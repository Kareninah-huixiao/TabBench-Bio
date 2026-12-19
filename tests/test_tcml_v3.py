"""Validation tests for the clean-slate TCML v3.0 run bundle (no SLURM execution)."""

import importlib.util
import json
from pathlib import Path

import pytest

from tabbench_bio.bio.datasets import runnable_specs
from tabbench_bio.config import load_config
from tabbench_bio.model_registry import MODEL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
TCML_DIR = REPO_ROOT / "scripts/tcml_v3"


def _load_module(name):
    spec = importlib.util.spec_from_file_location(f"tcml_v3_{name}", TCML_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tdc_rerun_is_limited_to_corrected_and_new_datasets(tmp_path):
    planner = _load_module("plan")
    grid = "grid_tdc_icc_aml.json"
    plan = planner.build_plan(run_root=tmp_path, grid_name=grid)
    assert plan["grid"] == grid
    assert planner._count_jobs_stdlib(REPO_ROOT, grid) == (
        len(plan["cpu_jobs"]),
        len(plan["gpu_jobs"]),
    )
    assert all(j["num_shards"] == 1 for j in plan["cpu_jobs"] + plan["gpu_jobs"])
    tdc = [s for s in runnable_specs() if s.source == "tdc"]
    assert len(tdc) == 6
    for cell in plan["cells"]:
        cfg = load_config(cell["config_path"])
        assert cfg["datasets_classification"] == [s.bio_id for s in tdc if s.is_classification]
        assert cfg["datasets_regression"] == [
            *(s.bio_id for s in tdc if not s.is_classification),
            "Clinical-ICC-OS18m",
            "AML-Cytarabine",
        ]


def test_tcml_v3_plan_generates_28_valid_cells_and_clean_jobs(tmp_path):
    plan_mod = _load_module("plan")
    run_root = tmp_path / "v3_clean"
    plan = plan_mod.build_plan(run_root=run_root, repo_root=REPO_ROOT)

    assert len(plan["cells"]) == 28
    assert plan["time_limit"] == 3600
    assert plan["cv_folds"] == 5
    assert plan["freeze_cell"] == "cap_25000"
    assert (run_root / "control/jobs.json").is_file()

    # Freeze reference cell must not exclude any dataset in benchmark_exclusions.json.
    exclusions = json.loads(
        (REPO_ROOT / "src/tabbench_bio/bio/data/benchmark_exclusions.json").read_text(
            encoding="utf-8"
        )
    )
    assert plan["freeze_cell"] not in exclusions["excluded_dataset_cells"]

    # Clean-slate guard refuses to re-plan over an existing job plan.
    with pytest.raises(AssertionError, match="existing job plan"):
        plan_mod.build_plan(run_root=run_root, repo_root=REPO_ROOT)

    # Stdlib counter used by login-node submit.sh matches full plan counts exactly.
    cpu_count, gpu_count = plan_mod._count_jobs_stdlib(REPO_ROOT)
    assert cpu_count == len(plan["cpu_jobs"])
    assert gpu_count == len(plan["gpu_jobs"])

    # Every cell config validates through load_config with uniform 3600s time limit.
    for entry in plan["cells"]:
        cfg_path = Path(entry["config_path"])
        assert cfg_path.is_file()
        cfg = load_config(str(cfg_path))
        assert cfg["autogluon_time_limit"] == 3600
        assert "DUMMY" in cfg["models"]
        assert "TABOMICS-8E" in cfg["models"]
        if entry["cell"] in {"cap_10000_n100", "cap_full"}:
            assert "AUTOGLUON" in cfg["models"]
        else:
            assert "AUTOGLUON" not in cfg["models"]

    # Tuned variants are included across all 28 cells; DUMMY runs in prepare (not duplicated).
    all_jobs = [*plan["cpu_jobs"], *plan["gpu_jobs"]]
    assert all(job["model"] != "DUMMY" for job in all_jobs)
    assert "DUMMY" in plan["environments"]["standard"]
    assert "TABOMICS-8E" in plan["environments"]["tabomics"]
    assert plan["environments"]["tabpfn4api"] == ["TABPFN-V4-API"]
    assert any(job["model"] == "TABPFN-V4-API" for job in plan["cpu_jobs"])
    tuned_models = {job["model"] for job in all_jobs if job["model"].endswith("-TUNED")}
    assert tuned_models == {"RF-TUNED", "XT-TUNED", "LR-TUNED", "XGB-TUNED", "NN_TORCH-TUNED"}

    # AUTOGLUON stays isolated to its own environment and is sharded 5 folds x 4 shards = 20/cell.
    ag_jobs = [job for job in plan["gpu_jobs"] if job["model"] == "AUTOGLUON"]
    assert {job["cell"] for job in ag_jobs} == {"cap_10000_n100", "cap_full"}
    assert len(ag_jobs) == 40
    assert {(j["seed_index"], j["num_shards"], j["shard_index"]) for j in ag_jobs} == {
        (s, 4, sh) for s in range(5) for sh in range(4)
    }
    assert plan["environments"]["autogluon"] == ["AUTOGLUON"]
    for profile, base_models in plan["environments"].items():
        assert (REPO_ROOT / "environments" / f"{profile}.txt").is_file()
        for base in base_models:
            assert base in MODEL_REGISTRY
        if profile != "autogluon":
            assert "AUTOGLUON" not in base_models

    # Large CPU and GPU cells have four shards per fold, including tuned models.
    gpu_ids = [j["job_id"] for j in plan["gpu_jobs"]]
    cpu_ids = [j["job_id"] for j in plan["cpu_jobs"]]
    assert len(gpu_ids) == len(set(gpu_ids)) and len(cpu_ids) == len(set(cpu_ids))
    cap_full_tabpfn = [
        j for j in plan["gpu_jobs"] if j["cell"] == "cap_full" and j["model"] == "TABPFN-V3.5"
    ]
    assert len(cap_full_tabpfn) == 20
    assert {(j["seed_index"], j["num_shards"], j["shard_index"]) for j in cap_full_tabpfn} == {
        (s, 4, sh) for s in range(5) for sh in range(4)
    }
    cap_full_rf_tuned = [
        j for j in plan["cpu_jobs"] if j["cell"] == "cap_full" and j["model"] == "RF-TUNED"
    ]
    assert len(cap_full_rf_tuned) == 20
    cap_full_rf = [j for j in plan["cpu_jobs"] if j["cell"] == "cap_full" and j["model"] == "RF"]
    assert len(cap_full_rf) == 20


def test_firepfn_workers_use_private_triton_caches(tmp_path, monkeypatch):
    run = _load_module("run")
    plan = _load_module("plan").build_plan(run_root=tmp_path, repo_root=REPO_ROOT)
    (tmp_path / "control/smoke.ok").touch()
    (tmp_path / "results/split_manifest.json").touch()
    monkeypatch.setattr(run, "_venv_python", lambda root, profile: root / profile / "bin/python")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    caches = []

    def check_worker(command, *, env, check):
        cache = Path(env["TRITON_CACHE_DIR"])
        assert cache.is_dir() and cache != tmp_path
        caches.append(cache)

    monkeypatch.setattr(run.subprocess, "run", check_worker)
    jobs = [i for i, job in enumerate(plan["gpu_jobs"]) if job["model"] == "FIREPFN"]
    for index in jobs[:2]:
        run.cmd_worker(plan, "gpu", index, threads=16)
    assert len(set(caches)) == 2
    assert all(not cache.exists() for cache in caches)


def test_tcml_v3_shell_and_sbatch_scripts_use_lf_and_expected_slurm_flags():
    shell_files = ("setup.sbatch", "worker.sbatch", "submit.sh")
    for name in shell_files:
        raw = (TCML_DIR / name).read_bytes()
        assert b"\r\n" not in raw, f"{name} must use LF line endings for Linux SLURM"
        assert raw.startswith(b"#!/usr/bin/env bash\n")

    submit_text = (TCML_DIR / "submit.sh").read_text(encoding="utf-8")
    for expected in (
        "--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G",
        "--partition=day",
        "--partition=L40Sday --account=l40s --gres=gpu:L40S:1",
        "--kill-on-invalid-dep=yes",
        "--resume",
        "smoke.ok",
        "ARRAY_CHUNK_SIZE=1000",
        "afterany:${prev_id}",
        "JOB_OFFSET",
        "EXPECTED_CPU_COUNT",
        "tbb-v3-env",
        "--job-name=tbb-v3-prep",
        "tbb-v3-prep",
        "tbb-v3-smoke",
        "tbb-v3-cpu",
        "tbb-v3-gpu",
        "tbb-v3-finalize",
        "--dry-run",
    ):
        assert expected in submit_text

    setup_text = (TCML_DIR / "setup.sbatch").read_text(encoding="utf-8")
    assert "EXPECTED_CPU_COUNT" in setup_text and "EXPECTED_GPU_COUNT" in setup_text

    # No executable script references legacy v2.0 baseline SQLite merging.
    for path in TCML_DIR.iterdir():
        if path.is_file() and path.suffix != ".md":
            assert "baseline.sqlite" not in path.read_text(encoding="utf-8")

    raw_grid = json.loads((REPO_ROOT / "configs/grid_sweep_all.json").read_text(encoding="utf-8"))
    assert raw_grid["time_limit"] == 3600


def test_mark_fully_skipped_jobs_done_materializes_dummy_skips_and_respects_shards(
    tmp_path, monkeypatch
):
    from tabbench_bio.config import config_for_cell
    from tabbench_bio.doctor import check_results
    from tabbench_bio.result_store import ResultRepository, consolidate_results

    monkeypatch.setenv("TABBENCH_WRITER_ID", "tbb-v3-prep")

    run_mod = _load_module("run")

    results_dir = tmp_path / "results"
    skip_dir = results_dir / "cap_2000_n200"
    live_dir = results_dir / "cap_2000_n100"
    skip_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    for cell_dir, n_train in ((skip_dir, 200), (live_dir, 100)):
        cfg = config_for_cell(
            2000,
            n_train,
            datasets=["OpenML-1458", "GEO-GSE10893"],
            datasets_regression=[],
            models=["DUMMY", "RF"],
            limits={},
            overrides={},
            n_rep=1,
            cv_folds=2,
            time_limit=3600,
            out_dir=str(cell_dir),
            cache_dir=str(tmp_path / ".cache"),
            test_size=0.2,
            random_state=42,
            min_samples_per_class=10,
        )
        (cell_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        # Simulate cmd_prepare having run only `--model DUMMY` under tbb-v3-prep.
        repo = ResultRepository(cell_dir, {**cfg, "models": ["DUMMY"]})
        for seed in (0, 1):
            if n_train == 200:
                for ds_key in ("GEO-GSE10893_0", "OpenML-1458_0"):
                    repo.write(
                        {
                            "dataset": ds_key,
                            "model": "DUMMY",
                            "status": "skip",
                            "reason": "duplicate_cell",
                            "error": "duplicate_cell",
                            "n_train_samples": 120,
                            "n_test_samples": 30,
                        },
                        seed=seed,
                    )
            else:
                # Shard 0 (GEO-GSE10893, Gene Expression sorts first) skipped; shard 1 (OpenML-1458) live.
                repo.write(
                    {
                        "dataset": "GEO-GSE10893_0",
                        "model": "DUMMY",
                        "status": "skip",
                        "reason": "duplicate_cell",
                        "error": "duplicate_cell",
                        "n_train_samples": 80,
                        "n_test_samples": 20,
                    },
                    seed=seed,
                )

    plan = {
        "run_root": str(tmp_path),
        "results_dir": str(results_dir),
        "cv_folds": 2,
        "cells": [
            {"cell": "cap_2000_n200", "config_path": str(skip_dir / "config.json")},
            {"cell": "cap_2000_n100", "config_path": str(live_dir / "config.json")},
        ],
        "cpu_jobs": [
            {
                "job_id": "cpu-0000",
                "cell": "cap_2000_n200",
                "model": "RF",
                "seed_index": None,
                "num_shards": 1,
                "shard_index": 0,
            },
            {
                "job_id": "cpu-0001",
                "cell": "cap_2000_n100",
                "model": "RF",
                "seed_index": None,
                "num_shards": 2,
                "shard_index": 0,
            },
            {
                "job_id": "cpu-0002",
                "cell": "cap_2000_n100",
                "model": "RF",
                "seed_index": None,
                "num_shards": 2,
                "shard_index": 1,
            },
        ],
        "gpu_jobs": [],
    }
    run_mod._materialize_prepare_skips(plan)
    run_mod._mark_fully_skipped_jobs_done(plan)
    assert (tmp_path / "control/done/cpu-0000.done").is_file()
    assert (tmp_path / "control/done/cpu-0001.done").is_file()
    assert not (tmp_path / "control/done/cpu-0002.done").exists()
    # Peer skip rows were persisted: cap_2000_n200 is complete; cap_2000_n100 has only the live shard pending.
    db = consolidate_results(results_dir)
    issues = check_results(db)
    assert all("cap_2000_n200" not in issue and "GEO-GSE10893_0" not in issue for issue in issues)
    repo = ResultRepository.from_root(results_dir, cell="cap_2000_n200")
    for seed in (0, 1):
        for ds_key in ("GEO-GSE10893_0", "OpenML-1458_0"):
            attempt = repo.current(seed, ds_key, "RF")
            assert attempt is not None and (attempt.status, attempt.reason) == (
                "skip",
                "duplicate_cell",
            )


def test_submit_sh_resume_windows_stay_below_slurm_max_array_size():
    submit_text = (TCML_DIR / "submit.sh").read_text(encoding="utf-8")
    assert "JOB_OFFSET=${chunk_offset}" in submit_text
    assert "windows.setdefault(idx // chunk_size, []).append(idx)" in submit_text
    assert "rel = [idx - offset for idx in windows[window]]" in submit_text
