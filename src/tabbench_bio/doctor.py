"""Read-only checks for an installed benchmark and its caches."""

import importlib.util
import io
import json
import math
import os
import pickle
import re
import sqlite3
import subprocess
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from itertools import product
from pathlib import Path

import pandas as pd

from tabbench_bio.bio.cache import load_cached_raw
from tabbench_bio.bio.datasets import load_specs
from tabbench_bio.bio.fingerprint import spec_fingerprint, validate_cached_spec
from tabbench_bio.io_utils import read_lf_bytes, read_result_blob
from tabbench_bio.model_metadata import load_model_catalog
from tabbench_bio.model_registry import MODEL_REGISTRY, canonical_model_key
from tabbench_bio.model_run import model_python
from tabbench_bio.resources import resource_root
from tabbench_bio.seeds import get_seeds
from tabbench_bio.web_metadata import SKILL_NAME

CHECKOUT = resource_root()


def check_metadata(root: Path) -> list[str]:
    problems = []
    try:
        load_model_catalog(root)
    except (OSError, ValueError) as exc:
        problems.append(f"Invalid model metadata/catalog: {exc}")
    for key, spec in MODEL_REGISTRY.items():
        profile = root / "environments" / f"{spec.environment}.txt"
        if not profile.is_file():
            problems.append(f"{key}: missing environment profile {profile}")
        if spec.estimator is not None:
            module, _ = spec.estimator.split(":")
            if importlib.util.find_spec(module) is None:
                problems.append(f"{key}: missing adapter module {module}")
    return problems


def check_skill(root: Path, site_dir: Path | None = None) -> list[str]:
    canonical = root / "skills" / SKILL_NAME
    source = canonical / "SKILL.md"
    if not source.is_file():
        return [f"Missing canonical skill: {source}"]
    problems = []
    if "license: EUPL-1.2" not in source.read_text(encoding="utf-8").splitlines():
        problems.append(f"{source}: expected license: EUPL-1.2")
    web = root.parent / "web" if root.name == "_resources" else root / "src/tabbench_bio/web"
    destinations = [(web, False)]
    if site_dir is not None:
        destinations.append((site_dir, True))
    for destination, required in destinations:
        copy = destination / "skill.md"
        if required and not copy.is_file():
            problems.append(f"Missing generated skill asset: {copy}")
        elif copy.is_file() and read_lf_bytes(copy) != read_lf_bytes(source):
            problems.append(f"Stale skill copy: {copy}; rebuild the site")
    return problems


def check_cache(cache_dir: Path) -> list[str]:
    specs = load_specs()
    problems = []
    raw_root = cache_dir / "bio"
    for path in sorted((raw_root / "datasets").glob("*.pkl")):
        try:
            raw = load_cached_raw(raw_root, path.stem)
            assert raw.bio_id in specs, f"{path}: dataset no longer registered"
            validate_cached_spec(raw, specs[raw.bio_id])
            specs[raw.bio_id].validate_target(raw.y, reported_type=raw.problem_type)
        except (AssertionError, ValueError, OSError, EOFError, pickle.UnpicklingError) as exc:
            problems.append(str(exc))
    for directory in sorted((cache_dir / "datasets_processed").glob("seed_*")):
        if not directory.is_dir():
            continue
        metadata = directory / "split_params.json"
        if not metadata.is_file() and "_frozen_" in directory.name:
            metadata = (
                directory.with_name(directory.name.split("_frozen_", 1)[0]) / "split_params.json"
            )
        if not metadata.is_file():
            problems.append(f"{directory}: missing split fingerprints; rebuild this cache")
            continue
        params = json.loads(metadata.read_text(encoding="utf-8"))
        if "dataset_specs" in params:
            for name, fingerprint in params["dataset_specs"].items():
                if name not in specs or spec_fingerprint(specs[name]) != fingerprint:
                    problems.append(f"{directory}: stale split specification for {name}")
        for path in directory.glob("*/dataset_spec.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            name = record["bio_id"]
            if name not in specs or spec_fingerprint(specs[name]) != record["spec_sha256"]:
                problems.append(f"{path.parent}: stale split specification for {name}")
        for frame in directory.rglob("*_train.pkl"):
            if "dataset_specs" not in params and not (frame.parent / "dataset_spec.json").is_file():
                problems.append(f"{frame}: missing dataset fingerprint; rebuild this cache")
    return problems


def check_adapter(key: str) -> list[str]:
    key = canonical_model_key(key)
    if key not in MODEL_REGISTRY:
        return [f"Unknown model: {key}"]
    try:
        python = model_python(MODEL_REGISTRY[key].environment)
    except AssertionError as exc:
        return [str(exc)]
    environment = dict(os.environ)
    environment.pop("PYTHONHOME", None)
    result = subprocess.run(
        [
            python,
            "-c",
            "import sys; from tabbench_bio.models.estimator import verify_estimator; "
            "verify_estimator(sys.argv[1])",
            key,
        ],
        env=environment,
        capture_output=True,
        text=True,
    )
    return (
        [] if result.returncode == 0 else [f"{key}: adapter import failed\n{result.stderr.strip()}"]
    )


def check_result_problem_types(path: Path) -> list[str]:
    """Compare registry tasks with run configs and complete out-of-fold targets."""
    specs = load_specs()
    problems = set()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        configs = {
            cell: json.loads(config)
            for cell, config in connection.execute("SELECT cell, config_json FROM cells")
        }
        for config in configs.values():
            for task in ("classification", "regression"):
                for name in config[f"datasets_{task}"]:
                    spec = specs.get(name)
                    if spec is None:
                        continue
                    try:
                        spec.validate_task(task)
                    except ValueError as exc:
                        problems.add(str(exc))

        columns = {row[1] for row in connection.execute("PRAGMA table_info(attempts)")}
        if "ground_truth_hash" not in columns:
            return sorted(problems)

        # A single holdout or incomplete shard can legitimately omit a class.
        folds = defaultdict(dict)
        for cell, key, seed, digest in connection.execute(
            "SELECT DISTINCT cell, dataset, seed, ground_truth_hash FROM attempts "
            "WHERE ground_truth_hash IS NOT NULL AND status='pass'"
        ):
            previous = folds[cell, key].setdefault(seed, digest)
            if previous != digest:
                problems.add(f"{cell}/{key}: conflicting recorded targets for fold {seed}")
        checked = set()
        for (cell, key), hashes in folds.items():
            config = configs.get(cell)
            spec = specs.get(key.removesuffix("_0"))
            if (
                not spec
                or not config
                or not config["cv_folds"]
                or set(hashes) != set(get_seeds(config))
            ):
                continue
            if spec.problem_type == "multiclass" and config.get("max_classes") == 2:
                continue
            identity = (key, frozenset(hashes.values()))
            if identity in checked:
                continue
            checked.add(identity)
            try:
                targets = pd.concat(
                    pd.read_csv(
                        io.BytesIO(read_result_blob(connection, digest)),
                        dtype=str,
                        keep_default_na=False,
                    )["target"]
                    for digest in hashes.values()
                )
                spec.validate_target(targets)
            except (AssertionError, KeyError, ValueError, zlib.error) as exc:
                problems.add(f"{cell}/{key}: invalid recorded targets: {exc}")
    return sorted(problems)


def check_results(path: Path) -> list[str]:
    """Check outcome presence against the datasets, folds and models stored per cell."""
    problems = []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        dataset_keys = {
            row[0] for row in connection.execute("SELECT DISTINCT dataset FROM attempts")
        }
        for cell, config_json in connection.execute("SELECT cell, config_json FROM cells"):
            rows = connection.execute(
                "SELECT seed, dataset, model, status, reason FROM attempts WHERE cell = ? "
                "ORDER BY CASE WHEN status='skip' AND reason IN ('benchmark_exclusion','dummy_unavailable') "
                "THEN 2 WHEN status='pass' THEN 1 ELSE 0 END DESC, timestamp DESC, attempt_id DESC",
                (cell,),
            ).fetchall()
            counts = Counter(row[:3] for row in rows)
            present = {row[:3] for row in rows if row[3] in {"pass", "fail", "skip"}}
            current = {}
            for row in rows:
                current.setdefault(row[:3], row[3:])
            config = json.loads(config_json)
            models = {"DUMMY", *config["models"]} | {model for _, _, model in counts}
            datasets = {dataset for _, dataset, _ in counts}
            for name in config["datasets_classification"] + config["datasets_regression"]:
                name = name.replace("/", "_").replace("\\", "_")
                # Biological tasks have one curated target; retain additional recorded targets.
                datasets.add(f"{name}_0")
                datasets.update(key for key in dataset_keys if key.rsplit("_", 1)[0] == name)
            seeds = set(get_seeds(config)) | {seed for seed, _, _ in counts}
            missing = sorted(
                (seed, dataset, model)
                for seed, dataset, model in product(seeds, datasets, models)
                if (seed, dataset, model) not in present
            )
            duplicates = sorted((key, n) for key, n in counts.items() if n > 1)
            gate_violations = sorted(
                (seed, dataset, model, status)
                for (seed, dataset, model), (status, _) in current.items()
                if model != "DUMMY"
                and (seed, dataset, "DUMMY") in current
                and current[(seed, dataset, "DUMMY")][0] != "pass"
                and status != "skip"
            )
            if gate_violations:
                problems.append(
                    f"{cell}: {len(gate_violations)} DUMMY eligibility violations; "
                    f"other models must skip when DUMMY fails or skips; first 10: {gate_violations[:10]}"
                )
            if missing:
                problems.append(
                    f"{cell}: {len(missing)} missing split coordinates "
                    f"(seed, dataset, model); first 10: {missing[:10]}"
                )
            if duplicates:
                problems.append(
                    f"{cell}: {len(duplicates)} duplicate split coordinates "
                    f"({sum(n - 1 for _, n in duplicates)} extra attempts); "
                    f"first 10 (coordinate, count): {duplicates[:10]}"
                )
    return problems


def check_resource_metadata(
    path: Path,
    *,
    expected_cpus: int = 16,
    expected_memory_gib: int = 80,
    require_metadata: bool = False,
) -> tuple[list[str], dict[str, int]]:
    """Validate allocation fields, not peak usage or GPU VRAM; never rewrite records."""
    if expected_cpus <= 0 or expected_memory_gib <= 0:
        raise ValueError("Expected CPU and RAM budgets must be positive")
    issues = Counter()
    stats = Counter()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(attempts)")}
        if "record_json" not in columns:
            return ["Missing attempts.record_json; resource allocations cannot be verified"], {}
        for model, text in connection.execute(
            "SELECT model, record_json FROM attempts WHERE status IN ('pass','fail')"
        ):
            stats["attempted"] += 1
            try:
                record = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                record = None
            if not isinstance(record, dict):
                issues[(model, "invalid record_json; expected a JSON object")] += 1
                stats["mismatched_records"] += 1
                stats["missing_metadata"] += 1
                continue
            hardware = record.get("hardware") or {}
            profile = record.get("resource_profile") or ""
            if not isinstance(hardware, dict) or not isinstance(profile, str):
                issues[(model, "invalid hardware or resource_profile metadata type")] += 1
                stats["mismatched_records"] += 1
                stats["missing_metadata"] += 1
                continue
            cpu = {"slurm_cpus_per_task": record.get("slurm_cpus_per_task")}
            cpu["hardware.allocated_cpus"] = hardware.get("allocated_cpus")
            ram = {"slurm_memory_mb": record.get("slurm_memory_mb")}
            ram["hardware.allocated_memory_mb"] = hardware.get("allocated_memory_mb")
            # A profile label describes an intended budget, not an observed allocation.
            missing = not any(v is not None for v in cpu.values()) or not any(
                v is not None for v in ram.values()
            )
            match = re.search(r"-(\d+)c-(\d+)g(?:-|$)", profile) or re.search(
                r"-(\d+)-(\d+)gb$", profile
            )
            if match:
                cpu["resource_profile.cpus"] = int(match[1])
                ram["resource_profile.memory_mib"] = int(match[2]) * 1024
            stats["missing_metadata"] += missing
            mismatched = False
            for fields, expected in [(cpu, expected_cpus), (ram, expected_memory_gib * 1024)]:
                for field, value in fields.items():
                    if value is not None and (isinstance(value, bool) or value != expected):
                        issues[(model, f"{field}={value!r}; expected {expected}")] += 1
                        mismatched = True
            threads = hardware.get("model_threads")
            if threads is not None and (
                isinstance(threads, bool) or not isinstance(threads, (int, float)) or threads <= 0
            ):
                issues[
                    (model, f"hardware.model_threads={threads!r}; expected a positive count")
                ] += 1
                mismatched = True
            stats["mismatched_records"] += mismatched
            if require_metadata and missing:
                issues[(model, "missing CPU or system-RAM allocation metadata")] += 1
    problems = [
        f"{model}: {count} evaluations with {description}"
        for (model, description), count in sorted(issues.items())
    ]
    return problems, dict(stats)


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_nonnegative_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def check_result_records(path: Path) -> list[str]:
    """Validate required non-null metadata fields and artifact pointers without reading blobs."""
    issues = Counter()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(attempts)")}
        if "record_json" not in columns:
            return ["Missing attempts.record_json; record completeness cannot be verified"]
        has_hashes = {"prediction_hash", "probability_hash", "ground_truth_hash"} <= columns
        select = (
            "SELECT model, status, reason, record_json, "
            "prediction_hash, probability_hash, ground_truth_hash FROM attempts"
            if has_hashes
            else "SELECT model, status, reason, record_json, NULL, NULL, NULL FROM attempts"
        )
        for model, status, reason, text, pred_hash, proba_hash, truth_hash in connection.execute(
            select
        ):
            try:
                record = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                issues[(model, status, "invalid record_json")] += 1
                continue
            if not isinstance(record, dict):
                issues[(model, status, "invalid record_json")] += 1
                continue
            if status in ("pass", "fail"):
                for field in ("n_train_samples", "n_test_samples", "n_features"):
                    if field not in record or not _is_positive_int(record[field]):
                        issues[(model, status, f"missing or invalid {field}")] += 1
                task_type = record["task_type"] if "task_type" in record else None
                if task_type not in ("classification", "regression"):
                    issues[(model, status, "missing or invalid task_type")] += 1
                if status == "pass":
                    for field in ("train_time_s", "inference_time_s"):
                        if field not in record or not _is_nonnegative_number(record[field]):
                            issues[(model, status, f"missing or invalid {field}")] += 1
                    if has_hashes:
                        if pred_hash is None:
                            issues[(model, status, "missing prediction_hash")] += 1
                        if truth_hash is None:
                            issues[(model, status, "missing ground_truth_hash")] += 1
                        if task_type == "classification" and proba_hash is None:
                            issues[(model, status, "missing probability_hash")] += 1
                        elif task_type == "regression" and proba_hash is not None:
                            issues[
                                (model, status, "unexpected probability_hash on regression")
                            ] += 1
                else:
                    error = record["error"] if "error" in record else None
                    if not isinstance(error, str) or not error.strip():
                        issues[(model, status, "missing error message")] += 1
            elif status == "skip" and reason in (
                "duplicate_cell",
                "model_limit",
                "class_limit",
                "classification_only",
            ):
                for field in ("n_train_samples", "n_test_samples"):
                    if field not in record or not _is_positive_int(record[field]):
                        issues[(model, f"skip:{reason}", f"missing or invalid {field}")] += 1
    return [
        f"{model} ({status}): {count} attempts with {description}"
        for (model, status, description), count in sorted(issues.items())
    ]


def cmd_doctor(args) -> None:
    checks = [
        ("Registry and environment files", check_metadata(CHECKOUT)),
        ("Skill source and copies", check_skill(CHECKOUT, args.site_dir)),
        ("Dataset caches", check_cache(args.cache_dir)),
    ]
    if args.results is not None:
        checks.append(("Result split coverage", check_results(args.results)))
        checks.append(("Registry problem types", check_result_problem_types(args.results)))
        checks.append(("Result record completeness", check_result_records(args.results)))
        resource_problems, resource_stats = check_resource_metadata(
            args.results,
            expected_cpus=getattr(args, "expected_cpus", 16),
            expected_memory_gib=getattr(args, "expected_memory_gib", 80),
            require_metadata=getattr(args, "require_resource_metadata", False),
        )
        checks.append(("Recorded CPU/RAM budgets", resource_problems))
        if resource_stats.get("missing_metadata"):
            print(
                f"WARN {resource_stats['missing_metadata']} attempted evaluations lack complete "
                "CPU/RAM allocation metadata; their budgets are unverified. "
                "Use --require-resource-metadata to fail on missing values."
            )
    checks.extend((f"Adapter {key}", check_adapter(key)) for key in args.model)
    for name, problems in checks:
        print(f"{'FAIL' if problems else 'OK'} {name}")
        for problem in problems:
            print(f"  {problem}")
    if not args.model:
        print("Adapter imports not tested; use --model KEY to check its installed environment.")
    raise SystemExit(1 if any(problems for _, problems in checks) else 0)
