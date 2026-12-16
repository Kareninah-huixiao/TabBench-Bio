"""Network-free protocol checks and an opt-in audit of the actual source releases."""

import gzip
import hashlib
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.benchmark import TabBenchBio
from tabbench_bio.bio.adapter import bio_raw_to_dataset, load_bio_dataset
from tabbench_bio.bio.datasets import get_spec, resolve_dataset_names, runnable_specs
from tabbench_bio.bio.fingerprint import spec_fingerprint
from tabbench_bio.bio.loaders import get_loader
from tabbench_bio.bio.loaders.clinical import RECIPES, ClinicalLoader, _assemble
from tabbench_bio.bio.loaders.clinical.ehr import (
    _admissions,
    _blood_pressure,
    _event_codes,
    _hospital_blocks,
    _indicators,
    _last_labs,
    _pressure_average,
)
from tabbench_bio.bio.loaders.clinical.molecular import _survival
from tabbench_bio.bio.loaders.clinical.pdac import (
    _MANIFESTS,
    _deduplicate_counts,
    _eligible_specimen,
    _manifest,
    _verify,
)
from tabbench_bio.bio.loaders.clinical.tissue import (
    _betas,
    expression_panel,
    gene_map,
    geo_metadata,
)
from tabbench_bio.bio.sample_order import sample_order_fingerprint
from tabbench_bio.dashboard_data import dataset_metadata, modality_memberships
from tabbench_bio.site import _dataset_overview, _samples_features_figdata
from tabbench_bio.tuning import selection_split

# Raw widths after encoding. The benchmark learns a narrower set in each training fold.
EXPECTED = {
    "Clinical-PDAC-OS1y": (528, 17747, 172),
    "Clinical-CRC": (957, 898, 483),
    "Clinical-DIVINE": (5789, 60, 1038),
    "Clinical-eICU": (1631, 587, 137),
    "Clinical-NAFLD-Fibrosis": (550, 15828, [107, 151, 137, 110, 45]),
    "Clinical-Placenta-GA": (1061, 30000, None),
    "Clinical-4C-eGFR": (645, 77, None),
    "Clinical-RCC-OS24m": (720, 202, 380),
    "Clinical-GAinS-SRS1": (477, 2760, 271),
    "Clinical-NHANES-HbA1c": (12112, 66, None),
}


def test_original_roster_and_cache_identities_are_unchanged():
    # Snapshot from 54ecf23, before the clinical extension. Include task and
    # iteration order as well as the raw cache and TCGA alignment identities.
    roster = [
        [
            (name, spec_fingerprint(get_spec(name)), sample_order_fingerprint(name))
            for name in resolve_dataset_names(None, task)
            if not get_spec(name).clinical
        ]
        for task in ("classification", "regression")
    ]
    assert [len(names) for names in roster] == [33, 13]
    assert hashlib.sha256(json.dumps(roster).encode()).hexdigest() == (
        "f2d879db3a5cb7aef273cf8a0d11fd2e6130145b16b3e29aa5ada367c5169cd0"
    )


def test_clinical_roster_is_a_second_modality_without_new_primary_categories():
    specs = [s for s in runnable_specs() if s.clinical]
    assert {s.bio_id for s in specs} == set(EXPECTED)
    assert {s.fetch_id for s in specs} == RECIPES.keys()
    cfg = {
        "datasets_classification": [s.bio_id for s in specs if s.is_classification],
        "datasets_regression": [s.bio_id for s in specs if not s.is_classification],
    }
    rows = dataset_metadata({"grid": cfg})
    assert len(rows) == len(specs) == 10
    existing = {s.modalities[0] for s in runnable_specs() if not s.clinical}
    for name, (primary, secondary) in modality_memberships(rows).items():
        assert primary in existing and secondary == "Clinical"
        spec = get_spec(name)
        assert not spec.redistributable and spec.license and spec.citation
        assert spec.download_files and all(
            a["algorithm"] == "sha256" for a in spec.download_files.values()
        )
        assert isinstance(get_loader(spec), ClinicalLoader)
        assert (spec.target, spec.problem_type, spec.group_column) == RECIPES[spec.fetch_id][1:]


def test_clinical_recipe_rejects_a_different_endpoint_before_download(tmp_path):
    spec = replace(get_spec("Clinical-CRC"), target="age")
    with pytest.raises(ValueError, match="expected crc"):
        get_loader(spec, cache_dir=tmp_path).fetch(spec)


def test_legacy_positioning_uses_primary_modality_and_a_separate_clinical_flag(tmp_path):
    rows = _dataset_overview(str(tmp_path), {"cache_dir": str(tmp_path)}, ["Clinical-CRC"], {})
    assert rows[0]["Type"] == "Metagenomics" and rows[0]["Clinical"] == "Yes"
    rows[0].update({"# Samples": 957, "# Features": 898})
    figure = _samples_features_figdata(rows)
    assert list(figure["modality_colors"]) == ["Metagenomics"]
    assert len(figure["points"]) == 1 and figure["points"][0]["clinical"]


def test_anonymous_shuffle_preserves_alignment_and_five_group_class_support():
    spec = get_spec("Clinical-CRC")
    index = pd.Index([f"person_{i}" for i in range(10)])
    X = pd.DataFrame({"assay": np.arange(10)}, index=index)
    y = X.assay % 2
    g = X.assay // 2
    raw = _assemble(spec, X, y, g)
    assert raw.X.index.equals(pd.RangeIndex(10))
    assert raw.X.assay.tolist() != list(range(10))
    assert raw.X.equals(_assemble(spec, X, y, g).X)
    assert np.array_equal(raw.y, raw.X.assay % 2)
    assert np.array_equal(raw.groups, raw.X.assay // 2)
    with pytest.raises(AssertionError, match="Misaligned"):
        _assemble(spec, X, y.iloc[::-1], g)
    with pytest.raises(AssertionError, match="five"):
        _assemble(spec, X, y, g.clip(upper=3))
    with pytest.raises(AssertionError, match="Class missing"):
        _assemble(spec, X, y.mask(g.eq(0), 0), g)
    with pytest.raises(AssertionError, match="Duplicate clinical"):
        _assemble(spec, X.assign(assay=0), y, g)


def test_survival_requires_known_outcome_and_preserves_cutoff():
    times = pd.Series([365, 366, 365, 366, 200, 400, 0, np.nan, -1])
    statuses = pd.Series(
        ["dead", "dead", "alive", "alive", "alive", "unknown", "dead", "dead", "dead"]
    )
    assert _survival(statuses, times, 365).to_dict() == {0: 1, 1: 0, 3: 0}


def test_icgc_eligibility_requires_pathology_and_checks_timing_before_ranking():
    s = SimpleNamespace(
        specimen_type="Primary tumour - solid tissue",
        tumour_confirmed="no",
        tumour_histological_type="",
        specimen_interval="90",
        specimen_donor_treatment_type="no treatment",
    )
    assert not _eligible_specimen(s, "C25")
    s.tumour_histological_type = "Pancreatic Ductal Adenocarcinoma"
    assert _eligible_specimen(s, "C25")
    assert not _eligible_specimen(s, "Periampullary")
    s.tumour_confirmed = "yes"
    s.specimen_interval = "91"
    assert not _eligible_specimen(s, "C25")
    s.specimen_interval = ""
    s.specimen_donor_treatment_type = "chemotherapy"
    assert not _eligible_specimen(s, "C25")
    s.specimen_donor_treatment_type = "surgery"
    s.tumour_histological_type = "Acinar Cell Carcinoma"
    assert not _eligible_specimen(s, "C25")
    s.specimen_type = "Metastasis"
    s.tumour_histological_type = ""
    assert not _eligible_specimen(s, "C25")


def test_canadian_reads_deduplicated_before_sum_and_conflicts_fail_closed():
    frame = pd.DataFrame(
        {
            "icgc_sample_id": ["s"] * 4,
            "analysis_id": ["a", "a", "b", "b"],
            "raw_data_accession": ["r", "r", "other", "other"],
            "gene_id": ["gene", "gene", "gene", "ENSG00000054654"],
            "raw_read_count": [7, 7, 3, 500],
        }
    )
    assert _deduplicate_counts(frame).to_dict() == {"gene": 10}
    frame.loc[0, "raw_read_count"] = 20
    with pytest.raises(AssertionError, match="Conflicting"):
        _deduplicate_counts(frame)
    with pytest.raises(ValueError, match="manifest changed"):
        _verify("PACA-CA", {"unexpected": "file"})


def test_private_manifest_cache_offline_rebuild_and_tamper_detection(tmp_path, monkeypatch):
    records = {"verified": "file"}
    digest = hashlib.sha256(json.dumps(records).encode()).hexdigest()
    monkeypatch.setitem(_MANIFESTS, "mock", digest)
    assert _manifest(tmp_path, "mock", lambda project: records) == records
    assert _manifest(tmp_path, "mock", pytest.fail) == records
    (tmp_path / f"mock-{digest}.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        _manifest(tmp_path, "mock", pytest.fail)


def test_expression_panel_intersects_before_normalization():
    a = pd.DataFrame({"large": [1e6], "shared": [3], "other": [1]}, index=["a"])
    b = pd.DataFrame({"other": [2], "shared": [6]}, index=["b"])
    X, y, groups = expression_panel(
        {"A": (a, pd.Series([0], index=a.index)), "B": (b, pd.Series([1], index=b.index))}
    )
    assert X.columns.tolist() == ["other", "shared"]
    np.testing.assert_allclose(X, np.log1p([[250000, 750000], [250000, 750000]]))
    assert X.index.equals(y.index) and X.index.equals(groups.index)


def test_geo_characteristics_follow_each_sample_and_reject_conflicts(tmp_path):
    path = tmp_path / "matrix.gz"
    header = (
        "!Sample_geo_accession\tA\tB\n"
        "!Sample_characteristics_ch1\tAge: 21\tstatus: stage: 1\n"
        "!Sample_characteristics_ch1\tstatus: stage: 2\tage: 35\n"
        "!Sample_characteristics_ch1\tother: value\t\n"
    )
    with gzip.open(path, "wt") as f:
        f.write(header)
    m = geo_metadata(path)
    assert m.age.tolist() == ["21", "35"]
    assert m.status.tolist() == ["stage: 2", "stage: 1"]
    assert pd.isna(m.at["B", "other"])
    with gzip.open(path, "wt") as f:
        f.write(header + "!Sample_characteristics_ch1\tAge: 99\t\n")
    with pytest.raises(AssertionError, match="Conflicting GEO"):
        geo_metadata(path)


def test_gene_map_drops_ambiguous_withdrawn_and_empty_ids_before_coding_filter(tmp_path):
    (tmp_path / "hgnc.txt").write_text(
        "symbol\tentrez_id\tensembl_gene_id\tlocus_group\tstatus\n"
        "A\t1\tambiguous\tprotein-coding gene\tApproved\n"
        "B\t2\tambiguous\tother\tApproved\n"
        "C\t3\tunique\tprotein-coding gene\tApproved\n"
        "D\t4\t\tprotein-coding gene\tApproved\n"
        "E\t5\told\tprotein-coding gene\tWithdrawn\n"
    )
    assert gene_map(tmp_path, "ensembl_gene_id", coding=True).to_dict() == {"unique": "C"}


def test_beta_matching_by_sample_not_order_and_missing_values_retained(tmp_path):
    path = tmp_path / "series_matrix.txt.gz"
    with gzip.open(path, "wt") as f:
        f.write('!series_matrix_table_begin\n"ID_REF"\t"B"\t"A"\n"cg1"\t0.4\tNA\n"cg2"\t0.3\t0.1\n')
    X = _betas(path, ["A", "B"], {"cg1"})
    assert X.columns.tolist() == ["cg1"]
    assert np.isnan(X.iloc[0, 0]) and X.iloc[1, 0] == pytest.approx(0.4)


def test_mortality_contradiction_can_be_in_a_later_icu_stay():
    patient = pd.DataFrame(
        {
            "patientunitstayid": [10, 11, 12, 13, 14, 15],
            "patienthealthsystemstayid": [1, 1, 2, 3, 4, 5],
            "uniquepid": [1, 1, 2, 3, 4, 5],
            "unitvisitnumber": [1, 2, 1, 1, 1, 1],
            "unitdischargestatus": ["Alive", "Expired", "Alive", "Alive", "Alive", "Alive"],
            "hospitaldischargestatus": "Alive",
            "hospitaldischargeyear": 2015,
            "hospitaladmitoffset": [0, 0, 0, 1, 0, 0],
            "age": "50",
            "unitdischargeoffset": [400, 500, 360, 400, 501, 361],
            "hospitaldischargeoffset": 500,
        }
    )
    assert _admissions(patient).index.tolist() == [15]


def test_six_hour_landmark_tests_collection_and_revision_and_vital_order():
    lab = pd.DataFrame(
        {
            "patientunitstayid": 1,
            "labname": "K",
            "labid": range(5),
            "labresultoffset": [200, 100, 300, 380, -1441],
            "labresultrevisedoffset": [360, 100, 361, 350, 10],
            "labresult": [4, 3, 9, 10, 11],
        }
    )
    assert _last_labs(lab).loc[1, "lab_K"] == 4
    vitals = pd.DataFrame(
        {
            "patientunitstayid": 1,
            "vitalaperiodicid": range(4),
            "observationoffset": [360, 0, 361, 359],
            "noninvasivesystolic": [140, 120, 190, 50],
            "noninvasivediastolic": 80,
            "noninvasivemean": 100,
        }
    )
    assert _blood_pressure(vitals).loc[1, "noninvasivesystolic_last"] == 140
    vitals["noninvasivesystolic"] = [80, 120, 190, 50]
    vitals["noninvasivemean"] = [80, 125, 100, 100]
    record = _blood_pressure(vitals).loc[1]
    assert record.noninvasivesystolic_last == 120
    assert np.isnan(record.noninvasivemean_last)


def test_hospital_assignment_is_order_independent_and_preserves_whole_sites():
    sites = pd.Series([1, 1, 2, 3, 4, 5, 6, 6])
    blocks = _hospital_blocks(sites)
    assert blocks.nunique() == 5 and blocks.groupby(sites).nunique().eq(1).all()
    assert blocks.equals(_hospital_blocks(sites.iloc[::-1]).sort_index())


def test_full_paths_distinguish_repeated_leaf_names_and_absent_records():
    frame = pd.DataFrame(
        {
            "patientunitstayid": [1, 1, 2, 3],
            "path": ["cardiac/multiple", "cardiac/multiple", "lung/multiple", "No Health Problems"],
        }
    )
    codes = _event_codes(frame, "path", "history", pd.Index([1, 2, 3, 4]))
    assert codes["history_cardiac/multiple"].tolist() == [1, 0, 0, 0]
    assert codes["history_lung/multiple"].tolist() == [0, 1, 0, 0]
    assert codes["history_No Health Problems"].tolist() == [0, 0, 1, 0]
    assert codes.history_recorded.tolist() == [1, 1, 1, 0]


def test_nhanes_averages_distinguish_missing_and_mixed_zero_readings():
    readings = pd.DataFrame([[None, None], [0, 0], [75, 0], [0, 60, 80], [65, 75, 85], [None, 72]])
    np.testing.assert_allclose(
        _pressure_average(readings, diastolic=True), [np.nan, 0, 75, 70, 80, 72]
    )
    np.testing.assert_allclose(
        _pressure_average(pd.DataFrame([[120, 110, 118], [None, 130, 120]]), diastolic=False),
        [114, 120],
    )


@pytest.mark.parametrize("fold", [1, 4])
def test_placenta_small_regression_holdout_retries_singleton_study(tmp_path, fold):
    name = "Clinical-Placenta-GA"
    studies = np.repeat(
        ["GSE98224", "GSE100197", "GSE71678", "GSE169598", "GSE307289"], [48, 82, 343, 96, 492]
    )
    groups = pd.Series(np.random.default_rng(42).permutation(studies))
    bench = TabBenchBio(
        [], [name], cache_dir=str(tmp_path), cv_folds=5, random_state=fold, train_subsample=20
    )
    frame = pd.DataFrame({"target": np.arange(len(groups), dtype=float)})
    train, _ = bench._split(frame, name, SimpleNamespace(groups=groups.to_numpy()))
    bench._training_groups[name] = groups
    sample = bench._subsample_train(train, name + "_0")
    assert sample.index.equals(train.sample(n=20, random_state=fold).index)
    g = groups.loc[sample.index]
    assert g.value_counts().min() == 1
    spec = {"validation_fraction": 0.2, "seed": fold}
    inner, valid = selection_split(sample, g, spec, False)
    assert min(len(inner), len(valid)) >= 2
    assert set(g.iloc[inner]).isdisjoint(g.iloc[valid])
    assert sorted([*inner, *valid]) == list(range(20))
    for a, b in zip((inner, valid), selection_split(sample, g, spec, False), strict=True):
        np.testing.assert_array_equal(a, b)


def test_grouped_regression_rejects_impossible_split():
    frame = pd.DataFrame({"target": range(20)})
    with pytest.raises(AssertionError, match="too small"):
        selection_split(
            frame, pd.Series([0] * 19 + [1]), {"seed": 1, "validation_fraction": 0.2}, False
        )


def test_regression_redraw_only_when_no_group_can_be_held_out(tmp_path):
    name = "Clinical-Placenta-GA"
    bench = TabBenchBio([], [name], cache_dir=str(tmp_path), train_subsample=20, random_state=0)
    frame = pd.DataFrame({"target": range(100)})
    groups = pd.Series(0, index=frame.index)
    groups.loc[frame.sample(n=20, random_state=0).index] = 1
    bench._training_groups[name] = groups
    draw = bench._subsample_train(frame, name + "_0")
    assert draw.index.equals(frame.sample(n=20, random_state=1).index)
    assert groups.loc[draw.index].value_counts().min() >= 2


def test_small_training_draw_keeps_class_quotas_and_allows_grouped_tuning(tmp_path):
    name = "Clinical-eICU"
    bench = TabBenchBio([name], [], cache_dir=str(tmp_path), train_subsample=20, random_state=0)
    train = pd.DataFrame({"target": [0] * 54 + [1] * 6})
    groups = pd.Series(["a", "b", "c"] * 20)
    bench._training_groups[name] = groups
    # The standard draw puts both positives in group c.
    first = train.loc[train.target == 1].sample(n=2, random_state=0)
    assert groups.loc[first.index].nunique() == 1
    sample = bench._subsample_train(train, name + "_0")
    assert sample.target.value_counts().to_dict() == {0: 18, 1: 2}
    assert groups.loc[sample.index[sample.target == 1]].nunique() == 2
    changed = train.copy()
    changed.insert(0, "assay", np.arange(len(train)))
    assert sample.index.equals(bench._subsample_train(changed, name + "_0").index)


def test_indicators_preserve_missingness_and_test_only_codes_are_dropped(tmp_path):
    frame = pd.DataFrame({"category": ["A", "B", None, "C"], "lab": [1, 2, 3, 4]})
    X = _indicators(frame, ["category"])
    assert X.loc[2].drop("lab").isna().all()
    X["target"] = [0, 1, 1, 0]
    bench = TabBenchBio(["Clinical-eICU"], [], cache_dir=str(tmp_path))
    train, test = bench._fit_apply_features(X.iloc[:3], X.iloc[3:], "Clinical-eICU_0")
    assert train.columns.equals(test.columns)
    assert "category_C" not in train and "category_B" in train


def test_existing_grouped_task_keeps_original_draw_and_constant_features(tmp_path):
    name = "TCGA-BRCA-Histology"
    key = name + "_0"
    bench = TabBenchBio(
        [name, "Clinical-eICU"],
        [],
        cache_dir=str(tmp_path),
        train_subsample=20,
        random_state=0,
        bio_max_features=3,
    )
    bench._training_groups[name] = pd.Series(["a", "b", "c"] * 20)
    frame = pd.DataFrame(
        {
            "a": np.arange(60),
            "b": np.arange(60) + 1,
            "constant": 0,
            "c": np.arange(60) + 2,
            "d": np.arange(60) + 3,
            "missing": np.nan,
            "target": [0] * 54 + [1] * 6,
        }
    )
    # With the pre-extension draw, both positives belong to one group. Only
    # clinical recipes may retry that draw or remove a training constant.
    draw = bench._subsample_train(frame, key)
    expected = [59, 33, 56, 45, 4, 7, 32, 22, 11, 48, 2, 31, 30, 42, 37, 10, 26, 53, 38, 28]
    assert draw.index.tolist() == expected
    held_out = frame.drop(draw.index)
    train, test = bench._fit_apply_features(draw, held_out, key)
    columns = ["constant", "c", "d", "target"]
    pd.testing.assert_frame_equal(train, draw[columns])
    pd.testing.assert_frame_equal(test, held_out[columns])


@pytest.mark.skipif("TABBENCH_CLINICAL_CACHE" not in os.environ, reason="opt-in source audit")
@pytest.mark.parametrize("name", EXPECTED)
def test_clinical_release(name):
    """Cold cache downloads multiple GB. Reuse a verified source cache when available."""
    root = os.environ["TABBENCH_CLINICAL_CACHE"]
    spec = get_spec(name)
    raw = load_bio_dataset(name, cache_dir=root)
    n, p, labels = EXPECTED[name]
    assert raw.X.shape == (n, p) and raw.X.columns.is_unique
    assert raw.X.index.equals(raw.y.index) and raw.X.index.equals(raw.groups.index)
    assert not raw.X.duplicated().any()
    assert raw.groups.nunique() == 5 and raw.groups.notna().all()
    assert np.isfinite(raw.y).all() and not np.isinf(raw.X.to_numpy()).any()
    if spec.fetch_id == "olink":
        assert raw.X.isna().sum().sum() == 9 and raw.X.isna().any(axis=1).sum() == 5
        assert not raw.X.eq(0).any().any() and raw.X.lt(0).any().any()
    elif spec.fetch_id == "divine":
        site_e = raw.X.loc[raw.groups.eq("Hospital E")]
        assert site_e[["frailty_No", "alcohol", "depression", "statins_pre"]].isna().all().all()
    elif spec.fetch_id == "eicu":
        assert set(raw.X.history_recorded) == set(raw.X.diagnosis_recorded) == {0, 1}
    elif spec.fetch_id == "gains":
        assert raw.X.isna().mean().le(0.5).sum() == 183
    elif spec.fetch_id in {"fibrosis", "pdac", "placenta"}:
        # A screen for near-identical tissue profiles, not an identity guarantee.
        between = raw.groups.to_numpy()[:, None] != raw.groups.to_numpy()
        assert np.corrcoef(raw.X.fillna(0).to_numpy())[between].max() < 0.99
    if spec.problem_type == "binary":
        assert raw.y.sum() == labels
    elif spec.problem_type == "multiclass":
        assert raw.y.value_counts().sort_index().tolist() == labels
    else:
        assert raw.y.nunique() >= 20
    forbidden = {
        "hospitaladmitoffset",
        "hospitaladmitsource",
        "hospitalid",
        "exitus_days",
        "ceiling",
        "covid_wave",
        "charlson_index",
        "analytics_available",
        "symptoms_days",
        "LBXGH",
        "LBXSGL",
        "LBXGLU",
        "LBXIN",
        "LBXSOSSI",
        "SEQN",
        "WTSAF2YR",
        "patientunitstayid",
        "sample_id",
        "subject_id",
        "raw_sample_nr",
        "plate",
        spec.target,
        spec.group_column,
    }
    assert forbidden.isdisjoint(raw.X.columns)
    dataset = bio_raw_to_dataset(raw, max_features=None)
    assert dataset.features.shape == (n, p)
    frame = dataset.to_dataframe()
    held = []
    for fold in range(5):
        bench = TabBenchBio(
            [name] if spec.is_classification else [],
            [] if spec.is_classification else [name],
            cv_folds=5,
            random_state=fold,
            train_subsample=100,
            bio_max_features=10000,
            cache_dir=root,
        )
        train, test = bench._split(frame, name, dataset)
        assert set(raw.groups.loc[train.index]).isdisjoint(raw.groups.loc[test.index])
        assert raw.groups.loc[test.index].nunique() == 1
        bench._training_groups[name] = raw.groups
        key = name + "_0"
        for budget in (20, 50, 100, 200, 500, 1000, None):
            bench.train_subsample = budget
            sample = bench._subsample_train(train[["target"]], key)
            assert len(sample) == min(budget or len(train), len(train))
            groups = bench.training_groups(key, sample)
            # Tuned models use seed 42. REALMLP and TABM use the fold index
            # and enlarge validation for small multiclass draws.
            fraction = (
                max(0.2, sample.target.nunique() / len(sample)) if spec.is_classification else 0.2
            )
            for seed in [0, 1, 2, 3, 4, 42]:
                split = {"validation_fraction": 0.2 if seed == 42 else fraction, "seed": seed}
                inner, valid = selection_split(sample, groups, split, spec.is_classification)
                assert min(len(inner), len(valid)) >= 2
                assert set(groups.iloc[inner]).isdisjoint(groups.iloc[valid])
        bench.train_subsample = 100
        train, test = bench._fit_apply_features(bench._subsample_train(train, key), test, key)
        assert train.columns.equals(test.columns) and 1 < len(train.columns) <= 10001
        assert len(train) == 100
        assert np.array_equal(test.target, raw.y.loc[test.index])
        held.extend(test.index)
    assert sorted(held) == list(range(n))
