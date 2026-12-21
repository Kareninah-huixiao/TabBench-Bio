import gzip
import hashlib
from zipfile import ZipFile

import pandas as pd
import pytest

from tabbench_bio.bio.loaders.clinical import gbm


@pytest.mark.parametrize(
    ("status", "death", "last", "expected"),
    [
        ("Dead", 100, 90, 100),
        ("Dead", 730, 729, 730),
        ("Dead", 900, 875, 730),
        ("Dead", 100, 120, None),
        ("Dead", None, 900, None),
        ("Alive", None, 729, None),
        ("Alive", None, 730, 730),
        ("Unknown", None, 900, None),
    ],
)
def test_target(status, death, last, expected):
    assert gbm._target(status, death, last) == expected


def test_cgga_archive_filters_and_aligns_profiles(tmp_path):
    with ZipFile(tmp_path / "clinical-325.zip", "w") as archive:
        archive.writestr(
            "clinical.txt",
            "CGGA_ID\tPRS_type\tHistology\tGrade\tAge\t1p19q_codeletion_status"
            "\tOS\tCensor (alive=0; dead=1)\n"
            "dead\tPrimary\tGBM\tWHO IV\t51\tNon-codel\t30\t1\n"
            "alive\tPrimary\tGBM\tWHO IV\t50\tNon-codel\t730\t0\n"
            "early\tPrimary\tGBM\tWHO IV\t54\tNon-codel\t500\t0\n"
            "lgg\tPrimary\tA\tWHO II\t49\tNon-codel\t450\t1\n"
            "recur\tRecurrent\tGBM\tWHO IV\t51\tNon-codel\t10\t1\n"
            "codel\tPrimary\tGBM\tWHO IV\t50\tCodel\t300\t1\n",
        )
        archive.writestr("__MACOSX/._clinical.txt", "metadata")
    with ZipFile(tmp_path / "counts-325.zip", "w") as archive:
        archive.writestr("counts.txt", "gene_name\talive\tdead\tearly\nA\t7\t11\t2\nB\t1\t3\t5\n")
    X, y = gbm._cgga(tmp_path, 325, pd.Series({"A": "ENSG1"}))
    assert X.index.tolist() == y.index.tolist() == ["dead", "alive"]
    assert X.columns.tolist() == ["ENSG1"]
    assert X.ENSG1.tolist() == [11, 7]
    assert y.tolist() == [30, 730]


@pytest.fixture
def hit():
    case = {
        "case_id": "test-id",
        "submitter_id": "TCGA-06-0000",
        "index_date": "Diagnosis",
        "diagnoses": [
            {
                "age_at_diagnosis": 18_000,
                "classification_of_tumor": "primary",
                "prior_treatment": "No",
                "primary_diagnosis": "Glioblastoma",
            }
        ],
        "samples": [{"sample_type": "Primary Tumor", "days_to_sample_procurement": 0}],
        "demographic": {"vital_status": "Dead", "days_to_death": 100},
    }
    entity = {
        "entity_submitter_id": "TCGA-06-0000-01A-01R-0010-41",
        "entity_type": "aliquot",
        "entity_id": "q",
    }
    return {
        "cases": [case],
        "file_id": "file",
        "md5sum": "checksum",
        "associated_entities": [entity],
    }


def test_gdc_candidate_requires_diagnostic_primary_tumor_and_fixed_centre(hit):
    case = hit["cases"][0]
    entity = hit["associated_entities"][0]
    assert gbm._candidate(hit, "TCGA-GBM")["group"] == "TCGA-Henry-Ford"
    entity["entity_submitter_id"] = "TCGA-06-0000-01A-01R-0010-01"
    assert gbm._candidate(hit, "TCGA-GBM") is None
    entity["entity_submitter_id"] = "TCGA-06-0000-02A-01R-0010-41"
    assert gbm._candidate(hit, "TCGA-GBM") is None
    case["index_date"] = "Sample Procurement"
    assert gbm._candidate(hit, "CPTAC-3") is None


def test_manifest_rejects_unverified_cached_records(tmp_path):
    (tmp_path / f"gdc-{gbm._MANIFEST_SHA256}.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="source manifest changed"):
        gbm._cached_manifest(tmp_path)


@pytest.mark.parametrize("offset", [-365, -31, -30, 0, 30, 31])
def test_all_pooled_samples_must_meet_procurement_window(hit, offset):
    hit["cases"][0]["samples"].append(
        {"sample_type": "Primary Tumor", "days_to_sample_procurement": offset}
    )
    assert (gbm._candidate(hit, "CPTAC-3") is not None) == (abs(offset) <= 30)


def test_progression_diagnosis_cannot_qualify_a_non_gbm_primary(hit):
    diagnoses = hit["cases"][0]["diagnoses"]
    diagnoses.append(dict(diagnoses[0], classification_of_tumor="Progression"))
    diagnoses[0]["primary_diagnosis"] = "Astrocytoma, NOS"
    assert gbm._candidate(hit, "TCGA-GBM") is None


@pytest.mark.parametrize(
    ("category", "notes", "exclude"),
    [
        ("Item in special subset", "BCR was notified that case was LGG.", True),
        ("Item in special subset", "Necrosis study", False),
        ("Item may not meet study protocol", "Case identified as a secondary GBM", True),
        ("History of unacceptable prior treatment related to a prior/other malignancy", "", True),
    ],
)
def test_only_approved_disqualifying_annotations_are_excluded(category, notes, exclude):
    flag = {"category": category, "notes": notes, "entity_type": "case", "status": "Approved"}
    assert gbm._excluded(flag) == exclude
    assert not gbm._excluded(dict(flag, status="Rescinded"))


def test_manifest_checks_pathology_and_aliquot_ancestors(hit, tmp_path, monkeypatch):
    sample = hit["cases"][0]["samples"][0]
    analyte = {"analyte_id": "rna", "aliquots": [{"aliquot_id": "q"}]}
    sample.update(sample_id="s", portions=[{"portion_id": "p", "analytes": [analyte]}])
    flags = []

    def query(endpoint, filters, fields):
        if endpoint == "annotations":
            return flags
        return [hit] if filters["cases.project.project_id"] == ["CPTAC-3"] else []

    monkeypatch.setattr(gbm, "_query", query)
    qc = tmp_path / "pathology.txt"
    qc.write_text("PATIENT_ID\tEXPERT_PATH_REVIEW\nTCGA-06-0000\tFAIL\n")
    assert gbm._gdc_manifest(tmp_path) == []
    qc.write_text("PATIENT_ID\tEXPERT_PATH_REVIEW\nTCGA-06-0000\tPASS\n")
    assert len(gbm._gdc_manifest(tmp_path)) == 1
    flags.append(
        {
            "entity_id": "rna",
            "entity_type": "analyte",
            "status": "Approved",
            "category": "Item flagged DNU",
        }
    )
    assert gbm._gdc_manifest(tmp_path) == []
    flags[0].update(category="Item is noncanonical", notes="Tumor Adjacent Normal")
    assert gbm._gdc_manifest(tmp_path) == []
    flags[0]["notes"] = "No Matching Normal"
    assert len(gbm._gdc_manifest(tmp_path)) == 1
    analyte["aliquots"][0]["aliquot_id"] = "unrelated"
    with pytest.raises(AssertionError, match="does not contribute"):
        gbm._gdc_manifest(tmp_path)


def test_reassigned_symbol_matches_by_gene_id_and_uses_unstranded_counts(tmp_path):
    path = tmp_path / "genes.gtf.gz"
    with gzip.open(path, "wt") as stream:
        for symbol, gene, kind in [
            ("NAA38", "ENSG00000128534.3", "protein_coding"),
            ("LSMD1", "ENSG00000183011.9", "protein_coding"),
            ("ambiguous", "ENSG1.1", "protein_coding"),
            ("ambiguous", "ENSG2.1", "pseudogene"),
        ]:
            stream.write(
                f'1\tsource\tgene\t1\t2\t.\t+\t.\tgene_id "{gene}"; '
                f'gene_name "{symbol}"; gene_type "{kind}";\n'
            )
    ids = gbm._cgga_gene_ids(path)
    assert "ambiguous" not in ids
    data = (
        b"gene_id\tgene_name\tgene_type\tunstranded\tstranded_second\n"
        b"ENSG00000128534.8\tLSM8\tprotein_coding\t11\t21\n"
        b"ENSG00000183011.13\tNAA38\tprotein_coding\t12\t22\n"
    )
    (tmp_path / "file.tsv").write_bytes(data)
    record = {"file": "file", "patient": "patient", "md5": hashlib.md5(data).hexdigest()}
    counts = gbm._count_file(tmp_path, record)
    assert counts[ids["NAA38"]] == 11
    assert counts[ids["LSMD1"]] == 12
