"""Overall survival capped at 24 months in adults with historical primary glioblastoma."""

import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from tabbench_bio.io_utils import atomic_write_json, download_file

from .tissue import expression_panel

_GDC = "https://api.gdc.cancer.gov/"
_CAP_DAYS = 730
_MANIFEST_SHA256 = "593924887b27dead2057ec2699da4bb6b252ac9d0ccec88cd41be6d73908425d"
_GDC_FIELDS = (
    "file_id,md5sum,associated_entities.entity_id,associated_entities.entity_submitter_id,"
    "associated_entities.entity_type,cases.case_id,cases.submitter_id,cases.index_date,"
    "cases.demographic.vital_status,cases.demographic.days_to_death,cases.diagnoses.primary_diagnosis,"
    "cases.diagnoses.age_at_diagnosis,cases.diagnoses.classification_of_tumor,"
    "cases.diagnoses.prior_treatment,cases.diagnoses.days_to_last_follow_up,"
    "cases.follow_ups.days_to_follow_up,cases.samples.sample_type,"
    "cases.samples.days_to_sample_procurement,cases.samples.sample_id,"
    "cases.samples.portions.portion_id,cases.samples.portions.analytes.analyte_id,"
    "cases.samples.portions.analytes.aliquots.aliquot_id"
)
_CASE_EXCLUSIONS = {
    "Case submitted is found to be a recurrence after submission",
    "Neoadjuvant therapy",
    "History of unacceptable prior treatment related to a prior/other malignancy",
    "Pathology outside specification",
    "Qualified in error",
}
_FILE_EXCLUSIONS = {"Duplicate item", "Item flagged DNU", "Center QC failed"}


def _query(endpoint, filters, fields):
    query = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": key, "value": values}}
            for key, values in filters.items()
        ],
    }
    response = requests.get(
        _GDC + endpoint,
        params={"filters": json.dumps(query), "fields": fields, "size": 5000},
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()["data"]
    assert len(data["hits"]) == data["pagination"]["total"]
    return data["hits"]


def _target(status, death, last_contact):
    if status == "Dead":
        if death is None or death <= 0 or last_contact > death:
            return None
        return min(death, _CAP_DAYS)
    if status == "Alive" and last_contact >= _CAP_DAYS:
        return _CAP_DAYS
    return None


def _candidate(hit, project):
    (case,) = hit["cases"]
    if "index_date" not in case or case["index_date"] != "Diagnosis":
        return None
    diagnoses = case["diagnoses"]
    if project == "TCGA-GBM":
        (primary,) = [d for d in diagnoses if d["classification_of_tumor"] == "primary"]
        if primary["prior_treatment"] != "No":
            return None
    else:
        assert project == "CPTAC-3"
        (primary,) = diagnoses
    if primary["primary_diagnosis"] != "Glioblastoma":
        return None
    age = primary["age_at_diagnosis"]
    if age is None or age < 18 * 365.25:
        return None
    samples = case["samples"]
    if not samples or any(s["sample_type"] != "Primary Tumor" for s in samples):
        return None
    for sample in samples:
        offset = sample["days_to_sample_procurement"]
        if offset is not None and abs(offset) > 30:
            return None
    (entity,) = hit["associated_entities"]
    assert entity["entity_type"] == "aliquot"
    if project == "TCGA-GBM":
        barcode = entity["entity_submitter_id"].split("-")
        if (
            len(barcode) != 7
            or "-".join(barcode[:3]) != case["submitter_id"]
            or not barcode[3].startswith("01")
            or barcode[-1] != "41"
        ):
            return None
        group = "TCGA-Henry-Ford" if barcode[1] == "06" else "TCGA-other"
    else:
        group = "CPTAC"
    followup = [d["days_to_last_follow_up"] for d in diagnoses if "days_to_last_follow_up" in d]
    if "follow_ups" in case:
        followup.extend(
            f["days_to_follow_up"] for f in case["follow_ups"] if "days_to_follow_up" in f
        )
    last = max((x for x in followup if x is not None), default=0)
    demo = case["demographic"]
    death = demo["days_to_death"] if "days_to_death" in demo else None
    days = _target(demo["vital_status"], death, last)
    if days is None:
        return None
    return {
        "patient": case["submitter_id"],
        "group": group,
        "file": hit["file_id"],
        "md5": hit["md5sum"],
        "days": days,
    }


def _lineage(hit):
    """Trace each primary sample contributing to the file's single, possibly pooled aliquot."""
    (entity,) = hit["associated_entities"]
    aliquot = entity["entity_id"]
    linked = {hit["file_id"], aliquot}
    for sample in hit["cases"][0]["samples"]:
        for portion in sample["portions"]:
            if "analytes" not in portion:
                continue
            for analyte in portion["analytes"]:
                if any(q["aliquot_id"] == aliquot for q in analyte["aliquots"]):
                    linked.update(
                        (sample["sample_id"], portion["portion_id"], analyte["analyte_id"])
                    )
        assert sample["sample_id"] in linked, "GDC sample does not contribute to RNA aliquot"
    return linked


def _excluded(flag):
    if flag["status"] != "Approved":
        return False
    if flag["category"] in _FILE_EXCLUSIONS:
        return True
    if flag["category"] == "Item is noncanonical":
        return flag["notes"] == "Tumor Adjacent Normal"
    if flag["entity_type"] != "case":
        return False
    if flag["category"] in _CASE_EXCLUSIONS:
        return True
    # These broad categories also contain unrelated notifications.
    return (
        flag["category"] == "Item may not meet study protocol" and "secondary GBM" in flag["notes"]
    ) or (flag["category"] == "Item in special subset" and "case was LGG" in flag["notes"])


def _gdc_manifest(root):
    qc = pd.read_csv(root / "pathology.txt", sep="\t", comment="#").set_index("PATIENT_ID")
    assert qc.index.is_unique and qc.EXPERT_PATH_REVIEW.isin(["PASS", "FAIL"]).all()
    failed = set(qc.index[qc.EXPERT_PATH_REVIEW == "FAIL"])
    records = {}
    for project in ("TCGA-GBM", "CPTAC-3"):
        filters = {
            "cases.project.project_id": [project],
            "data_type": ["Gene Expression Quantification"],
            "analysis.workflow_type": ["STAR - Counts"],
            "access": ["open"],
            "cases.samples.sample_type": ["Primary Tumor"],
        }
        if project == "CPTAC-3":
            filters["cases.primary_site"] = ["Brain"]
        for hit in _query("files", filters, _GDC_FIELDS):
            record = _candidate(hit, project)
            if record is None or record["patient"] in failed:
                continue
            case = hit["cases"][0]["case_id"]
            assert case not in records, "Multiple eligible GBM RNA files for one patient"
            records[case] = record, _lineage(hit)

    excluded = set()
    ids = sorted(records)
    for i in range(0, len(ids), 70):
        flags = _query(
            "annotations",
            {"case_id": ids[i : i + 70]},
            "case_id,category,entity_type,entity_id,notes,status",
        )
        for flag in flags:
            if _excluded(flag):
                excluded.add(
                    flag["case_id"] if flag["entity_type"] == "case" else flag["entity_id"]
                )
    manifest = [
        row
        for case, (row, linked) in records.items()
        if case not in excluded and linked.isdisjoint(excluded)
    ]
    assert len({r["patient"] for r in manifest}) == len(manifest)
    assert len({r["file"] for r in manifest}) == len(manifest)
    return sorted(manifest, key=lambda r: r["patient"])


def _cached_manifest(root):
    path = root / f"gdc-{_MANIFEST_SHA256}.json"
    exists = path.is_file()
    rows = json.loads(path.read_text(encoding="utf-8")) if exists else _gdc_manifest(root)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != _MANIFEST_SHA256:
        raise ValueError(f"GBM: GDC clinical or RNA source manifest changed ({digest})")
    if not exists:
        atomic_write_json(path, rows)
    return rows


def _count_file(root, record):
    fname = record["file"] + ".tsv"
    path = download_file(
        _GDC + "data/" + record["file"],
        root / fname,
        checksum=record["md5"],
        algorithm="md5",
        timeout=180,
    )
    frame = pd.read_csv(
        path, sep="\t", comment="#", usecols=["gene_id", "gene_name", "gene_type", "unstranded"]
    )
    coding = frame.gene_type.eq("protein_coding") & ~frame.gene_name.duplicated(keep=False)
    counts = frame.loc[coding].set_index("gene_id").unstranded
    counts.index = counts.index.str.split(".").str[0]
    assert counts.index.is_unique
    return counts.rename(record["patient"])


def _gdc_parts(root, manifest):
    with ThreadPoolExecutor(max_workers=5) as pool:
        samples = list(pool.map(lambda row: _count_file(root, row), manifest))
    m = pd.DataFrame(manifest).set_index("patient")
    assert all(s.index.equals(samples[0].index) for s in samples)
    X = pd.concat(samples, axis=1, verify_integrity=True).T
    assert X.index.equals(m.index)
    return {name: (X.loc[block.index], block.days) for name, block in m.groupby("group")}


def _cgga_gene_ids(path):
    """Resolve CGGA symbols in the annotation used to quantify the reads."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if "\tgene\t" in line:
                attrs = dict(re.findall(r'(\w+) "([^"]+)"', line.split("\t", 8)[8]))
                rows.append(
                    (attrs["gene_name"], attrs["gene_id"].split(".")[0], attrs["gene_type"])
                )
    genes = pd.DataFrame(rows, columns=["symbol", "id", "biotype"])
    coding = genes.biotype.eq("protein_coding") & ~genes.symbol.duplicated(keep=False)
    ids = genes.loc[coding].set_index("symbol").id
    assert ids.is_unique
    return ids


def _read_cgga(path, **kwargs):
    with ZipFile(path) as archive:
        (member,) = [
            name
            for name in archive.namelist()
            if name.endswith(".txt") and not name.startswith("__MACOSX/")
        ]
        with archive.open(member) as stream:
            return pd.read_csv(stream, sep="\t", **kwargs)


def _cgga(root, batch, gene_ids):
    clinical = _read_cgga(root / f"clinical-{batch}.zip").set_index("CGGA_ID")
    assert clinical.index.is_unique
    primary = (
        clinical.PRS_type.eq("Primary")
        & clinical.Histology.eq("GBM")
        & clinical.Grade.eq("WHO IV")
        & clinical.Age.ge(18)
        & ~clinical["1p19q_codeletion_status"].eq("Codel")
    )
    c = clinical.loc[primary]
    status = c["Censor (alive=0; dead=1)"]
    eligible = c.OS.gt(0) & (status.eq(1) | (status.eq(0) & c.OS.ge(_CAP_DAYS)))
    y = c.OS.loc[eligible].clip(upper=_CAP_DAYS)
    wanted = {"gene_name", *y.index}
    counts = _read_cgga(
        root / f"counts-{batch}.zip",
        usecols=wanted.__contains__,
    ).set_index("gene_name")
    assert set(counts.columns) == set(y.index) and counts.index.is_unique
    shared = counts.index.intersection(gene_ids.index)
    X = counts.loc[shared, y.index].T
    X.columns = gene_ids.loc[shared]
    return X, y


def gbm_survival(root):
    manifest = _cached_manifest(root)
    gene_ids = _cgga_gene_ids(root / "gencode.v19.annotation.gtf.gz")
    parts = {
        **_gdc_parts(root, manifest),
        **{f"CGGA-{batch}": _cgga(root, batch, gene_ids) for batch in (325, 693)},
    }
    assert set(parts) == {"TCGA-Henry-Ford", "TCGA-other", "CPTAC", "CGGA-325", "CGGA-693"}
    all_ids = [str(pid) for _, y in parts.values() for pid in y.index]
    assert len(set(all_ids)) == len(all_ids), "Participant ID repeats across GBM sources"
    X, days, groups = expression_panel(parts)
    assert np.isfinite(days).all() and days.gt(0).all() and days.le(_CAP_DAYS).all()
    return X, days * 24 / _CAP_DAYS, groups
