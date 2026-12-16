"""Retrospective classification of death by day 365 from diagnosis using pancreatic tumour RNA."""

from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

from tabbench_bio.io_utils import atomic_write_json, download_file

from .molecular import _survival
from .tissue import expression_panel, gene_map, geo_metadata

_ICGC = "https://object.genomeinformatics.org/icgc25k-open/"
_GDC = "https://api.gdc.cancer.gov/"
# Release 28 has conflicting raw counts for the same sample, analysis, accession
# and Ensembl ID in PACA-CA. Exclude these IDs across all five cohorts. The list
# was determined from all 242 Canadian expression files before survival selection.
_AMBIGUOUS = frozenset(
    """
ENSG00000054654 ENSG00000062038 ENSG00000070614 ENSG00000075884 ENSG00000082805
ENSG00000089486 ENSG00000100181 ENSG00000100644 ENSG00000100865 ENSG00000103047
ENSG00000115896 ENSG00000125388 ENSG00000131558 ENSG00000136960 ENSG00000140395
ENSG00000140543 ENSG00000140545 ENSG00000140553 ENSG00000143198 ENSG00000145451
ENSG00000145990 ENSG00000146143 ENSG00000148357 ENSG00000149187 ENSG00000149256
ENSG00000149927 ENSG00000151338 ENSG00000152270 ENSG00000158623 ENSG00000159307
ENSG00000159733 ENSG00000162105 ENSG00000164023 ENSG00000166111 ENSG00000166548
ENSG00000166862 ENSG00000168434 ENSG00000168447 ENSG00000168807 ENSG00000170044
ENSG00000171914 ENSG00000175344 ENSG00000175806 ENSG00000178974 ENSG00000182732
ENSG00000183715 ENSG00000184232 ENSG00000185261 ENSG00000185630 ENSG00000189229
ENSG00000196083 ENSG00000196326 ENSG00000198125 ENSG00000204929 ENSG00000205592
ENSG00000205832 ENSG00000211445 ENSG00000215182 ENSG00000215529 ENSG00000224078
ENSG00000225657 ENSG00000228252 ENSG00000230561 ENSG00000231160 ENSG00000233806
ENSG00000235590 ENSG00000240761 ENSG00000244607 ENSG00000245322 ENSG00000245937
ENSG00000249413 ENSG00000249751 ENSG00000249835 ENSG00000250025 ENSG00000250156
ENSG00000251364 ENSG00000251574 ENSG00000253111 ENSG00000253496 ENSG00000254562
ENSG00000255458 ENSG00000258654 ENSG00000258760 ENSG00000259146 ENSG00000259673
ENSG00000260141 ENSG00000260264 ENSG00000260517 ENSG00000260528 ENSG00000261064
""".split()
)
# Hash canonical manifests, not API pagination, record order or irrelevant metadata.
_MANIFESTS = {
    "PACA-AU": "264f6b2f842084af869593e9a5e70a7ef48a8bc2bfc7633681eebca16020970c",
    "PACA-CA": "a022ecb175b52698f185c02698888f326c0465777987f7b30e7486db682a6a38",
    "TCGA-PAAD": "5f9e10f6f6368577a5ed87560729eb51384132d1a26c10bcf6c361e519fd7b6f",
    "CPTAC-3": "887c59ea3f1d2215cc906735d1d489a129340f2b30a0895b2cbc6c8d78d75719",
}


def _verify(project, manifest):
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if digest != _MANIFESTS[project]:
        raise ValueError(f"{project}: clinical or RNA source manifest changed ({digest})")


def _manifest(root, project, fetch, *args):
    """Keep verified metadata in the private raw cache for offline reassembly."""
    path = root / f"{project}-{_MANIFESTS[project]}.json"
    if path.is_file():
        records = json.loads(path.read_text(encoding="utf-8"))
        _verify(project, records)
        return records
    records = fetch(project, *args)
    _verify(project, records)
    atomic_write_json(path, records)
    return records


def _fetch(root, assets):
    def fetch(item):
        filename, (url, checksum) = item
        download_file(url, root / filename, checksum=checksum, algorithm="md5", timeout=180)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, assets.items()))


def _gdc_manifest(project, whitelist):
    filters = {
        "cases.project.project_id": project,
        "data_type": "Gene Expression Quantification",
        "analysis.workflow_type": "STAR - Counts",
        "access": "open",
    }
    if project == "CPTAC-3":
        filters["cases.primary_site"] = "Pancreas"
    query = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": k, "value": [v]}} for k, v in filters.items()
        ],
    }
    fields = (
        "file_id,md5sum,cases.submitter_id,cases.index_date,cases.demographic.vital_status,"
        "cases.demographic.days_to_death,cases.diagnoses.days_to_last_follow_up,"
        "cases.follow_ups.days_to_follow_up,cases.samples.sample_type,cases.samples.submitter_id"
    )
    response = requests.get(
        _GDC + "files",
        params={"filters": json.dumps(query), "fields": fields, "size": 2000},
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()["data"]
    assert len(data["hits"]) == data["pagination"]["total"]
    records = []
    for hit in data["hits"]:
        (case,) = hit["cases"]
        patient = case["submitter_id"]
        primary = [
            s["submitter_id"]
            for s in case["samples"]
            if s["sample_type"] in ("Primary Tumor", "Additional - New Primary")
        ]
        if not primary or patient not in whitelist:
            continue
        # A CPTAC aliquot can pool several primary samples from one patient.
        assert len(primary) == len(case["samples"]), "Mixed GDC tissue types"
        assert case["index_date"] == "Diagnosis", "Unexpected GDC survival origin"
        demo = case["demographic"]
        status = demo["vital_status"].lower()
        # Missing death times must never be replaced with a last-contact date.
        times = [d.get("days_to_last_follow_up") for d in case.get("diagnoses", [])]
        times.extend(f.get("days_to_follow_up") for f in case.get("follow_ups", []))
        days = (
            demo.get("days_to_death")
            if status == "dead"
            else max((t for t in times if t is not None), default=None)
        )
        records.append((patient, min(primary), hit["file_id"], hit["md5sum"], status, days))
    return sorted(records)


def _gdc(root, project, whitelist):
    records = _manifest(root, project, _gdc_manifest, whitelist)
    m = pd.DataFrame(records, columns=["patient", "sample", "file", "md5", "status", "days"])
    m = m.drop_duplicates("patient").set_index("patient")
    assert set(m.index) == whitelist
    y = _survival(m.status, m.days, 365)
    rows = m.loc[y.index]
    _fetch(root, {r.file + ".tsv": (_GDC + "data/" + r.file, r.md5) for r in rows.itertuples()})
    counts = {}
    for patient, file in rows.file.items():
        frame = pd.read_csv(
            root / f"{file}.tsv", sep="\t", comment="#", usecols=["gene_id", "unstranded"]
        )
        counts[patient] = frame.set_index("gene_id").unstranded
    return pd.DataFrame(counts), y


def _icgc_manifest(project):
    params = {"list-type": 2, "prefix": f"release_28/data/{project}/"}
    keys = {}
    while True:
        response = requests.get(_ICGC, params=params, timeout=120)
        response.raise_for_status()
        page = ElementTree.fromstring(response.content)
        for obj in page.findall("{*}Contents"):
            key = obj.findtext("{*}Key")
            if key.endswith(".gz") and key.split("/")[4] in ("exp_seq", "donor", "specimen"):
                keys[key] = obj.findtext("{*}ETag").strip('"')
        if page.findtext("{*}IsTruncated") == "false":
            break
        params["continuation-token"] = page.findtext("{*}NextContinuationToken")
        assert params["continuation-token"]
    donors = {k.split("/")[3] for k in keys if "/exp_seq/" in k}
    return {k: v for k, v in keys.items() if k.split("/")[3] in donors}


def _deduplicate_counts(frame):
    # PACA-CA repeats reads with different normalized values. Only collapse
    # identical observations. A conflicting raw count requires a fresh audit.
    fields = ["icgc_sample_id", "analysis_id", "raw_data_accession", "gene_id"]
    unique = frame.loc[~frame.gene_id.isin(_AMBIGUOUS)].drop_duplicates([*fields, "raw_read_count"])
    assert not unique.duplicated(fields).any(), "Conflicting ICGC read counts"
    return unique.groupby("gene_id").raw_read_count.sum()


def _eligible_specimen(s, diagnosis):
    """Apply the same pathology and collection rules before ranking either cohort."""
    if not s.specimen_type.startswith("Primary tumour"):
        return False
    histology = s.tumour_histological_type.lower()
    if "acinar" in histology or "ampull" in diagnosis.lower() or "ampull" in histology:
        return False
    assert s.tumour_confirmed in {"yes", "no", ""}
    # PACA-AU often supplies a specific invasive histology without a separate
    # confirmation. A primary-site label alone cannot override a negative flag.
    if s.tumour_confirmed == "no" and not (
        "carcinoma" in histology or "with invasion" in histology
    ):
        return False
    if s.specimen_donor_treatment_type not in {"", "no treatment", "surgery"}:
        return False
    return s.specimen_interval == "" or 0 <= int(s.specimen_interval) <= 90


def _icgc(root, project):
    keys = _manifest(root, project, _icgc_manifest)
    files = {"_".join(k.split("/")[3:]): (_ICGC + k, checksum) for k, checksum in keys.items()}
    _fetch(root, files)

    def header(kind):
        with gzip.open(root / f"{kind}.tsv.gz", "rt") as stream:
            return stream.readline().rstrip("\n").split("\t")

    def metadata(kind):
        rows = []
        for name in sorted(files):
            if f"_{kind}_" in name:
                with gzip.open(root / name, "rt", encoding="utf-8") as stream:
                    rows.extend(line.rstrip("\n").split("\t") for line in stream)
        return pd.DataFrame(rows, columns=header(kind))

    donors = metadata("donor").set_index("icgc_donor_id")
    specimens = metadata("specimen").set_index("icgc_specimen_id")
    assert donors.index.is_unique and specimens.index.is_unique
    status = donors.donor_vital_status.replace("deceased", "dead")
    days = pd.to_numeric(donors.donor_survival_time.replace("", np.nan))
    follow = pd.to_numeric(donors.donor_interval_of_last_followup.replace("", np.nan))
    days = days.fillna(follow.where(status.eq("alive")))
    # Same diagnosis origin in both countries, independent of specimen interval.
    y = _survival(status, days, 365)
    cols = [
        "icgc_donor_id",
        "icgc_sample_id",
        "icgc_specimen_id",
        "analysis_id",
        "raw_data_accession",
        "gene_id",
        "raw_read_count",
    ]
    names = header("exp_seq")
    selected = {}
    for donor in y.index:
        paths = sorted(root / f for f in files if f.startswith(f"{donor}_exp_seq_"))
        frame = pd.concat([pd.read_csv(p, sep="\t", names=names, usecols=cols) for p in paths])
        assert frame.icgc_donor_id.eq(donor).all()
        candidates = {}
        for (specimen, sample), df in frame.groupby(["icgc_specimen_id", "icgc_sample_id"]):
            s = specimens.loc[specimen]
            assert s.icgc_donor_id == donor
            if not _eligible_specimen(s, donors.at[donor, "donor_diagnosis_icd10"]):
                continue
            assert not s.specimen_interval or int(s.specimen_interval) < days.at[donor]
            counts = _deduplicate_counts(df.loc[df.gene_id.str.startswith("ENSG")])
            if (counts > 0).sum() <= 1000:
                continue
            rank = (s.specimen_type != "Primary tumour - solid tissue", -counts.sum(), sample)
            candidates[rank] = counts
        if candidates:
            selected[donor] = candidates[min(candidates)]
    return pd.DataFrame(selected).fillna(0), y.loc[list(selected)]


def _kirby(root):
    m = geo_metadata(root / "GSE79668_series_matrix.txt.gz")
    y = _survival(
        m["patient survival status"].str.lower(), m["survival time (days)"].astype(float), 365
    )
    counts = pd.read_csv(root / "GSE79668_51_tumors_sharedgenecounts.txt.gz", sep="\t", index_col=0)
    ids = []
    for title in m.loc[y.index, "title"]:
        (match,) = [c for c in counts if title == c or title.startswith(c + "_")]
        ids.append(match)
    assert len(set(ids)) == len(y)
    counts = counts[ids]
    counts.columns = y.index
    counts.index = counts.index.str.rsplit("_", n=1).str[-1]
    return counts, y


def pdac(root):
    tcga = set(pd.read_csv(root / "nicolle.txt", sep="\t")["Tumor Sample ID"].str[:12])
    cptac = set(pd.read_json(root / "cao.json").patientId)
    assert len(tcga) == 150 and len(cptac) == 140
    mapping = gene_map(root, "ensembl_gene_id", coding=True).drop(_AMBIGUOUS, errors="ignore")
    parts = {}
    for name, (counts, y) in {
        "TCGA-PAAD": _gdc(root, "TCGA-PAAD", tcga),
        "CPTAC-3": _gdc(root, "CPTAC-3", cptac),
        "PACA-AU": _icgc(root, "PACA-AU"),
        "PACA-CA": _icgc(root, "PACA-CA"),
        "GSE79668": _kirby(root),
    }.items():
        symbols = counts.index.str.split(".").str[0].map(mapping)
        parts[name] = counts.groupby(symbols).sum().T, y
    return expression_panel(parts)
