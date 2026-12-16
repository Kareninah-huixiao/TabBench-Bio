"""Pretreatment breast tumour expression and pathological complete response at surgery."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from .tissue import geo_metadata

# Platform, deposited pCR field, negative, positive and unreported codes.
_STUDIES = {
    "GSE16446": ("GPL570", "pcr", "0", "1", "NA"),
    "GSE25066": ("GPL96", "pathologic_response_pcr_rd", "RD", "pCR", "NA"),
    "GSE32646": ("GPL570", "pathologic response pcr ncr", "nCR", "pCR", None),
    "GSE41998": ("GPL571", "pcr", "No", "Yes", "0"),
    "GSE66305": ("GPL570", "pcr (1=yes)", "0", "1", None),
}


def _responses(study, m):
    _, field, negative, positive, missing = _STUDIES[study]
    calls = m[field]
    assert set(calls.dropna()) <= {negative, positive, missing}, f"Unknown pCR code in {study}"
    y = calls.map({negative: 0, positive: 1})
    assert m.title.is_unique and m.title.notna().all()
    if study == "GSE25066":
        # Keep I-SPY out of the pooled series as well as the standalone cohorts.
        assert m["sample id"].is_unique and m["sample id"].notna().all()
        assert set(m.source) <= {"ISPY", "MDACC", "LBJ/IN/GEI", "USO"}
        y = y.loc[m.source.ne("ISPY")]
    elif study == "GSE41998":
        # pcrrcb1 also counts minimal residual disease. Only pcr defines the target.
        assert m.loc[y.eq(1), "pcrrcb1"].eq("Yes").all()
    elif study == "GSE66305":
        assert m["disease state"].eq("HER2-positive breast cancer").all()
        assert y.notna().all(), "Missing CHER-LOB pCR call"
    return y.dropna().astype(int)


def _probe_genes(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip() == "!platform_table_begin":
                break
        probes = pd.read_csv(stream, sep="\t", usecols=["ID", "Gene ID"], dtype=str)
    genes = probes.set_index("ID")["Gene ID"]
    assert genes.index.is_unique and genes.index.notna().all()
    return genes[genes.str.fullmatch(r"[1-9][0-9]*", na=False)]


def _collapse_specimens(X, y, specimens):
    # Suffixes distinguish repeated profiles of the same baseline specimen.
    patient = specimens.str.extract(r"^([A-Z][0-9]{7})-[0-9]+$", expand=False)
    assert patient.notna().all() and specimens.is_unique
    assert X.index.equals(y.index) and y.index.equals(patient.index)
    assert y.groupby(patient).nunique().eq(1).all(), "Conflicting pCR calls for one specimen"
    return X.groupby(patient).median(), y.groupby(patient).first()


def _cohort(root, study):
    path = root / f"{study}.gz"
    m = geo_metadata(path)
    y = _responses(study, m)
    probes = pd.read_csv(path, sep="\t", comment="!", index_col="ID_REF")
    assert probes.index.is_unique and probes.columns.equals(m.index), "Misaligned GEO matrix"
    platform = _STUDIES[study][0]
    genes = _probe_genes(root / f"{platform}.gz")
    mapped = probes.index.astype(str).map(genes)
    X = probes[y.index].groupby(mapped).median().T
    if study == "GSE41998":
        return _collapse_specimens(X, y, m.loc[y.index, "specimen name"])
    return X, y


def breast_pcr(root):
    frames, labels, groups = [], [], []
    for study in _STUDIES:
        X, y = _cohort(root, study)
        frames.append(X)
        labels.append(y)
        groups.append(pd.Series(study, index=y.index))

    # Compare relative expression within a specimen across different array scales.
    panel = pd.concat(frames, join="inner", verify_integrity=True).sort_index(axis=1)
    assert panel.shape == (971, 12502) and np.isfinite(panel.to_numpy()).all()
    X = panel.rank(axis=1, pct=True).add_prefix("Entrez_")
    return X, pd.concat(labels), pd.concat(groups)
