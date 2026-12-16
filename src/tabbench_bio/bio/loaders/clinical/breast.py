"""Pretreatment breast tumour expression and pathological complete response at surgery."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from .tissue import geo_metadata

# Platform, deposited pCR field, negative, positive and unreported codes.
_STUDIES = {
    "GSE16446": ("GPL570", "pcr", "0", "1", "NA"),
    "GSE22226": ("GPL1708", "pathological complete response (pcr)", "No", "Yes", "N/A"),
    "GSE25066": ("GPL96", "pathologic_response_pcr_rd", "RD", "pCR", "NA"),
    "GSE32646": ("GPL570", "pathologic response pcr ncr", "nCR", "pCR", None),
    "GSE41998": ("GPL571", "pcr", "No", "Yes", "0"),
}


def _responses(study, m):
    _, field, negative, positive, missing = _STUDIES[study]
    calls = m[field]
    assert set(calls.dropna()) <= {negative, positive, missing}, f"Unknown pCR code in {study}"
    y = calls.map({negative: 0, positive: 1})
    assert m.title.is_unique and m.title.notna().all()
    if study == "GSE22226":
        ids = m.loc[y.notna(), "i-spy id"]
        assert ids.is_unique and ids.notna().all()
        assert y.eq(1).equals(m["rcb class"].eq("0=RCB index 0"))
    elif study == "GSE25066":
        # Exclude the entire I-SPY cohort, including participants absent from GPL1708.
        assert m["sample id"].is_unique and m["sample id"].notna().all()
        assert set(m.source) <= {"ISPY", "MDACC", "LBJ/IN/GEI", "USO"}
        y = y.loc[m.source.ne("ISPY")]
    elif study == "GSE41998":
        # pcrrcb1 also counts minimal residual disease. Only pcr defines the target.
        assert m.loc[y.eq(1), "pcrrcb1"].eq("Yes").all()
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
    # In I-SPY channel 1 is the reference and channel 2 is the tumour.
    m = geo_metadata(path, channel=2 if study == "GSE22226" else 1)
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
    assert panel.shape == (1007, 12000) and not np.isinf(panel.to_numpy()).any()
    X = panel.rank(axis=1, pct=True).add_prefix("Entrez_")
    return X, pd.concat(labels), pd.concat(groups)
