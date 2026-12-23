"""Biopsy-associated rejection from blood RNA in GSE175718."""

import numpy as np
import pandas as pd

from .tissue import geo_metadata

# PRJNA733336 original FASTQ names, date immediately before ".HiSeq4000".
# Four main dates each cover two prefixes. Pool the three small later dates.
_MAIN_DATES = {
    "710": "2019-10-29",
    "711": "2019-10-29",
    "712": "2019-08-30",
    "713": "2019-08-30",
    "714": "2019-10-16",
    "715": "2019-10-16",
    "716": "2019-10-11",
    "717": "2019-10-11",
}
_LATE = {
    "2019-11-13": (
        "710_B05 710_D01 710_F02 710_F04 710_F05 710_G01 710_G02 710_G03 710_G06 "
        "710_H01 710_H02 710_H03 711_A01 711_B05 711_D01 711_F02 711_F04 711_F05 "
        "711_G01 711_G03 711_G06 711_H01 711_H03 716_A06 717_A06"
    ),
    "2019-12-20": "711_G02 711_H02",
    "2020-07-20": "712_B02 713_D05 713_G06 714_A03 714_A06 714_E02 714_H05 715_A06 716_A04 717_F04",
}
# GEO gene count totals exceed the single-end reads in SRR14675578 and SRR14675592.
_EXCLUDE = {"GC080710_H03", "GC080711_B05"}


def _sequencing_blocks(titles):
    assert titles.is_unique and titles.str.fullmatch(r"GC08071[0-7]_[A-H]0[1-6]").all()
    codes = titles.to_series().str.removeprefix("GC080")
    blocks = codes.str[:3].map(_MAIN_DATES)
    late = [code for run in _LATE.values() for code in run.split()]
    assert len(set(late)) == len(late) == 37 and set(late) <= set(codes)
    return blocks.mask(codes.isin(late), "later")


def _kidney_labels(m):
    assert m[["ar", "abmrh", "tcmr"]].isin(["0", "1"]).all().all()
    rejection = m.ar.eq("1")
    assert rejection.equals(m.abmrh.eq("1") | m.tcmr.eq("1"))
    # GEO embeds a colon-delimited coding legend in the characteristic name.
    polyoma = m["polyoma (no"].str.extract(
        r"^0_viremia:1_pvan:2_unknown:3\): ([0-3])$", expand=False
    )
    assert polyoma.notna().all()
    keep = (rejection | polyoma.eq("0")) & ~m.index.isin(_EXCLUDE)
    return rejection.loc[keep].astype(int)


def kidney_rejection(root):
    m = geo_metadata(root / "GSE175718_series_matrix.txt.gz").set_index("title")
    blocks = _sequencing_blocks(m.index)
    y = _kidney_labels(m)
    assert len(m) == 384 and len(y) == 309 and y.sum() == 136
    counts = pd.read_csv(root / "GSE175718_counts.csv.gz", index_col=0)
    assert counts.columns.is_unique and set(counts.columns) == set(m.index)
    # Both March-like names are ambiguous. Drop all four rows before normalization.
    ambiguous = counts.index.duplicated(keep=False)
    assert sorted(counts.index[ambiguous]) == ["1-Mar", "1-Mar", "2-Mar", "2-Mar"]
    X = counts.loc[~ambiguous, y.index].T
    assert X.shape == (309, 58824) and (X >= 0).all().all()
    total = X.sum(axis=1)
    assert total.gt(0).all()
    return np.log1p(X.div(total, axis=0) * 1e6), y, blocks.loc[y.index]
