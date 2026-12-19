"""Capped overall survival from tumour proteomics in three ICC cohorts."""

from contextlib import closing

import numpy as np
import openpyxl
import pandas as pd


def _capped_survival(months, died):
    assert months.index.equals(died.index) and died.dtype == bool
    assert np.isfinite(months).all() and months.gt(0).all()
    # Censoring at the cap is sufficient to know the capped time.
    return months[died | months.ge(18)].clip(upper=18)


def _werner(path):
    # The declared worksheet dimensions truncate some records. Preserve literal NA codes.
    with closing(openpyxl.load_workbook(path, read_only=True, data_only=True)) as book:
        sheet = book.active
        sheet.reset_dimensions()
        rows = sheet.values
        frame = pd.DataFrame(rows, columns=next(rows))
    tumour = frame.loc[frame.Group.eq("Tumor")].set_index("Sample")
    assert (
        tumour.index.is_unique and tumour.Patient_No.is_unique and tumour.Patient_No.notna().all()
    )
    return tumour


def icc(root):
    with pd.ExcelFile(root / "d2.xlsx") as book:
        fu = book.parse(1, header=1, dtype={"Patient_ID": str})
        table = book.parse(4, header=None)
    fu = fu.loc[fu.Proteome.eq("Yes")].set_index("Patient_ID")
    samples = table.iloc[2, 2:].astype(int).astype(str).to_numpy()
    assert fu.index.is_unique and len(fu) == len(samples) == 214 and set(fu.index) == set(samples)
    # FU labels both physical plexes 6 and 7 as Group 06.
    headers = table.iloc[1, 2:]
    assert headers.dropna().tolist() == [f"Group {6 if i == 7 else i:02}" for i in range(1, 23)]
    plex = pd.Series(headers.notna().cumsum().to_numpy(), index=samples)
    blocks = pd.cut(plex, [0, 7, 14, 22], labels=["fu1", "fu2", "fu3"]).astype(str)
    proteins = pd.DataFrame(
        table.iloc[3:, 2:].to_numpy(float), index=table.iloc[3:, 1], columns=samples
    ).T
    time = "OS, overall survival (day)"
    fu = fu.loc[fu["TNM stage"].ne("IV")].dropna(subset=[time])
    assert fu.OS_event.isin([0, 1]).all()

    msk = _werner(root / "w3.xlsx")
    assert msk.Alive.isin(["DOD", "DOC", "NED", "AWD"]).all()
    ukf = _werner(root / "w11.xlsx")
    ukf = ukf.loc[
        ukf["Distant.Metastasis"].ne("M1") & ukf["Residual.Status"].eq("R0") & ukf.futime.ne("NA")
    ]
    assert ukf.fustat.isin(["0", "1"]).all()
    assert (len(fu), len(msk), len(ukf)) == (197, 80, 41)

    y = pd.concat(
        [
            _capped_survival(pd.to_numeric(fu[time]) * 12 / 365, fu.OS_event.eq(1)),
            _capped_survival(
                pd.to_numeric(msk.daystolastfu) * 12 / 365, msk.Alive.isin(["DOD", "DOC"])
            ),
            _capped_survival(pd.to_numeric(ukf.futime), ukf.fustat.eq("1")),
        ],
        verify_integrity=True,
    )
    groups = pd.concat(
        [blocks, pd.Series("MSKCC", index=msk.index), pd.Series("UKF", index=ukf.index)]
    )
    X = pd.concat(
        [
            proteins.loc[fu.index],
            pd.read_excel(root / "w4.xlsx").set_index("Protein").T.loc[msk.index],
            pd.read_excel(root / "w7.xlsx").set_index("Protein").T.loc[ukf.index],
        ],
        join="inner",
        verify_integrity=True,
    )
    assert X.shape == (318, 7211) and len(y) == 270
    return X.loc[y.index], y, groups.loc[y.index]
