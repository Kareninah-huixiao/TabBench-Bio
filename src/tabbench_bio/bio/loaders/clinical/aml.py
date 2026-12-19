"""Ex vivo cytarabine sensitivity in Beat AML and FIMM specimens."""

from contextlib import closing
from zipfile import ZipFile

import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr


def _log_ic50(x, viability):
    """Fractional binomial probit fit on log10 micromolar concentrations."""
    y = np.clip(viability / 100, 0, 1)
    if y.max() == 0:
        return x.min()
    if y.min() == 1:
        return x.max()

    def loss(b):
        z = b[0] + x * b[1]
        q = np.clip(ndtr(z), 1e-14, 1 - 1e-14)
        nll = -(y * np.log(q) + (1 - y) * np.log1p(-q))
        gradient = (q - y) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) / (q * (1 - q))
        return nll.sum(), np.array([gradient.sum(), gradient @ x])

    fit = minimize(loss, [0.0, -1.0], jac=True, method="BFGS", tol=1e-8)
    assert np.max(np.abs(fit.jac)) < 1e-5, fit.message
    intercept, slope = fit.x
    if slope >= 0:
        assert y.min() > 0.5, "Increasing curve without a defensible upper bound"
        return x.max()
    return np.clip(-intercept / slope, x.min(), x.max())


def _fit_curves(values):
    x = np.log10(values.columns.to_numpy(float))
    assert np.isfinite(x).all() and (np.diff(x) > 0).all()
    rows = values.to_numpy(float)
    assert np.isfinite(rows).all(), "Incomplete cytarabine dose series"
    return pd.Series([_log_ic50(x, row) for row in rows], index=values.index)


def _cytarabine(path):
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    return frame.loc[frame.inhibitor.str.lower().eq("cytarabine")].copy()


def _beat(root):
    sample, patient = "dbgap_rnaseq_sample", "dbgap_subject_id"
    counts = root / "beatcounts.txt"
    samples = pd.read_csv(counts, sep="\t", nrows=0).columns[4:]
    published = _cytarabine(root / "beatfit.txt")
    clinical = pd.read_excel(root / "beatclinical.xlsx").dropna(subset=[sample])
    mapping = pd.read_excel(root / "beatmap.xlsx").dropna(subset=[sample])
    cohort = (
        published.loc[published[sample].isin(samples)]
        .merge(
            clinical[[sample, patient, "used_manuscript_analyses", "dxAtSpecimenAcquisition"]],
            on=[sample, patient],
            validate="1:1",
        )
        .merge(mapping[[sample, patient, "rna_seq_id"]], on=[sample, patient], validate="1:1")
    )
    cohort = cohort.set_index(sample).sort_index()
    assert len(cohort) == 329 and cohort.index.is_unique

    raw = _cytarabine(root / "beatraw.txt")
    raw = raw.loc[raw[sample].isin(cohort.index)].copy()
    linked = cohort.loc[raw[sample]]
    assert np.array_equal(raw[patient], linked[patient])
    dna = "dbgap_dnaseq_sample"
    assert np.array_equal(raw[dna].fillna(""), linked[dna].fillna(""))
    assert raw.passed_qc.eq(True).all()
    raw["normalized_viability"] = raw.normalized_viability.clip(0, 100)
    doses = raw.pivot_table(
        index=sample, columns="well_concentration", values="normalized_viability", aggfunc="mean"
    )
    assert doses.shape == (329, 7) and doses.index.equals(cohort.index)
    fitted = _fit_curves(doses)
    np.testing.assert_allclose(fitted, np.log10(cohort.ic50), atol=0.001, rtol=0)

    aml_at_sampling = cohort.dxAtSpecimenAcquisition.str.startswith("ACUTE MYELOID", na=False)
    cohort = cohort.loc[cohort.used_manuscript_analyses.eq("yes") & aml_at_sampling]
    assert len(cohort) == cohort[patient].nunique() == 273
    wave = cohort.rna_seq_id.str[:2].map(
        {"15": "w12", "16": "w12", "20": "w12", "30": "w3", "40": "w4"}
    )
    genes = pd.read_csv(
        counts, sep="\t", usecols=["stable_id", "biotype", *cohort.index], low_memory=False
    ).set_index("stable_id")
    return (
        genes.loc[genes.biotype.eq("protein_coding"), cohort.index],
        fitted.loc[cohort.index],
        wave,
    )


def _fimm_samples(assay, summary, clinical, medium, libraries, samples):
    # Require the same specimen in the assay, summary, metadata and RNA releases.
    medium = medium.dropna(subset=["Sample_ID"])
    assert medium.Patient_ID.eq(medium.Sample_ID.str[:-3]).all()
    frame = (
        assay.loc[assay.Sample_ID.str.startswith("AML_")]
        .merge(clinical, on="Sample_ID", validate="1:1")
        .merge(medium[["Sample_ID", "Medium"]], on="Sample_ID", validate="1:1")
        .merge(libraries[["Sample_ID", "Library"]], on="Sample_ID", validate="1:1")
    )
    assert frame.Patient_ID.eq("FPM_" + frame.Sample_ID.str[:-3]).all()
    eligible = frame.loc[
        frame.Sample_ID.isin(summary)
        & frame.Sample_ID.isin(samples)
        & frame.Medium.notna()
        & frame.Library.notna()
        & frame.DSRT.eq("available")
        & frame["RNA-seq"].eq("available")
    ]
    return eligible.sort_values("Sample_ID").drop_duplicates("Patient_ID").set_index("Sample_ID")


def _fimm(path):
    with ZipFile(path) as archive:
        files = {
            name.split("/File_")[1].split("_")[0]: name
            for name in archive.namelist()
            if "/File_" in name
        }
        with (
            archive.open(files["3.2"]) as src,
            closing(openpyxl.load_workbook(src, read_only=True, data_only=True)) as book,
        ):
            rows = book.active.iter_rows(min_row=3, values_only=True)
            columns = next(rows)
            assay = pd.DataFrame([row for row in rows if row[2] == "Cytarabine"], columns=columns)
        assert len(assay) == 181 and assay.Compound_ID.eq("FIMM023812").all()
        assert assay.Sample_ID.is_unique
        assert (assay.loc[:, "C_1":"C_5"].to_numpy() == [1, 10, 100, 1000, 10000]).all()
        counts = pd.read_csv(archive.open(files["8"]), index_col=0)
        cohort = _fimm_samples(
            assay,
            pd.read_excel(archive.open(files["3.1"]), nrows=0).columns,
            pd.read_excel(archive.open(files["0"])),
            pd.read_excel(archive.open(files["4"])),
            pd.read_csv(archive.open(files["9"])),
            counts.columns,
        )
    assert len(cohort) == cohort.Patient_ID.nunique() == 107
    doses = cohort.loc[:, "V_1":"V_5"].copy()
    doses.columns = [0.001, 0.01, 0.1, 1, 10]  # nM to micromolar
    return counts.loc[:, cohort.index], _fit_curves(doses), cohort.Library


def aml(root):
    beat, beat_y, wave = _beat(root)
    fimm, fimm_y, library = _fimm(root / "fimm.zip")
    genes = beat.index[beat.index.isin(fimm.index)]
    assert len(genes) == 19721 and genes.is_unique and fimm.index.is_unique
    X = pd.concat([beat.loc[genes].T, fimm.loc[genes].T], verify_integrity=True)
    assert np.isfinite(X.to_numpy()).all() and X.ge(0).all().all()
    y = pd.concat([beat_y, fimm_y]).clip(np.log10(0.0137), 1.0)
    return X.rank(axis=1, pct=True, method="average"), y, pd.concat([wave, library])
