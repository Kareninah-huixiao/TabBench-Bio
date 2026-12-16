"""Study-specific clinical tasks from stool, plasma and serum assays."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rdata


def olink(root):
    assay = pd.read_csv(root / "olinkdata_4c_raw_imputed.csv")
    clinical = pd.read_csv(root / "metadata_4C_age_sex_egfr_uacr.csv")
    m = assay.merge(clinical, on="patid", validate="one_to_one").set_index("patid")
    m = m.loc[m.qc_by_them.eq("PASS") & m.egfr.gt(0)]
    X = m.filter(regex=r"^raw_(?!sample_nr$|sortedout_)")
    assert X.shape == (645, 77) and np.isfinite(X).all().all()
    assert set(m.plate) == set(range(1, 11))
    # Nine exact zeros correspond to source substitutions at half the assay
    # limit. Leave imputation to training. Nonzero NPX can legitimately be negative.
    zero = X.eq(0)
    assert zero.sum().sum() == 9 and zero.any(axis=1).sum() == 5
    return X.mask(zero), np.log(m.egfr), (m.plate.astype(int) + 1) // 2


# Mi et al., supplementary Fig. S1E. Remove before within-sample centering.
_CONTAMINANTS = (
    "ACTB VCL TAGLN2 ACTC1 ACTN1 FERMT3 TMSB4X PPBP PF4 CFL1 YWHAZ GAPDH "
    "YWHAE LDHB PFN1 F13A1 GSN HBA1 HBB ALDOA ACTG1 HBD"
).split()


def gains(root):
    key = pd.read_csv(root / "minimal_clinical_dataset_key.csv")
    m = key.loc[
        key.Study.eq("GAinS") & key.Timepoint.eq("P1") & key.SRS.isin(["SRS1", "non-SRS1"])
    ].set_index("Injection")
    assert m.index.is_unique
    assert (
        len(m) == 477 and m.PatientID_anonymised.is_unique and m.PatientID_anonymised.notna().all()
    )
    names = [f"{i} Razor Intensity" for i in m.index]
    raw = pd.read_csv(
        root / "razor_intensities_tsv-26-32.zip",
        sep="\t",
        usecols=["Gene Names", "Protein ID", *names],
    )
    keep = ~raw["Gene Names"].isin(_CONTAMINANTS)
    assert (~keep).sum() == 22
    X = raw.loc[keep].set_index("Protein ID")[names].T
    assert X.columns.is_unique
    X.index = m.index
    assert (X >= 0).all().all()
    # Zero signifies non-detection. The benchmark filters sparse columns after splitting.
    X = np.log2(X.where(X > 0))
    X = X.sub(X.median(axis=1), axis=0)
    plates = m.Plate.str.removeprefix("plate").astype(int)
    groups = pd.cut(plates, bins=[0, 6, 12, 17, 23, 28], labels=False)
    return X, m.SRS.eq("SRS1").astype(int), groups


def _survival(status, time, horizon):
    """Fixed-horizon death. Never impute unknown status or early censoring as survival."""
    observed = status.isin(["dead", "alive"]) & time.gt(0) & np.isfinite(time)
    keep = observed & (status.eq("dead") | time.gt(horizon))
    return time.loc[keep].le(horizon).astype(int)


def checkmate(root):
    with (root / "ST001237.json").open(encoding="utf-8") as stream:
        (study,) = json.load(stream)
    assert study["METABOLOMICS WORKBENCH"]["ANALYSIS_ID"] == "AN002055"
    censor = "OS_Censor (1 means the time is a censoring time and 0 means a failure time in OS)"
    records = []
    for row in study["SUBJECT_SAMPLE_FACTORS"]:
        if row["Factors"]["Time point"] != "baseline":
            continue
        extra = row["Additional sample data"]
        records.append(
            (
                row["Sample ID"],
                row["Subject ID"],
                row["Factors"][censor],
                float(extra["OS (Overall Survival, months)"]),
                int(extra["raw file name"].split("_")[0]),
            )
        )
    m = pd.DataFrame(records, columns=["sample", "patient", "status", "months", "order"])
    m = m.set_index("sample")
    assert m.index.is_unique and m.patient.is_unique and m.order.is_unique and len(m) == 741
    # The release represents the non-censored level by a dash, never literal "0".
    assert m.status.value_counts().to_dict() == {"-": 505, "1": 236}
    y = _survival(m.status.map({"-": "dead", "1": "alive"}), m.months, 24)
    assert len(y) == 720 and y.sum() == 380
    # Filename prefix is an acquisition-order proxy. No inference about trial sites.
    groups = pd.qcut(m.loc[y.index, "order"], 5, labels=False)
    raw = pd.DataFrame(study["MS_METABOLITE_DATA"]["Data"]).set_index("Metabolite")
    X = raw.drop(index=["Kyn/Trp", "Kynurenine_\u03bcM", "Tryptophan_\u03bcM"])[y.index].T
    return X.replace("", np.nan).astype(float), y, groups


_COUNTRIES = {
    "FengQ_2015": "AUT",
    "ZellerG_2014": "FRA",
    "YuJ_2015": "CHN",
    "VogtmannE_2016": "USA",
    "YachidaS_2019": "JPN",
}


def crc(root):
    meta = rdata.read_rda(root / "sampleMetadata.rda")["sampleMetadata"]
    age = pd.to_numeric(meta.age, errors="coerce")
    meta = meta.loc[
        meta.study_name.isin(_COUNTRIES)
        & meta.body_site.eq("stool")
        & (meta.age_category.isin(["adult", "senior"]) | age.ge(18))
    ].copy()
    meta["day"] = pd.to_numeric(meta.days_from_first_collection, errors="coerce").fillna(0)
    parts, samples = [], []
    for study in _COUNTRIES:
        (matrix,) = rdata.read_rda(root / f"{study}.rda").values()
        taxa = pd.Index(matrix.coords["dim_0"].values).str.split("|", regex=False).str[-1]
        species = taxa.str.startswith("s__")
        frame = pd.DataFrame(
            matrix.values[species].T, columns=taxa[species], index=matrix.coords["dim_1"].values
        )
        assert frame.index.is_unique and frame.columns.is_unique
        assert (frame >= 0).all().all() and np.allclose(frame.sum(axis=1), 100, atol=0.1)
        m = meta.loc[meta.study_name.eq(study) & meta.sample_id.isin(frame.index)]
        m = m.sort_values(["day", "sample_id"]).drop_duplicates("subject_id")
        polyps = m.disease.str.contains(r"\bfew_polyps\b", na=False)
        m = m.loc[m.study_condition.isin(["CRC", "control"]) & ~polyps]
        m = m.set_index("sample_id")
        assert m.index.is_unique and set(m.country) == {_COUNTRIES[study]}
        # Match the metadata's index dtype too (R strings can arrive as either
        # object or pandas StringDtype). Never align by file order.
        aligned = frame.reindex(m.index)
        assert aligned.notna().all().all()
        parts.append(aligned)
        samples.append(m)
    m = pd.concat(samples, verify_integrity=True)
    assert m.subject_id.is_unique and m.subject_id.notna().all()
    # Absent species have zero relative abundance in that study's MetaPhlAn output.
    X = pd.concat(parts, sort=True).fillna(0)
    assert X.shape == (957, 898)
    return (
        np.log1p(X),
        m.study_condition.eq("CRC").astype(int),
        m.study_name.astype(str).map(_COUNTRIES),
    )
