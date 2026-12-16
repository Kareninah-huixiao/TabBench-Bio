"""Hospital outcomes from admission and intensive care records."""

from __future__ import annotations

from zipfile import ZipFile

import numpy as np
import pandas as pd


def _indicators(frame, columns):
    """Expand nominal fields, retaining missing observations in every indicator."""
    out = [frame.drop(columns=columns)]
    for name in columns:
        values = frame[name]
        block = pd.get_dummies(values, prefix=name, dtype="float32")
        block.loc[values.isna()] = np.nan
        out.append(block)
    return pd.concat(out, axis=1)


def divine(root):
    with ZipFile(root / "divine.zip") as archive:

        def table(name):
            with archive.open(f"bruigtp-DIVINE-datasets-b2101ad/data/{name}.csv") as stream:
                frame = pd.read_csv(stream).set_index("record_id")
                assert frame.index.is_unique
                return frame

        follow = table("end_followup")
        assert follow[["exitus", "discharge"]].isin(["Yes", "No"]).all().all()
        symptoms = table("symptoms").loc[follow.index, "symptoms_days"]
        # Exclude unconfirmed outcomes and symptom onset after admission.
        keep = (follow.exitus.eq("Yes") ^ follow.discharge.eq("Yes")) & ~symptoms.gt(0)
        blocks = []
        for name in (
            "demographic",
            "analytics",
            "vital_signs",
            "comorbidities",
            "concomitant_medication",
        ):
            frame = table(name).loc[follow.index]
            assert frame.center.equals(follow.center)
            blocks.append(frame.drop(columns=["center", "covid_wave"]))
    # The last three variables are structurally sparse across hospitals.
    X = (
        pd.concat(blocks, axis=1, verify_integrity=True)
        .loc[keep]
        .drop(
            columns=[
                "ceiling",
                "ceiling_dico",
                "charlson_index",
                "analytics_available",
                "sociofunctional",
                "type_dm",
                "hematologic_neo_type",
            ]
        )
    )
    assert X.shape == (5789, 56)
    assert X.sex.dropna().isin(["Male", "Female"]).all()
    X["sex"] = X.sex.map({"Female": 0, "Male": 1})
    # Hospital E records a uniform negative for these fields. Treat those
    # blocks as unavailable, without estimating prevalence from held-out data.
    site_e = follow.loc[X.index, "center"].eq("Hospital E")
    undocumented = ["alcohol", "mild_kidney_disease", "coronary_disease", "depression", "frailty"]
    assert site_e.sum() == 532 and X.loc[site_e, undocumented].eq("No").all().all()
    X.loc[site_e, undocumented] = np.nan
    X = _indicators(X, ["frailty", "smoker"])
    for col in X.select_dtypes(exclude="number"):
        assert X[col].dropna().isin(["Yes", "No"]).all(), col
        X[col] = X[col].map({"No": 0, "Yes": 1})
    return X, follow.loc[keep, "exitus"].eq("Yes").astype(int), follow.loc[keep, "center"]


_STAY = "patientunitstayid"


def _admissions(patient):
    # Same-year hospitalization order is unavailable. Use a fixed ID tie-break.
    assert patient.uniquepid.notna().all()
    deaths = patient.loc[patient.unitdischargestatus.eq("Expired"), "patienthealthsystemstayid"]
    m = (
        patient.loc[patient.unitvisitnumber.eq(1)]
        .sort_values(["uniquepid", "hospitaldischargeyear", "patienthealthsystemstayid", _STAY])
        .drop_duplicates("uniquepid")
        .set_index(_STAY)
    )
    assert m.index.is_unique
    m["age"] = pd.to_numeric(m.age.replace("> 89", "90"))
    contradiction = m.hospitaldischargestatus.eq("Alive") & m.patienthealthsystemstayid.isin(deaths)
    return m.loc[
        m.age.between(18, 90)
        & m.hospitaladmitoffset.le(0)
        & m.unitdischargeoffset.gt(360)
        & m.hospitaldischargeoffset.ge(m.unitdischargeoffset)
        & m.hospitaldischargestatus.isin(["Alive", "Expired"])
        & ~contradiction
    ].copy()


def _last_labs(lab):
    # Both specimen time and last revision must be available at the landmark.
    valid = (
        lab.labresultoffset.ge(-1440)
        & lab.labresultoffset.le(lab.labresultrevisedoffset)
        & lab.labresultrevisedoffset.le(360)
    )
    recent = lab.loc[valid].sort_values(["labresultoffset", "labresultrevisedoffset", "labid"])
    return recent.groupby([_STAY, "labname"]).labresult.last().unstack().add_prefix("lab_")


def _blood_pressure(vitals):
    v = vitals.loc[vitals.observationoffset.between(-1440, 360)].sort_values(
        ["observationoffset", "vitalaperiodicid"]
    )
    bounds = {
        "noninvasivesystolic": (30, 300),
        "noninvasivediastolic": (10, 200),
        "noninvasivemean": (20, 250),
    }
    for col, limits in bounds.items():
        v[col] = v[col].where(v[col].between(*limits))
    v.loc[v.noninvasivesystolic <= v.noninvasivediastolic, list(bounds)] = np.nan
    invalid_mean = (v.noninvasivemean > v.noninvasivesystolic) | (
        v.noninvasivemean < v.noninvasivediastolic
    )
    v.loc[invalid_mean, "noninvasivemean"] = np.nan
    summary = v.groupby(_STAY)[list(bounds)].agg(["mean", "min", "max", "last"])
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    return summary


def site_blocks(sites, *, prefix):
    # Assign whole sites by size, breaking ties by site code.
    loads = np.zeros(5, dtype=int)
    block = {}
    for site, count in sorted(sites.value_counts().items(), key=lambda x: (-x[1], x[0])):
        fold = loads.argmin()
        loads[fold] += count
        block[site] = f"{prefix}_{fold + 1}"
    return sites.map(block)


def _event_codes(frame, path, prefix, stays):
    """Keep distinct concepts with a shared leaf and distinguish unrecorded stays."""
    assert frame[path].notna().all()
    codes = pd.crosstab(frame[_STAY], frame[path]).clip(upper=1)
    # Brackets and less-than signs are reserved in XGBoost feature names.
    codes.columns = codes.columns.str.translate(str.maketrans({"[": "(", "]": ")", "<": "lt"}))
    assert codes.columns.is_unique
    codes = codes.add_prefix(prefix + "_").reindex(stays, fill_value=0)
    codes[prefix + "_recorded"] = stays.isin(frame[_STAY]).astype(int)
    return codes


def eicu(root):
    m = _admissions(pd.read_csv(root / "patient.csv.gz"))
    assert len(m) == 1631 and m.hospitalid.nunique() == 186
    for col, low, high in [("admissionheight", 100, 250), ("admissionweight", 25, 300)]:
        m[col] = m[col].where(m[col].between(low, high))
    bmi = m.admissionweight / (m.admissionheight / 100) ** 2
    m["bmi"] = bmi.where(bmi.between(10, 100))
    nominal = ["gender", "ethnicity", "unittype", "unitadmitsource"]
    X = _indicators(m[["age", "admissionheight", "admissionweight", "bmi", *nominal]], nominal)

    def events(name):
        df = pd.read_csv(root / f"{name}.csv.gz")
        return df.loc[df[_STAY].isin(m.index)]

    X = X.join(_last_labs(events("lab"))).join(_blood_pressure(events("vitalAperiodic")))
    history = events("pastHistory")
    history = history.loc[
        history.pasthistoryoffset.le(360)
        & history.pasthistoryenteredoffset.le(360)
        & ~history.pasthistoryvalue.isin(["Performed", "Not Performed", "Not Obtainable"])
    ]
    dx = events("admissionDx")
    dx = dx.loc[
        dx.admitdxenteredoffset.le(360)
        & ~dx.admitdxpath.str.contains(r"Additional APACHE\s+Information", na=True)
        & ~dx.admitdxname.isin(["Yes", "No", "none"])
    ]
    X = X.join(_event_codes(history, "pasthistorypath", "history", X.index))
    X = X.join(_event_codes(dx, "admitdxpath", "diagnosis", X.index))
    groups = site_blocks(m.hospitalid, prefix="hospital_block")
    return X, m.hospitaldischargestatus.eq("Expired").astype(int), groups
