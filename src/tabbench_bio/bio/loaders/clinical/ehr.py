"""Hospital outcomes and estimation of a withheld laboratory assay."""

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


def _hospital_blocks(hospitals):
    # Greedy balancing uses only hospital counts, never mortality.
    loads = np.zeros(5, dtype=int)
    block = {}
    for site, count in sorted(hospitals.value_counts().items(), key=lambda x: (-x[1], x[0])):
        fold = loads.argmin()
        loads[fold] += count
        block[site] = f"hospital_block_{fold + 1}"
    return hospitals.map(block)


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
    return X, m.hospitaldischargestatus.eq("Expired").astype(int), _hospital_blocks(m.hospitalid)


# Fixed allowlist. In particular calculated osmolality includes glucose.
_PANELS = {
    "DEMO": "RIDAGEYR RIAGENDR RIDRETH1 INDFMPIR DMDEDUC2",
    "CBC": (
        "LBXWBCSI LBXLYPCT LBXMOPCT LBXNEPCT LBXEOPCT LBXBAPCT LBDLYMNO LBDMONO "
        "LBDNENO LBDEONO LBDBANO LBXRBCSI LBXHGB LBXHCT LBXMCVSI LBXMCHSI LBXMC "
        "LBXRDW LBXPLTSI LBXMPSI"
    ),
    "BIOPRO": (
        "LBXSAL LBXSATSI LBXSASSI LBXSAPSI LBXSBU LBXSCA LBXSCR LBXSC3SI LBXSGTSI "
        "LBXSIR LBXSLDSI LBXSPH LBXSTB LBXSTP LBXSUA LBXSNASI LBXSKSI LBXSCLSI LBXSGB"
    ),
    "BMX": "BMXWT BMXHT BMXBMI BMXLEG BMXARML BMXARMC BMXWAIST",
    "BPX": "BPXPLS BPXSY1 BPXSY2 BPXSY3 BPXSY4 BPXDI1 BPXDI2 BPXDI3 BPXDI4",
    "TCHOL": "LBXTC",
    "HDL": "LBDHDD",
    "TRIGLY": "LBXTR LBDLDL",
    "GHB": "LBXGH",
}


def _cycle(root, suffix):
    def read(panel):
        df = pd.read_sas(root / f"{panel}_{suffix}.xpt").set_index("SEQN")
        assert df.index.is_unique
        return df.select_dtypes(include="number").mask(lambda x: x.abs() < 1e-30, 0)

    panels = [read(name)[cols.split()] for name, cols in _PANELS.items()]
    glucose = read("GLU")
    fasting = glucose if suffix in "FGH" else read("FASTQX")
    insulin = glucose if suffix in "FG" else read("INS")
    m = pd.concat(
        [*panels, glucose.WTSAF2YR, insulin.LBXIN, fasting.PHAFSTHR, fasting.PHAFSTMN], axis=1
    )
    minutes = m.PHAFSTHR * 60 + m.PHAFSTMN
    keep = (
        m.RIDAGEYR.ge(18)
        & m.WTSAF2YR.gt(0)
        & minutes.between(510, 1440, inclusive="left")
        & m.LBXIN.gt(0)
        & m.LBXGH.gt(0)
        & m.LBXTR.notna()
        & m.LBXWBCSI.notna()
        & m.LBXSAL.notna()
    )
    return m.loc[keep].drop(columns=["WTSAF2YR", "LBXIN", "PHAFSTHR", "PHAFSTMN"])


def _pressure_average(readings, *, diastolic):
    """NHANES physician manual, section 3. Use only observed attempts."""
    observed = readings.notna()
    subsequent = readings.where(observed.cumsum(axis=1).gt(1))
    average = subsequent.mean(axis=1).fillna(readings.mean(axis=1))
    if diastolic:
        mixed = readings.eq(0).any(axis=1) & readings.gt(0).any(axis=1)
        average = average.mask(mixed, readings.where(readings.gt(0)).mean(axis=1))
    return average


def nhanes(root):
    m = pd.concat(
        [
            _cycle(root, suffix).assign(cycle=str(year))
            for suffix, year in zip("FGHIJ", range(2009, 2019, 2), strict=True)
        ],
        verify_integrity=True,
    )
    assert len(m) == 12112
    y, groups = np.log(m.pop("LBXGH")), m.pop("cycle")
    for field in ("BPXSY", "BPXDI"):
        cols = [f"{field}{i}" for i in range(1, 5)]
        m[field] = _pressure_average(m[cols], diastolic=field == "BPXDI")
        m = m.drop(columns=cols)
    m["DMDEDUC2"] = m.DMDEDUC2.replace({7: np.nan, 9: np.nan})
    return _indicators(m, ["RIDRETH1", "DMDEDUC2"]), y, groups
