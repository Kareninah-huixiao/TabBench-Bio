"""Study-disjoint tissue tasks. Match source identifiers before combining cohorts."""

from __future__ import annotations

import csv
import gzip
import hashlib
import tarfile

import numpy as np
import pandas as pd


def geo_metadata(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        fields = {}
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            key, *values = row
            if key == "!series_matrix_table_begin":
                break
            if key == "!Sample_geo_accession":
                fields["gsm"] = values
            if key == "!Sample_title":
                fields["title"] = values
            if key == "!Sample_supplementary_file":
                fields["idat"] = values
            if key == "!Sample_characteristics_ch1":
                name = values[0].partition(":")[0].lower()
                fields[name] = [v.partition(":")[2].strip() for v in values]
    return pd.DataFrame(fields).set_index("gsm", verify_integrity=True)


def gene_map(root, *, coding=False):
    df = pd.read_csv(
        root / "hgnc.txt",
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=["symbol", "entrez_id", "ensembl_gene_id", "locus_group", "status"],
    )
    if coding:
        df = df.loc[df.status.eq("Approved") & df.locus_group.eq("protein-coding gene")]
    return df


def expression_panel(parts):
    """Align the annotated gene vocabulary, then log-normalize per specimen."""
    genes = sorted(set.intersection(*(set(X.columns) for X, _ in parts.values())))
    frames, labels, groups = [], [], []
    for study, (X, y) in parts.items():
        assert X.index.is_unique and X.index.equals(y.index)
        data = X[genes].to_numpy(dtype=float)
        assert np.isfinite(data).all() and (data >= 0).all()
        total = data.sum(axis=1, keepdims=True)
        assert (total > 0).all()
        index = study + ":" + y.index.astype(str)
        frames.append(pd.DataFrame(np.log1p(1e6 * data / total), index=index, columns=genes))
        labels.append(pd.Series(y.to_numpy(), index=index))
        groups.append(pd.Series(study, index=index))
    return pd.concat(frames, verify_integrity=True), pd.concat(labels), pd.concat(groups)


def _epos(path):
    columns = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile():
                continue
            gsm = member.name.split("_")[0]
            assert gsm not in columns
            with gzip.open(archive.extractfile(member)) as stream:
                columns[gsm] = pd.read_csv(stream, sep="\t", header=None, index_col=0)[1]
    return pd.DataFrame(columns)


# The six VCU normal controls are inferred from the published baseline table
# and histology. NAS alone misses two of them.
_VCU_CONTROLS = ["GSM3758073", "GSM3758074", "GSM3758075", "GSM3758076", "GSM3758077", "GSM3758082"]


def fibrosis(root):
    hgnc = gene_map(root)
    parts = {}
    for study, filename in {
        "GSE135251": "RAW.tar",
        "GSE130970": "counts.csv.gz",
        "GSE162694": "raw_counts.csv.gz",
        "GSE174478": "raw_gene_counts_matrix.txt.gz",
        "GSE240729": "merged.counts.67samp.txt.gz",
    }.items():
        m = geo_metadata(root / f"{study}_series_matrix.txt.gz")
        path = root / f"{study}_{filename}"
        if study == "GSE135251":
            counts = _epos(path)
            m = m.loc[m.disease.eq("NAFLD")]
            ids = m.index
        else:
            counts = pd.read_csv(path, sep="," if "csv" in filename else "\t", index_col=0)
            if study == "GSE130970":
                m = m.drop(index=_VCU_CONTROLS)
                ids = m.title
            elif study == "GSE240729":
                ids = "s" + m.title
                m["fibrosis stage"] = m.fibrosisscore.str.removeprefix("F")
            else:
                if study == "GSE162694":
                    m = m.loc[m["fibrosis stage"].ne("normal liver histology")]
                ids = m.title.str.split().str[-1]
        assert ids.is_unique and counts.columns.is_unique
        source = "entrez_id" if study == "GSE130970" else "ensembl_gene_id"
        mapping = hgnc.drop_duplicates(source).set_index(source).symbol
        counts = counts.loc[:, ids]
        counts.columns = m.index
        symbols = counts.index.astype(str).str.split(".").str[0].map(mapping)
        assert counts.notna().all().all()
        X = counts.groupby(symbols).sum().T
        parts[study] = X, m["fibrosis stage"].astype(int)
    return expression_panel(parts)


def _probe_rank(name):
    return hashlib.blake2b(name.encode(), digest_size=8).digest()


def _betas(path, samples, candidates):
    """Stream only the identifier-selected CpGs, never ranking on measurements."""
    series = "series_matrix" in path.name
    sep = "\t" if series else ","
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        if series:
            for line in stream:
                if line.startswith("!series_matrix_table_begin"):
                    break
        header = next(csv.reader([next(stream)], delimiter=sep))[1:]
        assert len(set(header)) == len(header) and set(samples) <= set(header)
        for line in stream:
            probe, _, content = line.partition(sep)
            probe = probe.strip('"')
            if probe in candidates:
                assert probe not in rows
                values = content.rstrip("\r\n").split(sep)
                rows[probe] = np.asarray(
                    [v if v not in {"NA", "null", ""} else np.nan for v in values], dtype="float32"
                )
    return pd.DataFrame(rows, index=header).loc[samples]


def placenta(root):
    toronto = root / "GSE98224-GPL13534_series_matrix.txt.gz"
    with gzip.open(toronto, "rt", encoding="utf-8") as stream:
        probes = [
            line.split("\t", 1)[0].strip('"') for line in stream if line.startswith(('"cg', "cg"))
        ]
    candidates = set(sorted(probes, key=_probe_rank)[:65000])
    parts, targets, groups = [], [], []
    seen_slides = set()
    for study, field in {
        "GSE98224": "ga week",
        "GSE100197": "gestational age",
        "GSE71678": "gestational age",
        "GSE169598": "gestational age weeks",
        "GSE307289": "ga",
    }.items():
        path = toronto if study == "GSE98224" else root / f"{study}_series_matrix.txt.gz"
        m = geo_metadata(path)
        if study == "GSE100197":
            m = m.loc[m["pathology group"].ne("REPLICATE") & m["450k plate"].ne("WG0022048-MSA4")]
            assert len(m) == 82 and m["subject id"].is_unique
        m = m.loc[m[field].ne("NA")]
        y = m[field].astype(float)
        if study == "GSE98224":
            days = m["ga day"].astype(int)
            assert days.between(0, 6).all()
            y += days / 7
        assert y.between(20, 45).all()
        if study == "GSE307289":
            slides = m.sentrix_id
            samples = slides + "_" + m.sentrix_position
            path = root / "GSE307289_processed_betas.csv.gz"
        else:
            slides = m.idat.str.extract(r"_(\d+)_R\d+C\d+", expand=False)
            samples = m.index
        assert samples.is_unique and slides.notna().all() and seen_slides.isdisjoint(slides)
        seen_slides.update(slides)
        frame = _betas(path, samples, candidates)
        frame.index = m.index
        candidates.intersection_update(frame.columns)
        parts.append(frame)
        targets.append(y)
        groups.append(pd.Series(study, index=m.index))
    panel = sorted(candidates, key=_probe_rank)[:30000]
    # This exact identifier list was checked against GPL13534, chromosomes 1–22.
    digest = hashlib.sha256("\n".join(panel).encode()).hexdigest()
    assert digest == "70cf10d838e4d65e74ffd29551ce9fbc1f87645288bbd804c883a6eae3058f86"
    X = pd.concat([frame[panel] for frame in parts], verify_integrity=True)
    assert X.shape == (1061, 30000)
    assert not ((X < 0) | (X > 1)).any().any()
    return X, pd.concat(targets), pd.concat(groups)
