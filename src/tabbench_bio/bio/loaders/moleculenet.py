"""Curated Tox21 assays with scaffold and identical-input separation."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from tabbench_bio.bio.cache import default_bio_cache_dir
from tabbench_bio.bio.loaders.base import BioRawDataset
from tabbench_bio.bio.loaders.tdc import prepare_tdc_table, scaffold_input_groups
from tabbench_bio.io_utils import download_file

if TYPE_CHECKING:
    from tabbench_bio.bio.datasets import BioDatasetSpec

ENDPOINTS = {"SR-MMP", "NR-AhR"}


def prepare_tox21_table(
    table: pd.DataFrame, *, endpoint: str, bio_id: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Select one measured assay; missing labels never become inactive labels."""
    assert endpoint in ENDPOINTS, f"Unsupported Tox21 assay: {endpoint}"
    assert {"smiles", endpoint} <= set(table.columns)
    target = pd.to_numeric(table[endpoint], errors="raise")
    assert set(target.dropna().unique()) == {0, 1}, f"{bio_id}: expected binary assay labels"
    labelled = table.loc[target.notna(), ["smiles"]].rename(columns={"smiles": "Drug"})
    labelled["Y"] = target.loc[target.notna()]
    X, y, scaffolds, metadata = prepare_tdc_table(labelled, bio_id=bio_id, problem_type="binary")
    groups, grouping = scaffold_input_groups(X, scaffolds)
    y.name = endpoint
    metadata.update(grouping)
    metadata.update(
        source_rows=len(table),
        unlabelled_rows_dropped=int(target.isna().sum()),
        endpoint=endpoint,
        endpoint_family="Tox21",
        rdkit_version=version("rdkit"),
        row_order="canonical parent SMILES, lexicographic",
    )
    return X, y, groups, metadata


class MoleculeNetLoader:
    """Download the pinned original Tox21 table and construct one curated endpoint."""

    def __init__(self, *, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir or (default_bio_cache_dir() / "moleculenet_raw"))

    def fetch(self, spec: BioDatasetSpec) -> BioRawDataset:
        assert spec.fetch_id in ENDPOINTS and spec.target == spec.fetch_id, (
            f"{spec.bio_id}: fetch_id and target must name the same curated Tox21 assay"
        )
        assert spec.problem_type == "binary"
        assert spec.download_url and spec.download_sha256, (
            f"{spec.bio_id}: missing download configuration"
        )
        path = download_file(
            spec.download_url,
            self.cache_dir / "tox21.csv.gz",
            checksum=spec.download_sha256,
        )
        X, y, groups, metadata = prepare_tox21_table(
            pd.read_csv(path), endpoint=spec.fetch_id, bio_id=spec.bio_id
        )
        metadata["source_sha256"] = spec.download_sha256
        return BioRawDataset(
            bio_id=spec.bio_id,
            X=X,
            y=y,
            groups=groups,
            problem_type="binary",
            license=spec.license,
            source_url=spec.source_url,
            citation=spec.citation,
            metadata=metadata,
        )
