"""Cohort boundaries and pathology calls in the breast response benchmark."""

import gzip

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.bio.datasets import get_spec
from tabbench_bio.bio.loaders.clinical.breast import (
    _STUDIES,
    _cohort,
    _collapse_specimens,
    _responses,
)


def test_breast_release_pins_only_the_five_studies_and_their_platforms():
    assert set(_STUDIES) == {"GSE16446", "GSE25066", "GSE32646", "GSE41998", "GSE66305"}
    platforms = {platform for platform, *_ in _STUDIES.values()}
    files = get_spec("Clinical-Breast-pCR").download_files
    assert set(files) == {f"{name}.gz" for name in set(_STUDIES) | platforms}


def test_cher_lob_uses_binary_pcr_and_median_of_unambiguous_probes(tmp_path):
    header = (
        "!Sample_geo_accession\tA\tB\n"
        "!Sample_title\tOne\tTwo\n"
        "!Sample_characteristics_ch1\tdisease state: HER2-positive breast cancer"
        "\tdisease state: HER2-positive breast cancer\n"
        "!Sample_characteristics_ch1\tcher-lob arm: C\tcher-lob arm: B\n"
        "!Sample_characteristics_ch1\tpcr (1=yes): 1\tpcr (1=yes): 0\n"
        "!series_matrix_table_begin\n"
    )
    with gzip.open(tmp_path / "GPL570.gz", "wt") as stream:
        stream.write("!platform_table_begin\nID\tGene ID\n1\t5\n2\t5\n3\t5 /// 6\n4\t6\n")
    path = tmp_path / "GSE66305.gz"
    with gzip.open(path, "wt") as stream:
        stream.write(header + "ID_REF\tA\tB\n1\t2\t1\n2\t6\t5\n3\t99\t99\n4\t2\t7\n")
    X, y = _cohort(tmp_path, "GSE66305")
    assert y.to_dict() == {"A": 1, "B": 0}
    assert X.index.equals(y.index) and X.columns.tolist() == ["5", "6"]
    np.testing.assert_allclose(X, [[4, 2], [3, 7]])
    with gzip.open(path, "wt") as stream:
        stream.write(header + "ID_REF\tB\tA\n1\t10\t20\n")
    with pytest.raises(AssertionError, match="Misaligned GEO"):
        _cohort(tmp_path, "GSE66305")


@pytest.mark.parametrize("call", [None, "Yes", "2"])
def test_cher_lob_rejects_missing_or_unknown_calls(call):
    m = pd.DataFrame(
        {"title": ["A"], "disease state": ["HER2-positive breast cancer"], "pcr (1=yes)": [call]}
    )
    with pytest.raises(AssertionError, match="pCR"):
        _responses("GSE66305", m)


def test_pooled_series_excludes_all_ispy_and_unknown_responses():
    m = pd.DataFrame(
        {
            "title": list("abcde"),
            "sample id": range(5),
            "source": ["ISPY", "MDACC", "ISPY", "USO", "LBJ/IN/GEI"],
            "pathologic_response_pcr_rd": ["pCR", "RD", "RD", "pCR", "NA"],
        }
    )
    assert _responses("GSE25066", m).to_dict() == {1: 0, 3: 1}
    with pytest.raises(AssertionError, match="Unknown pCR"):
        _responses("GSE25066", m.assign(pathologic_response_pcr_rd="RCB-0/I"))


def test_zero_is_unreported_in_gse41998_and_negative_in_top():
    m = pd.DataFrame(
        {
            "title": list("abcde"),
            "pcr": ["Yes", "No", "No", "0", None],
            "pcrrcb1": ["Yes", "Yes", "No", "0", None],
        }
    )
    assert _responses("GSE41998", m).to_dict() == {0: 1, 1: 0, 2: 0}
    top = m.iloc[:3].assign(pcr=["1", "0", "NA"])
    assert _responses("GSE16446", top).to_dict() == {0: 1, 1: 0}


def test_repeated_profiles_contribute_one_specimen_and_require_agreement():
    samples = pd.Series(["E0000001-1", "E0000002-1", "E0000001-2", "E0000001-4"])
    frame = pd.DataFrame({"gene": [7, 2, 1, 3]})
    labels = pd.Series([1, 0, 1, 1])
    X, y = _collapse_specimens(frame, labels, samples)
    assert X.gene.tolist() == [3, 2] and X.index.equals(y.index)
    assert y.tolist() == [1, 0]
    with pytest.raises(AssertionError, match="Conflicting pCR"):
        _collapse_specimens(frame, pd.Series([1, 0, 0, 1]), samples)
