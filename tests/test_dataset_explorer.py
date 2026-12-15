import json

import pandas as pd

from tabbench_bio import dashboard as build_site


def test_clinical_scores_count_once_overall_and_once_per_membership():
    datasets = [
        {"dataset_id": "a", "modality": "Other", "modalities": ["Other", "Clinical"]},
        {"dataset_id": "b", "modality": "Other"},
    ]
    cell = "cap_10000_n100"
    scores = pd.DataFrame(
        {
            "dataset": ["a", "b"],
            "cell": cell,
            "model": "RF",
            "key": ["a_0", "b_0"],
            "seed": 0,
            "imputed": False,
            "f1_macro": [0.2, 0.8],
        }
    )
    run_stats = scores.assign(status="pass", train_time_s=[2.0, 4.0], inference_time_s=0.1)
    costs = build_site.build_cost_grid(
        {"RF": {}}, datasets, [cell], ["all", "Other", "Clinical"], ["f1_macro"], scores, run_stats
    )
    assert {row["domain"]: row["f1_macro"] for row in costs} == {
        "all": 0.5,
        "Other": 0.5,
        "Clinical": 0.2,
    }
    coverage = build_site.build_model_card_coverage(datasets, [cell], scores)
    assert {row["domain"]: row["successful_fits"] for row in coverage} == {
        "Other": 2,
        "Clinical": 1,
    }
    clf = pd.concat([scores, scores.assign(model="LR", f1_macro=[0.6, 0.4])])
    domains, _, rows, _ = build_site.build_domain_elo(
        [], {"RF": {}, "LR": {}}, datasets, [cell], 10, clf=clf, reg=clf.iloc[:0]
    )
    assert set(domains) == {"all", "Other", "Clinical"}
    assert {row["domain"]: row["n_targets"] for row in rows} == {
        "all": 2,
        "Other": 2,
        "Clinical": 1,
    }


def test_dataset_explorer_exports_each_cell_and_preserves_metric_means(tmp_path):
    classification = pd.DataFrame(
        [
            {"dataset": "classification", "cell": "small", "model": "RF", "f1_macro__mean": 0.25},
            {"dataset": "classification", "cell": "large", "model": "RF", "f1_macro__mean": 0.75},
            {"dataset": "classification", "cell": "large", "model": "ALT", "f1_macro__mean": None},
        ]
    ).to_dict("records")
    regression = pd.DataFrame(
        [
            {
                "dataset": "regression",
                "cell": "small",
                "model": "RF",
                "rmse": 1.0,
                "mae": 0.5,
                "r2": 0.2,
            },
            {
                "dataset": "regression",
                "cell": "small",
                "model": "RF",
                "rmse": 3.0,
                "mae": 1.5,
                "r2": 0.6,
            },
            {
                "dataset": "regression",
                "cell": "large",
                "model": "RF",
                "rmse": 0.5,
                "mae": 0.25,
                "r2": 0.8,
            },
        ]
    )
    dashboard = {
        "meta": {"reference_cell": "small"},
        "models": {"RF": {}, "ALT": {}},
        "cell_options": [{"id": "small"}, {"id": "large"}],
        "datasets": [
            {
                "dataset_id": "classification",
                "task": "Classification",
                "performance": {
                    "cell": "small",
                    "metrics": [{"key": "f1_macro", "better": "high"}],
                },
            },
            {
                "dataset_id": "regression",
                "task": "Regression",
                "performance": {
                    "cell": "large",
                    "metrics": [{"key": "rmse", "better": "low"}, {"key": "r2", "better": "high"}],
                },
            },
        ],
    }
    build_site.write_dataset_explorer(tmp_path / "site", dashboard, classification, regression)
    output = tmp_path / "site" / "data" / "datasets"
    index = json.loads((output / "index.json").read_text("utf-8"))
    assert len(index["datasets"]) == 2
    exported = {
        dataset["dataset_id"]: json.loads((output / dataset["scores_file"]).read_text("utf-8"))[
            "scores"
        ]
        for dataset in index["datasets"]
    }
    assert exported["classification"] == [
        {"cell": "small", "model_id": "RF", "values": {"f1_macro": 0.25}},
        {"cell": "large", "model_id": "RF", "values": {"f1_macro": 0.75}},
        {"cell": "large", "model_id": "ALT", "values": {"f1_macro": None}},
    ]
    regression = {row["cell"]: row["values"] for row in exported["regression"]}
    assert regression == {"small": {"rmse": 2.0, "r2": 0.4}, "large": {"rmse": 0.5, "r2": 0.8}}
    assert index["datasets"][1]["default_cell"] == "large"
    assert "performance" not in index["datasets"][0]
