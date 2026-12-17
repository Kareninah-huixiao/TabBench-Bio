"""Native estimator factory for iLTM (Integrated Large Tabular Model)."""

from importlib.metadata import version

import numpy as np
from iltm import iLTMClassifier, iLTMRegressor
from iltm.model_checkpoints import resolve_model_checkpoint

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_NAME = "xgbrconcat"


def _xgb_features(X):
    # XGBoost rejects brackets and '<' in names, including some taxonomic labels.
    if X.columns.str.contains(r"[\[\]<]").any():
        return X.set_axis([f"f{i}" for i in range(X.shape[1])], axis="columns", copy=False)
    return X


class _ILTMEstimator:
    def __init__(self, task: str, *, fit_device: str, num_cpus: int, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.num_cpus = num_cpus
        self.random_state = random_state
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        resolve_model_checkpoint(CHECKPOINT_NAME)
        estimator = iLTMRegressor if self.regression else iLTMClassifier
        self.model = estimator(
            device=self.fit_device,
            seed=self.random_state,
            n_jobs=self.num_cpus,
            checkpoint=CHECKPOINT_NAME,
        )

    def fit(self, X, y):
        self.prepare()
        assert self.model is not None
        self.model.fit(_xgb_features(X), y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(_xgb_features(X))

    def predict_proba(self, X):
        assert not self.regression and self.model is not None
        return self.model.predict_proba(_xgb_features(X))


def create_iltm(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _ILTMEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"ILTM does not accept parameters: {sorted(params)}"
    if version("iltm") != "0.1.8":
        raise RuntimeError("ILTM requires iltm==0.1.8; install the iltm profile.")
    fit_device = torch_device(device, num_cpus, "iLTM")
    return _ILTMEstimator(task, fit_device=fit_device, num_cpus=num_cpus, random_state=random_state)
