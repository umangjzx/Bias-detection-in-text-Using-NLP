"""Load the saved model or train one from the repo datasets."""
from __future__ import annotations

import os

from . import data
from .model import BiasModel

MODEL_PATH = os.environ.get("BIAS_MODEL", os.path.join(data.ROOT, "bias_model.joblib"))


def get_model(path: str = MODEL_PATH, retrain: bool = False) -> BiasModel:
    if not retrain and os.path.exists(path):
        try:
            return BiasModel.load(path)
        except Exception:
            pass  # corrupt or tampered: fall through and retrain
    df = data.combined()
    model = BiasModel().fit(df["text"], df["label"])
    try:
        model.save(path)
    except OSError:
        pass
    return model
