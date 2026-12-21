"""python -m bias.train  ->  honest evaluation, then (re)train and save the model."""
from __future__ import annotations

from . import data
from .model import BiasModel
from .service import MODEL_PATH, get_model


def main() -> None:
    hand, syn = data.load(data.HAND), data.load(data.SYNTHETIC)
    comb = data.combined()
    print(f"unique texts: hand-written={len(hand)}  synthetic={len(syn)}  combined={len(comb)}")
    print("5-fold CV on combined (optimistic: templates repeat):", BiasModel.cross_validate(comb["text"], comb["label"]))
    print("train synthetic -> test hand-written (honest):       ",
          BiasModel.cross_source(syn["text"], syn["label"], hand["text"], hand["label"]))
    print("train hand-written -> test synthetic:                ",
          BiasModel.cross_source(hand["text"], hand["label"], syn["text"], syn["label"]))
    get_model(retrain=True)
    print("saved ->", MODEL_PATH)


if __name__ == "__main__":
    main()
