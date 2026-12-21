"""Dataset loading with de-duplication.

The generated datasets in this repo repeat a small set of sentences: bias_detection_dataset_50000.csv holds
~180 unique texts and the 2,000-row file about as many. Training and testing on duplicates leaks test data into
training and produces near-perfect but meaningless metrics, so everything here works on UNIQUE texts.
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAND = "bias_dataset.csv"                      # hand-written sentences
SYNTHETIC = "bias_detection_dataset_2000.csv"  # template-generated


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path if os.path.isabs(path) else os.path.join(ROOT, path))
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    conflicting = df.groupby("text")["label"].nunique()
    df = df[~df["text"].isin(conflicting[conflicting > 1].index)]   # same text, different labels: drop
    return df.drop_duplicates("text").reset_index(drop=True)


def combined() -> pd.DataFrame:
    parts = [load(HAND), load(SYNTHETIC)]
    return pd.concat(parts).drop_duplicates("text").reset_index(drop=True)
