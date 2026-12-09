import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from transformers import pipeline

from preprocess import normalize

sys.stdout.reconfigure(encoding="utf-8")
LABELS = ["positive", "neutral", "negative"]
MAP = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
clf = pipeline("text-classification", model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
               truncation=True, max_length=128, batch_size=32)


def load(path, thar=False):
    df = pd.read_csv(path, dtype=str).fillna("")
    df["human_label"] = df["human_label"].str.strip().str.lower()
    df = df[df["human_label"].isin(LABELS)]
    if thar:
        df = df[df["filter_kept"] == "True"]
    return df.reset_index(drop=True)


def run(name, df):
    y = df["human_label"].to_numpy()
    xlm = np.array([MAP.get(o["label"].lower(), o["label"].lower())
                    for o in clf(df["text"].apply(normalize).tolist())])
    eng = df["model_pred"].str.lower().to_numpy()

    def f1(p, i):
        return f1_score(y[i], p[i], average="macro", zero_division=0)

    def nr(p):
        return recall_score(y, p, labels=["negative"], average=None, zero_division=0)[0]

    allx = np.arange(len(y))
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1(xlm, i) - f1(eng, i))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"\n{name} (n={len(y)})")
    print(f"  macro-F1:        english model {f1(eng, allx):.3f}   multilingual {f1(xlm, allx):.3f}")
    print(f"  negative recall: english model {nr(eng):.2f}    multilingual {nr(xlm):.2f}")
    print(f"  difference (multilingual - english): {f1(xlm, allx) - f1(eng, allx):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


run("Nike (English)", load("data/processed/label_me_nike_shoes.csv"))
run("Mahindra Thar (English)", load("data/processed/label_me_mahindra_thar_v2.csv", thar=True))
