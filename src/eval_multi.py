import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from transformers import pipeline

from preprocess import normalize

sys.stdout.reconfigure(encoding="utf-8")
path = sys.argv[1]
df = pd.read_csv(path, dtype=str).fillna("")
df["human_label"] = df["human_label"].str.strip().str.lower()
df = df[df["human_label"].isin(["positive", "neutral", "negative"]) & (df["lang"] != "")].reset_index(drop=True)
print(f"Labeled on-target rows: {len(df)}")
print("by language:", df["lang"].value_counts().to_dict(), " by label:", df["human_label"].value_counts().to_dict())

MODELS = {"english": "cardiffnlp/twitter-roberta-base-sentiment-latest",
          "multilingual": "cardiffnlp/twitter-xlm-roberta-base-sentiment"}
MAP = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
texts = df["text"].apply(normalize).tolist()
for name, mid in MODELS.items():
    clf = pipeline("text-classification", model=mid, truncation=True, max_length=128, batch_size=32)
    pred = [MAP.get(o["label"].lower(), o["label"].lower()) for o in clf(texts)]
    df[name] = pred
    print(f"{name}: predicted labels seen = {sorted(set(pred))}")
df.to_csv("data/processed/multi_eval_preds.csv", index=False)


def mf1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def negrec(y, p):
    return recall_score(y, p, labels=["negative"], average=None, zero_division=0)[0]


def report(name, d):
    y = d["human_label"].to_numpy()
    a, b = d["english"].to_numpy(), d["multilingual"].to_numpy()
    flag = "  (VERY ROUGH, n < 30)" if len(d) < 30 else ""
    print(f"\n{name} (n={len(d)}){flag}")
    print(f"  macro-F1:        english {mf1(y, a):.3f}   multilingual {mf1(y, b):.3f}")
    print(f"  negative recall: english {negrec(y, a):.2f}    multilingual {negrec(y, b):.2f}")
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        diffs.append(mf1(y[i], b[i]) - mf1(y[i], a[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  difference (multilingual - english): {mf1(y, b) - mf1(y, a):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


report("ALL", df)
for lang, g in df.groupby("lang"):
    if len(g) >= 15:
        report(f"lang={lang}", g)
    else:
        print(f"\nlang={lang}: only {len(g)} rows, skipped")
