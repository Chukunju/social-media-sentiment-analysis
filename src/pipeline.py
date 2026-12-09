import os
import re

import pandas as pd

from classify import classify
from collector import fetch_youtube_comments
from sentiment import score


def slugify(brand):
    return re.sub(r"\W+", "_", brand.lower()).strip("_")


def build_dataset(brand, multilingual=False):
    """All collected comments with relevant, aspect, sentiment, confidence, model. Cached on disk."""
    os.makedirs("data/processed", exist_ok=True)
    suffix = "_multi" if multilingual else ""
    path = f"data/processed/{slugify(brand)}{suffix}_v2.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    if multilingual:
        from collect_multi import fetch_multilingual
        raw = fetch_multilingual(brand)
    else:
        raw = fetch_youtube_comments(brand)
    df = classify(brand, raw)
    df["sentiment"] = None
    df["confidence"] = None
    df["model"] = None
    rel = df["relevant"]
    if rel.any():
        labels, confs, kinds = score(df.loc[rel, "text"].tolist())
        df.loc[rel, "sentiment"] = labels
        df.loc[rel, "confidence"] = confs
        df.loc[rel, "model"] = kinds
    df.to_csv(path, index=False)
    print(f"{len(df)} comments collected, {int(rel.sum())} kept by the relevance classifier")
    return df
