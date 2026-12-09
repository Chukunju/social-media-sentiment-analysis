import glob
import sys

import pandas as pd

from classify import classify

sys.stdout.reconfigure(encoding="utf-8")
lab = pd.read_csv("data/processed/label_me_multi.csv", dtype=str).fillna("")
lab["human_label"] = lab["human_label"].str.strip().str.lower()
lab = lab[lab["human_label"].isin(["positive", "neutral", "negative", "irrelevant"])]
src = pd.concat([pd.read_csv(f, usecols=["brand", "text"])
                 for f in glob.glob("data/raw/youtube_multi_*.csv")]).drop_duplicates(subset="text")
lab = lab.merge(src, on="text", how="left")
print(lab["brand"].isna().sum(), "rows with no matching brand (dropped)")
lab = lab.dropna(subset=["brand"])
df = pd.concat([classify(b, g.drop(columns="brand")) for b, g in lab.groupby("brand")])
df.to_csv("data/processed/multi_relevance_eval.csv", index=False, encoding="utf-8-sig")

on = df["human_label"] != "irrelevant"
kept = df["relevant"]
print(f"\nRows: {len(df)}  (human-irrelevant: {int((~on).sum())}, on-target: {int(on.sum())})")
print(f"Off-target among comments the filter KEPT:   {(~on[kept]).mean():.1%}  (n={int(kept.sum())})")
print(f"On-target comments kept (recall):            {kept[on].mean():.1%}  (n={int(on.sum())})")
print(f"Irrelevant comments removed:                 {(~kept[~on]).mean():.1%}  (n={int((~on).sum())})")
for lang in ["hindi", "hinglish"]:
    m = on & (df["lang"] == lang)
    if m.sum():
        print(f"  recall, {lang}: {kept[m].mean():.1%}  (n={int(m.sum())})")
