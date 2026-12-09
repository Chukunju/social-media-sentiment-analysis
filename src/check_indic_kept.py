import sys

import pandas as pd

from routing import is_indic

sys.stdout.reconfigure(encoding="utf-8")
df = pd.read_csv("data/processed/mahindra_thar_multi_v2.csv")
df["indic"] = df["text"].apply(is_indic)
df["relevant"] = df["relevant"].astype(str).str.lower().eq("true")
print(f"Collected: {len(df)}  Indic-looking: {int(df['indic'].sum())}")
print(f"Kept rate, Indic-looking comments:     {df[df['indic']]['relevant'].mean():.0%}  (n={int(df['indic'].sum())})")
print(f"Kept rate, all other comments:         {df[~df['indic']]['relevant'].mean():.0%}  (n={int((~df['indic']).sum())})")
dropped = df[df["indic"] & ~df["relevant"]]
dropped[["text"]].to_csv("reports/dropped_indic.csv", index=False, encoding="utf-8-sig")
print(f"{len(dropped)} dropped Indic-looking comments saved to reports/dropped_indic.csv (open in Excel)")
