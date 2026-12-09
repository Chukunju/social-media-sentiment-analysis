import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv("data/processed/multi_eval_preds.csv", dtype=str).fillna("")
order = ["negative", "neutral", "positive"]
for m in ("english", "multilingual"):
    print(f"\n{m}: rows = human label, columns = model")
    print(pd.crosstab(d["human_label"], d[m]).reindex(index=order, columns=order, fill_value=0))
w = d[(d["human_label"] == "negative") & (d["multilingual"] != "negative")]
print(f"\nNegatives the multilingual model missed ({len(w)}), up to 10:")
for r in w.head(10).itertuples():
    print(f"  [{r.multilingual}] {r.text[:110]}")
