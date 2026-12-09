import sys

import pandas as pd

from pipeline import build_dataset

sys.stdout.reconfigure(encoding="utf-8")
brand = " ".join(sys.argv[1:])
df = build_dataset(brand, multilingual=True)
kept = df[df["relevant"].astype(str).str.lower().eq("true")]
print(f"{len(df)} collected, {len(kept)} kept by the relevance classifier")
print("routed to:", kept["model"].value_counts().to_dict())
print(pd.crosstab(kept["model"], kept["sentiment"], normalize="index").round(2))
