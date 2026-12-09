import sys

import pandas as pd

from routing import is_indic

sys.stdout.reconfigure(encoding="utf-8")
for name, path in [("Nike", "data/processed/label_me_nike_shoes.csv"),
                   ("Thar", "data/processed/label_me_mahindra_thar_v2.csv")]:
    df = pd.read_csv(path, dtype=str).fillna("")
    df = df[df["human_label"].str.strip() != ""]
    hit = df[df["text"].apply(is_indic)]
    print(f"{name}: {len(hit)} of {len(df)} labeled English-channel comments would go to the multilingual model")
    for t in hit["text"].head(8):
        print("   ", t[:110])
