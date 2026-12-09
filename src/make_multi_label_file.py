import glob
import os
import re

import pandas as pd

DEVA = re.compile(r"[\u0900-\u097F]")
MARKERS = {"hai", "hain", "nahi", "nahin", "bhai", "kya", "bahut", "bahot", "bohot",
           "acha", "accha", "achha", "mast", "yaar", "lekin", "hota", "hoga", "wala",
           "wali", "mein", "mera", "meri", "aap", "kaise", "kyun", "kitna", "thoda",
           "sahi", "abhi", "bhi", "aur"}
OUT = "data/processed/label_me_multi.csv"


def deva_share(t):
    letters = [c for c in t if c.isalpha()]
    return sum(bool(DEVA.match(c)) for c in letters) / len(letters) if letters else 0.0


def marker_hits(t):
    return sum(w in MARKERS for w in re.findall(r"[a-z]+", t.lower()))


if os.path.exists(OUT):
    raise SystemExit(f"{OUT} already exists. Delete it first if you really want to rebuild (labels would be lost).")

files = sorted(glob.glob("data/raw/youtube_multi_*.csv"))
df = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(subset="text")
df["deva"] = df["text"].apply(deva_share)
df["hits"] = df["text"].apply(marker_hits)
d = df[df["deva"] >= 0.3]
h = df[(df["deva"] < 0.3) & (df["hits"] >= 2)]
print(f"{len(files)} cache files, {len(df)} unique comments: "
      f"{len(d)} Devanagari-heavy, {len(h)} Hinglish-marked")
s = pd.concat([d.sample(min(80, len(d)), random_state=42),
               h.sample(min(120, len(h)), random_state=42)]).sample(frac=1, random_state=7)
out = s[["text"]].copy()
out["human_label"] = ""
out["lang"] = ["hindi" if x >= 0.3 else "" for x in s["deva"]]
out.to_csv(OUT, index=False)
print(f"Saved {OUT} with {len(out)} rows")
