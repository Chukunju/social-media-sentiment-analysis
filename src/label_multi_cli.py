import sys

import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, dtype=str).fillna("")
sent = {"p": "positive", "n": "neutral", "g": "negative", "x": "irrelevant"}
langs = {"h": "hindi", "l": "hinglish", "e": "english", "o": "other"}
todo = df.index[df["human_label"] == ""].tolist()
print(f"{len(todo)} left. Sentiment toward the BRAND/PRODUCT: p=positive n=neutral g=negative x=irrelevant")
print("Rows with no language shown need a second key: l=hinglish (romanized Hindi) e=english o=other, e.g. 'pl' or 'gl'")
print("s=skip  q=save and quit\n")
for i in todo:
    shown = df.at[i, "lang"] or "?"
    print(f"[{i}] ({shown}) {df.at[i, 'text']}")
    while True:
        raw = input("> ").strip().lower()
        if raw in ("q", "s"):
            break
        if raw and raw[0] in sent:
            lang = df.at[i, "lang"]
            if len(raw) > 1 and raw[1] in langs:
                lang = langs[raw[1]]
            if raw[0] == "x" or lang:
                break
            print("Add a language key, e.g. pl / nl / gl")
    if raw == "q":
        break
    if raw != "s":
        df.at[i, "human_label"] = sent[raw[0]]
        if raw[0] != "x":
            df.at[i, "lang"] = lang
    df.to_csv(path, index=False)
df.to_csv(path, index=False)
print("Saved.")
