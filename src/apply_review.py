import pandas as pd

PATH = "data/processed/label_me_multi.csv"
rev = pd.read_csv("reports/review_multi.csv", dtype=str, encoding="utf-8-sig").fillna("")
rev["new_label"] = rev["new_label"].str.strip().str.lower()
rev = rev[rev["new_label"].isin(["positive", "neutral", "negative", "irrelevant"])]
lab = pd.read_csv(PATH, dtype=str).fillna("")
log = []
for r in rev.itertuples():
    m = lab.index[lab["text"] == r.text]
    if len(m) != 1:
        print("could not match one row for:", r.text[:60])
        continue
    log.append({"text": r.text, "old": lab.at[m[0], "human_label"], "new": r.new_label})
    lab.at[m[0], "human_label"] = r.new_label
lab.to_csv(PATH, index=False)
pd.DataFrame(log).to_csv("reports/label_changes.csv", index=False, encoding="utf-8-sig")
print(len(log), "labels changed (log in reports/label_changes.csv)")
