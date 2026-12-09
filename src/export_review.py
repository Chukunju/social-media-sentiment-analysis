import pandas as pd

d = pd.read_csv("data/processed/multi_eval_preds.csv", dtype=str).fillna("")
opp = {"negative": "positive", "positive": "negative"}
bad = d[d.apply(lambda r: r["human_label"] in opp and r["english"] == opp[r["human_label"]]
                and r["multilingual"] == opp[r["human_label"]], axis=1)]
out = bad[["text", "lang", "human_label", "english", "multilingual"]].copy()
out["new_label"] = ""
out.to_csv("reports/review_multi.csv", index=False, encoding="utf-8-sig")
print(len(out), "rows where BOTH models say the opposite polarity -> reports/review_multi.csv")
