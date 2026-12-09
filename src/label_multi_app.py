import pandas as pd
import streamlit as st

PATH = "data/processed/label_me_multi.csv"
LANGS = ["hindi", "hinglish", "english", "other"]
SENT = ["positive", "neutral", "negative"]

st.set_page_config(page_title="Label comments", layout="centered")
order = st.sidebar.radio("Show first", ["Hinglish / roman script", "Hindi (Devanagari)", "File order"])
df = pd.read_csv(PATH, dtype=str).fillna("")
todo = df.index[df["human_label"] == ""].tolist()
if order.startswith("Hindi"):
    todo.sort(key=lambda i: df.at[i, "lang"] != "hindi")
elif order.startswith("Hinglish"):
    todo.sort(key=lambda i: df.at[i, "lang"] == "hindi")
done = len(df) - len(todo)
st.write(f"{done} done, {len(todo)} left. Labeled so far by language: "
         f"{df[df['human_label'].isin(SENT)]['lang'].value_counts().to_dict()}")
if not todo:
    st.success("All rows are done.")
    st.stop()

i = todo[0]
st.caption("Judge sentiment toward the product or brand. Irrelevant = reviewer, video, jokes, other brands. "
           "Neutral = questions or plain statements. Skip anything you cannot read; do not guess.")
st.text_area("Comment", value=df.at[i, "text"], height=130, disabled=True, key=f"t{i}")
pre = df.at[i, "lang"]
lang = st.radio("Language", LANGS, horizontal=True, key=f"lang{i}",
                index=LANGS.index(pre) if pre in LANGS else None)

cols = st.columns(5)
choice = None
for col, (label, val) in zip(cols, [("Positive", "positive"), ("Neutral", "neutral"),
                                    ("Negative", "negative"), ("Irrelevant", "irrelevant"),
                                    ("Skip", "skip")]):
    if col.button(label, key=f"{val}{i}"):
        choice = val
if choice:
    if choice in SENT and not lang:
        st.error("Pick the language first.")
    else:
        df.at[i, "human_label"] = choice
        if choice in SENT:
            df.at[i, "lang"] = lang
        df.to_csv(PATH, index=False)
        st.rerun()
