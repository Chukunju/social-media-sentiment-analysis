import pandas as pd


def sample_df():
    rows = []

    def add(aspect, labels):
        for i, s in enumerate(labels):
            rows.append({"text": f"{aspect} comment number {i} with enough words to count",
                         "likes": i, "relevant": True, "aspect": aspect,
                         "sentiment": s, "confidence": 0.9})

    add("battery", ["negative"] * 8 + ["positive"] * 2 + ["neutral"] * 2)   # 12 -> weakness
    add("design", ["positive"] * 7 + ["negative"] + ["neutral"] * 2)        # 10 -> strength
    add("price", ["positive", "negative", "neutral", "positive", "neutral", "negative"])  # 6 -> thin
    add("tiny", ["positive"] * 3)                                           # 3 -> not shown
    rows.append({"text": "off topic chatter about the video intro", "likes": 0,
                 "relevant": False, "aspect": None, "sentiment": None, "confidence": None})
    return pd.DataFrame(rows)
