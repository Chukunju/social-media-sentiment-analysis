from preprocess import normalize
from routing import is_indic

MODELS = {"english": "cardiffnlp/twitter-roberta-base-sentiment-latest",
          "multilingual": "cardiffnlp/twitter-xlm-roberta-base-sentiment"}
LABEL_MAP = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
_pipes = {}


def _clf(kind):
    if kind not in _pipes:
        from transformers import pipeline  # heavy import only when a model is needed
        _pipes[kind] = pipeline("text-classification", model=MODELS[kind],
                                truncation=True, max_length=128, batch_size=32)
    return _pipes[kind]


def warm():
    _clf("english")


def route(text):
    return "multilingual" if is_indic(str(text)) else "english"


def score(texts):
    texts = [str(t) for t in texts]
    kinds = [route(t) for t in texts]
    labels = [None] * len(texts)
    confs = [None] * len(texts)
    for kind in MODELS:
        idx = [i for i, k in enumerate(kinds) if k == kind]
        if not idx:
            continue
        out = _clf(kind)([normalize(texts[i]) for i in idx])
        for i, o in zip(idx, out):
            lab = o["label"].lower()
            labels[i] = LABEL_MAP.get(lab, lab)
            confs[i] = round(float(o["score"]), 3)
    return labels, confs, kinds
