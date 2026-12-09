import sentiment


def test_route():
    assert sentiment.route("\u092f\u0939 \u092b\u094b\u0928 \u092c\u0939\u0941\u0924 \u0905\u091a\u094d\u091b\u093e \u0939\u0948") == "multilingual"
    assert sentiment.route("bahut acha phone hai bhai") == "multilingual"
    assert sentiment.route("Great shoes, very comfortable") == "english"
    assert sentiment.route("") == "english"


def test_score_routes_and_keeps_order(monkeypatch):
    def fake(kind):
        def run(batch):
            lab = "LABEL_2" if kind == "multilingual" else "negative"
            return [{"label": lab, "score": 0.9} for _ in batch]
        return run

    monkeypatch.setattr(sentiment, "_clf", fake)
    texts = ["Great shoes", "bahut acha hai bhai", "Bad quality", "\u092f\u0939 \u0905\u091a\u094d\u091b\u093e \u0939\u0948"]
    labels, confs, kinds = sentiment.score(texts)
    assert kinds == ["english", "multilingual", "english", "multilingual"]
    assert labels == ["negative", "positive", "negative", "positive"]
    assert confs == [0.9, 0.9, 0.9, 0.9]
