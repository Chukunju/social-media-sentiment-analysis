import pandas as pd

from helpers import sample_df
from insights import aspect_stats, check_report, near_threshold, prep, verdict


def test_verdict_thresholds():
    assert verdict(9, 50) == "thin"
    assert verdict(10, 20) == "strength"
    assert verdict(10, -10) == "weakness"
    assert verdict(10, 0) == "mixed"


def test_near_threshold():
    assert near_threshold(10, 22) is True
    assert near_threshold(10, 40) is False
    assert near_threshold(10, -12) is True


def test_aspect_stats():
    stats = aspect_stats(prep(sample_df())).set_index("aspect")
    assert set(stats.index) == {"battery", "design", "price"}   # "tiny" has < 5 mentions
    assert stats.loc["battery", "mentions"] == 12
    assert stats.loc["battery", "verdict"] == "weakness"
    assert stats.loc["design", "verdict"] == "strength"
    assert stats.loc["price", "verdict"] == "thin"


def _qdf():
    return pd.DataFrame([
        {"id": "Q1", "aspect": "battery", "sentiment": "negative", "text": "bad battery"},
        {"id": "Q2", "aspect": "battery", "sentiment": "positive", "text": "good battery"},
    ])


def test_check_report_clean():
    stats = aspect_stats(prep(sample_df()))
    text = "* **battery** - 12 mentions. Praise: ok [Q2]. Complaints: bad [Q1]."
    assert check_report(text, stats, _qdf()) == []


def test_check_report_flags_problems():
    stats = aspect_stats(prep(sample_df()))
    bad_id = check_report("* **battery** - 12 mentions. Complaints: x [Q9].", stats, _qdf())
    assert any("do not exist" in n for n in bad_id)
    wrong_tag = check_report("* **battery** - 12 mentions. Praise: x [Q1]. Complaints: y [Q1].",
                             stats, _qdf())
    assert any("Praise cites negative" in n for n in wrong_tag)
    bad_count = check_report("* **battery** - 99 mentions. Complaints: x [Q1].", stats, _qdf())
    assert any("mention count" in n for n in bad_count)
