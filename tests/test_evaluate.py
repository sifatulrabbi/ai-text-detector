import pytest

from ai_text_detector.evaluate import evaluate, load_rows
from fakes import KeywordScorer

ROWS = [
    {"version": "ai-v", "label": "ai", "section": "Job", "text": "leveraged seamless pipelines"},
    {"version": "ai-v", "label": "ai", "section": "Job", "text": "seamless handoffs"},
    {"version": "ai-v", "label": "ai", "section": "Side", "text": "leveraged things"},
    {"version": "me", "label": "human", "section": "Job", "text": "fixed the login"},
    {"version": "me", "label": "human", "section": "Job", "text": "wrote the go load test"},
    {"version": "me", "label": "human", "section": "Side", "text": "built a bot"},
]


def test_rows_group_into_sections_per_version_in_file_order():
    report = evaluate(ROWS, KeywordScorer(), max_words=100, threshold=0.0)
    assert [(v.name, v.label, v.units) for v in report.versions] == [("ai-v", "ai", 3), ("me", "human", 3)]


def test_each_signal_reports_auroc_between_ai_and_human_units():
    report = evaluate(ROWS, KeywordScorer(), max_words=100, threshold=0.0)
    assert report.auroc["alone"] == 1.0
    assert report.auroc["window"] == 1.0


def test_window_signals_count_each_window_once_and_reliable_ones_skip_short_windows():
    scorer = KeywordScorer(weights={"seamless": 3.0, "login": 9.0})
    report = evaluate(ROWS, scorer, max_words=100, threshold=0.0, min_words=4)
    assert [(w.version, w.words) for w in report.windows] == [("ai-v", 5), ("ai-v", 2), ("me", 8), ("me", 3)]
    assert report.auroc["window"] == 0.375
    assert report.auroc["window_reliable"] == 0.0


def test_versions_report_mean_scores_and_share_flagged_at_the_threshold():
    report = evaluate(ROWS, KeywordScorer(), max_words=100, threshold=0.0)
    ai, me = report.versions
    assert me.mean_alone == pytest.approx(-5.0)
    assert ai.flagged_alone == pytest.approx(1 / 3)
    assert me.flagged_alone == 0.0


def test_load_rows_reads_jsonl(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text('{"version": "v", "label": "ai", "section": "S", "text": "t"}\n\n')
    assert load_rows(path) == [{"version": "v", "label": "ai", "section": "S", "text": "t"}]
