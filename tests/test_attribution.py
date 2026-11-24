import pytest

from ai_text_detector.attribution import attribute
from ai_text_detector.document import Section, Unit
from fakes import KeywordScorer


def section(title, *bullets):
    return Section(title, [Unit("bullet", b) for b in bullets])


def test_each_unit_gets_its_alone_score_window_score_and_occlusion_drop():
    scorer = KeywordScorer()
    [a, b, c] = attribute([section("Job", "leveraged seamless synergy", "fixed the login", "wrote tests")], scorer, max_words=100)

    assert [s.unit.text for s in (a, b, c)] == ["leveraged seamless synergy", "fixed the login", "wrote tests"]
    assert a.alone == pytest.approx(2.0)
    assert b.alone == pytest.approx(-5.0)
    assert a.window == b.window == c.window == pytest.approx(2.0)
    assert a.occlusion == pytest.approx(7.0)
    assert b.occlusion == pytest.approx(0.0)
    assert a.section == "Job"


def test_occlusion_is_undefined_for_a_unit_alone_in_its_window():
    [only] = attribute([section("Solo", "leveraged it")], KeywordScorer(), max_words=100)
    assert only.occlusion is None
    assert only.window == only.alone


def test_windows_never_cross_sections_and_respect_the_word_budget():
    scorer = KeywordScorer()
    scores = attribute([section("A", "one two", "three four"), section("B", "five six")], scorer, max_words=3)
    assert [s.window_index for s in scores] == [0, 1, 2]
    assert all(s.occlusion is None for s in scores)


def test_all_texts_are_scored_in_one_batch():
    scorer = KeywordScorer()
    attribute([section("A", "x", "y"), section("B", "z")], scorer, max_words=100)
    assert len(scorer.calls) == 1
