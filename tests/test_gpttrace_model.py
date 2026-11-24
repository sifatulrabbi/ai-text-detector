import math

import pytest

from ai_text_detector.gpttrace import GPTTraceScorer

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def scorer():
    return GPTTraceScorer()


def test_scores_are_finite_and_keep_input_order(scorer):
    texts = ["short one", "a much longer sentence about fixing the login after the launch traffic broke it", "short one"]
    scores = scorer.score(texts)
    assert len(scores) == 3
    assert all(math.isfinite(s) for s in scores)
    assert scores[0] == pytest.approx(scores[2], abs=1e-3)


def test_a_whole_resume_section_is_scored_without_truncation(scorer):
    section = " ".join(["Built the queue and worker logic for the agent, with retries and no duplicates."] * 70)
    before = scorer.truncated
    scorer.score([section])
    assert scorer.truncated == before


def test_batching_does_not_change_a_score(scorer):
    text = "Built the widget from scratch for websites to embed the chat bot."
    alone = scorer.score([text])[0]
    batched = scorer.score(["x", text, "a different and much longer text " * 20])[1]
    assert batched == pytest.approx(alone, abs=0.05)
