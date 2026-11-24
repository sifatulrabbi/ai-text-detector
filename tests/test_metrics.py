import pytest

from ai_text_detector.metrics import auroc, threshold_at_fpr, tpr_at_threshold


def test_auroc_is_one_for_perfect_separation_and_zero_when_reversed():
    assert auroc(positives=[3, 4], negatives=[1, 2]) == 1.0
    assert auroc(positives=[1, 2], negatives=[3, 4]) == 0.0


def test_auroc_counts_ties_as_half():
    assert auroc(positives=[1, 1], negatives=[1, 1]) == 0.5


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        auroc(positives=[1], negatives=[])


def test_threshold_flags_at_most_the_requested_share_of_negatives():
    negatives = list(range(100))
    threshold = threshold_at_fpr(negatives, fpr=0.05)
    assert sum(n > threshold for n in negatives) == 5


def test_tpr_counts_positives_strictly_above_the_threshold():
    assert tpr_at_threshold([1, 2, 3, 4], threshold=2) == 0.5
