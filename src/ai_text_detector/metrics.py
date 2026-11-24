import math
from typing import Sequence


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    if not positives or not negatives:
        raise ValueError("auroc needs at least one positive and one negative score")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def threshold_at_fpr(negatives: Sequence[float], fpr: float) -> float:
    ordered = sorted(negatives, reverse=True)
    allowed = math.floor(fpr * len(ordered))
    return ordered[allowed] if allowed < len(ordered) else -math.inf


def tpr_at_threshold(positives: Sequence[float], threshold: float) -> float:
    return sum(p > threshold for p in positives) / len(positives)
