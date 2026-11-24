from typing import Protocol, Sequence


class Scorer(Protocol):
    def score(self, texts: Sequence[str]) -> list[float]: ...
