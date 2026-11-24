from dataclasses import dataclass

from ai_text_detector.document import Section, Unit, windows, word_count
from ai_text_detector.scorer import Scorer

JOINER = "\n"


@dataclass(frozen=True)
class UnitScore:
    section: str
    unit: Unit
    window_index: int
    window_words: int
    window: float
    alone: float
    occlusion: float | None


def attribute(sections: list[Section], scorer: Scorer, max_words: int) -> list[UnitScore]:
    plan: list[tuple[str, int, list[Unit]]] = []
    for section in sections:
        for group in windows(section.units, max_words):
            plan.append((section.title, len(plan), group))

    texts: list[str] = []

    def ask(text: str) -> int:
        texts.append(text)
        return len(texts) - 1

    jobs = []
    for title, index, group in plan:
        full = ask(JOINER.join(u.text for u in group))
        for i, unit in enumerate(group):
            alone = ask(unit.text)
            without = ask(JOINER.join(u.text for j, u in enumerate(group) if j != i)) if len(group) > 1 else None
            jobs.append((title, index, sum(word_count(u.text) for u in group), unit, full, alone, without))

    scores = scorer.score(texts)
    return [
        UnitScore(
            section=title,
            unit=unit,
            window_index=index,
            window_words=words,
            window=scores[full],
            alone=scores[alone],
            occlusion=None if without is None else scores[full] - scores[without],
        )
        for title, index, words, unit, full, alone, without in jobs
    ]
