import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from ai_text_detector.attribution import UnitScore, attribute
from ai_text_detector.document import Section, Unit, parse
from ai_text_detector.metrics import auroc, threshold_at_fpr, tpr_at_threshold
from ai_text_detector.scorer import Scorer

UNIT_SIGNALS = ("alone", "occlusion")
AI, HUMAN = "ai", "human"
DEFAULT_MIN_WORDS = 100


@dataclass(frozen=True)
class WindowScore:
    version: str
    label: str
    section: str
    words: int
    score: float


@dataclass(frozen=True)
class VersionStats:
    name: str
    label: str
    units: int
    windows: int
    mean_alone: float
    mean_window: float
    flagged_alone: float
    flagged_windows: float


@dataclass
class Report:
    versions: list[VersionStats]
    windows: list[WindowScore]
    auroc: dict[str, float]
    tpr_at_5pct_fpr: dict[str, float]
    min_words: int
    scores: dict[str, list[UnitScore]] = field(repr=False)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def document_rows(name: str, label: str, text: str, split: str = "auto") -> list[dict]:
    return [
        {"version": name, "label": label, "section": section.title, "kind": unit.kind, "text": unit.text}
        for section in parse(text, split=split)
        for unit in section.units
    ]


def to_sections(rows: list[dict]) -> list[Section]:
    sections: list[Section] = []
    for row in rows:
        if not sections or sections[-1].title != row["section"]:
            sections.append(Section(row["section"]))
        sections[-1].units.append(Unit(row.get("kind", "bullet"), row["text"]))
    return sections


def distinct_windows(version: str, label: str, scores: list[UnitScore]) -> list[WindowScore]:
    seen: dict[int, WindowScore] = {}
    for s in scores:
        seen.setdefault(s.window_index, WindowScore(version, label, s.section, s.window_words, s.window))
    return list(seen.values())


def separation(ai: list[float], human: list[float]) -> tuple[float, float] | None:
    if not ai or not human:
        return None
    return auroc(ai, human), tpr_at_threshold(ai, threshold_at_fpr(human, 0.05))


def evaluate(rows: list[dict], scorer: Scorer, max_words: int, threshold: float, min_words: int = DEFAULT_MIN_WORDS) -> Report:
    versions: dict[str, tuple[str, list[dict]]] = {}
    for row in rows:
        versions.setdefault(row["version"], (row["label"], []))[1].append(row)

    by_version = {name: attribute(to_sections(vrows), scorer, max_words) for name, (_, vrows) in versions.items()}
    window_scores = [w for name, (label, _) in versions.items() for w in distinct_windows(name, label, by_version[name])]

    stats = []
    for name, (label, _) in versions.items():
        scores = by_version[name]
        mine = [w for w in window_scores if w.version == name]
        reliable = [w for w in mine if w.words >= min_words]
        stats.append(
            VersionStats(
                name=name,
                label=label,
                units=len(scores),
                windows=len(mine),
                mean_alone=statistics.fmean(s.alone for s in scores),
                mean_window=statistics.fmean(w.score for w in mine),
                flagged_alone=sum(s.alone > threshold for s in scores) / len(scores),
                flagged_windows=sum(w.score > threshold for w in reliable) / len(reliable) if reliable else 0.0,
            )
        )

    def unit_values(label: str, name: str) -> list[float]:
        return [
            value
            for version, (vlabel, _) in versions.items()
            if vlabel == label
            for s in by_version[version]
            if (value := getattr(s, name)) is not None
        ]

    def window_values(label: str, reliable_only: bool) -> list[float]:
        return [w.score for w in window_scores if w.label == label and (not reliable_only or w.words >= min_words)]

    candidates = {name: (unit_values(AI, name), unit_values(HUMAN, name)) for name in UNIT_SIGNALS}
    candidates["window"] = (window_values(AI, False), window_values(HUMAN, False))
    candidates["window_reliable"] = (window_values(AI, True), window_values(HUMAN, True))

    areas, recall = {}, {}
    for name, (ai, human) in candidates.items():
        result = separation(ai, human)
        if result:
            areas[name], recall[name] = result

    return Report(versions=stats, windows=window_scores, auroc=areas, tpr_at_5pct_fpr=recall, min_words=min_words, scores=by_version)
