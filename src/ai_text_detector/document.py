import math
import re
from dataclasses import dataclass, field

COMMENT = re.compile(r"<!--.*?-->", re.S)
HEADING = re.compile(r"^#{1,6}\s+(.*)$")
BULLET = re.compile(r"^(?:[-*+]|\d+[.)])\s+(.*)$")
RULE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
EMPHASIS = re.compile(r"(\*\*|__|`|(?<!\w)_|_(?!\w))")


@dataclass(frozen=True)
class Unit:
    kind: str
    text: str


@dataclass
class Section:
    title: str
    units: list[Unit] = field(default_factory=list)


def clean(text: str) -> str:
    text = LINK.sub(r"\1", text)
    text = EMPHASIS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


RULE_LINE = re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.M)


def parse(markdown: str, split: str = "auto") -> list[Section]:
    text = COMMENT.sub("", markdown)
    if split == "headings" or (split == "auto" and not RULE_LINE.search(text)):
        return parse_headings(text)
    blocks = [parse_headings(block) for block in RULE_LINE.split(text)]
    return [Section(parts[0].title, [u for part in parts for u in part.units]) for parts in blocks if parts]


def parse_headings(markdown: str) -> list[Section]:
    sections = [Section("")]
    kind, buffer = None, []

    def flush():
        nonlocal kind, buffer
        text = clean(" ".join(buffer))
        if kind and text:
            sections[-1].units.append(Unit(kind, text))
        kind, buffer = None, []

    for raw in markdown.splitlines():
        line = raw.strip()
        heading = HEADING.match(line)
        bullet = BULLET.match(line)
        if not line or RULE.match(line):
            flush()
        elif heading:
            flush()
            sections.append(Section(clean(heading.group(1))))
        elif bullet:
            flush()
            kind, buffer = "bullet", [bullet.group(1)]
        elif kind == "bullet" and raw[:1].isspace():
            buffer.append(line)
        else:
            if kind != "paragraph":
                flush()
                kind = "paragraph"
            buffer.append(line)
    flush()
    return [s for s in sections if s.units]


def word_count(text: str) -> int:
    return len(text.split())


def windows(units: list[Unit], max_words: int) -> list[list[Unit]]:
    total = sum(word_count(u.text) for u in units)
    target_count = max(1, math.ceil(total / max_words))
    target = total / target_count
    packed: list[list[Unit]] = []
    words = 0
    for unit in units:
        size = word_count(unit.text)
        overflows = words + size > max_words
        moves_away = len(packed) < target_count and abs(words + size - target) > abs(words - target)
        if not packed or overflows or moves_away:
            packed.append([unit])
            words = size
        else:
            packed[-1].append(unit)
            words += size
    return packed
