import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from ai_text_detector.attribution import UnitScore, attribute
from ai_text_detector.document import parse
from ai_text_detector.evaluate import DEFAULT_MIN_WORDS, Report, document_rows, evaluate, load_rows
from ai_text_detector.scorer import Scorer

DEFAULT_THRESHOLD = 0.0
DEFAULT_MAX_WORDS = 4000
TEXT_WIDTH = 96


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-text-detector", description="Local AI-text detector built on GPTTrace v8s.")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="window logit above which text reads as AI (default 0, the model's raw cut-off; the card's strict 1%% FPR cut is 9.3)")
    common.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS, help="word budget for each scoring window; sections longer than this are split (default 4000, under the model's 7999 tokens)")
    common.add_argument("--split", choices=["auto", "rules", "headings"], default="auto", help="section boundaries: '---' rules when present (auto), always rules, or every heading")
    common.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help="windows shorter than this are marked low confidence")
    common.add_argument("--device", default=None, help="torch device, defaults to mps when available")
    common.add_argument("--no-typography", action="store_true", help="skip folding curly quotes and ellipses to ASCII")

    score = sub.add_parser("score", parents=[common], help="score a Markdown or plain text file, '-' for stdin")
    score.add_argument("path")
    score.add_argument("--json", action="store_true")
    score.add_argument("--sort", choices=["order", "alone", "occlusion"], default="order")

    ev = sub.add_parser("eval", parents=[common], help="measure separation on labelled documents or a labelled JSONL set")
    ev.add_argument("path", type=Path, nargs="?", help="JSONL rows with version, label, section and text")
    ev.add_argument("--ai", type=Path, nargs="+", default=[], help="documents known to be AI-written")
    ev.add_argument("--human", type=Path, nargs="+", default=[], help="documents known to be human-written")
    return parser


def labelled_rows(args: argparse.Namespace) -> list[dict]:
    rows = load_rows(args.path) if args.path else []
    for label, paths in (("ai", args.ai), ("human", args.human)):
        for path in paths:
            rows += document_rows(path.name, label, path.read_text(), args.split)
    return rows


def default_scorer(args: argparse.Namespace) -> Scorer:
    from ai_text_detector.gpttrace import GPTTraceScorer

    return GPTTraceScorer(device=args.device, typography=not args.no_typography)


def fmt(value: float | None) -> str:
    return "    -" if value is None else f"{value:5.1f}"


def shorten(text: str) -> str:
    return text if len(text) <= TEXT_WIDTH else text[: TEXT_WIDTH - 3] + "..."


def verdict(window: float, words: int, threshold: float, min_words: int) -> str:
    label = "AI" if window > threshold else "human"
    return f"{label}?" if words < min_words else label


def sort_key(mode: str):
    if mode == "alone":
        return lambda s: -s.alone
    if mode == "occlusion":
        return lambda s: -(s.occlusion if s.occlusion is not None else float("-inf"))
    return None


def print_scores(scores: list[UnitScore], threshold: float, min_words: int, mode: str) -> None:
    print(f"Window logits above {threshold:g} read as AI. A '?' marks windows under {min_words} words, which the model can't judge reliably.\n")
    print(f"{'window':>6} {'logit':>6} {'words':>5}  {'verdict':<7} section")
    seen: set[int] = set()
    for s in scores:
        if s.window_index not in seen:
            seen.add(s.window_index)
            print(f"{s.window_index:>6} {s.window:>6.1f} {s.window_words:>5}  {verdict(s.window, s.window_words, threshold, min_words):<7} {s.section}")
    print()
    print("Per unit (hints only: single bullets are too short to judge). alone = scored by itself, occl = window drop when removed.")
    print(f"{'window':>6} {'alone':>5} {'occl':>5}  text")
    key = sort_key(mode)
    for s in sorted(scores, key=key) if key else scores:
        print(f"{s.window_index:>6} {fmt(s.alone)} {fmt(s.occlusion)}  {shorten(s.unit.text)}")


def score_json(scores: list[UnitScore], threshold: float, min_words: int) -> str:
    return json.dumps(
        {
            "threshold": threshold,
            "min_words": min_words,
            "units": [
                {
                    "section": s.section,
                    "kind": s.unit.kind,
                    "text": s.unit.text,
                    "window": s.window_index,
                    "window_words": s.window_words,
                    "window_logit": s.window,
                    "alone_logit": s.alone,
                    "occlusion": s.occlusion,
                    "flagged": s.window > threshold,
                    "low_confidence": s.window_words < min_words,
                }
                for s in scores
            ],
        },
        indent=2,
    )


def print_report(report: Report, threshold: float) -> None:
    print(f"{'version':<20} {'label':<6} {'units':>5} {'windows':>7} {'mean alone':>10} {'mean window':>11} {'flagged windows':>15}")
    for v in report.versions:
        print(f"{v.name:<20} {v.label:<6} {v.units:>5} {v.windows:>7} {v.mean_alone:>10.2f} {v.mean_window:>11.2f} {v.flagged_windows:>15.0%}")
    print(f"\nflagged windows = share of windows with {report.min_words}+ words above {threshold:g}\n")
    print(f"{'version':<20} {'logit':>6} {'words':>5}  section")
    for w in report.windows:
        print(f"{w.version:<20} {w.score:>6.2f} {w.words:>5}  {w.section}{'' if w.words >= report.min_words else '  (short)'}")
    print()
    print(f"{'signal':<16} {'AUROC':>6} {'TPR@5%FPR':>10}")
    for name, value in report.auroc.items():
        print(f"{name:<16} {value:>6.3f} {report.tpr_at_5pct_fpr[name]:>10.0%}")


def main(argv: list[str] | None = None, scorer_factory: Callable[[argparse.Namespace], Scorer] = default_scorer) -> int:
    args = build_parser().parse_args(argv)
    scorer = scorer_factory(args)

    if args.command == "score":
        text = sys.stdin.read() if args.path == "-" else Path(args.path).read_text()
        scores = attribute(parse(text, split=args.split), scorer, args.max_words)
        if args.json:
            print(score_json(scores, args.threshold, args.min_words))
        else:
            print_scores(scores, args.threshold, args.min_words, args.sort)
    else:
        report = evaluate(labelled_rows(args), scorer, args.max_words, args.threshold, args.min_words)
        print_report(report, args.threshold)

    if getattr(scorer, "truncated", 0):
        print(f"warning: {scorer.truncated} texts hit the model's token limit and were truncated; lower --max-words", file=sys.stderr)
    return 0
