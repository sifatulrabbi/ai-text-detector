import json

from ai_text_detector.cli import main
from fakes import KeywordScorer


def run(argv, capsys):
    code = main(argv, scorer_factory=lambda args: KeywordScorer())
    return code, capsys.readouterr().out


def test_score_prints_every_unit_with_its_scores(tmp_path, capsys):
    resume = tmp_path / "resume.md"
    resume.write_text("## Job\n- leveraged seamless synergy\n- fixed the login\n")
    code, out = run(["score", str(resume)], capsys)
    assert code == 0
    assert "leveraged seamless synergy" in out
    assert "fixed the login" in out
    assert "Job" in out


def test_score_json_flags_units_by_their_window_and_marks_short_windows(tmp_path, capsys):
    resume = tmp_path / "resume.md"
    resume.write_text("## Job\n- leveraged seamless synergy\n- plain words here\n## Side\n- fixed the login\n")
    code, out = run(["score", str(resume), "--json", "--min-words", "4"], capsys)
    report = json.loads(out)
    units = report["units"]
    assert report["threshold"] == 0.0
    assert [u["text"] for u in units] == ["leveraged seamless synergy", "plain words here", "fixed the login"]
    assert [u["flagged"] for u in units] == [True, True, False]
    assert [u["window_words"] for u in units] == [6, 6, 3]
    assert [u["low_confidence"] for u in units] == [False, False, True]


def test_score_splits_on_rules_by_default_and_on_headings_when_asked(tmp_path, capsys):
    resume = tmp_path / "resume.md"
    resume.write_text("## Job\n- a\n### Details\n- b\n\n---\n\n## Side\n- c\n")
    _, out = run(["score", str(resume), "--json"], capsys)
    assert [u["section"] for u in json.loads(out)["units"]] == ["Job", "Job", "Side"]
    _, out = run(["score", str(resume), "--json", "--split", "headings"], capsys)
    assert [u["section"] for u in json.loads(out)["units"]] == ["Job", "Details", "Side"]


def test_score_reads_stdin(monkeypatch, capsys):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("- leveraged it\n"))
    code, out = run(["score", "-", "--json"], capsys)
    assert json.loads(out)["units"][0]["text"] == "leveraged it"


def test_eval_scores_labelled_documents_section_by_section(tmp_path, capsys):
    ai = tmp_path / "ai.md"
    ai.write_text("## Job\n- leveraged seamless pipelines\n\n---\n\n## Side\n- seamless handoffs\n")
    human = tmp_path / "me.md"
    human.write_text("## Job\n- fixed the login\n\n---\n\n## Side\n- built a bot\n")
    code, out = run(["eval", "--ai", str(ai), "--human", str(human), "--min-words", "1"], capsys)
    assert code == 0
    assert "ai.md" in out and "me.md" in out
    assert "window_reliable   1.000" in out


def test_eval_prints_auroc_per_signal(tmp_path, capsys):
    rows = tmp_path / "set.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {"version": "a", "label": "ai", "section": "S", "text": "leveraged seamless"},
                {"version": "h", "label": "human", "section": "S", "text": "fixed login"},
            ]
        )
    )
    code, out = run(["eval", str(rows)], capsys)
    assert code == 0
    assert "AUROC" in out
    assert "alone" in out
