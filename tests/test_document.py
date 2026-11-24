from ai_text_detector.document import Unit, parse, windows


def texts(section):
    return [u.text for u in section.units]


def test_headings_split_sections_and_bullets_become_units():
    sections = parse("# Name\nSenior Engineer\n\n## Experience\n\n- Built **James2** with `uv`.\n- Shipped _PPTX_.\n")
    assert [s.title for s in sections] == ["Name", "Experience"]
    assert texts(sections[1]) == ["Built James2 with uv.", "Shipped PPTX."]
    assert [u.kind for u in sections[1].units] == ["bullet", "bullet"]


def test_html_comments_are_ignored():
    sections = parse("<!-- metadata\n- secret -->\n## A\n- kept\n")
    assert [texts(s) for s in sections] == [["kept"]]


def test_paragraph_lines_join_until_a_blank_line():
    sections = parse("## Summary\nfirst line\nsecond line\n\nnext paragraph\n")
    assert texts(sections[0]) == ["first line second line", "next paragraph"]
    assert [u.kind for u in sections[0].units] == ["paragraph", "paragraph"]


def test_indented_lines_continue_the_previous_bullet():
    sections = parse("## A\n- starts here\n  and continues\n- another\n")
    assert texts(sections[0]) == ["starts here and continues", "another"]


def test_text_without_headings_is_one_untitled_section():
    sections = parse("just some text\n\n* a star bullet\n1. a numbered bullet\n")
    assert len(sections) == 1
    assert sections[0].title == ""
    assert texts(sections[0]) == ["just some text", "a star bullet", "a numbered bullet"]


def test_links_keep_their_text_and_rules_are_dropped():
    sections = parse("## A\n[my site](https://x.com) | [gh](https://github.com)\n\n---\n")
    assert texts(sections[0]) == ["my site | gh"]


def test_empty_sections_are_dropped():
    assert [s.title for s in parse("# Title only\n## B\n- x\n")] == ["B"]


RULED = "# Name\nSenior Engineer\n\n---\n\n## Experience\n\n### Job A\n- a1\n- a2\n\n### Job A notes\n- a3\n\n---\n\n### Job B\n- b1\n"


def test_horizontal_rules_split_blocks_that_keep_their_first_titled_section():
    sections = parse(RULED)
    assert [(s.title, texts(s)) for s in sections] == [("Name", ["Senior Engineer"]), ("Job A", ["a1", "a2", "a3"]), ("Job B", ["b1"])]


def test_headings_mode_ignores_rules_and_splits_at_every_heading():
    assert [s.title for s in parse(RULED, split="headings")] == ["Name", "Job A", "Job A notes", "Job B"]


def test_rules_inside_comments_do_not_split():
    assert [s.title for s in parse("<!--\n---\n-->\n## A\n- x\n## B\n- y\n")] == ["A", "B"]


def test_windows_pack_consecutive_units_within_the_word_budget():
    units = [Unit("bullet", w) for w in ["a b c", "d e", "f g h i", "j"]]
    assert [[u.text for u in w] for w in windows(units, max_words=5)] == [["a b c", "d e"], ["f g h i", "j"]]


def test_windows_split_evenly_instead_of_leaving_a_tiny_tail():
    units = [Unit("bullet", f"w{i} x y") for i in range(6)] + [Unit("bullet", "tail")]
    sizes = [sum(len(u.text.split()) for u in w) for w in windows(units, max_words=9)]
    assert sizes == [6, 6, 7]


def test_a_unit_longer_than_the_budget_gets_its_own_window():
    units = [Unit("bullet", "a"), Unit("bullet", "b c d e f g"), Unit("bullet", "h")]
    assert [[u.text for u in w] for w in windows(units, max_words=3)] == [["a"], ["b c d e f g"], ["h"]]
