"""`zotero-cli read ITEM --find TEXT`: locate a passage without returning pages."""

import argparse

import pytest

from zotero_mcp import cli_standalone
from zotero_mcp.cli_standalone import build_parser
from zotero_mcp.tools import read_pdf as read_pdf_mod
from zotero_mcp.tools.read_pdf import PdfReadError, find_in_pages, format_find


def find(pages, query, **kwargs):
    return find_in_pages(range(len(pages)), pages, query, **kwargs)


def pages_of(result):
    return [m["page"] for m in result["matches"]]


class TestMatcher:
    def test_ignores_case_whitespace_and_punctuation(self):
        r = find(["We run a Robustness\n  Check, here."], "robustness   check")
        assert pages_of(r) == [1]

    def test_ignores_line_break_hyphenation(self):
        assert pages_of(find(["a robust-\nness check"], "robustness")) == [1]
        assert pages_of(find(["a robust­ness check"], "robustness")) == [1]

    def test_ignores_ligatures(self):
        assert pages_of(find(["the ﬁrst result"], "first")) == [1]
        assert pages_of(find(["the first result"], "ﬁrst")) == [1]

    def test_match_must_start_a_word(self):
        assert find(["we start here"], "art")["matches"] == []
        # A line-break hyphen joins the word, so the tail is not its own hit.
        assert find(["robust-\nness"], "ness")["matches"] == []
        assert pages_of(find(["art at the start"], "art")) == [1]
        assert pages_of(find(["a well-known fact"], "known")) == [1]

    def test_bullet_and_spaced_dash_are_word_starts(self):
        # A hard hyphen is a line break only after a letter, and only when the
        # whitespace after it contains a newline. A bullet or a spaced dash is not.
        assert find(["Background\n- colchicine reduced flares"], "colchicine")["hits"] == 1
        assert find(["Patients - colchicine helped"], "colchicine")["hits"] == 1
        phrase = find(
            ["Criteria\n- Imaging showing meningeal enhancement"],
            "imaging showing meningeal",
        )
        assert phrase["mode"] == "phrase" and phrase["hits"] == 1
        assert find(["robust- ness"], "ness")["hits"] == 1

    def test_repeated_query_word_counts_once(self):
        r = find(["renal injury"], "renal renal")
        assert r["mode"] == "words"
        assert r["hits"] == 1
        assert [m["hits"] for m in r["matches"]] == [1]

    def test_other_line_breaks_after_a_hyphen_still_join_the_word(self):
        # CR, VT, FF, NEL and the Unicode line/paragraph separators break a line too.
        for sep in ["\r", "\r\n", "\v", "\f", "\x85", "\u2028", "\u2029"]:
            assert find(["x robust-" + sep + "ness"], "ness")["matches"] == [], repr(sep)

    def test_combining_spacing_mark_before_a_hyphen_keeps_the_word(self):
        # Devanagari vowel sign U+093E is a spacing combining mark (Mc).
        assert find(["\u0915\u093e-\n\u0932"], "\u0932")["matches"] == []

    def test_distinct_prefix_query_words_keep_their_counts(self):
        # "ren" is a prefix of "renal": both are distinct query words and count.
        r = find(["renal failure", "renal disease and renovascular"], "renal ren")
        assert r["mode"] == "words"
        assert r["hits"] == 5
        assert [(m["page"], m["hits"]) for m in r["matches"]] == [(2, 3), (1, 2)]

    def test_long_token_snippet_is_capped_and_marked(self):
        snippet = find(["dose" + "X" * 50000], "dose")["matches"][0]["snippets"][0]
        assert snippet.startswith("dose") and snippet.endswith("…")
        assert len(snippet) <= 12 * 40 + 1
        kept = find(["intro " + "dose" + "Y" * 50000 + " tail"], "dose")["matches"][0]["snippets"][0]
        assert kept.startswith("intro dose") and kept.endswith("tail") and "…" in kept
        assert len(kept) < 2000
        # The cut marker is not doubled when nothing follows it.
        alone = find(["x" * 41 + " " + "y" * 50], "x", context=1)["matches"][0]["snippets"][0]
        assert alone == "x" * 40 + "…"
        # Whitespace inside a multi-word match does not use up the cap.
        spaced = find(["dose" + " " * 40 + "rate tail"], "dose rate", context=1)
        assert spaced["matches"][0]["snippets"] == ["dose rate tail"]

    def test_prefix_match_shows_the_whole_word(self):
        r = find(["Statistical checks pass."], "check")
        assert r["matches"][0]["snippets"] == ["Statistical checks pass."]

    def test_ranks_by_hits_then_page(self):
        r = find(["cat", "cat cat", "dog", "cat cat"], "cat")
        assert pages_of(r) == [2, 4, 1]
        assert [m["hits"] for m in r["matches"]] == [2, 2, 1]
        assert r["hits"] == 5 and r["mode"] == "phrase"

    def test_page_numbers_are_one_based_from_the_given_indices(self):
        r = find_in_pages([6, 7], ["x", "cat"], "cat")
        assert pages_of(r) == [8]

    def test_caps_pages_and_snippets(self):
        pages = [" ".join(["cat"] * (i + 1)) for i in range(14)]
        r = find(pages, "cat")
        assert len(r["matches"]) == 10
        assert pages_of(r)[0] == 14
        assert all(len(m["snippets"]) <= 3 for m in r["matches"])
        assert r["matches"][0]["hits"] == 14
        assert r["more_pages"] == [1, 2, 3, 4]
        assert r["hits"] == sum(range(1, 15))

    def test_words_mode_when_the_phrase_is_nowhere(self):
        pages = ["alpha only", "beta only", "alpha gamma beta gamma alpha", "beta alpha"]
        r = find(pages, "alpha beta")
        assert r["mode"] == "words"
        assert pages_of(r) == [3, 4]
        assert r["matches"][0]["hits"] == 3

    def test_phrase_mode_wins_when_any_page_has_the_phrase(self):
        r = find(["alpha beta", "alpha beta x alpha beta"], "alpha beta")
        assert r["mode"] == "phrase" and pages_of(r) == [2, 1]

    def test_single_word_has_no_words_fallback(self):
        assert find(["alpha"], "beta")["matches"] == []

    @pytest.mark.parametrize("query", ["", "   ", "?! -- ."])
    def test_empty_query_is_an_error(self, query):
        with pytest.raises(PdfReadError) as err:
            find(["text"], query)
        assert err.value.code == "empty_query"

    def test_scanned_pdf_is_an_error_not_no_match(self):
        with pytest.raises(PdfReadError) as err:
            find(["", "  "], "x")
        assert err.value.code == "no_text_layer"

    def test_snippet_context_and_cleanup(self):
        words = [f"w{i}" for i in range(40)]
        text = " ".join(words[:20]) + " **TARGET** | `x` " + " ".join(words[20:])
        snippet = find([text], "target", context=3)["matches"][0]["snippets"][0]
        assert snippet == "…w17 w18 w19 TARGET x w20 w21…"

    def test_snippet_joins_hyphenation_and_has_no_ellipsis_at_page_edges(self):
        snippet = find(["a robust-\nness check"], "check")["matches"][0]["snippets"][0]
        assert snippet == "a robustness check"

    def test_context_is_clamped(self):
        text = " ".join(f"w{i}" for i in range(100)) + " target " + " ".join(f"v{i}" for i in range(100))
        snippet = find([text], "target", context=1000)["matches"][0]["snippets"][0]
        assert len(snippet.split()) == 121
        snippet = find([text], "target", context=0)["matches"][0]["snippets"][0]
        assert len(snippet.split()) == 3


class TestNumbers:
    """Numbers match whole, and dotless "ı" reads as "i" (#953)."""

    @pytest.mark.parametrize("query,page", [
        ("0.05", "p = 0.055"), ("0,05", "p = 0,057"), ("2.5", "25 patients"),
        ("25", "a 2.5 mg dose"), ("2", "in 2023"), ("2", "0.2 mg"), ("2", "2.5 mg"),
        ("5", "0.5 mg"), ("IL-1", "IL-17 levels"), ("12", "refs 1,2"), ("10", "1 0"),
        ("10", "|1|0|"), ("10", "10⁹ cells"), ("3", "2​3"), ("23", "2\n3"),
        ("2024", "12.03.2024"), ("1,234", "1 23 4"),
    ])
    def test_partial_or_differently_split_number_is_not_a_hit(self, query, page):
        assert find([page], query)["matches"] == []

    @pytest.mark.parametrize("query", ["1234", "1,234", "1.234", "1'234", "1 234", "1 234"])
    @pytest.mark.parametrize("page", ["1234", "1,234", "1.234", "1'234", "1 234", "1 234"])
    def test_grouping_marks_do_not_matter(self, query, page):
        assert find([f"n = {page} total"], query)["hits"] == 1

    @pytest.mark.parametrize("query,page", [
        ("2", "2 mg."), ("2", "in group 2."), ("2.5", "2-5"), ("18-65", "aged 18–65"),
        ("1:2", "a 1-2 ratio"), ("1000", "1.000"), ("1234", "12­34"), ("1234", "12​34"),
        ("IL-1", "IL-1 levels"), ("10500", "10 500"), ("234", "1,234"), ("chec", "checks"),
    ])
    def test_still_a_hit(self, query, page):
        assert find([page], query)["hits"] == 1

    def test_words_mode_counts_each_number_once(self):
        r = find(["25 then 2.5"], "2.5 25")
        assert (r["mode"], r["hits"]) == ("words", 2)
        r = find(["1,234"], "1234 1,234")
        assert (r["mode"], r["hits"]) == ("words", 1)

    def test_text_blocks_follow_the_same_rules(self):
        r = read_pdf_mod._find_in_blocks(["in 2023", "2 mg"], 1, 2, "2", 12)
        assert r["hits"] == 1 and r["matches"][0]["snippets"] == ["in 2023 2 mg"]

    @pytest.mark.parametrize("query,page", [
        ("TANI", "tanı konuldu"), ("tanı", "TANI"), ("tani", "Tanı"),
    ])
    def test_dotless_i_folds_to_i(self, query, page):
        assert find([page], query)["hits"] == 1


class TestFormat:
    def result(self, **over):
        base = dict(item_key="K1", title="A Paper", total_pages=22,
                    **find(["x", "we run a robustness check", "robustness check"],
                           "robustness check"))
        base["pages_searched"] = 22
        base.update(over)
        return base

    def test_markdown_shape(self):
        lines = format_find(self.result(more_pages=[7, 9])).splitlines()
        assert lines[0] == '# "robustness check" in A Paper (K1): 2 hits on 4 of 22 pages'
        assert lines[1].startswith("p.2 (1 hit): we run a robustness check")
        assert "Also on pages 7, 9" in lines
        assert lines[-1] == "Read one: zotero-cli read K1 --start-page 2"

    def test_no_match_is_an_answer(self):
        r = self.result(matches=[], more_pages=[], hits=0, query="zzz")
        assert format_find(r) == 'No match for "zzz" in A Paper (22 pages).'

    def test_words_mode_is_named_in_the_header(self):
        r = self.result(mode="words")
        assert "no exact phrase; pages with all words" in format_find(r).splitlines()[0]


class TestCli:
    def test_find_needs_no_start_page(self):
        parsed = build_parser().parse_args(["read", "K1", "--find", "x"])
        assert parsed.find == "x" and parsed.start_page is None and parsed.context == 12

    def test_find_help_states_the_folding_and_that_snippets_are_cleaned(self):
        import argparse

        read = next(
            a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)
        ).choices["read"]
        help_text = next(a.help for a in read._actions if a.dest == "find")
        assert "folds accents" in help_text
        assert "drops symbols" in help_text
        assert "word prefixes" in help_text
        assert "joins the words of a phrase" in help_text
        assert "not quotable" in help_text

    def test_plain_read_still_needs_a_start_page(self, capsys):
        with pytest.raises(SystemExit):
            cli_standalone.cmd_read(build_parser().parse_args(["read", "K1"]))
        assert "start" in capsys.readouterr().err

    def test_find_with_image_is_an_error(self):
        parsed = build_parser().parse_args(["read", "K1", "--find", "x", "--format", "image"])
        with pytest.raises(cli_standalone._cli_json.CliError) as err:
            cli_standalone.cmd_read(parsed)
        assert err.value.code == "bad_find"

    def test_cmd_read_routes_find(self, monkeypatch, capsys):
        called = {}

        def fake(item_key, query, start_page=None, end_page=None, *, context, ctx):
            called.update(item_key=item_key, query=query, start=start_page, end=end_page,
                          context=context)
            return dict(item_key=item_key, title="T", total_pages=3,
                        **find(["a", "needle here", "b"], query))

        monkeypatch.setattr(read_pdf_mod, "find_in_pdf", fake)
        args = argparse.Namespace(verbose=False, json_out=False, item_key="K1", find="needle",
                                  start_page=None, end_page=None, context=5, format="text")
        from unittest.mock import patch
        with patch("zotero_mcp.cli_standalone.setup_zotero_environment"):
            cli_standalone.cmd_read(args)
        assert called == dict(item_key="K1", query="needle", start=None, end=None, context=5)
        assert capsys.readouterr().out.startswith('# "needle" in T (K1): 1 hit on 1 of 3 pages')

    def test_cmd_read_find_json_shape(self, monkeypatch, capsys):
        import json
        from unittest.mock import patch

        monkeypatch.setattr(
            read_pdf_mod, "find_in_pdf",
            lambda item_key, query, *a, **k: dict(item_key=item_key, title="T", total_pages=2,
                                                  **find(["needle", "x"], query)))
        args = argparse.Namespace(verbose=False, json_out=True, item_key="K1", find="needle",
                                  start_page=None, end_page=None, context=12, format="text")
        with patch("zotero_mcp.cli_standalone.setup_zotero_environment"):
            cli_standalone.cmd_read(args)
        data = json.loads(capsys.readouterr().out)["data"]
        assert data["mode"] == "phrase" and data["total_pages"] == 2
        assert data["matches"] == [{"page": 1, "hits": 1, "snippets": ["needle"]}]
        assert data["more_pages"] == []
