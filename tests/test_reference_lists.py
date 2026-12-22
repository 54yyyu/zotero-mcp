"""Reference lists left out of the passage index (``chunking.strip_reference_lists``).

All text here is synthetic.
"""

from __future__ import annotations

import re
import sys

import pytest

from zotero_mcp.reference_lists import find_reference_spans, split_into_passages_excluding
from zotero_mcp.semantic_search import split_into_passages

SURNAMES = [
    "Abbott",
    "Barker",
    "Carver",
    "Dalton",
    "Ellison",
    "Fenwick",
    "Garland",
    "Hollis",
    "Ingram",
    "Jarvis",
    "Keller",
    "Lowry",
    "Marsh",
    "Norris",
    "Osborne",
    "Pryor",
]
BODY_SENTENCES = [
    "The argument of this section turns on a distinction that is easy to state and hard to apply.",
    "Consider a committee that must decide whether to fund a project under uncertainty.",
    "Nothing in what follows depends on the members agreeing about what matters most.",
    "What the committee owes to those affected is not settled by counting their preferences.",
    "One might object that this places too much weight on the procedure and too little on outcomes.",
    "The reply is that procedures shape which outcomes count as acceptable in the first place.",
    "We can see this most clearly when the stakes are high and the evidence is thin.",
    "Such cases are common in public administration, where decisions are rarely reversible.",
]


def body(n_chars: int, seed: int = 0) -> str:
    """Prose without years or citation cues, in paragraphs."""
    out, i = [], seed
    while sum(len(s) + 1 for s in out) < n_chars:
        out.append(BODY_SENTENCES[i % len(BODY_SENTENCES)])
        i += 1
        if i % 4 == 0:
            out[-1] += "\n\n"
    return " ".join(out).replace("\n\n ", "\n\n").strip()


def author_year_entry(i: int) -> str:
    a, b = SURNAMES[i % len(SURNAMES)], SURNAMES[(i * 7 + 3) % len(SURNAMES)]
    year = 1960 + (i * 3) % 60
    return (
        f"{a}, J. K., and {b}, M. ({year}). A study of decision making under constraint, "
        f"part {i}. Journal of Applied Inquiry, {10 + i}, {100 + i}–{120 + i}."
    )


def bibliography(n: int, heading: str | None = "References", start: int = 0) -> str:
    lines = [f"\n\n{heading}\n\n"] if heading else ["\n\n"]
    lines.append("\n".join(author_year_entry(start + i) for i in range(n)))
    return "".join(lines)


def numbered_bibliography(n: int, style: str) -> str:
    out = []
    for i in range(1, n + 1):
        a = SURNAMES[i % len(SURNAMES)]
        mark = {"dot": f"{i}.", "paren": f"{i})", "bracket": f"[{i}]"}[style]
        out.append(
            f"{mark} {a}, A. B., Carver, C. D. Effects of feedback on learning. "
            f"Science {300 + i}, {1000 + i}–{1010 + i} ({1990 + i % 30})."
        )
    return "\n\n" + "\n".join(out)


def endnotes(n: int, heading: bool = True) -> str:
    """Notes of the usual mix: full citations, Ibid., short forms, discursive notes."""
    out = ["\n\nNotes\n\n"] if heading else ["\n\n"]
    for i in range(1, n + 1):
        a = SURNAMES[i % len(SURNAMES)]
        kind = i % 4
        if kind == 0:
            note = (
                f"{i}. See {a}, The Limits of Procedure (Oxford: Oxford University Press, "
                f"{1980 + i}), pp. {10 + i}–{20 + i}."
            )
        elif kind == 1:
            note = f"{i}. Ibid., p. {40 + i}."
        elif kind == 2:
            note = f"{i}. {a} ({1980 + i}), {50 + i}."
        else:
            note = (
                f"{i}. I do not claim that every committee works this way; the point is only "
                f"that some do, and that their members cannot tell from the inside which kind "
                f"of committee they sit on. Compare {a}, Committees (London: Verso, {1975 + i}), "
                f"pp. {5 + i}–{9 + i}."
            )
        out.append(note)
    return out[0] + "\n".join(out[1:])


def removed(text: str) -> str:
    return "".join(text[a:b] for a, b in find_reference_spans(text))


def kept(text: str) -> str:
    spans = find_reference_spans(text)
    pieces, at = [], 0
    for a, b in spans:
        pieces.append(text[at:a])
        at = b
    pieces.append(text[at:])
    return "".join(pieces)


class TestFindReferenceSpans:
    def test_short_text_gives_nothing(self):
        assert find_reference_spans(bibliography(5)) == []
        assert find_reference_spans("") == []

    def test_body_alone_gives_nothing(self):
        assert find_reference_spans(body(20000)) == []

    def test_bibliography_after_heading_is_removed_from_the_heading(self):
        text = body(9000) + bibliography(40)
        spans = find_reference_spans(text)
        assert len(spans) == 1
        a, b = spans[0]
        assert text[a:].lstrip().startswith("References")
        assert b == len(text)
        assert body(9000) in kept(text)

    def test_bibliography_without_heading_is_removed_near_its_start(self):
        b0 = body(9000)
        text = b0 + bibliography(40, heading=None)
        ((a, b),) = find_reference_spans(text)
        list_start = len(b0) + 2
        assert abs(a - list_start) <= 300
        assert b == len(text)

    @pytest.mark.parametrize("style", ["dot", "paren", "bracket"])
    def test_numbered_bibliography_is_removed_whatever_the_numbering(self, style):
        # Numbering alone is no sign of notes: bibliographies are numbered too.
        text = body(9000) + numbered_bibliography(40, style)
        rm = removed(text)
        assert "Effects of feedback" in rm
        assert "Effects of feedback" not in kept(text)

    def test_endnotes_with_heading_are_kept(self):
        text = body(9000) + endnotes(60)
        assert "Ibid." in kept(text)
        assert "I do not claim" in kept(text)
        assert "Limits of Procedure" not in removed(text)

    def test_endnotes_without_heading_are_kept_by_their_content(self):
        text = body(9000) + endnotes(60, heading=False)
        assert "I do not claim" in kept(text)
        assert "Ibid." not in removed(text)

    def test_notes_then_bibliography_keeps_notes_and_removes_list(self):
        text = body(9000) + endnotes(60) + bibliography(40, heading="Bibliography")
        assert "I do not claim" in kept(text)
        assert "decision making under constraint" in removed(text)
        assert "decision making under constraint" not in kept(text)

    def test_two_chapters_with_their_own_lists(self):
        ch1, ch2 = body(9000, 1), body(9000, 5)
        text = ch1 + bibliography(30) + "\n\nChapter 2\n\n" + ch2 + bibliography(30, start=50)
        spans = find_reference_spans(text)
        assert len(spans) == 2
        k = kept(text)
        assert ch1 in k
        assert ch2 in k

    def test_one_dense_footnote_paragraph_is_kept(self):
        note = " ".join(author_year_entry(i) for i in range(5))  # well under 2,000 characters
        text = body(6000) + "\n\n" + note + "\n\n" + body(6000, 3)
        assert find_reference_spans(text) == []

    def test_spans_are_sorted_and_disjoint(self):
        text = body(9000) + bibliography(30) + body(9000, 2) + bibliography(30, start=40)
        spans = find_reference_spans(text)
        assert spans == sorted(spans)
        assert all(b1 <= a2 for (_, b1), (a2, _) in zip(spans, spans[1:]))
        assert all(0 <= a < b <= len(text) for a, b in spans)

    def test_german_heading(self):
        text = body(9000) + bibliography(40, heading="Literaturverzeichnis")
        ((a, _),) = find_reference_spans(text)
        assert text[a:].lstrip().startswith("Literaturverzeichnis")


class TestSplitExcluding:
    def test_no_spans_equals_plain_split(self):
        text = "  \n" + body(12000)
        assert split_into_passages_excluding(text, [], 1500, 200, 100) == [
            (t, a + 3, b + 3) for t, a, b in split_into_passages(text, 1500, 200, 100)
        ]

    def test_offsets_point_into_the_whole_text(self):
        text = body(9000) + bibliography(40) + "\n\nAppendix\n\n" + body(5000, 2)
        spans = find_reference_spans(text)
        passages = split_into_passages_excluding(text, spans, 1500, 200, 100)
        assert passages
        for t, a, b in passages:
            assert t == text[a:b].strip()
            assert all(b <= s or a >= e for s, e in spans)
        assert any("Appendix" in t for t, _, _ in passages)

    def test_max_chunks_counts_all_regions(self):
        text = body(9000) + bibliography(40) + body(9000, 2)
        spans = find_reference_spans(text)
        assert len(split_into_passages_excluding(text, spans, 1500, 200, 3)) == 3

    def test_blank_region_gives_no_passage(self):
        text = body(3000) + "   \n\n  " + body(3000)
        spans = [(3000, 3000 + 7)]
        for t, _, _ in split_into_passages_excluding(text, spans, 1500, 200, 100):
            assert t.strip()


def test_page_after_a_removed_list_is_right():
    from zotero_mcp.semantic_search import _page_for_offset

    text = body(4000) + "\f" + body(2000, 1) + bibliography(40) + "\f" + "Chapter 2\n\n" + body(4000, 2)
    spans = find_reference_spans(text)
    passages = split_into_passages_excluding(text, spans, 1500, 200, 100)
    last = passages[-1]
    assert _page_for_offset(text, last[1]) == 3
    assert re.search(r"Chapter 2|committee|argument", last[0])


# ---------------------------------------------------------------------------
# Wiring: _build_item_records with chunking.strip_reference_lists
# ---------------------------------------------------------------------------


class _FakeChroma:
    embedding_max_tokens = 8000
    embedding_model = "default"
    embedding_config: dict = {}
    persist_directory = "/nonexistent"

    def truncate_text(self, text, max_tokens=None):
        return text

    def get_existing_ids(self, ids):
        return set()


def _search(monkeypatch, strip: bool | None):
    pytest.importorskip("chromadb")
    from zotero_mcp import semantic_search

    monkeypatch.setattr(semantic_search, "get_zotero_client", lambda: object())
    search = semantic_search.ZoteroSemanticSearch(chroma_client=_FakeChroma())
    cfg = {"enabled": True, "chunk_size": 1500, "overlap": 200, "max_chunks_per_item": 400}
    if strip is not None:
        cfg["strip_reference_lists"] = strip
    search._chunking_config = cfg
    search._run_group_id = 0
    return search, semantic_search


def _records(search, semantic_search, text):
    unit = semantic_search._attachment_unit("ATT00001", text, file_stamp="1:1", group_id=0)
    return search._build_item_records(unit, chunking=True)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
class TestBuildItemRecords:
    TEXT = body(9000) + bibliography(40) + "\n\nAppendix\n\n" + body(4000, 2)

    def test_off_by_default_and_unchanged(self, monkeypatch):
        default, ss = _search(monkeypatch, None)
        off, _ = _search(monkeypatch, False)
        recs = _records(default, ss, self.TEXT)
        assert recs == _records(off, ss, self.TEXT)
        plain = split_into_passages(self.TEXT, 1500, 200, 400)
        assert [r["document"] for r in recs[1:]] == [t for t, _, _ in plain]

    def test_on_leaves_the_list_out_of_passages_only(self, monkeypatch):
        on, ss = _search(monkeypatch, True)
        off, _ = _search(monkeypatch, False)
        recs_on, recs_off = _records(on, ss, self.TEXT), _records(off, ss, self.TEXT)
        assert recs_on[0] == recs_off[0]  # the attachment record keeps the whole text
        passages = recs_on[1:]
        assert passages and len(passages) < len(recs_off) - 1
        assert not any("decision making under constraint" in r["document"] for r in passages)
        assert any("Appendix" in r["document"] for r in passages)
        n = len(passages)
        assert [r["metadata"]["chunk_index"] for r in passages] == list(range(n))
        assert {r["metadata"]["n_chunks"] for r in passages} == {n}
        assert [r["id"] for r in passages] == [f"ATT00001#{i}" for i in range(n)]
        for r in passages:
            m = r["metadata"]
            assert r["document"] == self.TEXT[m["char_start"] : m["char_end"]].strip()

    def test_the_section_headings_are_parsed_once(self, monkeypatch):
        on, ss = _search(monkeypatch, True)
        calls = []
        parse = ss._section_offsets
        monkeypatch.setattr(ss, "_section_offsets", lambda text: calls.append(1) or parse(text))
        with_patch = _records(on, ss, self.TEXT)
        assert len(calls) == 1
        monkeypatch.setattr(ss, "_section_offsets", parse)
        assert with_patch == _records(on, ss, self.TEXT)

    def test_a_file_that_is_only_a_list_still_gets_passages(self, monkeypatch):
        on, ss = _search(monkeypatch, True)
        text = bibliography(80, heading="Bibliography").lstrip()
        assert find_reference_spans(text)  # the whole file is a list
        passages = _records(on, ss, text)[1:]
        assert passages
        assert passages == _records(_search(monkeypatch, False)[0], ss, text)[1:]


def test_status_line_names_the_setting():
    from zotero_mcp.semantic_summary import format_chunking_status

    assert format_chunking_status({"chunking": {"enabled": True}}) == "enabled"
    on = {"chunking": {"enabled": True, "strip_reference_lists": True}}
    assert format_chunking_status(on) == "enabled, reference lists left out"


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
def test_text_after_a_removed_list_is_not_labelled_references(monkeypatch):
    on, ss = _search(monkeypatch, True)
    text = body(9000) + bibliography(40) + "\n\nII. A New Topic\n\n" + body(4000, 2)
    passages = _records(on, ss, text)[1:]
    after = [r for r in passages if r["metadata"]["char_start"] > find_reference_spans(text)[-1][0]]
    assert after
    assert all(r["metadata"]["section"] != "References" for r in after)


class TestReviewCases:
    def test_short_dense_footnote_between_yearless_body_is_kept(self):
        # A citation-dense note of ~1,250 characters; the window vote reaches past it,
        # into body text, unless the edges are trimmed.
        note = " ".join(author_year_entry(i) for i in range(8))[:1250]
        text = body(6000) + "\n" + note + "\n" + body(6000, 3)
        assert find_reference_spans(text) == []

    def test_heading_after_a_page_break(self):
        text = body(9000) + "\fReferences\n" + bibliography(40, heading=None).lstrip()
        ((a, _),) = find_reference_spans(text)
        assert text[a:].startswith("References")

    def test_numbered_bibliography_with_undated_entries_is_removed(self):
        lines = []
        for i in range(1, 41):
            date = "n.d." if i % 6 == 0 else ("forthcoming" if i % 7 == 0 else f"({1990 + i % 30})")
            lines.append(
                f"{i}. {SURNAMES[i % 16]}, A. B. Effects of feedback on learning. "
                f"Journal of Learning {300 + i}, {1000 + i}–{1010 + i} {date}."
            )
        text = body(9000) + "\n\n" + "\n".join(lines)
        assert "Effects of feedback" in removed(text)

    def test_notes_fixture_reaches_the_candidate_stage(self):
        # Keep-tests mean something only if the notes were dense enough to be candidates.
        from zotero_mcp.reference_lists import _candidate_stretches, _Counts

        for text in (body(9000) + endnotes(60), body(9000) + endnotes(60, heading=False)):
            assert _candidate_stretches(_Counts(text))
            assert "I do not claim" in kept(text)

    def test_notes_and_references_is_decided_by_content(self):
        notes = endnotes(60).replace("Notes", "Notes and References", 1)
        assert "I do not claim" in kept(body(9000) + notes)
        refs = bibliography(40, heading="Notes and References")
        assert "decision making under constraint" in removed(body(9000) + refs)


def test_dated_discursive_notes_are_kept():
    # Scholarly notes where nearly every note cites a dated work: the year test alone
    # would call them a list; how the notes open shows they are notes.
    notes = []
    for i in range(1, 50):
        a = SURNAMES[i % 16]
        opening = ["See", "On this point, see", "For a different view, see", "I follow"][i % 4]
        notes.append(
            f"{i}. {opening} {a}, The Limits of Procedure (Oxford: Oxford University "
            f"Press, {1970 + i % 40}), pp. {10 + i}–{20 + i}, who argues that committees "
            f"rarely know their own rules."
        )
    text = body(9000) + "\n\n" + "\n".join(notes)
    from zotero_mcp.reference_lists import _candidate_stretches, _Counts

    assert _candidate_stretches(_Counts(text))
    assert "who argues" in kept(text)
    assert "who argues" not in removed(text)


class TestRoundTwo:
    def test_press_in_its_ordinary_sense_is_no_citation_cue(self):
        unit = (
            "In 1998 and 1999 the press reported on the committee, and the press asked again "
            "in 2001, 2002, 2003 and 2004 whether the press office would answer. "
        )
        text = body(3000) + "\n\n" + unit * 30 + "\n\n" + body(3000, 2)
        assert find_reference_spans(text) == []

    def test_a_list_does_not_reach_back_into_kept_notes(self):
        text = body(9000) + endnotes(60) + "\n" + bibliography(40, heading="References")
        k = kept(text)
        for i in (57, 58, 59, 60):
            assert f"\n{i}. " in k

    def test_quoted_false_is_off(self):
        from zotero_mcp.semantic_search import _config_flag

        assert _config_flag("false") is False
        assert _config_flag("true") is True
        assert _config_flag(None) is False
        assert _config_flag(True) is True

    def test_blank_region_between_spans_gives_no_passage(self):
        left, blank, right = body(3000), "   \n\n  ", body(3000, 1)
        text = left + blank + right
        spans = [(len(left), len(left) + len(blank))]
        passages = split_into_passages_excluding(text, spans, 1500, 200, 100)
        assert passages
        assert all(t.strip() for t, _, _ in passages)
        assert all(not (a < spans[0][1] and b > spans[0][0]) for _, a, b in passages)


def realistic_endnotes(n: int) -> str:
    """Unheaded notes whose text holds numbers of its own: pages, volumes, days."""
    out = []
    for i in range(1, n + 1):
        a, b = SURNAMES[i % len(SURNAMES)], SURNAMES[(i + 5) % len(SURNAMES)]
        out.append(
            [
                f"{i}. See {a}, The Limits of Procedure ({1960 + i}), p. 42. Compare {b} ({1970 + i}).",
                f"{i}. Ibid., p. 45. See also {a}, Journal of Inquiry 12 ({1980 + i}), pp. 10–20.",
                f"{i}. On 14 May {1990 + i % 10}, {a} argued this fails, p. 18. See {b} (1999).",
                f"{i}. I follow {a} (2001), Vol. 3 (2001), p. 5.",
            ][i % 4]
        )
    return "\n\n" + "\n".join(out)


class TestRoundThree:
    def test_notes_with_stray_numbers_are_kept(self):
        text = body(4000) + realistic_endnotes(40)
        from zotero_mcp.reference_lists import _candidate_stretches, _Counts

        assert _candidate_stretches(_Counts(text))  # dense enough to be tested at all
        assert find_reference_spans(text) == []

    def test_lower_case_note_openings_continue_the_numbering(self):
        from zotero_mcp.reference_lists import _numbered_entries

        seg = "1. Müller 1990, 4.\n2. vgl. ebd., S. 45.\n3. ebd.\n4. Émile 1991.\n5. cf. ibid.\n"
        assert len(_numbered_entries(seg)) == 5

    def test_short_notes_count(self):
        from zotero_mcp.reference_lists import _is_notes

        seg = "\n".join(
            f"{i}. Id." if i % 3 == 0 else f"{i}. {SURNAMES[i % 16]}, A Study (London, {1980 + i}), 4."
            for i in range(1, 31)
        )
        text = body(3000) + "\n\n" + seg
        assert _is_notes(text, 3000, len(text))

    def test_bibliography_with_consecutive_volumes_and_page_numbers_is_removed(self):
        entries = []
        for i in range(60):
            a = SURNAMES[i % len(SURNAMES)]
            entries.append(
                f"{a}, J. K. A study, part {i}. Journal of Inquiry {12 + i} ({1960 + i % 60}), {100 + i}–{120 + i}."
            )
            if i % 15 == 14:
                entries.append(f"\f{200 + i // 15}")
        text = body(6000) + "\n\nReferences\n\n" + "\n".join(entries)
        assert removed(text).count("A study, part") >= 55

    @pytest.mark.parametrize("pad", range(0, 250, 25))
    def test_text_after_a_list_is_kept_whatever_the_alignment(self, pad):
        after = "\n\nAppendix\n\nIn 2020 the committee met again. " + body(4000, 3)
        text = body(6000) + "x" * pad + bibliography(40) + after
        spans = find_reference_spans(text)
        assert spans
        assert after.strip() in kept(text)
        assert "decision making under constraint, part 39" not in kept(text)

    def test_heading_search_does_not_stop_mid_line(self):
        from zotero_mcp.reference_lists import _LIST_HEADING, _headings

        t = "intro\nReferences to earlier work follow here.\n"
        assert list(_LIST_HEADING.finditer(t, 0, t.index(" to")))  # endpos alone would match
        assert _headings(_LIST_HEADING, t, 0, t.index(" to")) == []

    def test_crlf_headings(self):
        text = body(9000).replace("\n", "\r\n") + bibliography(40).replace("\n", "\r\n")
        a, _ = find_reference_spans(text)[0]
        assert text[a:].startswith("References")

    def test_decimal_ranges_and_place_abbreviations_are_no_citations(self):
        unit = (
            "In 1998 and 2001, U.S. trade policy shifted as U.S. and U.K. negotiators debated "
            "whether E.U. tariffs introduced in 1995 harmed U.S. exports to the E.U. and U.K. "
            "markets before the 2004 enlargement, with effects of 0.31-0.53 and 12.5–14.2. "
        )
        assert find_reference_spans(body(3000) + "\n\n" + unit * 15 + "\n\n" + body(3000)) == []

    def test_no_reach_back_across_body_to_an_earlier_heading(self):
        later = bibliography(40, heading=None)
        between = body(700, 1)
        text = body(5000) + "\n\nReferences\n\n" + bibliography(3, heading=None) + "\n\n" + between + later
        text += "\n\n" + body(2000, 2)
        assert between.strip() in kept(text)
        assert "part 39" not in kept(text)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
def test_a_list_with_only_a_page_number_beside_it_keeps_its_passages(monkeypatch):
    on, ss = _search(monkeypatch, True)
    text = "1\n\nBibliography\n\n" + bibliography(40, heading=None).lstrip()
    passages = _records(on, ss, text)[1:]
    assert passages == _records(_search(monkeypatch, False)[0], ss, text)[1:]


def test_full_citation_notes_with_one_ibid_are_kept():
    notes = [
        f"{i}. {SURNAMES[i % 16]} {SURNAMES[(i + 3) % 16]}, “A Study of Committees,” Journal of Inquiry "
        f"{10 + i} ({1980 + i}): {100 + i}–{120 + i}."
        for i in range(1, 30)
    ]
    notes[14] = "15. Ibid."
    text = body(4000) + "\n\n" + "\n".join(notes)
    from zotero_mcp.reference_lists import _candidate_stretches, _Counts

    assert _candidate_stretches(_Counts(text))  # dense enough to be tested at all
    assert find_reference_spans(text) == []


def test_one_title_first_entry_does_not_make_a_long_list_notes():
    entries = [
        f"{i}. {SURNAMES[i % 16]}, A. B. A study, part {i}. Journal of Inquiry {12 + i}, {100 + i}–{120 + i} ({1960 + i})."
        for i in range(1, 41)
    ]
    entries[20] = "21. This Is Not a Pipe. Journal of Inquiry 33, 1–9 (1990)."
    text = body(4000) + "\n\n" + "\n".join(entries)
    assert "part 40" in removed(text)


@pytest.mark.parametrize(
    "first_line",
    [
        "As J. K. Abbott showed (p. 5), the committee met again.",
        "The committee met again in 2020.",
        "On this point see Abbott, Journal of Inquiry 12.",
    ],
)
@pytest.mark.parametrize("pad", range(0, 250, 25))
def test_a_heading_after_a_list_stops_it_even_before_a_citing_line(first_line, pad):
    after = f"\n\nAppendix\n\n{first_line}\n" + body(3000, 3)
    text = body(6000) + "x" * pad + bibliography(40) + after
    assert find_reference_spans(text)
    assert after.strip() in kept(text)


class TestRoundFour:
    LEAD = "x" * 2999 + "\n"
    ROW = "Smith, J. A study (2001), 11–19.".ljust(49) + "\n"

    @pytest.mark.parametrize(
        "line", ["As J. K. Abbott showed (p. 5), the committee met again.", "The committee last met in 2020."]
    )
    def test_a_citing_line_after_a_list_without_a_heading_is_kept(self, line):
        after = f"\n\n{line}\n" + body(4000, 3)
        text = body(6000) + bibliography(40) + after
        assert find_reference_spans(text)
        assert after.strip() in kept(text)

    def test_a_trailing_ibid_still_shows_notes(self):
        notes = "".join(f"{i}. Smith, J. A study (2001), 11–19.".ljust(99) + "\n" for i in range(1, 30))
        text = self.LEAD + notes + "30. Ibid.\n" + "plain " * 100
        from zotero_mcp.reference_lists import _candidate_stretches, _Counts

        assert _candidate_stretches(_Counts(text))  # dense enough to be tested at all
        assert find_reference_spans(text) == []

    def test_an_appendix_after_a_list_at_the_end_of_the_text_is_kept(self):
        text = self.LEAD + self.ROW * 61 + "\nAppendix\n\nThe committee met again.\n"
        assert find_reference_spans(text)
        assert "Appendix\n\nThe committee met again." in kept(text)

    def test_run_together_list_ends_at_its_last_entry(self):
        text = self.LEAD + (self.ROW[:-1] + " ") * 60 + "The body resumes. " + "plain " * 100
        assert "The body resumes." in kept(text)
        assert "11–19." not in kept(text)[-700:]

    def test_a_cue_in_prose_after_a_list_is_not_an_entry(self):
        text = self.LEAD + self.ROW * 60 + "Appendix\nThe committee met again (see pp. 5–6).\n" + "plain " * 100
        assert find_reference_spans(text)
        assert "Appendix\nThe committee met again (see pp. 5–6)." in kept(text)

    def test_a_wrapped_entry_line_is_no_heading(self):
        text = self.LEAD + self.ROW * 59 + "\nJournal of Inquiry\n(2001), 21–24.\n" + "plain " * 100
        assert "Journal of Inquiry" not in kept(text)

    def test_line_start_numbers_win_over_numbers_inside_entries(self):
        from zotero_mcp.reference_lists import _is_notes

        seg = "".join(
            f"{i}. Smith, J. A study (2001), 11–19. Accessed {i + 1} May 2020.\n{i + 1}. Ibid.\n"
            for i in range(1, 30, 2)
        )
        assert _is_notes(seg, 0, len(seg))

    def test_a_chain_after_a_long_gap_is_found(self):
        from zotero_mcp.reference_lists import _numbered_entries

        seg = "1. Preface\n" + "plain " * 1400 + "\n" + "".join(f"{i}. Entry {i}.\n" for i in range(2, 7))
        assert len(_numbered_entries(seg)) == 5

    def test_a_notes_heading_between_page_breaks(self):
        text = body(4000) + "\fNotes\f" + "\n".join(f"{i}. Smith, J. A study (2001), 11–19." for i in range(1, 80))
        assert find_reference_spans(text) == []

    @pytest.mark.parametrize(
        "odd", ["21. On the Origin of Committees. London, 1990.", "21. See, J. A study. Journal 3, 1–9 (1990)."]
    )
    def test_one_title_first_or_see_entry_does_not_make_a_short_list_notes(self, odd):
        entries = [
            f"{i}. {SURNAMES[i % 16]}, A. B. A study, part {i}. Journal of Inquiry {12 + i}, {100 + i}–{120 + i} ({1960 + i})."
            for i in range(1, 31)
        ]
        entries[20] = odd
        text = body(4000) + "\n\n" + "\n".join(entries)
        assert "part 30" in removed(text)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
def test_kept_text_is_counted_before_the_passage_cap(monkeypatch):
    on, ss = _search(monkeypatch, True)
    on._chunking_config["max_chunks_per_item"] = 1
    text = "A short introduction of a few words.\n\n" + bibliography(40, heading=None).lstrip() + "\n\n" + body(500, 1)
    assert find_reference_spans(text)
    passages = _records(on, ss, text)[1:]
    assert not any("decision making under constraint" in r["document"] for r in passages)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
def test_a_recognised_heading_right_after_a_list_keeps_its_label(monkeypatch):
    on, ss = _search(monkeypatch, True)
    text = body(9000) + bibliography(40) + "\n\nAppendix\n\n" + body(4000, 2)
    passages = _records(on, ss, text)[1:]
    after = [r for r in passages if r["metadata"]["char_start"] >= text.index("\n\nAppendix")]
    assert after and after[0]["metadata"]["section"] == "Appendix"


# SHA-256 of the records v0.18.0 builds for these texts (json.dumps, sort_keys=True).
_V0_18_0_RECORDS = {
    "article": "02b7e411079424fc402a764acaee09186bd99e8276a6e5352b877ab9cd1c3144",
    "notes_then_list": "585d71571e2048d5e08bf355d2253cace75857123bacafd27dc84ca0748ec733",
    "plain": "b2a027f18d1eb5d168c8cf5fb09107780c50893cf5715c31e6baad85fc33cc02",
}


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="chromadb is incompatible with Python 3.14+")
@pytest.mark.parametrize("strip", [None, False])
def test_records_with_the_setting_off_are_those_of_v0_18_0(monkeypatch, strip):
    import hashlib
    import json

    texts = {
        "article": body(9000) + bibliography(40) + "\n\nAppendix\n\n" + body(4000, 2),
        "notes_then_list": "\n\f  "
        + body(6000)
        + endnotes(40)
        + bibliography(30, heading="Bibliography")
        + "\f"
        + body(2000, 1),
        "plain": body(12000, 3),
    }
    search, ss = _search(monkeypatch, strip)
    for name, text in texts.items():
        recs = _records(search, ss, text)
        digest = hashlib.sha256(json.dumps(recs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert digest == _V0_18_0_RECORDS[name], name


class TestComputerScienceLists:
    """Entries with full first names, no "pp.", the year last, or volume(issue):pages."""

    STYLES = [
        "{s} Name, Other Person, and Third Author. A study of things, part {i}. In Proceedings of KDD, {y}.",
        "{s} N, Person O (2018) A study of things, part {i}. Philos Technol {v}({i}):543-556",
        "{s} Name and Other Person. A study of things, part {i}. arXiv preprint arXiv:16{i:02d}.06565, {y}.",
    ]

    @pytest.mark.parametrize("style", STYLES)
    def test_a_list_in_this_style_is_found(self, style):
        rows = [style.format(s=SURNAMES[i % 16], i=i, y=1990 + i, v=10 + i) for i in range(1, 41)]
        text = body(6000) + "\n\n## References\n\n" + "\n\n".join(rows) + "\n"
        assert "part 20" in removed(text)
        assert "part 40" in removed(text)

    def test_prose_ending_in_a_year_is_not_a_list(self):
        prose = "".join(f"The second survey of the committee was published in Paris, {1990 + i}.\n" for i in range(60))
        assert find_reference_spans(body(4000) + prose + body(2000, 1)) == []


def test_superscript_note_numbers_are_notes():
    notes = [
        f"(<sup>{i}</sup>) An excellent overview of point {i} is in {SURNAMES[i % 16]}, *A Study* (Cambridge: Cambridge University Press, {1980 + i})."
        for i in range(1, 40)
    ]
    for i in range(3, 40, 4):
        notes[i - 1] = f"(<sup>{i}</sup>) On this see the discussion above."
    text = body(4000) + "\n\n" + " ".join(notes) + "\n"
    assert find_reference_spans(text) == []


@pytest.mark.parametrize("opening", ["For example, Smith shows this.", "But see Smith, who disagrees."])
def test_a_formula_opening_in_a_few_notes_keeps_them(opening):
    from zotero_mcp.reference_lists import _is_notes

    notes = [f"{i}. Smith, J. A study (2001), 11–19." for i in range(1, 31)]
    notes[9] = f"10. {opening}"
    seg = "\n".join(notes)
    assert _is_notes(seg, 0, len(seg))


class TestRoundFive:
    """Kimi's fourth-round inputs, and shapes from the real-data check that followed."""

    LEAD = "x" * 2999 + "\n"
    ROW = "Smith, J. A study (2001), 11–19.".ljust(49) + "\n"

    def test_prose_lines_after_a_list_are_kept_even_when_one_cites(self):
        after = (
            "The committee met again.\nIt considered the procedure.\nAs J. K. Abbott showed (p. 5), nothing changed.\n"
        )
        text = self.LEAD + self.ROW * 60 + after + "plain " * 100
        assert find_reference_spans(text)
        assert after in kept(text)

    def test_a_dated_sentence_after_a_run_together_list_is_kept(self):
        text = self.LEAD + (self.ROW[:-1] + " ") * 60 + "The body resumed in 2020. " + "plain " * 100
        assert find_reference_spans(text)
        assert "The body resumed in 2020." in kept(text)

    def test_a_timeline_of_two_sentence_lines_is_not_a_list(self):
        prose = "".join(
            f"The committee reopened its survey. A second report followed. The third survey appeared in Paris, {1990 + i}.\n"
            for i in range(40)
        )
        assert find_reference_spans(body(4000) + "\n\n" + prose + body(2000, 1)) == []

    def test_volume_issue_numbers_in_prose_are_not_cues(self):
        unit = (
            "In 1998, 1999, 2000 and 2001 the committee tabulated 31(4):543 and 32(1):544; "
            "in 2002 and 2003 it added 33(2):545 and 34(5):546.\n"
        )
        assert find_reference_spans(body(3000) + "\n\n" + unit * 30 + "\n\n" + body(3000, 1)) == []

    def test_counting_long_lines_is_linear(self):
        import time

        from zotero_mcp.reference_lists import _Counts

        row = "One. Two. " + "x" * 490 + ", 2018.\n"
        t0 = time.perf_counter()
        _Counts(row * 6000)
        assert time.perf_counter() - t0 < 2

    def test_a_section_word_inside_a_list_does_not_end_it(self):
        text = self.LEAD + self.ROW * 45 + "Introduction\n" + self.ROW * 45
        spans = find_reference_spans(text)
        assert spans and spans[-1][1] >= len(text) - 60

    def test_citation_dense_prose_is_kept(self):
        para = (
            "On Zimmerman's view (2002, pp. 560-561), Sally is equally blameworthy in each case, but she is "
            "responsible for more events (Enoch and Marmor 2007, p. 12). It is not clear that this is right "
            "(Smith 2001, p. 3; Jones 1999, pp. 4-5; Brown 2004, p. 77). We think it would fail (Green 1990, p. 8).\n"
        )
        assert find_reference_spans(body(3000) + "\n\n" + para * 12 + "\n" + body(3000, 1)) == []

    def test_a_footnote_at_a_page_foot_inside_a_list_does_not_end_it(self):
        note = "\n\n1 I could explain why this is so, but it would take a little longer than I have space for here.\n\f48 T. Author\n\n"
        text = body(4000) + "\n\nReferences\n\n" + self.ROW * 50 + note + self.ROW * 50 + "\n\nEND OF FILE"
        spans = find_reference_spans(text)
        assert spans and spans[-1][1] >= text.index("\n\nEND OF FILE") - 60

    def test_a_running_head_between_run_together_lines_does_not_end_a_list(self):
        page = (self.ROW[:-1] + " ") * 25
        text = body(4000) + "\n\nReferences\n\n" + page + "\n\f## the author's name\n\n" + page + "\n\nEND"
        spans = find_reference_spans(text)
        assert spans and spans[-1][1] >= text.index("\n\nEND") - 60

    def test_springer_single_page_volume_issue_counts(self):
        rows = [
            f"{SURNAMES[i % 16]} AB, Other C (19{60 + i}) A study of things, part {i}. J Personal Soc Psychol {10 + i}({i % 9 + 1}):{300 + i}"
            for i in range(1, 41)
        ]
        text = body(6000) + "\n\nReferences\n\n" + " ".join(rows) + "\n"
        assert "part 30" in removed(text)


class TestRoundSix:
    """OpenAI's fifth-round inputs, and a notes section split into several dense stretches."""

    LEAD = "x" * 2999 + "\n"
    ROW = "Smith, J. A study (2001), 11–19.".ljust(49) + "\n"

    @staticmethod
    def line(s):
        return s.ljust(49) + "\n"

    @pytest.mark.parametrize(
        "text", ["A." * 300_000, "9" * 600_000, "Ab.C" * 150_000, "Ab" * 150 + "– x. y. , 1990.\n"]
    )
    def test_cue_counting_stays_fast_on_pathological_runs(self, text):
        import time

        from zotero_mcp.reference_lists import _Counts

        t0 = time.perf_counter()
        _Counts(text)
        assert time.perf_counter() - t0 < 2

    def test_an_appendix_after_a_blank_line_ends_a_list_whatever_follows(self):
        text = self.LEAD + self.ROW * 60 + "\nAppendix\n\nHowever, the committee reopened talks in 2020 (p. 5).\n"
        assert find_reference_spans(text)
        assert "Appendix\n\nHowever, the committee reopened talks in 2020 (p. 5)." in kept(text)

    def test_a_short_citing_stretch_is_not_made_long_by_the_lines_after_it(self):
        text = (
            self.LEAD
            + self.line("Miller cites Smith (2001, p. 12) on tax law.") * 30
            + self.line("The committee met in 2020 to discuss tax law.") * 10
        )
        assert find_reference_spans(text) == []

    def test_a_wrapped_last_entry_after_a_title_case_line_is_removed(self):
        text = (
            self.LEAD
            + self.ROW * 60
            + "Ada Lovelace. A Study of Committees.\nJournal of Inquiry 2 (2001), pp. 11–19.\n"
        )
        assert "Journal of Inquiry 2" not in kept(text)

    def test_prose_after_a_page_break_after_a_list_is_kept(self):
        text = (
            self.LEAD
            + (self.ROW * 60).rstrip("\n")
            + "\fThe committee met again.\nAs J. K. Abbott showed (p. 5), talks resumed in 2021.\n"
        )
        assert find_reference_spans(text)
        assert "As J. K. Abbott" in kept(text)

    @pytest.mark.parametrize("sep", ["\n", "\r\n", "\f"])
    @pytest.mark.parametrize("author", ["John von Neumann", "[Hopper et al., 1960] Grace Hopper", "Grace Hopper"])
    def test_entries_whose_only_cue_is_the_year_at_the_end(self, sep, author):
        rows = sep.join(
            f"{author}. A study of computing, part {i}. Computing Surveys, New York, {1960 + i}." for i in range(40)
        )
        assert "part 30" in removed(self.LEAD + rows + "\n")

    def test_a_timeline_with_a_place_before_the_comma_is_not_a_list(self):
        rows = "".join(
            f"In Paris, delegates reopened talks. A second report followed. A third appeared in Lyon, {1950 + i}.\n"
            for i in range(40)
        )
        assert find_reference_spans(self.LEAD + rows + "plain " * 300) == []

    def test_a_notes_section_split_into_stretches_is_kept_whole(self):
        def cite(i):
            return f"{i} {SURNAMES[i % 16]}, A. B. A study (Cambridge: Cambridge University Press, {1960 + i}), p. {i}."

        def comment(i):
            return f"{i} Taking point {i} out of the figures would not help, since voters object to any change."

        first = " ".join(comment(i) if i % 3 == 0 else cite(i) for i in range(1, 37))
        gap = " " + "plain words of a long comment that holds no citation at all. " * 20
        # On its own the second stretch reads as a list: every note in it is a full citation.
        second = " ".join(cite(i) for i in range(37, 70))
        assert find_reference_spans(body(4000) + "\n\n" + "\n\n".join(cite(i) for i in range(1, 34)))
        text = body(4000) + "\n\nNotes\n\n" + first + gap + second + "\n\n" + body(2000, 1)
        assert find_reference_spans(text) == []

    def test_a_list_numbered_anew_after_notes_is_removed(self):
        def cite(i):
            return f"{i} {SURNAMES[i % 16]}, A. B. A study (Cambridge: Cambridge University Press, {1960 + i}), p. {i}."

        def comment(i):
            return f"{i} Taking point {i} out of the figures would not help, since voters object to any change."

        notes = " ".join(comment(i) if i % 3 == 0 else cite(i) for i in range(1, 37))
        gap = " " + "plain words of a long comment that holds no citation at all. " * 20
        # The list's own numbering starts again; its first entry is lost to the start snap.
        bibliography = "\n".join(cite(i).replace("Cambridge: ", "") for i in range(2, 40))
        text = body(4000) + "\n\nNotes\n\n" + notes + gap + "\n" + bibliography + "\n\n" + body(2000, 1)
        assert "A study (Cambridge University Press, 1990), p. 30." in removed(text)


class TestRoundSeven:
    """OpenAI's seventh-round inputs."""

    LEAD = "x" * 2999 + "\n"
    ROW = "Smith, J. A study (2001), 11–19.".ljust(49) + "\n"

    @staticmethod
    def rows(lo, hi):
        return "".join(f"[{i}] Smith, J. A study (2001), 11–19.".ljust(49) + "\n" for i in range(lo, hi + 1))

    @staticmethod
    def cues(line):
        from zotero_mcp.reference_lists import _Counts

        return sum(_Counts((line + "\n") * 40).cues)

    def test_a_two_word_sentence_before_citing_prose_keeps_both(self):
        text = self.LEAD + self.ROW * 60 + "Talks resumed.\nAs J. K. Abbott showed (p. 5), talks resumed in 2021.\n"
        assert text[find_reference_spans(text)[-1][1] :] == (
            "Talks resumed.\nAs J. K. Abbott showed (p. 5), talks resumed in 2021.\n"
        )

    def test_the_list_ends_at_a_page_break(self):
        tail = "The committee met again.\nAs J. K. Abbott showed (p. 5), talks resumed in 2021.\n"
        text = self.LEAD + (self.ROW * 60).rstrip("\n") + "\f" + tail
        assert text[find_reference_spans(text)[-1][1] :] == tail

    def test_prose_after_page_break_separated_entries_at_the_text_end_is_kept(self):
        tail = "Committee members reopened talks immediately."
        text = self.LEAD + "Smith, J. A study (2001), 11–19.\f" * 92 + tail
        assert find_reference_spans(text)
        assert text.endswith(tail) and tail in kept(text)

    def test_a_short_notes_stretch_bridges_two_long_ones(self):
        gap = "x" * 2000 + "\n"
        text = self.LEAD + "Notes\n" + self.rows(1, 60) + gap + self.rows(61, 75) + gap + self.rows(76, 145)
        assert find_reference_spans(text) == []

    def test_a_mixed_heading_ends_the_notes_carry_over(self):
        gap = "x" * 2000 + "\n"
        text = self.LEAD + "Notes\n" + self.rows(1, 60) + gap + "References and Notes\n" + self.rows(61, 130)
        assert "[100]" in removed(text)
        assert "[30]" in kept(text)

    @pytest.mark.parametrize(
        "line",
        [
            "Émile Borel, Alice Martin. A study of computing. Computing Surveys, 1990.",
            "1. Grace Hopper. A study of computing. Computing Surveys, 1990.",
            "2) Grace Hopper. A study of computing. Computing Surveys, 1990.",
        ],
    )
    def test_year_last_entries_with_accents_or_numbers(self, line):
        assert self.cues(line) > 0

    def test_a_number_glued_to_a_word_is_no_volume_cue(self):
        assert self.cues("Record (2001) calibration model12(3):45–67; summary follows.") == 0

    def test_the_note_range_follows_numbers_run_together_after_the_last_line(self):
        from zotero_mcp.reference_lists import _entry_number_range

        assert _entry_number_range("10 A\n11 B\n12 C\n13 D\n14 E 15 F 16 G 17 H 18 I") == (10, 18)

    def test_an_authors_sentence_of_only_separators_does_not_crash(self):
        from zotero_mcp.reference_lists import _Counts

        _Counts(", . x. y, 1990.\n")

    def test_random_citation_fragments_never_crash_and_stay_fast(self):
        import random
        import time

        from zotero_mcp.reference_lists import kept_chars

        parts = [", ", ". ", "\f", "\n", "\r\n", " ", "1990", "2001.", "(2001)", "12", "3(4):5", "11–19.", "p. 5"]
        parts += ["A.", "Ab", "É", "Smith", "von", "and", "[1]", "1.", "2)", "<sup>3</sup>", "Notes", "References"]
        parts += ["Appendix", "#", "doi", "x"]
        rnd = random.Random(2)
        for _ in range(400):
            text = "".join(rnd.choice(parts) for _ in range(rnd.choice([5, 50, 500, 3000])))
            t0 = time.perf_counter()
            kept_chars(text, find_reference_spans(text))
            assert time.perf_counter() - t0 < 2


class TestRealDataRegressions:
    """Lists the fifth- to seventh-round fixes lost in a real library, now found again."""

    def test_a_page_range_after_pp_counts_as_its_own_cue(self):
        from zotero_mcp.reference_lists import _CUE

        assert len(_CUE.findall("Free Press, 1967), pp. 297-354. O")) == 3

    def test_a_page_range_glued_to_a_comma_is_a_cue(self):
        from zotero_mcp.reference_lists import _CUE

        assert _CUE.findall("Thingstudies, 26 (1987),114-139. ") == ["114-139."]
        assert _CUE.findall("between 0,31-0,53. ") == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            # numbered entries, one per line
            (
                "".join(
                    f"{i}. Kennedy PR, Bakay RAE. A study, part {i}. Neurorep. 1990;{i}:1-9.\n" for i in range(1, 22)
                ),
                True,
            ),
            # unnumbered entries, one per line
            (
                "".join(f"Balls, M. A study of testing, part {i}. London: Academic Press, 1983.\n" for i in range(22)),
                True,
            ),
            # numbered entries run together on one line
            (
                " ".join(
                    f"[{i}] Sendhil Mullainathan. A study, part {i}. Retrieved from https://x.org/{i}"
                    for i in range(20)
                ),
                True,
            ),
            # citing prose, as dense in years and pages as a list
            (("Miller cites Smith (2001, p. 12) on tax law.".ljust(49) + "\n") * 30, False),
        ],
    )
    def test_a_trimmed_short_stretch_needs_entries_as_dense_as_a_list(self, text, expected):
        from zotero_mcp.reference_lists import _has_entries

        assert _has_entries(text, 0, len(text)) is expected

    def test_a_year_last_entry_longer_than_the_lookback_counts(self):
        from zotero_mcp.reference_lists import _Counts

        authors = ", ".join(f"Grace{chr(65 + i % 26)} Hopper{i}" for i in range(30))
        line = f"{authors}, and Ada Lovelace. A study of computing. In Proceedings of Computing, 2021."
        assert len(line) > 400
        assert sum(_Counts(line + "\n").cues) >= 2


class TestPortFindings:
    """Cases found while porting the detector to another project."""

    ROW = "Smith, J. A. (2001). A title of the work. Journal of Things 3(2): 101-145. "
    AFTER = "This paragraph is plain prose that follows the list. It has sentences. More words here.\n"

    @pytest.mark.parametrize("gap", ["\n\n", "\n"])
    def test_a_run_together_list_ending_its_line_ends_there(self, gap):
        text = "Intro prose.\n\n" + (self.ROW * 40).rstrip() + gap + self.AFTER
        assert find_reference_spans(text)
        assert self.AFTER in kept(text)

    NOTES = "".join(f"{i}. Smith, J. A. 2001. A Title. Journal 3(2): 101-145.\n" for i in range(1, 60))

    @pytest.mark.parametrize(
        "heading", ["7. Notes", "# 7 Notes", "VII. NOTES", "## 7. Notes", "**7. Notes**", "Notes ##"]
    )
    def test_a_numbered_notes_heading_keeps_the_notes(self, heading):
        text = body(3000) + "\n\n" + heading + "\n" + self.NOTES
        assert find_reference_spans(text) == []

    @pytest.mark.parametrize("heading", ["7. References", "VII. REFERENCES", "7.2. Bibliography", "# 7 References"])
    def test_a_numbered_list_heading_goes_with_its_list(self, heading):
        text = body(3000) + "\n\n" + heading + "\n" + bibliography(40, None) + "\n\nAppendix\n\n" + body(2000, 1)
        assert heading in removed(text)

    @pytest.mark.parametrize("hyphen", ["‐", "‑"])
    def test_surnames_with_unicode_hyphens_read_as_names(self, hyphen):
        from zotero_mcp.reference_lists import _ENTRY_START, _is_author_list

        line = f"Lévi{hyphen}Strauss, C. 1962. La pensée sauvage. Paris: Plon."
        assert _ENTRY_START.match(line)
        authors = f"Jean{hyphen}Paul Sartre, Simone de Beauvoir"
        assert _is_author_list(authors, 0, len(authors))

    def test_a_running_head_with_a_page_number_does_not_cut_a_list(self):
        pages = [bibliography(12, None, start=12 * i).strip() for i in range(6)]
        text = body(3000) + "\n\nReferences\n" + "".join(f"{p}\n\f{94 + i} References\n" for i, p in enumerate(pages))
        text += "\n\nAppendix\n\n" + body(2000, 1)
        assert len(find_reference_spans(text)) == 1
        assert "94 References" in removed(text)

    def test_a_run_together_list_ending_without_a_full_stop_does_not_take_the_next_paragraph(self):
        note = "**Publisher's Note** The publisher remains neutral with regard to jurisdictional claims.\n"
        text = "Intro prose.\n\n" + (self.ROW * 40) + "Smith, J. (2003). A title. https://doi.org/10.1/x\n\n" + note
        assert find_reference_spans(text)
        assert note in kept(text)

    @pytest.mark.parametrize(
        "tail",
        ["\n\n2000.\n", "\n(4), 214–239.\n", "\n\nA. Brown and C. Davis, eds, Newtown: Example Press, pp. 117–40.\n"],
    )
    def test_the_wrapped_tail_of_a_run_together_list_goes_with_it(self, tail):
        text = (
            "Intro prose.\n\n"
            + (self.ROW * 40)
            + "Smith, J. A title. Oxford University Press,"
            + tail
            + "\n\n"
            + self.AFTER
        )
        assert tail.strip() in removed(text)
        assert self.AFTER in kept(text)


class TestRoundEight:
    """Outside review, round eight."""

    RUN = "x" * 2999 + "\n" + "Smith, J. A. (2001). A title of the work. Journal of Things 3(2): 101-145. " * 40

    @staticmethod
    def kept(text):
        spans = find_reference_spans(text, [])
        pieces, at = [], 0
        for a, b in spans:
            pieces.append(text[at:a])
            at = b
        return "".join(pieces) + text[at:]

    def test_a_paragraph_after_a_blank_line_is_no_wrapped_tail(self):
        text = self.RUN + "Smith, J. (2003). A title. https://doi.org/10.1/x\n\n2024 marked the start of a new phase.\n"
        assert "2024 marked the start of a new phase." in self.kept(text)

    def test_a_wrapped_tail_ends_at_its_full_stop(self):
        text = (
            self.RUN + "Smith, J. A title. Oxford University Press,\n2000. The publisher is not responsible for it.\n"
        )
        kept = self.kept(text)
        assert "2000." not in kept
        assert "The publisher is not responsible for it." in kept

    def test_a_title_after_a_wrapped_year_goes_with_the_entry(self):
        text = self.RUN + "Smith, J.,\n2000. A study of the effects of climate change\n\nFollowing prose.\n"
        kept = self.kept(text)
        assert "climate change" not in kept
        assert "Following prose." in kept

    def test_a_list_reaching_the_end_of_the_text_leaves_a_last_sentence(self):
        entry = "Smith, J. (2001) A title. Journal of Things 3(2): 101-145 "
        prefix = "x" * 2999 + "\n" + entry * 40
        prefix += " " * (-len(prefix) % 250)
        assert "The committee met" in self.kept(prefix + "The committee met and decided it was over.")

    def test_notes_numbered_from_four_go_on_with_a_notes_section(self):
        notes_1 = "Notes\n" + "".join(
            f"{i}. " + "Smith, J. (2001) A study. University Press, pp. 1-2. " * 20 + "\n" for i in (1, 2, 3)
        )
        gap = "\n\n" + "Plain prose sentence without dates or citations. " * 50 + "\n\n"
        notes_2 = "".join(f"{i}. Smith, J. (2001). A study. University Press, pp. 1-2.\n" for i in range(4, 60))
        text = "x" * 3000 + "\n\n" + notes_1 + gap + notes_2
        assert "59. Smith" in self.kept(text)

    def test_an_abbreviation_ending_the_line_is_no_full_stop(self):
        text = self.RUN + "Smith, J. (2003). A title. Oxford University Press, pp.\n321.\n\nThe committee met again.\n"
        kept = self.kept(text)
        assert "321." not in kept
        assert "The committee met again." in kept

    def test_a_wrapped_numbered_entry_is_no_notes_heading(self):
        def entry(i):
            return f"{i}. Smith, J. A study (2001), 11–19.".ljust(49) + "\n"

        text = (
            "x" * 2999
            + "\nReferences\n"
            + "".join(entry(i) for i in range(1, 51))
            + "51. Notes\non method. Smith, J. (2001), 11–19.\n"
            + "".join(entry(i) for i in range(52, 111))
        )
        assert "Smith, J. A study" not in self.kept(text)

    def test_a_list_after_page_breaks_only_starts_at_a_page_break(self):
        text = (
            "x" * 2990
            + "\fThe committee's conclusion remains under seal.\f"
            + "Smith, J. A study (2001), 11–19.\f" * 100
        )
        assert "The committee's conclusion remains under seal." in self.kept(text)

    @pytest.mark.parametrize(
        "tail",
        [
            "Newtown a. M.\n\n1981.\n",
            "accessed\n\n2008.\n",
            "Journal of Things 12\n\n(4), 214–239.\n",
            "In A. Brown,\n\nC. Davis, and E. Fox, *A Collected Volume*. Oxford, Oxford University Press, 19 – 136.\n",
        ],
    )
    def test_a_citation_tail_goes_with_the_list(self, tail):
        text = (
            self.RUN
            + "Smith, J. 2001, A title, "
            + tail
            + "\n\nThe committee met again and decided that it was over.\n"
        )
        kept = self.kept(text)
        assert tail.strip().split("\n")[-1] not in kept
        assert "The committee met again" in kept

    def test_a_numbered_paragraph_after_a_blank_line_is_no_wrapped_tail(self):
        after = "1. The authors declare no competing financial interests in connection with this work.\n"
        text = self.RUN + "Smith, J. (2003). A title. https://doi.org/10.1/x\n\n" + after
        assert after.strip() in self.kept(text)

    def test_a_line_ending_after_an_initial_and_a_comma_is_unfinished(self):
        text = (
            self.RUN + "Smith, J. (2003) A title, edited by Brown, K.,\nNewtown: Example & Sons.\n\nFollowing prose.\n"
        )
        kept = self.kept(text)
        assert "Newtown" not in kept
        assert "Following prose." in kept

    def test_a_list_running_to_the_end_of_the_text_ends_there(self):
        row = "Smith, J. A. (2001). A title of the work. Journal of Things 3(2): 101-145. "
        tail = "Smith, J. (2001) On the long and varied development of trade in the early economic history of modern Europe."
        assert "modern Europe" not in self.kept(row * 39 + tail)

    def test_a_restarted_list_after_unnumbered_notes_is_no_continuation(self):
        notes = "Notes\n" + "See Smith, J. (2001). A study. University Press, pp. 11-19.\n" * 45
        gap = "\n\n" + "Plain prose sentence without dates or citations. " * 50 + "\n\n"
        bib = "Further Reading\n" + "".join(
            f"[{i}] Smith, J. A. (2001). A study of testing, part {i}. Journal of Things 3(2): 101-145.\n"
            for i in range(1, 50)
        )
        text = body(3000) + "\n\n" + notes + gap + bib
        spans = find_reference_spans(text)
        assert any(a <= text.index("part 30.") < b for a, b in spans)

    def test_a_dotted_section_number_needs_no_final_dot(self):
        text = body(3000) + "\n\n7.2 Notes\n" + TestPortFindings.NOTES
        assert find_reference_spans(text) == []
