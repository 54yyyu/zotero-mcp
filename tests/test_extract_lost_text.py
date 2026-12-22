"""Text pdf-inspector loses without saying so, or that no parser reads as the file is written.

All PDFs are synthetic: numbered glyph names (3B2 / Advent fonts), an OCR layer
clipped by its own form, words run together, pages read in part.
"""

import sys
from types import SimpleNamespace

import pytest

pymupdf = pytest.importorskip("pymupdf")

from zotero_mcp import extract  # noqa: E402
from zotero_mcp.extract import _numbered_glyph_map, extract_pdf  # noqa: E402

LINES = [
    "Every market needs a rule about who may sell and who may buy,",
    "and a judge who can say when the rule has been broken by them.",
    "The first section describes how such rules were written down,",
    "the second one asks whether the people who followed them agreed.",
] * 6


def _numbered_font_pdf(path, lines=LINES, name="C{}", base="ABCDEF+AdvTimes", readable_first=False):
    """Pages whose only font names each glyph by number and has no Unicode map."""
    chars = sorted(set("".join(lines)))
    codes = {char: code for code, char in enumerate(chars, start=1)}
    names = "".join("/" + name.format(ord(char)) for char in chars)
    with pymupdf.open() as pdf:
        for _ in range(2):
            page = pdf.new_page()
            page.insert_text((60, 60), "x", fontname="helv")
            font = page.get_fonts()[0][0]
            shown = "\n".join(
                f"1 0 0 1 60 {740 - 14 * row} Tm <{''.join(f'{codes[c]:02x}' for c in line)}> Tj"
                for row, line in enumerate(lines)
            )
            pdf.update_stream(page.get_contents()[0], f"BT /helv 11 Tf\n{shown}\nET".encode())
        widths = " ".join(str(int(pymupdf.get_text_length(char, fontsize=1000))) for char in chars)
        pdf.update_object(font, (
            "<</Type/Font/Subtype/Type1/BaseFont/" + base +
            f"/FirstChar 1/LastChar {len(chars)}/Widths[{widths}]"
            f"/Encoding<</Type/Encoding/Differences[1{names}]>>>>"
        ))
        if readable_first:
            page = pdf.new_page(0)
            for row in range(40):
                page.insert_text((60, 60 + 14 * row), f"Row {row} of a page that any parser reads well.")
        pdf.save(path)
    return path


def test_reads_fonts_that_name_their_glyphs_by_number(tmp_path):
    doc = extract_pdf(_numbered_font_pdf(tmp_path / "advent.pdf"))
    assert doc.page_numbers == (0, 1)
    assert doc.needs_ocr == ()
    for page in doc.pages:
        text = " ".join(page.split())
        assert "Every market needs a rule about who may sell" in text
        assert "whether the people who followed them agreed" in text


def test_numbered_glyphs_keep_page_numbers_in_a_subset(tmp_path):
    doc = extract_pdf(_numbered_font_pdf(tmp_path / "advent.pdf"), pages=[1])
    assert doc.page_numbers == (1,)
    assert doc.page_count == 2
    assert "Every market" in " ".join(doc.text.split())


def test_a_mixed_file_reads_the_same_whole_in_part_and_capped(tmp_path):
    path = _numbered_font_pdf(tmp_path / "mixed.pdf", readable_first=True)
    whole = extract_pdf(path)
    assert "Row 39" in whole.pages[0] and "Every market" in " ".join(whole.pages[2].split())
    for pages in ([0], [2, 0], [1, 1]):
        assert extract_pdf(path, pages=pages).pages == tuple(whole.pages[n] for n in pages)
        assert extract_pdf(path, pages=pages, reuse=True).pages == tuple(whole.pages[n] for n in pages)
    assert extract_pdf(path, max_pages=2).pages == whole.pages[:2]


def test_a_flagged_page_with_some_text_has_its_fonts_looked_at(monkeypatch):
    # A running head in an ordinary font: flagged, but not blank.
    first = SimpleNamespace(pages=[SimpleNamespace(page=0, needs_ocr=True, markdown="SMITH AND JONES")])
    second = SimpleNamespace(pages=[SimpleNamespace(page=0, needs_ocr=False, markdown=TEXT)])
    monkeypatch.setattr(extract, "_with_numbered_glyphs_mapped", lambda path: b"copy")
    monkeypatch.setattr(
        extract, "_pdf_inspector", lambda: SimpleNamespace(extract_pages_markdown_bytes=lambda data, pages: second)
    )
    assert extract._read_numbered_glyphs("a.pdf", first, None) == (second, b"copy")


def test_numbered_names_in_an_unknown_font_family_are_not_decoded(tmp_path):
    doc = extract_pdf(_numbered_font_pdf(tmp_path / "other.pdf", base="ABCDEF+Oddity"))
    assert "market" not in doc.text
    assert doc.needs_ocr == (0, 1)


def test_glyph_names_that_carry_no_code_stay_unread_and_flagged(tmp_path):
    doc = extract_pdf(_numbered_font_pdf(tmp_path / "opaque.pdf", name="G{}x"))
    assert "market" not in doc.text
    assert doc.needs_ocr == (0, 1)


def test_numbered_glyph_map_follows_standard_encoding():
    names = "".join(f"/C{ord(char)}" for char in "abcdefgh")
    mapping = _numbered_glyph_map(f"1{names}/C174/C39/C208 40/C40._/C135/.notdef/C65")
    assert "".join(mapping[code] for code in range(1, 9)) == "abcdefgh"
    assert (mapping[9], mapping[10], mapping[11]) == ("fi", "\u2019", "\u2014")
    assert (mapping[40], mapping[41], mapping[43]) == ("(", "\ufffd", "A")
    assert 42 not in mapping


@pytest.mark.parametrize("differences", [
    "1/C35/C61",  # a symbol font of the same family: C35 is not "#" there
    "1/C97/C98/C99/C100/C101/C102/C103/C104/alpha",  # ordinary names among them
    "32/space/a/b/c/d/e/f/g/h/i",
    "250/C97/C98/C99/C100/C101/C102/C103/C104/C105/C106",  # runs past code 255
])
def test_other_fonts_get_no_numbered_glyph_map(differences):
    assert _numbered_glyph_map(differences) is None


def _clipped_ocr_pdf(path):
    """A scan whose MediaBox starts at y=500 and whose OCR form carries that MediaBox as its BBox (OCRmyPDF 17)."""
    with pymupdf.open() as source, pymupdf.open() as pdf:
        layer = source.new_page(width=600, height=800)
        for row, line in enumerate(LINES):
            layer.insert_text((60, 420 + 14 * row), line, fontsize=11, render_mode=3)
        page = pdf.new_page(width=600, height=800)
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        image.clear_with(245)
        page.insert_image(page.rect, stream=image.tobytes("png"), keep_proportion=False)
        picture = page.get_images()[0]
        page.show_pdf_page(page.rect, source, 0)
        form = next(x for x in page.get_xobjects() if "Tj" in (pdf.xref_stream(x[0]) or b"").decode("latin-1")
                    or "TJ" in (pdf.xref_stream(x[0]) or b"").decode("latin-1"))[0]
        pdf.xref_set_key(form, "Matrix", "null")
        pdf.xref_set_key(form, "BBox", "[0 500 600 1300]")
        pdf.xref_set_key(page.xref, "Resources", f"<</XObject<</OCR-abc {form} 0 R/Im0 {picture[0]} 0 R>>>>")
        content = pdf.get_new_xref()
        pdf.update_object(content, "<<>>")
        pdf.update_stream(content, b"q 1 0 0 1 0 500 cm /OCR-abc Do Q q 600 0 0 800 0 500 cm /Im0 Do Q")
        pdf.xref_set_key(page.xref, "Contents", f"{content} 0 R")
        pdf.xref_set_key(page.xref, "MediaBox", "[0 500 600 1300]")
        pdf.xref_set_key(page.xref, "CropBox", "null")
        pdf.save(path)
    return path


def test_reads_an_ocr_layer_clipped_by_its_own_form(tmp_path):
    path = _clipped_ocr_pdf(tmp_path / "clipped.pdf")
    before = path.read_bytes()
    with pymupdf.open(path) as pdf:
        assert "judge" not in pdf[0].get_text()  # the clip holds in PyMuPDF
    doc = extract_pdf(path)
    assert "a judge who can say when the rule has been broken" in " ".join(doc.text.split())
    assert doc.needs_ocr == ()
    assert path.read_bytes() == before


def test_only_ocrmypdfs_own_clip_is_lifted(tmp_path):
    path = _clipped_ocr_pdf(tmp_path / "clipped.pdf")
    with pymupdf.open(path) as pdf:
        form = next(x[0] for x in pdf[0].get_xobjects() if x[1].startswith("OCR-"))
        pdf.xref_set_key(form, "BBox", "[0 700 600 1300]")  # not the page's MediaBox: a clip somebody meant
        extract._unclip_ocr_layer(pdf, 0)
        assert pdf.xref_get_key(form, "BBox")[1] == "[0 700 600 1300]"


class _Page:
    """A page as the recovery routes see it."""

    def __init__(self, visible, hidden=""):
        self.visible, self.hidden = visible, hidden

    def layers(self):
        return extract._Layers(
            visible=extract._words(self.visible), hidden=extract._words(self.hidden),
            visible_text=self.visible, hidden_text=self.hidden,
        )

    def is_scan(self, parsed):
        return False

    def plain(self):
        return self.visible + "\n" + self.hidden


UNFLAGGED = SimpleNamespace(page=0, needs_ocr=False, ocr_reason=None)
TEXT = "\n".join(LINES[:12])


def test_words_run_together_are_read_with_their_spaces():
    markdown = "# Rules\n\n" + "\n".join(line.replace(" ", "") for line in LINES[:12])
    text = extract._recover_page(_Page("Rules\n" + TEXT), UNFLAGGED, markdown)
    assert text.startswith(extract._TEXT_LAYER_NOTE)
    assert "a judge who can say" in text


def test_a_long_page_with_words_run_together_reaches_the_recovery(tmp_path):
    path = tmp_path / "long.pdf"
    lines = list(LINES)
    lines[-1] = "a sentence found only at the very end of this long page"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for row, line in enumerate(lines):
            page.insert_text((60, 60 + 14 * row), line, fontsize=11)
        pdf.save(path)
    spaced = " ".join(LINES[:16])
    fused = " ".join(line.replace(" ", "").replace(",", "") for line in lines[16:])
    pages, recovered = extract._recover_pages(str(path), [UNFLAGGED], [spaced + "\n" + fused])
    assert len(spaced.split()) >= extract._OCR_RECOVERY_MAX_WORDS
    assert recovered == {0}
    assert "a sentence found only at the very end" in pages[0]


@pytest.mark.parametrize("markdown", [
    "# Rules\n\n" + TEXT,
    # Long words and URLs of an ordinary page.
    TEXT + "\nRechtsschutzversicherungsgesellschaften "
    "[https://example.org/averyveryverylongpathsegmentindeed](https://example.org/averyveryverylongpathsegmentindeed)",
])
def test_a_complete_page_keeps_its_markdown(markdown):
    assert extract._recover_page(_Page("Rules\n" + TEXT), UNFLAGGED, markdown) is None


def test_a_page_read_in_part_is_completed():
    assert "a judge who can say" in extract._recover_page(_Page("4 SMITH AND JONES\n" + TEXT), UNFLAGGED, "SMITH AND JONES")


def test_an_ocr_layer_over_part_of_the_page_is_read():
    text = extract._recover_page(_Page("Screen shown to the participants", TEXT), UNFLAGGED, "# Screen shown to the participants")
    assert "Screen shown" in text and "a judge who can say" in text


def test_a_missing_footer_does_not_cost_the_page_its_headings():
    body = " ".join(LINES[:3])
    footer = " ".join(["All rights reserved under the terms of the licence agreement by the publisher online"] * 4)
    assert extract._recover_page(_Page(body + "\n" + footer), UNFLAGGED, "## Heading\n\n" + body) is None


def test_two_layers_of_similar_size_are_not_both_taken():
    misread = TEXT.replace("m", "rn").replace("l", "1")
    markdown = "\n".join(line.replace(" ", "") for line in LINES[:12])
    assert extract._recover_page(_Page(TEXT, misread), UNFLAGGED, markdown) is None


def test_a_layer_that_repeats_the_visible_text_is_not_added_to_it():
    visible = "\n".join(LINES[:8])
    hidden = visible + "\n" + "\n".join(f"Label {n} of the chart shown above the text" for n in range(60))
    assert extract._recover_page(_Page(visible, hidden), UNFLAGGED, visible) is None


def test_more_words_alone_do_not_prove_the_runs_were_separated():
    markdown = "\n".join(line.replace(" ", "") for line in LINES[:4])
    other = "An unrelated passage of the same page about wholly different things in short words. " * 6
    assert extract._recover_page(_Page(other), UNFLAGGED, markdown + " " + "filler words here " * 20) is None


def test_long_words_hyphenated_at_line_ends_are_not_runs():
    words = [f"{head}versicherungsgesellschaften" for head in ("kranken", "lebens", "unfall", "haftpflicht", "rechtsschutz")]
    plain = "\n".join(f"{word[:14]}-\n{word[14:]}" for word in words)
    assert extract._recover_page(_Page(plain), UNFLAGGED, "# Liste\n\n" + "\n".join(words)) is None


def test_text_that_does_not_read_never_replaces_markdown():
    assert extract._recover_page(_Page("4+ (,;:&# " * 60), UNFLAGGED, "SMITH AND JONES") is None


@pytest.mark.parametrize("text", ["\x01\x02\x03 \x04\x05 ab " * 50, "* -$ : : $ D \" $ 0 # " * 50])
def test_glyph_numbers_are_not_taken_for_a_text_layer(text):
    assert extract._is_garbled(text)


@pytest.mark.parametrize("text", [TEXT, "12 034 5.6 78,9 100 % 3 400 " * 20, "x := √(|y|) + ∑(a × b) ≤ c " * 20, "市場には規則が必要である。" * 20])
def test_readable_text_layers_are_kept(text):
    assert not extract._is_garbled(text)


def test_without_pymupdf_the_first_read_stands(tmp_path, monkeypatch):
    path = _numbered_font_pdf(tmp_path / "advent.pdf")
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)
    doc = extract_pdf(path)
    assert doc.page_count == 2
    assert "market" not in doc.text
