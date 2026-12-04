"""Real-parser regressions for scanned PDFs with an invisible OCR layer (#724)."""

import re
import sys

import pytest

from zotero_mcp.extract import PAGE_SEPARATOR, extract_pdf


@pytest.fixture
def scanned_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf", reason="Build the synthetic PDF")
    path = tmp_path / "ocr.pdf"
    with pymupdf.open() as pdf:
        for index in range(2):
            page = pdf.new_page()
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
            image.clear_with(245)
            page.insert_image(page.rect, stream=image.tobytes("png"), keep_proportion=False)
            page.insert_textbox(
                pymupdf.Rect(60, 100, 520, 500),
                f"OCR_PAGE_{index}: " + " ".join(f"word{n}" for n in range(50)),
                fontsize=12,
                render_mode=3,
            )
            page.insert_text((60, 800), f"VISIBLE STAMP {index}", fontsize=10)
        page = pdf.new_page()
        page.insert_image(page.rect, stream=image.tobytes("png"), keep_proportion=False)
        pdf.save(path)
    return path


@pytest.mark.parametrize(
    ("options", "page_numbers", "needs_ocr", "truncated"),
    [
        ({}, (0, 1, 2), (2,), False),
        ({"pages": [1]}, (1,), (), False),
        ({"pages": [2, 1, 0]}, (2, 1, 0), (2,), False),
        ({"max_pages": 1}, (0,), (), True),
    ],
)
def test_recovers_ocr_text_without_losing_page_provenance(scanned_pdf, options, page_numbers, needs_ocr, truncated):
    doc = extract_pdf(scanned_pdf, **options)
    assert doc.page_numbers == page_numbers
    assert doc.page_count == 3
    assert doc.needs_ocr == needs_ocr
    assert doc.truncated == truncated
    for number, text in zip(doc.page_numbers, doc.pages):
        if number < 2:
            assert f"OCR_PAGE_{number}" in text
            assert f"VISIBLE STAMP {number}" in text
            assert f"OCR_PAGE_{1 - number}" not in text
        else:
            assert "OCR_PAGE_" not in text
    assert doc.text == PAGE_SEPARATOR.join(doc.pages)
    assert doc.text.count(PAGE_SEPARATOR) == len(doc.pages) - 1


def test_missing_optional_pymupdf_keeps_markdown_result(scanned_pdf, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)
    doc = extract_pdf(scanned_pdf, pages=[0])
    assert "VISIBLE STAMP 0" in doc.text
    assert "OCR_PAGE_0" not in doc.text


@pytest.mark.parametrize("with_image", [False, True])
def test_born_digital_text_keeps_markdown_structure(tmp_path, with_image):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "digital.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 100), "Ordinary heading", fontsize=24)
        page.insert_text((60, 150), "Born digital body", fontsize=12)
        if with_image:
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
            image.clear_with(245)
            page.insert_image(pymupdf.Rect(60, 200, 160, 300), stream=image.tobytes("png"))
        pdf.save(path)
    import pdf_inspector

    expected = pdf_inspector.extract_pages_markdown(str(path)).pages[0].markdown
    assert extract_pdf(path).pages == (expected,)


def test_cached_page_reads_keep_recovered_text_on_the_correct_page(scanned_pdf):
    second = extract_pdf(scanned_pdf, pages=[1], reuse=True)
    first = extract_pdf(scanned_pdf, pages=[0], reuse=True)
    assert second.page_numbers == (1,)
    assert "OCR_PAGE_1" in second.text and "OCR_PAGE_0" not in second.text
    assert first.page_numbers == (0,)
    assert "OCR_PAGE_0" in first.text and "OCR_PAGE_1" not in first.text


def test_optional_recovery_error_preserves_successful_primary_parse(scanned_pdf, monkeypatch):
    import pymupdf

    def unavailable(*args, **kwargs):
        raise RuntimeError("Optional parser cannot open this file")

    monkeypatch.setattr(pymupdf, "open", unavailable)
    doc = extract_pdf(scanned_pdf, pages=[1])
    assert "VISIBLE STAMP 1" in doc.text
    assert doc.page_numbers == (1,)


def test_fragmented_ocr_spans_are_not_mistaken_for_visible_stamp(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "fragmented.pdf"
    body = "102020261020202610202026"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        image.clear_with(245)
        page.insert_image(page.rect, stream=image.tobytes("png"), keep_proportion=False)
        for index, char in enumerate(body):
            page.insert_text((60 + 12 * index, 100), char, fontsize=12, render_mode=3)
        page.insert_text((60, 800), "Downloaded at 10/20/2026", fontsize=10)
        pdf.save(path)
    assert body in re.sub(r"\s+", "", extract_pdf(path).text)


def _review_scan_page(pdf, pymupdf):
    page = pdf.new_page()
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
    image.clear_with(250)
    page.insert_image(page.rect, stream=image.tobytes("png"), keep_proportion=False)
    return page


@pytest.mark.parametrize("variant", ["misread", "heading", "case"])
def test_two_text_layers_do_not_duplicate_the_page(tmp_path, variant):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "two-layers.pdf"
    body = " ".join(["the quiet market sold silver lamps and simple maps"] * 12)
    with pymupdf.open() as pdf:
        page = _review_scan_page(pdf, pymupdf)
        if variant == "heading":
            for box, text, size in [
                ((60, 80, 540, 300), body, 11),
                ((60, 320, 540, 360), "Second section", 22),
                ((60, 370, 540, 700), body, 11),
            ]:
                for mode in (0, 3):
                    page.insert_textbox(pymupdf.Rect(box), text, fontsize=size, render_mode=mode)
        else:
            page.insert_textbox(pymupdf.Rect(60, 80, 540, 760), body, fontsize=11)
            hidden = body.upper() if variant == "case" else body.replace("m", "rn").replace("l", "1")
            page.insert_textbox(pymupdf.Rect(60, 80, 540, 760), hidden, fontsize=11, render_mode=3)
        pdf.save(path)
    doc = extract_pdf(path, pages=[0])
    # At most one transcription plus the recovery hint, never both full layers.
    assert len(re.findall(r"\w{2,}", doc.text)) <= (240 if variant == "heading" else 140)
    if variant in ("heading", "case"):
        assert "*[Plain text" not in doc.text


def _review_chart_pdf(path, kind, pymupdf):
    doc = pymupdf.open()
    page = doc.new_page()
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False)
    image.clear_with(200)
    page.insert_image(
        page.rect if kind == "glyph_scan" else pymupdf.Rect(72, 80, 400, 300),
        stream=image.tobytes("png"),
        keep_proportion=False,
    )
    page.insert_textbox(
        pymupdf.Rect(90, 90, 500, 280),
        "Readable hidden transcription of scan " * 15
        if kind == "glyph_scan"
        else "Annual Rainfall in Millimetres by Region",
        fontsize=11,
        render_mode=3,
    )
    page.insert_text((90, 280), "1990 2000 2010 Year", fontsize=11, render_mode=3)
    body = [
        "The committee reviewed the proposal and found the budget sound.",
        "Several members asked for a clearer timeline before the vote.",
        "A revised plan will be circulated to all members next month.",
    ] * (1 if kind == "glyph_scan" else 4)
    if kind == "figure":
        page.insert_text((72, 330), "Results and Discussion", fontsize=20)
        for i, line in enumerate(body):
            page.insert_text((72, 360 + 16 * i), line, fontsize=11)
    else:
        chars = sorted(set("".join(body)))
        code = {c: i + 1 for i, c in enumerate(chars)}
        font = doc.get_new_xref()
        glyph_names = " ".join(f"/C{ord(c)}" for c in chars)
        doc.update_object(
            font,
            f"<</Type/Font/Subtype/Type1/BaseFont/Times-Roman/FirstChar 1/LastChar {len(chars)}"
            f"/Encoding<</Type/Encoding/Differences[1 {glyph_names}]>>>>",
        )
        page.clean_contents()
        xref = page.xref
        for key in ("Resources", "Font"):
            xtype, value = doc.xref_get_key(xref, key)
            if xtype != "xref":
                break
            xref = int(value.split()[0])
        doc.xref_set_key(
            xref,
            "FX" if key == "Font" and xtype == "xref" else ("Font/FX" if key == "Font" else "Resources/Font/FX"),
            f"{font} 0 R",
        )
        ops = "".join(
            f"BT /FX 11 Tf 72 {462 - 16 * i} Td <{''.join(f'{code[c]:02x}' for c in line)}> Tj ET\n"
            for i, line in enumerate(body)
        )
        content = page.get_contents()[0]
        doc.update_stream(content, doc.xref_stream(content) + b"\n" + ops.encode())
    doc.new_page().insert_text((72, 100), "An ordinary second page.", fontsize=11)
    doc.save(path)
    doc.close()


@pytest.mark.parametrize("kind", ["glyph", "figure"])
def test_chart_ocr_does_not_replace_the_body(tmp_path, kind):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / f"{kind}.pdf"
    _review_chart_pdf(path, kind, pymupdf)
    doc = extract_pdf(path, pages=[0])
    assert "*[Plain text" not in doc.text
    assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", doc.text)
    if kind == "glyph":
        assert doc.needs_ocr == (0,)
    else:
        assert "# Results and Discussion" in doc.text
        assert "The committee reviewed" in doc.text


def test_failed_optional_page_does_not_stop_later_pages(scanned_pdf, monkeypatch, caplog):
    pymupdf = pytest.importorskip("pymupdf")
    original = pymupdf.Page.get_text

    def fail_first(self, *args, **kwargs):
        if self.number == 0:
            raise RuntimeError("synthetic first-page failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", fail_first)
    doc = extract_pdf(scanned_pdf, pages=[0, 1])
    assert "OCR_PAGE_0" not in doc.pages[0]
    assert "OCR_PAGE_1" in doc.pages[1]
    assert "recovery" in caplog.text.lower()


def test_undecodable_visible_remainder_keeps_ocr_route(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "unreadable-remainder.pdf"
    _review_chart_pdf(path, "glyph_scan", pymupdf)
    doc = extract_pdf(path, pages=[0])
    assert doc.needs_ocr == (0,)
    assert "Plain text from the PDF's OCR layer" not in doc.text
    assert "\ufffd" not in doc.text


def _cost_pdf(tmp_path, pymupdf, mixed):
    path = tmp_path / "cost.pdf"
    with pymupdf.open() as pdf:
        for short in [True, False] if mixed else [False, False]:
            page = _review_scan_page(pdf, pymupdf)
            page.insert_textbox(
                pymupdf.Rect(60, 100, 520, 700),
                " ".join(f"word{n}" for n in range(180)),
                fontsize=9,
                render_mode=3 if short else 0,
            )
            if short:
                page.insert_text((60, 800), "DOWNLOAD STAMP", fontsize=10)
        pdf.save(path)
    return path


def test_rich_document_never_opens_optional_parser(tmp_path, monkeypatch):
    import pymupdf

    path = _cost_pdf(tmp_path, pymupdf, mixed=False)
    import pdf_inspector

    expected = tuple(p.markdown for p in pdf_inspector.extract_pages_markdown(str(path)).pages)
    assert all(len(text.split()) >= 150 for text in expected)
    opened = []
    original = pymupdf.open

    def counted(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(pymupdf, "open", counted)
    assert extract_pdf(path).pages == expected
    assert opened == []


def test_mixed_document_inspects_images_only_on_short_pages(tmp_path, monkeypatch):
    import pymupdf

    path = _cost_pdf(tmp_path, pymupdf, mixed=True)
    visited = []
    original = pymupdf.Page.get_image_info

    def counted(page, *args, **kwargs):
        visited.append(page.number)
        return original(page, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_image_info", counted)
    doc = extract_pdf(path)
    assert "word179" in doc.pages[0] and "DOWNLOAD STAMP" in doc.pages[0]
    assert "word179" in doc.pages[1] and "*[Plain text" not in doc.pages[1]
    assert visited == [0]


@pytest.mark.parametrize("variant", ["heading", "misread"])
def test_short_duplicate_layers_never_emit_both_copies(tmp_path, variant):
    import pdf_inspector
    import pymupdf

    path = tmp_path / f"short-{variant}.pdf"
    body = "The quiet market sold silver lamps and simple maps."
    with pymupdf.open() as pdf:
        page = _review_scan_page(pdf, pymupdf)
        for mode in (0, 3):
            text = body.replace("m", "rn").replace("l", "1") if mode == 3 and variant == "misread" else body
            page.insert_text((60, 80), text, fontsize=11, render_mode=mode)
            page.insert_text((60, 130), "Second section", fontsize=22, render_mode=mode)
            page.insert_text((60, 180), text, fontsize=11, render_mode=mode)
        pdf.save(path)
    expected = pdf_inspector.extract_pages_markdown(str(path)).pages[0].markdown
    assert len(expected.split()) < 60
    doc = extract_pdf(path)
    assert len(doc.text.split()) <= len(expected.split()) + 12
    if variant == "heading":
        assert doc.pages == (expected,)


def _scan_with_layer(path, pymupdf, *, strips=1, visible=""):
    """One scanned page: its image (whole, or in horizontal strips), an OCR layer, visible text."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
        image.clear_with(245)
        height = page.rect.height / strips
        for strip in range(strips):
            page.insert_image(pymupdf.Rect(0, strip * height, page.rect.width, (strip + 1) * height),
                              stream=image.tobytes("png"), keep_proportion=False)
        page.insert_textbox(pymupdf.Rect(60, 150, 520, 700),
                            "OCR_BODY " + " ".join(f"word{n}" for n in range(300)),
                            fontsize=9, render_mode=3)
        page.insert_textbox(pymupdf.Rect(60, 20, 540, 140), visible, fontsize=7)
        pdf.save(path)
    return path


def test_a_page_image_stored_in_strips_is_still_a_scan(tmp_path):
    """Scanners write a page as a few bands. No band covers the page, so the
    page was not taken for a scan and only its stamp came back."""
    pymupdf = pytest.importorskip("pymupdf")
    path = _scan_with_layer(tmp_path / "strips.pdf", pymupdf, strips=4,
                            visible="Downloaded by a library on 1 January 2020")
    text = extract_pdf(path).text
    assert "OCR_BODY" in text and "word299" in text
    assert "Downloaded by a library" in text


def test_a_stamp_with_running_head_and_footer_does_not_hide_the_ocr_layer(tmp_path):
    """Sixty visible words were the limit for looking at a page at all."""
    pymupdf = pytest.importorskip("pymupdf")
    visible = ("Downloaded by the University Library at 10:22 on 01 January 2020 from the publisher. "
               "For personal use only; all use is subject to the terms and conditions of access. "
               "Journal of Historical Studies, Volume 12, Number 3, Autumn 1982, pages 211 to 219. "
               "Published by the Society; copyright 1982 the Society and the author, all rights reserved. "
               "Smith and Jones: The grain trade of the northern provinces in the eighteenth century, "
               "a reassessment of the customs records and of the port books kept at the two harbours.")
    assert 60 <= len(visible.split()) < 150
    path = _scan_with_layer(tmp_path / "stamped.pdf", pymupdf, visible=visible)
    text = extract_pdf(path).text
    assert "OCR_BODY" in text and "word299" in text
    assert "Journal of Historical Studies" in text


# --- pdf-inspector 1.x blanks pages it flags; PyMuPDF reads what they hold ---

_FILLER = " ".join(["the quiet market sold silver lamps and simple maps"] * 12) + " closing remark"


def _image(page, pymupdf, rect):
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
    image.clear_with(230)
    page.insert_image(rect, stream=image.tobytes("png"), keep_proportion=False)


def _partial_scan(path, pymupdf, cover, pages=1):
    """Pages whose image covers only part of the page, under an OCR layer (as ocrmypdf writes some)."""
    with pymupdf.open() as pdf:
        for number in range(pages):
            page = pdf.new_page()
            _image(page, pymupdf, pymupdf.Rect(0, 0, page.rect.width, page.rect.height * cover))
            page.insert_textbox(
                pymupdf.Rect(60, 150, 520, 700), f"OCR_PAGE_{number} {_FILLER}", fontsize=9, render_mode=3
            )
        pdf.save(path)
    return path


def _parsed(path, page=0):
    import pdf_inspector

    return pdf_inspector.extract_pages_markdown(str(path)).pages[page]


def test_invisible_text_layer_is_read_below_the_image_cover_rule(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "ocrmypdf.pdf", pymupdf, cover=0.71)
    parsed = _parsed(path)
    assert (parsed.needs_ocr, parsed.ocr_reason, parsed.markdown.strip()) == (True, "invisible_text_layer", "")
    doc = extract_pdf(path)
    assert doc.pages[0].startswith("*[Plain text from the PDF's OCR layer")
    assert "OCR_PAGE_0" in doc.text and "closing remark" in doc.text
    assert doc.needs_ocr == ()


def test_low_cover_hidden_text_on_a_blank_flagged_page_is_read_as_text_layer(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "low-cover.pdf", pymupdf, cover=0.4)
    parsed = _parsed(path)
    assert (parsed.needs_ocr, parsed.ocr_reason, parsed.markdown.strip()) == (True, None, "")
    doc = extract_pdf(path, pages=[0])
    assert doc.pages[0].startswith("*[Plain text from the PDF's text layer")
    assert "closing remark" in doc.text and doc.needs_ocr == ()


def _blank_parse(monkeypatch, reason, whole_text=False):
    """Make pdf-inspector flag and blank every page, as 1.x does for fonts it suspects.

    Its whole-document text is empty too unless ``whole_text``, so the #611
    fallback cannot answer for the routes under test.
    """
    import types

    import pdf_inspector

    real = pdf_inspector.extract_pages_markdown
    if not whole_text:
        monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: "")

    def blanked(path, **kwargs):
        result = real(path, **kwargs)
        pages = [types.SimpleNamespace(page=p.page, markdown="", needs_ocr=True, ocr_reason=reason) for p in result.pages]
        return types.SimpleNamespace(pages=pages)

    monkeypatch.setattr(pdf_inspector, "extract_pages_markdown", blanked)


def _plain_text(monkeypatch, pymupdf, fake):
    """Replace what PyMuPDF reads as a page's plain text; its structured output stays real."""
    original = pymupdf.Page.get_text
    monkeypatch.setattr(
        pymupdf.Page, "get_text", lambda self, *a, **k: original(self, *a, **k) if a or k else fake(self)
    )


def _born_digital(path, pymupdf, pages=1, text=None):
    with pymupdf.open() as pdf:
        for number in range(pages):
            pdf.new_page().insert_textbox(
                pymupdf.Rect(60, 80, 540, 760), text or f"Born digital page {number}. {_FILLER}", fontsize=10
            )
        pdf.save(path)
    return path


@pytest.mark.parametrize("reason", ["suspected_garbled_text", "scanned", None])
def test_flagged_born_digital_page_is_read_from_its_text_layer(tmp_path, monkeypatch, reason):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, reason)
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2) and doc.needs_ocr == ()
    for number, text in zip(doc.page_numbers, doc.pages):
        assert text.startswith("*[Plain text from the PDF's text layer")
        assert f"Born digital page {number}." in text
    assert doc.text.count(PAGE_SEPARATOR) == 2


def test_recovered_pages_keep_their_provenance_in_any_order(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, "suspected_garbled_text")
    doc = extract_pdf(path, pages=[2, 1, 1, 0, 99])
    assert doc.page_numbers == (2, 1, 1, 0)
    for number, text in zip(doc.page_numbers, doc.pages):
        assert f"Born digital page {number}." in text
    assert doc.pages[1] == doc.pages[2] and doc.needs_ocr == ()
    whole = extract_pdf(path)
    capped = extract_pdf(path, max_pages=2)
    assert capped.pages == whole.pages[:2] and capped.truncated
    assert extract_pdf(path, pages=[1], reuse=True).pages == (whole.pages[1],)


def test_text_layer_that_reads_as_control_characters_stays_flagged(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf)
    _blank_parse(monkeypatch, "suspected_garbled_text")
    shifted = "\x03".join("WHPSWDWLRQ WR FRQWLQXH ZDVWLQJ KLV WLPH".split()) * 10  # Unicode - 29, 1990s TrueType
    _plain_text(monkeypatch, pymupdf, lambda page: "\x0b\x03\x08\x19\x02" * 40)
    doc = extract_pdf(path)
    assert doc.needs_ocr == (0,) and "*[Plain text" not in doc.text
    _plain_text(monkeypatch, pymupdf, lambda page: shifted.replace("\x03", "\x03\x03"))
    assert extract_pdf(path).needs_ocr == (0,)


def test_jstor_nul_between_stamp_lines_reads_as_a_space(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "jstor.pdf", pymupdf, cover=0.95)
    layer = (
        "This content downloaded from\n\x00128.230.234.162 on Fri, 27 Nov 2026 12:18:02 UTC\x00All use subject to "
        f"https://about.jstor.org/terms\nOCR_PAGE_0 {_FILLER}"
    )
    _plain_text(monkeypatch, pymupdf, lambda page: layer)
    doc = extract_pdf(path)
    assert doc.pages[0].startswith("*[Plain text from the PDF's OCR layer")
    text = doc.text
    assert "\x00" not in text
    assert "\n 128.230.234.162 on Fri" in text and "UTC All use subject to" in text


def test_ocr_layer_with_other_controls_is_not_taken_by_the_text_layer_route(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "scan.pdf", pymupdf, cover=0.95)
    layer = f"OCR_PAGE_0 {_FILLER} \x92quoted\x92 \x07"
    import pdf_inspector

    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: "")  # no #611 answer
    _plain_text(monkeypatch, pymupdf, lambda page: layer)
    doc = extract_pdf(path, pages=[0])
    assert doc.needs_ocr == (0,) and "OCR_PAGE_0" not in doc.text


_SHORT_BODY = "the quiet market sold silver lamps closing remark"
_LONG_BODY = " ".join(["the quiet market sold silver lamps and simple maps"] * 6) + " closing remark"


def _two_layer_page(path, pymupdf, body, *, cover, positioned):
    """A visible body and its hidden copy; ``positioned`` places each hidden word alone, with no space glyphs."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        if cover:
            _image(page, pymupdf, page.rect)
        page.insert_textbox(pymupdf.Rect(60, 80, 540, 400), body, fontsize=11)
        if positioned:
            x, y = 60, 440
            for word in body.split():
                page.insert_text((x, y), word, fontsize=11, render_mode=3)
                x += 9 * len(word) + 6
                if x > 480:
                    x, y = 60, y + 16
        else:
            page.insert_textbox(pymupdf.Rect(60, 420, 540, 760), body, fontsize=11, render_mode=3)
        pdf.save(path)
    return path


@pytest.mark.parametrize("cover", [0.95, 0.0])
@pytest.mark.parametrize("body", [_SHORT_BODY, _LONG_BODY], ids=["short", "long"])
@pytest.mark.parametrize("positioned", [False, True], ids=["spaced", "positioned"])
def test_a_blank_page_with_a_visible_body_and_its_hidden_copy_gives_one_copy(
    tmp_path, monkeypatch, cover, body, positioned
):
    pymupdf = pytest.importorskip("pymupdf")
    path = _two_layer_page(tmp_path / "two-layers.pdf", pymupdf, body, cover=cover, positioned=positioned)
    _blank_parse(monkeypatch, "invisible_text_layer" if cover else "suspected_garbled_text")
    doc = extract_pdf(path, pages=[0])
    assert doc.needs_ocr == () and doc.text.count("closing remark") == 1
    assert doc.pages[0].startswith("*[Plain text from the PDF's text layer")


def test_without_the_layer_split_a_duplicate_page_stays_blank_rather_than_doubled(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    from zotero_mcp import extract

    path = _two_layer_page(tmp_path / "two-layers.pdf", pymupdf, _LONG_BODY, cover=0.95, positioned=False)
    _blank_parse(monkeypatch, "invisible_text_layer")
    monkeypatch.setattr(extract, "_page_layers", lambda page: extract._traced_layers(page)[0])  # before char_flags
    doc = extract_pdf(path, pages=[0])
    assert doc.needs_ocr == (0,) and doc.pages == ("",)


def test_partial_markdown_over_two_layers_is_replaced_by_one_copy(tmp_path, monkeypatch):
    import types

    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _two_layer_page(tmp_path / "two-layers.pdf", pymupdf, _LONG_BODY, cover=0.95, positioned=False)
    partial = " ".join(_LONG_BODY.split()[:20])
    monkeypatch.setattr(
        pdf_inspector,
        "extract_pages_markdown",
        lambda path, **k: types.SimpleNamespace(
            pages=[types.SimpleNamespace(page=0, markdown=partial, needs_ocr=True, ocr_reason="invisible_text_layer")]
        ),
    )
    doc = extract_pdf(path)
    assert doc.text.count("closing remark") == 1 and len(re.findall(r"simple\s+maps", doc.text)) == 6


def test_layers_that_share_only_part_of_their_words_are_both_kept(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "overlap.pdf"
    shared = " ".join(["the quiet market sold silver lamps and simple maps"] * 5)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(60, 80, 540, 400), shared + " visible only remark", fontsize=11)
        page.insert_textbox(
            pymupdf.Rect(60, 420, 540, 760),
            shared + " " + " ".join(["hidden words nobody else reads"] * 5),
            fontsize=11,
            render_mode=3,
        )
        pdf.save(path)
    _blank_parse(monkeypatch, "suspected_garbled_text")
    doc = extract_pdf(path, pages=[0])
    assert "visible only remark" in doc.text and "nobody else reads" in doc.text


def test_a_heading_echoed_in_the_ocr_layer_is_not_a_duplicate(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "echo.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _image(page, pymupdf, page.rect)
        page.insert_text((60, 60), "the quiet market sold silver lamps", fontsize=10)
        page.insert_textbox(pymupdf.Rect(60, 150, 520, 760), f"OCR_PAGE_0 {_FILLER}", fontsize=9, render_mode=3)
        pdf.save(path)
    _blank_parse(monkeypatch, "invisible_text_layer")
    doc = extract_pdf(path)
    assert "closing remark" in doc.text and doc.needs_ocr == ()


def test_repaired_file_recovers_on_the_right_page(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    from zotero_mcp import extract

    clean = _partial_scan(tmp_path / "clean.pdf", pymupdf, cover=0.71, pages=2)
    path = tmp_path / "damaged.pdf"
    path.write_bytes(b"\x00" * 2000 + clean.read_bytes())
    extract._repair_memo.clear()
    doc = extract_pdf(path, pages=[1])
    assert doc.page_numbers == (1,) and "OCR_PAGE_1" in doc.text and "OCR_PAGE_0" not in doc.text


def _few_pages_pass(monkeypatch, pymupdf, passing):
    original = pymupdf.Page.get_text
    _plain_text(monkeypatch, pymupdf, lambda page: original(page) if page.number in passing else "\x01" * 50)


@pytest.mark.parametrize(
    ("options", "fallback_wins"),
    [({}, True), ({"max_pages": 3}, True), ({"pages": [0, 1, 2]}, False), ({"pages": [0]}, False),
     ({"pages": [2, 1, 0]}, False), ({"max_pages": 2}, False)],
)
def test_whole_document_text_wins_when_few_flagged_pages_pass(tmp_path, monkeypatch, options, fallback_wins):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, None, whole_text=True)
    _few_pages_pass(monkeypatch, pymupdf, passing={0})
    doc = extract_pdf(path, **options)
    if fallback_wins:
        assert len(doc.pages) == 1 and "Born digital page 2." in doc.text and "*[Plain text" not in doc.text
    else:
        first = doc.pages[doc.page_numbers.index(0)]
        assert first.startswith("*[Plain text from the PDF's text layer")
        assert "Born digital page 2." not in doc.text


def test_recovered_pages_win_when_most_flagged_pages_pass(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, None, whole_text=True)
    _few_pages_pass(monkeypatch, pymupdf, passing={0, 1})
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2) and doc.needs_ocr == (2,)
    assert "Born digital page 1." in doc.pages[1] and doc.pages[2] == ""


def _without_pymupdf(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)


def test_without_pymupdf_a_blanked_born_digital_page_is_read_by_pdf_inspector(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=2)
    _blank_parse(monkeypatch, "suspected_garbled_text")
    _without_pymupdf(monkeypatch)
    doc = extract_pdf(path, pages=[1, 0])
    assert doc.page_numbers == (1, 0) and doc.needs_ocr == ()
    for number, text in zip(doc.page_numbers, doc.pages):
        assert text.startswith("*[Plain text from the PDF's text layer") and f"Born digital page {number}." in text


def _abbyy_style_scan(path, pymupdf):
    """A scan whose OCR layer sets render mode 3 before each text object, as ABBYY FineReader writes it.

    pdf-inspector's positional pass reads such a layer; one that sets the mode
    inside the text object (PyMuPDF, ocrmypdf) it skips.
    """
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _image(page, pymupdf, page.rect)
        page.insert_textbox(pymupdf.Rect(60, 150, 520, 700), f"OCR_PAGE_0 {_FILLER}", fontsize=9)
        for xref in page.get_contents():
            pdf.update_stream(xref, pdf.xref_stream(xref).replace(b"BT", b"3 Tr BT"))
        pdf.save(path)
    return path


def test_without_pymupdf_an_ocr_layer_pdf_inspector_reads_is_recovered(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _abbyy_style_scan(tmp_path / "scan.pdf", pymupdf)
    assert [s["type"] for s in pymupdf.open(path)[0].get_texttrace()] == [3]  # the premise: one hidden layer
    _blank_parse(monkeypatch, "invisible_text_layer")
    _without_pymupdf(monkeypatch)
    doc = extract_pdf(path)
    assert doc.pages[0].startswith("*[Plain text from the PDF's OCR layer") and "closing remark" in doc.text


def test_without_pymupdf_a_page_left_blank_is_named_once_in_a_warning(tmp_path, monkeypatch, caplog):
    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=2)
    _blank_parse(monkeypatch, "scanned")
    monkeypatch.setattr(pdf_inspector, "extract_text_with_positions", lambda path, pages=None: [])
    _without_pymupdf(monkeypatch)
    with caplog.at_level("WARNING", logger="zotero_mcp.extract"):
        doc = extract_pdf(path)
        extract_pdf(path)
    assert doc.needs_ocr == (0, 1) and "*[Plain text" not in doc.text
    warnings = [r.getMessage() for r in caplog.records if "stay blank" in r.getMessage()]
    assert len(warnings) == 1 and "2 page(s)" in warnings[0] and "pages 1, 2" in warnings[0]
    assert "PyMuPDF may read" in warnings[0]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("first\r\nsecond\rthird\ffourth " + "word " * 10, "first\nsecond\nthird\nfourth"),
        ("a\x00b " + "word " * 10, "a b"),
        ("it\x92s \x93quoted\x94 \x96 dash " + "word " * 30, "it’s “quoted” – dash"),
        ("line one\x85line two " + "word " * 10, "line one\nline two"),
        ("joined\x07words " + "word " * 10, "joined words"),
        ("हिंदी भाषा का एक वाक्य है जो यहाँ लिखा गया है", "हिंदी"),
        ("small  caps " + "word " * 10, ""),
    ],
)
def test_text_layer_normalisation(raw, expected):
    from zotero_mcp.extract import _clean_text_layer

    assert expected in _clean_text_layer(raw)


@pytest.mark.parametrize(
    "raw",
    ["2026 1700 3.14159 42% 1,000,000 17 18 19", "letters � " * 10, "\x03".join(["WHPS"] * 12)],
)
def test_text_layer_rejects_numbers_replacement_characters_and_control_soup(raw):
    from zotero_mcp.extract import _clean_text_layer

    assert _clean_text_layer(raw) is None


def test_ocr_layer_keeps_numeric_text_and_rejects_controls():
    from zotero_mcp.extract import _clean_ocr_layer

    assert _clean_ocr_layer("2026 1700 3.14159 42% 1,000,000") == "2026 1700 3.14159 42% 1,000,000"
    assert _clean_ocr_layer("row\r\nnext\fpage") == "row\nnext\npage"
    assert _clean_ocr_layer("ok \x92 text") is None
    assert _clean_ocr_layer("ok � text") is None
    assert _clean_ocr_layer("one stray glyph � in a long page " + "of plain text " * 200) is not None


def test_a_capped_read_is_the_same_with_and_without_the_memo(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    from zotero_mcp import extract

    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=4)
    _blank_parse(monkeypatch, None, whole_text=True)
    _few_pages_pass(monkeypatch, pymupdf, passing={0})
    extract._parse_memo.clear()
    direct = extract_pdf(path, max_pages=2)
    reused = extract_pdf(path, max_pages=2, reuse=True)
    extract._parse_memo.clear()
    assert direct == reused
    assert direct.page_numbers == (0, 1) and direct.truncated and direct.needs_ocr == (1,)
    assert "Born digital page 2." not in direct.text


def test_a_one_page_read_is_the_same_with_and_without_the_memo(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    from zotero_mcp import extract

    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=1)
    _blank_parse(monkeypatch, None, whole_text=True)
    extract._parse_memo.clear()
    direct = extract_pdf(path, pages=[0])
    reused = extract_pdf(path, pages=[0], reuse=True)
    extract._parse_memo.clear()
    assert direct == reused and direct.pages[0].startswith("*[Plain text from the PDF's text layer")


@pytest.mark.parametrize(("passing", "whole_wins"), [({0}, True), ({0, 1}, False)])
def test_ocr_route_pages_give_way_to_the_whole_document_only_when_most_stay_blank(
    tmp_path, monkeypatch, passing, whole_wins
):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "scan.pdf", pymupdf, cover=0.71, pages=3)
    _blank_parse(monkeypatch, "invisible_text_layer", whole_text=True)
    original = pymupdf.Page.get_text
    _plain_text(monkeypatch, pymupdf, lambda page: original(page) if page.number in passing else "\x01" * 50)
    doc = extract_pdf(path)
    if whole_wins:
        assert len(doc.pages) == 1 and "OCR_PAGE_2" in doc.text and "*[Plain text" not in doc.text
    else:
        assert doc.page_numbers == (0, 1, 2) and doc.needs_ocr == (2,)
        assert doc.pages[0].startswith("*[Plain text from the PDF's OCR layer")


def test_whole_document_text_that_fails_the_gate_does_not_replace_recovered_pages(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    import pdf_inspector

    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, None)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: "Q9/fB:F8X:OQf9(Y/ " * 2000)
    _few_pages_pass(monkeypatch, pymupdf, passing={0})
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2) and "Q9/fB" not in doc.text


@pytest.mark.parametrize(("controls", "passes"), [(5, True), (20, False)])
def test_text_layer_control_budget_alone(controls, passes):
    from zotero_mcp.extract import _clean_text_layer

    raw = "alpha beta gamma delta " * 10 + "\x07" * controls
    assert (_clean_text_layer(raw) is not None) is passes


@pytest.mark.parametrize(("private", "passes"), [(10, True), (1000, False)])
def test_text_layer_private_use_characters_are_capped(private, passes):
    from zotero_mcp.extract import _clean_text_layer

    assert (_clean_text_layer("alpha beta gamma delta epsilon " + "" * private) is not None) is passes


@pytest.mark.parametrize(
    ("token", "word"),
    [("aa---bb", False), ("aa..bb", False), ("U.S.", True), ("well-known", True), ("it’s", True), ("(word),", True),
     ("COVID19", False)],
)
def test_word_shape(token, word):
    from zotero_mcp.extract import _is_word

    assert _is_word(token) is word


@pytest.mark.parametrize(("token", "number"), [("246-247,", True), ("42%", True), ("1@$%^", False), ("3.14", True)])
def test_number_shape(token, number):
    from zotero_mcp.extract import _is_number

    assert _is_number(token) is number


def test_a_windows_1252_quote_inside_a_word_still_counts_as_a_word():
    from zotero_mcp.extract import _clean_text_layer

    # The quote is mapped before words are counted; the 5 % control budget still counts it.
    raw = "it\x92s don\x92t can\x92t won\x92t isn\x92t 1 2 3 " + "alpha beta gamma " * 10
    assert _clean_text_layer(raw).startswith("it’s don’t can’t won’t isn’t")
    assert _clean_text_layer("it\x92s don\x92t can\x92t won\x92t isn\x92t x" + "\x00" * 50) is None


def test_ocr_layer_line_separators_and_nul():
    from zotero_mcp.extract import _clean_ocr_layer

    assert _clean_ocr_layer("short page\x85second line") == "short page\nsecond line"
    assert _clean_ocr_layer("stamp line\x00" + "body " * 40) is not None
    assert _clean_ocr_layer("\x00".join("letters between every glyph")) is None


def test_the_text_output_is_read_only_for_layers_of_similar_size(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "scan.pdf", pymupdf, cover=0.95)
    with pymupdf.open(path) as pdf:
        pdf[0].insert_text((60, 60), "DOWNLOAD STAMP", fontsize=10)
        pdf.save(tmp_path / "stamped.pdf")
    calls = []
    original = pymupdf.Page.get_text
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a, **k: (calls.append(a), original(self, *a, **k))[1])
    doc = extract_pdf(tmp_path / "stamped.pdf")
    assert doc.pages[0].startswith("*[Plain text from the PDF's OCR layer")
    assert "closing remark" in doc.text and ("dict",) not in calls


@pytest.mark.parametrize(("shared", "duplicate"), [(79, False), (81, True), (4, False)])
def test_duplicate_layer_threshold(shared, duplicate):
    from collections import Counter

    from zotero_mcp.extract import _duplicate_layers, _Layers

    common = Counter({f"w{n}": 1 for n in range(shared)})
    visible = common + Counter({f"v{n}": 1 for n in range(100 - shared)})
    hidden = common + Counter({f"h{n}": 1 for n in range(100 - shared)}) if shared > 4 else common
    assert _duplicate_layers(_Layers(visible=visible, hidden=hidden)) is duplicate


def test_spans_apart_are_joined_with_a_space_and_spans_inside_a_word_are_not():
    from zotero_mcp.extract import _join_spans

    def span(text, x0, x1):
        return {"text": text, "bbox": (x0, 0, x1, 10), "size": 10}

    assert _join_spans([span("Ital", 0, 20), span("ic", 20, 30)]) == "Italic"
    assert _join_spans([span("small", 0, 25), span("CAPS", 30, 50)]) == "small CAPS"
    assert _join_spans([span("word ", 0, 25), span("next", 30, 50)]) == "word next"


def test_digit_noise_in_the_ocr_layer_does_not_skip_the_layer_split(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    body = " ".join(["a tie of an ox to us"] * 8) + " closing remark"
    noise = " ".join(["123456789012"] * 10)
    path = tmp_path / "noise.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _image(page, pymupdf, page.rect)
        page.insert_textbox(pymupdf.Rect(60, 80, 540, 400), body, fontsize=11)
        page.insert_textbox(pymupdf.Rect(60, 420, 540, 760), body + " " + noise, fontsize=11, render_mode=3)
        pdf.save(path)
    _blank_parse(monkeypatch, "invisible_text_layer")
    doc = extract_pdf(path, pages=[0])
    assert doc.text.count("closing remark") == 1 and doc.needs_ocr == ()


@pytest.mark.parametrize("gate", ["text", "ocr"])
def test_text_shifted_by_a_broken_font_map_is_rejected(gate):
    from zotero_mcp.extract import _clean_ocr_layer, _clean_text_layer

    clean = _clean_text_layer if gate == "text" else _clean_ocr_layer
    run_together = "\n".join(["6HFRQGWKHIRUPXODWLRQRIOLEHUW", "PLQLPDOLPSOLFDWLRQVRIUHVSHFWLQJ"] * 10)
    assert clean(run_together) is None
    shifted = "This content downloaded from JSTOR\n" + "KH ZKL DQGRWKHQGFXKHDWZH KHDUDQVDQ DQNIRUKLF RQWQWKDW " * 4
    assert clean(shifted) is None
    assert clean("GM NMBEBMR GM GMA:OHK A> HGL HMHMA>HK GMA:M HK AHEA>HKAB HK GL A>GMGM GMGM\n" * 3) is None
    assert clean("A SHORT HEADING IN CAPITALS " + "and its body in plain prose " * 2) is not None
    sql = "Each part has a master row in the INVENTORY table and one row in INVENTORY_HISTORY for SUPPLIER ORDERS. "
    assert clean(sql * 4) is not None
    assert clean("an ordinary line of prose with a Donaudampfschifffahrtsgesellschaft in it " * 3) is not None


def test_a_two_column_page_from_the_positional_pass_reads_column_by_column():
    import types

    from zotero_mcp.extract import _InspectorPage

    def item(text, x, y):
        return types.SimpleNamespace(item_type="text", text=text, x=x, y=y, width=200, font_size=10, render_mode=0)

    # ABBYY writes each line across both columns.
    items = [item("left one", 50, 700), item("right one", 320, 700), item("left two", 50, 686), item("right two", 320, 686)]
    assert _InspectorPage(items).plain() == "left one\nleft two\nright one\nright two"
    one_column = [item("a line across the page", 50, 700), item("the next line", 50, 686)]
    assert _InspectorPage(one_column).plain() == "a line across the page\nthe next line"


def _positional(text, x, y, width=200, size=10, mode=0):
    import types

    return types.SimpleNamespace(item_type="text", text=text, x=x, y=y, width=width, font_size=size, render_mode=mode)


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        # one row of two columns: two lines, not one
        ([("left", 50, 700), ("right", 320, 700)], "left\nright"),
        # two spans side by side in one column, no gutter: kept in order on one line
        ([("first half", 50, 700, 235), ("second half", 285, 700, 235), ("next", 50, 686, 235), ("line", 285, 686, 235)],
         "first halfsecond half\nnextline"),
        # a form: short cells in two columns keep their rows
        ([("Name:", 50, 700, 30), ("Alice", 320, 700, 30), ("Date:", 50, 686, 30), ("1 Jan", 320, 686, 30)],
         "Name:\nAlice\nDate:\n1 Jan"),
    ],
)
def test_positional_lines_and_columns(items, expected):
    from zotero_mcp.extract import _InspectorPage

    assert _InspectorPage([_positional(*item) for item in items]).plain() == expected


def test_a_line_drawn_right_to_left_never_fuses_its_words():
    from zotero_mcp.extract import _InspectorPage

    text = _InspectorPage([_positional("world", 300, 700, 40), _positional("Hello", 50, 700, 40)]).plain()
    assert "worldHello" not in text and "Helloworld" not in text


@pytest.mark.parametrize(
    "text",
    [
        "漢字かな交じり文の一行がここに続きます" * 10,
        "THIS IS AN OFFICIAL NOTICE AND ALL PARTIES MUST APPEAR BEFORE THE COURT ON MONDAY " * 2,
        "See https://example.org/a/very/long/path/to/a/resource/with/an/identifier for details and more. " * 3,
        "ΑΥΤΗ ΕΙΝΑΙ ΜΙΑ ΕΠΙΣΗΜΗ ΑΝΑΚΟΙΝΩΣΗ ΓΙΑ ΟΛΟΥΣ ΤΟΥΣ ΠΟΛΙΤΕΣ ΤΗΣ ΠΟΛΗΣ " * 2,
        "FOR MORE INFORMATION SEE HTTPS://EXAMPLE.ORG/CONSORTIUM OR WRITE TO HTTPS://EXAMPLE.ORG/CONTACT "
        "BEFORE MONDAY THE FIRST OF THE MONTH",
    ],
)
def test_real_text_is_not_taken_for_cipher(text):
    from zotero_mcp.extract import _reads_as_cipher

    assert not _reads_as_cipher(text)


def test_without_pymupdf_a_stamp_does_not_pass_for_an_ocr_page_the_parser_cannot_see(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    path = _partial_scan(tmp_path / "scan.pdf", pymupdf, cover=0.95)  # hidden layer set inside BT: dropped
    with pymupdf.open(path) as pdf:
        pdf[0].insert_text((60, 60), "This content downloaded from a library for personal use only", fontsize=9)
        pdf.save(tmp_path / "stamped.pdf")
    _blank_parse(monkeypatch, "invisible_text_layer")
    _without_pymupdf(monkeypatch)
    doc = extract_pdf(tmp_path / "stamped.pdf")
    assert doc.needs_ocr == (0,) and "*[Plain text" not in doc.text


def test_without_pymupdf_no_warning_when_the_whole_document_text_answers(tmp_path, monkeypatch, caplog):
    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=2)
    _blank_parse(monkeypatch, "scanned", whole_text=True)
    monkeypatch.setattr(pdf_inspector, "extract_text_with_positions", lambda path, pages=None: [])
    _without_pymupdf(monkeypatch)
    with caplog.at_level("WARNING", logger="zotero_mcp.extract"):
        doc = extract_pdf(path)
    assert "Born digital page 1." in doc.text and "stay blank" not in caplog.text


def test_the_whole_document_text_must_hold_what_the_pages_recovered(tmp_path, monkeypatch):
    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=3)
    _blank_parse(monkeypatch, None)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: "unrelated boilerplate words repeated " * 400)
    _few_pages_pass(monkeypatch, pymupdf, passing={0})
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2) and "boilerplate" not in doc.text


def test_cipher_the_pages_rejected_does_not_return_through_the_whole_document_text(tmp_path, monkeypatch):
    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=2)
    _blank_parse(monkeypatch, "suspected_garbled_text")
    cipher = "\n".join(["6HFRQGWKHIRUPXODWLRQRIOLEHUW", "PLQLPDOLPSOLFDWLRQVRIUHVSHFWLQJ"] * 20)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: cipher)
    _plain_text(monkeypatch, pymupdf, lambda page: cipher)
    doc = extract_pdf(path)
    assert "6HFRQ" not in doc.text and doc.needs_ocr == (0, 1)


def test_cipher_does_not_return_when_the_markdown_pass_fails(tmp_path, monkeypatch):
    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf)
    cipher = "WKH TXLFN EURZQ IRA MXPSV RYHU WKH ODCB GRJ DQG UXQV DZDB IURP WKH IDUP " * 4

    def broken(path, **kwargs):
        raise RuntimeError("content stream rejected")

    monkeypatch.setattr(pdf_inspector, "extract_pages_markdown", broken)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: cipher)
    with pytest.raises(RuntimeError, match="content stream rejected"):
        extract_pdf(path)


def test_without_pymupdf_the_warning_leaves_out_a_flagged_page_that_shows_a_stamp(tmp_path, monkeypatch, caplog):
    import types

    import pdf_inspector

    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf, pages=2)
    real = pdf_inspector.extract_pages_markdown

    def stamped(path, **kwargs):
        pages = real(path, **kwargs).pages
        return types.SimpleNamespace(pages=[
            types.SimpleNamespace(page=p.page, markdown="Downloaded by a library" if p.page == 0 else "",
                                  needs_ocr=True, ocr_reason="scanned")
            for p in pages
        ])

    monkeypatch.setattr(pdf_inspector, "extract_pages_markdown", stamped)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda path: "")
    monkeypatch.setattr(pdf_inspector, "extract_text_with_positions", lambda path, pages=None: [])
    _without_pymupdf(monkeypatch)
    with caplog.at_level("WARNING", logger="zotero_mcp.extract"):
        extract_pdf(path)
    warnings = [r.getMessage() for r in caplog.records if "stay blank" in r.getMessage()]
    assert len(warnings) == 1 and "1 page(s)" in warnings[0] and "(pages 2)" in warnings[0]


def test_one_string_drawn_twice_in_place_reads_once():
    from zotero_mcp.extract import _InspectorPage

    items = [_positional("Introduction", 50, 700, 80, mode=0), _positional("Introduction", 50, 700, 80, mode=0)]
    assert _InspectorPage(items).plain() == "Introduction"


@pytest.mark.parametrize("hidden_first", [False, True])
def test_a_hidden_copy_drawn_where_the_visible_text_is_stays_in_the_hidden_layer(hidden_first):
    from zotero_mcp.extract import _InspectorPage

    items = [_positional("Introduction", 50, 700, 80, mode=0), _positional("Introduction", 50, 700, 80, mode=3)]
    layers = _InspectorPage(items[::-1] if hidden_first else items).layers()
    assert (layers.visible_text, layers.hidden_text) == ("Introduction", "Introduction")


def _stamped_scan(path, pymupdf):
    """A scan with no OCR layer and a download stamp in visible text."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        _image(page, pymupdf, page.rect)
        page.insert_text((60, 60), "This content downloaded from a library for personal use only", fontsize=9)
        pdf.save(path)
    return path


@pytest.mark.parametrize("with_pymupdf", [True, False])
def test_a_stamp_on_a_scan_keeps_the_page_flagged_for_ocr(tmp_path, monkeypatch, with_pymupdf):
    pymupdf = pytest.importorskip("pymupdf")
    path = _stamped_scan(tmp_path / "stamped.pdf", pymupdf)
    _blank_parse(monkeypatch, "scanned")
    if not with_pymupdf:
        _without_pymupdf(monkeypatch)
    doc = extract_pdf(path)
    assert doc.needs_ocr == (0,)
    assert "downloaded" in doc.text  # the words are kept; only the flag stays


@pytest.mark.parametrize("with_pymupdf", [True, False])
def test_a_born_digital_page_taken_for_a_scan_is_still_read(tmp_path, monkeypatch, with_pymupdf):
    pymupdf = pytest.importorskip("pymupdf")
    path = _born_digital(tmp_path / "digital.pdf", pymupdf)
    _blank_parse(monkeypatch, "scanned")
    if not with_pymupdf:
        _without_pymupdf(monkeypatch)
    doc = extract_pdf(path)
    assert doc.needs_ocr == () and "closing remark" in doc.text


def test_without_the_layer_split_positioned_hidden_words_do_not_double_the_page(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    from zotero_mcp import extract

    path = _two_layer_page(tmp_path / "two-layers.pdf", pymupdf, _LONG_BODY, cover=0.95, positioned=True)
    _blank_parse(monkeypatch, "invisible_text_layer")
    monkeypatch.setattr(extract, "_page_layers", lambda page: extract._traced_layers(page)[0])  # before char_flags
    doc = extract_pdf(path, pages=[0])
    assert doc.text.count("quiet") <= _LONG_BODY.count("quiet")  # one copy, or none


def test_a_footer_across_both_columns_comes_after_them():
    from zotero_mcp.extract import _InspectorPage

    rows = [("left one", 50, 700), ("right one", 320, 700), ("left two", 50, 686), ("right two", 320, 686)]
    items = [_positional(text, x, y, 235) for text, x, y in rows]
    items.append(_positional("Page footer across the page", 50, 60, 500))
    assert _InspectorPage(items).plain() == "left one\nleft two\nright one\nright two\nPage footer across the page"
