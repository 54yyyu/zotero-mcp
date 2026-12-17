"""PDFs with a damaged cross-reference table are read through PyMuPDF's repaired copy (#563).

pdf-inspector raises "Invalid PDF structure" for some damage; PyMuPDF rebuilds
the file. Since pdf-inspector 1.x it rebuilds a wrong ``startxref`` or a missing
table itself, so those files must read without the repair, and bytes before the
header still need it. The files here are real PDFs broken the way producers
break them.
"""

import re
import sys

import pytest

from zotero_mcp import extract
from zotero_mcp.extract import extract_pdf, pdf_page_count

pymupdf = pytest.importorskip("pymupdf")


def _good_pdf() -> bytes:
    with pymupdf.open() as pdf:
        for number in range(1, 4):
            page = pdf.new_page()
            page.insert_text((72, 100), f"Body text of page {number} for the damaged file.", fontsize=11)
        return pdf.tobytes()


def _wrong_startxref(data: bytes) -> bytes:
    return re.sub(rb"startxref\s+\d+", b"startxref\n12345", data)


def _no_xref(data: bytes) -> bytes:
    return data[:data.rfind(b"xref")]


def _junk_before_header(data: bytes) -> bytes:
    return b"\x00" * 2000 + data


@pytest.fixture(autouse=True)
def _fresh_memos():
    extract._parse_memo.clear()
    extract._repair_memo.clear()
    yield
    extract._parse_memo.clear()
    extract._repair_memo.clear()


@pytest.mark.parametrize("damage", [_junk_before_header])
class TestDamagedFiles:
    def _path(self, tmp_path, damage):
        import pdf_inspector

        path = tmp_path / "damaged.pdf"
        path.write_bytes(damage(_good_pdf()))
        # The premise: pdf-inspector alone refuses it, for the page count and for the pages.
        with pytest.raises(ValueError):
            pdf_inspector.classify_pdf(str(path))
        with pytest.raises(ValueError):
            pdf_inspector.extract_pages_markdown(str(path))
        return path

    def test_page_count(self, tmp_path, damage):
        assert pdf_page_count(self._path(tmp_path, damage)) == 3

    def test_every_page_keeps_its_own_text(self, tmp_path, damage):
        doc = extract_pdf(self._path(tmp_path, damage))
        assert doc.page_count == 3 and doc.page_numbers == (0, 1, 2)
        for number, text in enumerate(doc.pages, start=1):
            assert f"page {number} for the damaged file" in text

    def test_a_page_range(self, tmp_path, damage):
        doc = extract_pdf(self._path(tmp_path, damage), pages=[1], reuse=True)
        assert doc.page_numbers == (1,) and "page 2 for the damaged file" in doc.text

    def test_without_pymupdf_the_original_error_stands(self, tmp_path, damage, monkeypatch):
        path = self._path(tmp_path, damage)
        monkeypatch.setitem(sys.modules, "pymupdf", None)
        monkeypatch.setitem(sys.modules, "fitz", None)
        with pytest.raises(ValueError):
            pdf_page_count(path)


@pytest.mark.parametrize("damage", [_wrong_startxref, _no_xref])
@pytest.mark.parametrize("without_pymupdf", [False, True])
def test_a_table_pdf_inspector_rebuilds_reads_without_the_repair(tmp_path, monkeypatch, damage, without_pymupdf):
    path = tmp_path / "damaged.pdf"
    path.write_bytes(damage(_good_pdf()))
    monkeypatch.setattr(extract, "_repaired_pdf", lambda _path: pytest.fail("pdf-inspector reads this file itself"))
    if without_pymupdf:
        monkeypatch.setitem(sys.modules, "pymupdf", None)
        monkeypatch.setitem(sys.modules, "fitz", None)
    assert pdf_page_count(path) == 3
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2)
    for number, text in enumerate(doc.pages, start=1):
        assert f"page {number} for the damaged file" in text


def test_the_file_is_re_saved_once_for_a_read(tmp_path, monkeypatch):
    path = tmp_path / "damaged.pdf"
    path.write_bytes(_junk_before_header(_good_pdf()))
    saves = []
    original = pymupdf.Document.tobytes
    monkeypatch.setattr(pymupdf.Document, "tobytes",
                        lambda self, *a, **k: (saves.append(1), original(self, *a, **k))[1])
    assert pdf_page_count(path) == 3
    assert extract_pdf(path, pages=[0]).page_numbers == (0,)
    assert len(saves) == 1


@pytest.mark.parametrize("content", [b"", b"this is not a PDF at all", b"<html><body>a page</body></html>"])
def test_a_file_that_is_no_pdf_still_fails(tmp_path, content):
    path = tmp_path / "not.pdf"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        pdf_page_count(path)
    with pytest.raises(ValueError):
        extract_pdf(path)


def test_a_sound_pdf_is_never_re_saved(tmp_path, monkeypatch):
    path = tmp_path / "good.pdf"
    path.write_bytes(_good_pdf())
    monkeypatch.setattr(extract, "_repaired_pdf", lambda _path: pytest.fail("no repair for a sound file"))
    assert pdf_page_count(path) == 3
    assert extract_pdf(path).page_count == 3


def _rejects_some_pages(monkeypatch, bad_pages):
    """pdf-inspector as it reads some Ghostscript 8/9 files: a few pages it rejects
    alone, and the whole document with them, in the file as written and in
    PyMuPDF's re-saved copy alike. The plain-text pass fails too. Returns the
    page lists the markdown pass was called with."""
    import pdf_inspector

    calls = []

    def rejecting(real):
        def extract_pages_markdown(source, pages=None, **kwargs):
            calls.append(None if pages is None else list(pages))
            if pages is None or set(pages) & bad_pages:
                raise ValueError("PDF parsing error: couldn't parse input")
            return real(source, pages=pages, **kwargs)
        return extract_pages_markdown

    def extract_text(source, *args, **kwargs):
        raise ValueError("PDF parsing error: couldn't parse input")

    for name in ("extract_pages_markdown", "extract_pages_markdown_bytes"):
        monkeypatch.setattr(pdf_inspector, name, rejecting(getattr(pdf_inspector, name)))
    for name in ("extract_text", "extract_text_bytes"):
        monkeypatch.setattr(pdf_inspector, name, extract_text)
    return calls


def _pdf(tmp_path, pages=3):
    with pymupdf.open() as pdf:
        for number in range(1, pages + 1):
            page = pdf.new_page()
            page.insert_text((72, 100), f"Body text of page {number} for the damaged file.", fontsize=11)
        path = tmp_path / "ghostscript.pdf"
        pdf.save(path)
    return path


def test_a_page_the_parser_rejects_does_not_lose_the_document(tmp_path, monkeypatch):
    path = _pdf(tmp_path)
    _rejects_some_pages(monkeypatch, {1})
    doc = extract_pdf(path)
    assert doc.page_count == 3
    assert doc.page_numbers == (0, 1, 2)
    for number in (1, 2, 3):
        assert f"Body text of page {number}" in doc.pages[number - 1]
    assert doc.needs_ocr == ()


def test_without_pymupdf_a_rejected_page_stays_blank_and_flagged(tmp_path, monkeypatch):
    import pdf_inspector

    path = _pdf(tmp_path)
    _rejects_some_pages(monkeypatch, {1})

    def positions(source, *args, **kwargs):
        raise ValueError("PDF parsing error: couldn't parse input")

    for name in ("extract_text_with_positions", "extract_text_with_positions_bytes"):
        if hasattr(pdf_inspector, name):
            monkeypatch.setattr(pdf_inspector, name, positions)
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)
    doc = extract_pdf(path)
    assert doc.page_numbers == (0, 1, 2)
    assert "Body text of page 1" in doc.pages[0] and "Body text of page 3" in doc.pages[2]
    assert doc.pages[1].strip() == ""
    assert doc.needs_ocr == (1,)


def test_a_capped_read_asks_only_for_the_pages_it_keeps(tmp_path, monkeypatch):
    path = _pdf(tmp_path, pages=6)
    calls = _rejects_some_pages(monkeypatch, {0})
    doc = extract_pdf(path, max_pages=2)
    assert doc.page_numbers == (0, 1) and doc.truncated
    assert "Body text of page 1" in doc.pages[0] and "Body text of page 2" in doc.pages[1]
    assert all(call is None or set(call) <= {0, 1} for call in calls)


def test_an_explicit_sparse_page_list_keeps_its_order(tmp_path, monkeypatch):
    path = _pdf(tmp_path, pages=6)
    calls = _rejects_some_pages(monkeypatch, {5})
    doc = extract_pdf(path, pages=[5, 4, 1])
    assert doc.page_numbers == (5, 4, 1)
    for number, text in zip((5, 4, 1), doc.pages):
        assert f"Body text of page {number + 1}" in text
    assert all(call is None or set(call) <= {1, 4, 5} for call in calls)


def test_the_split_read_finds_few_rejected_pages_in_few_calls(tmp_path, monkeypatch):
    path = _pdf(tmp_path, pages=64)
    calls = _rejects_some_pages(monkeypatch, {20})
    doc = extract_pdf(path)
    assert "Body text of page 21" in doc.pages[20] and "Body text of page 64" in doc.pages[63]
    assert len(calls) < 20  # a page at a time would be 64


def test_the_call_budget_leaves_the_rest_to_recovery(tmp_path, monkeypatch):
    from zotero_mcp import extract as module

    monkeypatch.setattr(module, "_SPLIT_READ_MAX_CALLS", 6)
    path = _pdf(tmp_path, pages=16)
    calls = _rejects_some_pages(monkeypatch, {0})
    doc = extract_pdf(path)
    assert len([c for c in calls if c is not None]) == 6  # breadth first: pages 0 and 1 are left to recovery
    for number in range(16):
        assert f"Body text of page {number + 1}" in doc.pages[number]


def test_a_document_whose_every_page_is_rejected_raises_the_parse_error(tmp_path, monkeypatch):
    path = _pdf(tmp_path)
    _rejects_some_pages(monkeypatch, {0, 1, 2})
    with pytest.raises(ValueError, match="couldn't parse input"):
        extract_pdf(path)


def test_an_error_that_is_not_a_parse_error_is_not_retried(tmp_path, monkeypatch):
    import pdf_inspector

    path = _pdf(tmp_path)
    calls = []

    def broken(source, pages=None, **kwargs):
        calls.append(pages)
        raise RuntimeError("something else")

    monkeypatch.setattr(pdf_inspector, "extract_pages_markdown", broken)
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    with pytest.raises(RuntimeError):
        extract_pdf(path)
    assert calls == [None]


def test_a_cipher_text_layer_still_raises_without_a_split_read(tmp_path, monkeypatch):
    import pdf_inspector

    path = _pdf(tmp_path)
    calls = _rejects_some_pages(monkeypatch, {1})
    monkeypatch.setattr(pdf_inspector, "extract_text", lambda *a, **k: "Q9/fB:F8X:OQf9(Y/ " * 50)
    with pytest.raises(ValueError, match="couldn't parse input"):
        extract_pdf(path)
    assert all(call is None for call in calls)
