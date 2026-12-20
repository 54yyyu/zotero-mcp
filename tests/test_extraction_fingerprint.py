"""The extraction fingerprint: what decides the text one file gets."""

import sys

import pytest

from zotero_mcp import extract


@pytest.fixture(autouse=True)
def _fresh_versions():
    extract._dist_version.cache_clear()
    extract._pymupdf_version.cache_clear()
    yield
    for cached in (extract._dist_version, extract._pymupdf_version):
        getattr(cached, "cache_clear", lambda: None)()  # a test may have replaced it


def test_a_pdf_fingerprint_names_the_parser_its_backends_the_revision_and_the_cap(monkeypatch):
    monkeypatch.setattr(extract, "_dist_version", lambda name: {"pdf-inspector": "9.9.9"}.get(name, "none"))
    monkeypatch.setattr(extract, "_pymupdf_version", lambda: "1.26.0")
    assert extract.extraction_fingerprint("a/b.PDF", pdf_max_pages=25) == (
        f"pdf;pdf-inspector=9.9.9;pymupdf=1.26.0;extract={extract.EXTRACT_REVISION['pdf']};maxpages=25"
    )


def test_each_kind_has_its_own_fingerprint_with_the_kind_in_it():
    pdf = extract.extraction_fingerprint("x.pdf", pdf_max_pages=50)
    html = extract.extraction_fingerprint("x.html", pdf_max_pages=50)
    text = extract.extraction_fingerprint("x.md", pdf_max_pages=50)
    assert pdf.startswith("pdf;") and html.startswith("html;") and text.startswith("text;")
    assert extract.extraction_fingerprint("x.txt", pdf_max_pages=50) == text


def test_a_pdf_library_change_leaves_html_and_text_alone(monkeypatch):
    before = [extract.extraction_fingerprint(p, pdf_max_pages=50) for p in ("x.pdf", "x.htm", "x.txt")]
    monkeypatch.setattr(extract, "_pymupdf_version", lambda: "0.0.1")
    after = [extract.extraction_fingerprint(p, pdf_max_pages=50) for p in ("x.pdf", "x.htm", "x.txt")]
    assert before[0] != after[0] and before[1:] == after[1:]


def test_the_page_cap_only_changes_pdfs():
    assert extract.extraction_fingerprint("x.pdf", pdf_max_pages=10) != extract.extraction_fingerprint(
        "x.pdf", pdf_max_pages=20
    )
    assert extract.extraction_fingerprint("x.html", pdf_max_pages=10) == extract.extraction_fingerprint(
        "x.html", pdf_max_pages=20
    )


def test_pymupdf_that_does_not_import_counts_as_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None)
    monkeypatch.setitem(sys.modules, "fitz", None)
    assert ";pymupdf=none;" in extract.extraction_fingerprint("x.pdf", pdf_max_pages=50)


def test_the_kind_is_the_one_extract_file_dispatches_on(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(extract, "extract_pdf", lambda p, **k: seen.append("pdf"))
    monkeypatch.setattr(extract, "extract_html", lambda p: seen.append("html"))
    monkeypatch.setattr(extract, "extract_text_file", lambda p: seen.append("text"))
    for name in ("a.pdf", "b.XHTML", "c.md"):
        extract.extract_file(tmp_path / name)
        assert extract.extraction_fingerprint(name, pdf_max_pages=1).split(";")[0] == seen[-1]


def test_a_revision_bump_for_one_kind_leaves_the_others_alone(monkeypatch):
    before = [extract.extraction_fingerprint(p, pdf_max_pages=50) for p in ("x.pdf", "x.htm", "x.txt")]
    monkeypatch.setitem(extract.EXTRACT_REVISION, "html", extract.EXTRACT_REVISION["html"] + 1)
    after = [extract.extraction_fingerprint(p, pdf_max_pages=50) for p in ("x.pdf", "x.htm", "x.txt")]
    assert [b == a for b, a in zip(before, after)] == [True, False, True]

