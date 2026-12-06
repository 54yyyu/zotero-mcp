"""`read` on an EPUB: its chapters, the spine documents in reading order, stand in for pages (#863)."""

import zipfile
from types import SimpleNamespace

import pytest
from conftest import DummyContext
from test_epub_cfi import _CONTAINER, make_epub

import zotero_mcp.local_db as local_db
from zotero_mcp.extract import extract_epub
from zotero_mcp.tools import read_pdf as read_pdf_mod
from zotero_mcp.tools.read_pdf import PdfReadError, find_in_pdf, format_find, read_pdf_text

CHAPTERS = [
    '<div><img src="images/cover.jpg" alt="Cover"/></div>',
    "<h1>Chapter One</h1><p>It was a bright <em>cold</em> day in April.</p>",
    "<h1>Chapter Two</h1><p>A low dose of 7.5 mg was enough.</p>",
    "<div></div>",
]
EPUB = "application/epub+zip"
ITEMS = {
    "EPUB1": {"data": {"itemType": "attachment", "contentType": EPUB, "filename": "book.epub", "title": "Book EPUB"}},
    "LINKED": {"data": {"itemType": "attachment", "contentType": "", "path": "C:/books/book.epub",
                        "title": "Linked EPUB"}},
    "BOOK": {"data": {"itemType": "book", "title": "A Book"}},
    "BOTH": {"data": {"itemType": "book", "title": "Both"}},
    "TWO_EPUBS": {"data": {"itemType": "book", "title": "Two EPUBs"}},
    "NO_FILE": {"data": {"itemType": "book", "title": "No File"}},
    "UNTYPED_PDF": {"data": {"itemType": "book", "title": "Untyped PDF"}},
}
CHILDREN = {
    "BOOK": [("EPUB1", "storage:book.epub", EPUB)],
    "BOTH": [("EPUB1", "storage:book.epub", EPUB), ("PDF1", "storage:paper.pdf", "application/pdf")],
    "TWO_EPUBS": [("GONE", "storage:gone.epub", EPUB), ("EPUB1", "storage:book.epub", EPUB)],
    "NO_FILE": [("GONE", "storage:gone.epub", EPUB)],
    "UNTYPED_PDF": [("EPUB1", "storage:book.epub", EPUB), ("PDF2", "C:/papers/paper.pdf", "")],
}


class _Library:
    def __init__(self, files):
        self.files = files

    def get_item(self, key):
        return ITEMS.get(key)

    def reader(self, db_path=None):
        library = self

        class Reader:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def resolve_attachment_file(self, key):
                return library.files.get(key)

            def get_attachment_by_key(self, key):
                return None

            def get_item_by_key(self, key):
                if key in CHILDREN:
                    return SimpleNamespace(item_id=key, title=ITEMS[key]["data"]["title"])
                return None

            def _iter_parent_attachments(self, item_id):
                return iter(CHILDREN[item_id])

        return Reader()


@pytest.fixture
def library(tmp_path, monkeypatch):
    """An EPUB of four chapters (a cover image, two chapters with text, a blank one), in local mode."""
    path = make_epub(tmp_path / "book.epub", CHAPTERS)
    fake = _Library({"EPUB1": path, "LINKED": path, "PDF1": tmp_path / "paper.pdf"})
    monkeypatch.setattr(read_pdf_mod._library, "get_library_backend", lambda: fake)
    monkeypatch.setattr(local_db, "LocalZoteroReader", fake.reader)
    monkeypatch.setattr(read_pdf_mod, "load_config",
                        lambda: SimpleNamespace(resolve_zotero_db_path=lambda: "zotero.sqlite"))
    monkeypatch.setattr(read_pdf_mod._utils, "is_local_mode", lambda: True)

    def no_api():
        raise AssertionError("an EPUB on disk is read without the API")

    monkeypatch.setattr(read_pdf_mod._client, "get_zotero_client", no_api)
    return fake


def test_each_spine_document_is_a_chapter_without_its_head(library):
    doc = extract_epub(library.files["EPUB1"], pages=[1, 2, 9])
    assert doc.page_count == 4 and doc.page_numbers == (1, 2) and doc.source == "epub"
    assert doc.pages[0] == "# Chapter One\n\nIt was a bright *cold* day in April."


def test_read_chapters(library):
    out = read_pdf_text("EPUB1", 2, 3, ctx=DummyContext())
    assert out.startswith("# Book EPUB, chapters 2-3 of 4")
    assert "## Chapter 2\n\n# Chapter One" in out and "## Chapter 3\n\n# Chapter Two" in out
    assert "Cover" not in out and "## Chapter 4" not in out


def test_a_cover_reads_as_its_image(library):
    assert "## Chapter 1\n\n![Cover](images/cover.jpg)" in read_pdf_text("EPUB1", 1, ctx=DummyContext())


def test_a_chapter_with_no_text_says_so(library):
    assert "## Chapter 4\n\n*[No text in this chapter]*" in read_pdf_text("EPUB1", 4, 9, ctx=DummyContext())


@pytest.mark.parametrize("start,end,code", [(0, None, "page_out_of_range"), (5, None, "page_out_of_range"),
                                            (3, 2, "invalid_page_range")])
def test_read_range_errors(library, start, end, code):
    with pytest.raises(PdfReadError) as err:
        read_pdf_text("EPUB1", start, end, ctx=DummyContext())
    assert err.value.code == code


def test_find_names_chapters(library):
    result = find_in_pdf("EPUB1", "dose of 7.5", ctx=DummyContext())
    assert [m["page"] for m in result["matches"]] == [3] and result["total_pages"] == 4
    out = format_find(result)
    assert "on 1 of 4 chapters" in out and "ch.3 (1 hit)" in out
    assert "zotero-cli read EPUB1 --start-page 3" in out


def test_find_within_a_chapter_range(library):
    result = find_in_pdf("EPUB1", "low dose", 1, 2, ctx=DummyContext())
    assert result["matches"] == [] and "(2 of 4 chapters)" in format_find(result)
    with pytest.raises(PdfReadError) as err:
        find_in_pdf("EPUB1", "low dose", 5, ctx=DummyContext())
    assert err.value.code == "page_out_of_range"


def test_image_needs_a_pdf(library):
    with pytest.raises(PdfReadError) as err:
        read_pdf_mod.render_pdf_pages("EPUB1", 1, ctx=DummyContext())
    assert err.value.code == "not_a_pdf" and "EPUB" in str(err.value)


def test_a_linked_epub_is_recognised_by_its_extension(library):
    assert read_pdf_mod._text_attachment("LINKED", ITEMS["LINKED"]) == (library.files["LINKED"], "Linked EPUB", True)


def test_an_item_with_an_epub_and_no_pdf_reads_the_epub(library):
    assert read_pdf_text("BOOK", 2, ctx=DummyContext()).startswith("# A Book, chapters 2-2 of 4")


def test_an_item_with_a_pdf_still_reads_the_pdf(library):
    assert read_pdf_mod._get_pdf_path("BOTH", DummyContext()) == (str(library.files["PDF1"]), "Both", False)


def test_a_broken_epub_says_so(library, tmp_path):
    (tmp_path / "book.epub").write_bytes(b"not a zip")
    with pytest.raises(PdfReadError) as err:
        read_pdf_text("EPUB1", 1, ctx=DummyContext())
    assert err.value.code == "epub_unreadable"


def _xhtml(body, head="<head><title>Book</title></head>", prolog='<?xml version="1.0" encoding="utf-8"?>'):
    return f'{prolog}<html xmlns="http://www.w3.org/1999/xhtml">{head}<body>{body}</body></html>'


def _epub_of(path, documents):
    """An EPUB of ``documents``: (manifest href, archive path, bytes) in spine order; a None href stays out of it."""
    spined = [href for href, _name, _doc in documents if href]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", _CONTAINER)
        manifest = "".join(f'<item id="d{i}" href="{href}" media-type="application/xhtml+xml"/>'
                           for i, href in enumerate(spined))
        spine = "".join(f'<itemref idref="d{i}"/>' for i in range(len(spined)))
        archive.writestr("OEBPS/content.opf",
                         '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                         f"<manifest>{manifest}</manifest><spine>{spine}</spine></package>")
        for _href, name, document in documents:
            archive.writestr(name, document)
    return str(path)


def test_spine_urls_heads_and_encodings(tmp_path):
    """Spine hrefs are URLs relative to the package; a document's prolog and head never reach the text."""
    documents = [  # (manifest href, archive path, document)
        ("Text%20One.xhtml", "OEBPS/Text One.xhtml", _xhtml("<p>One</p>").encode()),
        ("./two.xhtml", "OEBPS/two.xhtml", _xhtml(
            "<p>Two</p>", head="<head><title>Book</title></head >",
            prolog='<?xml version="1.0"?><!DOCTYPE html [<!ENTITY nbsp "&#160;">]>').encode()),
        ("../Shared/three.xhtml", "Shared/three.xhtml",
         b'<?xml version="1.0"?><h:html xmlns:h="http://www.w3.org/1999/xhtml">'
         b"<h:head><h:title>Book</h:title></h:head><h:body><h:p>Three</h:p></h:body></h:html>"),
        ("four.xhtml", "OEBPS/four.xhtml", _xhtml("<p>Four</p>", prolog='<?xml version="1.0" encoding="UTF-16"?>')
         .encode("utf-16")),
        ("five.xhtml", "OEBPS/five.xhtml", b"\xef\xbb\xbf" + _xhtml("<p>Five</p>").encode()),
    ]
    assert extract_epub(_epub_of(tmp_path / "urls.epub", documents)).pages == ("One", "Two", "Three", "Four", "Five")


def test_a_member_named_by_the_href_as_written_comes_first(tmp_path):
    documents = [("Lit%20One.xhtml", "OEBPS/Lit%20One.xhtml", _xhtml("<p>Literal</p>").encode()),
                 (None, "OEBPS/Lit One.xhtml", _xhtml("<p>Decoded</p>").encode())]
    assert extract_epub(_epub_of(tmp_path / "literal.epub", documents)).pages == ("Literal",)


def test_the_first_epub_on_disk_is_read(library):
    assert read_pdf_text("TWO_EPUBS", 2, ctx=DummyContext()).startswith("# Two EPUBs, chapters 2-2 of 4")


def test_an_epub_not_on_disk_says_so(library):
    with pytest.raises(PdfReadError) as err:
        read_pdf_text("NO_FILE", 1, ctx=DummyContext())
    assert err.value.code == "attachment_file_missing" and "GONE" in str(err.value)


def test_a_pdf_with_no_content_type_still_wins(library, monkeypatch):
    def download():
        raise LookupError("the PDF download path")

    monkeypatch.setattr(read_pdf_mod._client, "get_zotero_client", download)
    with pytest.raises(LookupError, match="PDF download"):
        read_pdf_mod._get_pdf_path("UNTYPED_PDF", DummyContext())


@pytest.mark.parametrize("end", [0, -1])
def test_find_with_only_a_bad_end(library, end):
    with pytest.raises(PdfReadError) as err:
        find_in_pdf("EPUB1", "dose", None, end, ctx=DummyContext())
    assert err.value.code == "invalid_page_range"


def test_find_in_chapters_with_no_text(library):
    with pytest.raises(PdfReadError) as err:
        find_in_pdf("EPUB1", "dose", 4, 4, ctx=DummyContext())
    assert err.value.code == "no_text_layer" and "EPUB chapters" in str(err.value)


def test_find_words_apart_names_chapters(library):
    assert "no exact phrase; chapters with all words" in format_find(
        find_in_pdf("EPUB1", "enough dose", ctx=DummyContext()))
