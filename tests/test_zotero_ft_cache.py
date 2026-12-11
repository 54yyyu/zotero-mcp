"""Regression tests for #291: read .zotero-ft-cache; survive filename drift.

Local fulltext extraction used to depend entirely on ``itemAttachments.path``
matching a file on disk. If Zotero (or a sync tool, or a non-ASCII rename)
changed the on-disk filename, ``_resolve_attachment_path`` returned ``None``,
``_extract_fulltext_for_item`` returned ``None``, and the indexer marked the
item ``has_fulltext='failed'`` — which incremental updates then skip until
``--force-rebuild``.

Two fixes here:

- ``.zotero-ft-cache``: Zotero writes a plain-text already-extracted
  full-text cache next to each indexed PDF. Reading it skips our own
  extraction entirely and is immune to filename drift.
- Storage-dir scan fallback: when the recorded path doesn't resolve, look
  in the attachment's storage folder for a file whose extension matches
  the recorded content type.
"""

from pathlib import Path

from conftest import extracted_doc, skip_on_ci

from zotero_mcp.extract import DEFAULT_ATTACHMENT_PRIORITY, ExtractedDoc
from zotero_mcp.local_db import (
    ExtractionTarget,
    LocalZoteroReader,
    _should_prefer_zotero_cache,
    _word_share,
)


class _Reader(LocalZoteroReader):
    """LocalZoteroReader stub: no DB, attachments / storage dir injected."""

    def __init__(self, attachments, storage_dir: Path):
        self.db_path = "/dev/null"
        self._connection = None
        self.pdf_max_pages = 10
        self.attachment_priority = DEFAULT_ATTACHMENT_PRIORITY
        self._attachments = attachments
        self._storage_dir = storage_dir

    def _iter_parent_attachments(self, _parent_item_id: int):
        yield from self._attachments

    def _get_storage_dir(self) -> Path:
        return self._storage_dir


# ---------------------------------------------------------------------------
# .zotero-ft-cache as the fallback path
# ---------------------------------------------------------------------------


@skip_on_ci
def test_ft_cache_covers_an_attachment_whose_file_cannot_be_resolved(tmp_path):
    """The cache is keyed by attachment key, not filename, so it still answers
    when the recorded filename has drifted and no file is found on disk."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "ABCDEFGH"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text(
        "Full body text extracted by Zotero, including the conclusion."
    )
    # Recorded sqlite path points at a filename that no longer exists, and the
    # storage scan finds no PDF beside it either.
    reader = _Reader(
        attachments=[
            ("ABCDEFGH", "storage:original-filename-renamed.pdf", "application/pdf")
        ],
        storage_dir=storage,
    )

    def _boom(_path):
        raise AssertionError("nothing resolvable to extract — must not be called")

    reader._extract_doc_from_file = _boom  # type: ignore[assignment]

    result = reader._extract_fulltext_for_item(item_id=1)
    assert result is not None
    text, source = result
    assert "Full body text" in text
    assert source == "zotero-cache"


@skip_on_ci
def test_our_extraction_wins_over_the_ft_cache(tmp_path):
    """The cache is flat pdftotext with no headings and usually no page
    separators, so a file we can parse ourselves takes precedence."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "BOTHAVAIL"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text("flat cached text")
    pdf = attachment_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")

    reader = _Reader(
        attachments=[("BOTHAVAIL", "storage:paper.pdf", "application/pdf")],
        storage_dir=storage,
    )
    reader._resolve_attachment_path = lambda _k, _p: pdf  # type: ignore[assignment]
    reader._extract_doc_from_file = (  # type: ignore[assignment]
        lambda _path: extracted_doc("## Heading\n\nparsed markdown")
    )

    text, source = reader._extract_fulltext_for_item(item_id=1)
    assert source == "pdf"
    assert "parsed markdown" in text
    assert "flat cached text" not in text


@skip_on_ci
def test_ft_cache_rescues_a_file_that_fails_to_parse(tmp_path):
    """A resolvable but unparseable file must not shadow a usable cache."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "CORRUPTP"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text("cached text for a corrupt PDF")
    pdf = attachment_dir / "paper.pdf"
    pdf.write_bytes(b"not actually a pdf")

    reader = _Reader(
        attachments=[("CORRUPTP", "storage:paper.pdf", "application/pdf")],
        storage_dir=storage,
    )
    reader._resolve_attachment_path = lambda _k, _p: pdf  # type: ignore[assignment]
    # What extract_file does for an unreadable file: log and yield nothing.
    reader._extract_doc_from_file = lambda _path: None  # type: ignore[assignment]

    text, source = reader._extract_fulltext_for_item(item_id=1)
    assert source == "zotero-cache"
    assert "cached text for a corrupt PDF" in text


@skip_on_ci
def test_empty_zotero_ft_cache_is_skipped(tmp_path):
    """An empty .zotero-ft-cache file shouldn't masquerade as fulltext."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "EMPTYCAC"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text("")
    reader = _Reader(
        attachments=[("EMPTYCAC", "storage:p.pdf", "application/pdf")],
        storage_dir=storage,
    )
    # No PDF on disk and the cache is empty — must return None, not fake hits.
    assert reader._extract_fulltext_for_item(item_id=1) is None


# ---------------------------------------------------------------------------
# Storage-dir scan fallback
# ---------------------------------------------------------------------------


@skip_on_ci
def test_storage_scan_recovers_from_renamed_pdf(tmp_path):
    """If the recorded filename doesn't resolve but the storage folder
    contains a PDF, use it instead of failing the extraction (#291)."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "RENAMED1"
    attachment_dir.mkdir(parents=True)
    # The actual file has a different name than what sqlite recorded.
    on_disk = attachment_dir / "actual-filename.pdf"
    on_disk.write_bytes(b"%PDF-1.4 fake content")

    reader = _Reader(
        attachments=[
            ("RENAMED1", "storage:recorded-name-but-not-on-disk.pdf", "application/pdf")
        ],
        storage_dir=storage,
    )

    captured: dict[str, Path] = {}

    def _fake_extract(path):
        captured["path"] = path
        return extracted_doc("extracted via scan fallback")

    reader._extract_doc_from_file = _fake_extract  # type: ignore[assignment]

    text, source = reader._extract_fulltext_for_item(item_id=1)
    assert text == "extracted via scan fallback"
    assert source == "pdf"
    assert captured["path"] == on_disk


@skip_on_ci
def test_storage_scan_picks_largest_when_multiple_pdfs(tmp_path):
    storage = tmp_path / "storage"
    attachment_dir = storage / "MULTIPDF"
    attachment_dir.mkdir(parents=True)
    small = attachment_dir / "thumbnail.pdf"
    small.write_bytes(b"%PDF-tiny")
    big = attachment_dir / "body.pdf"
    big.write_bytes(b"%PDF-" + b"x" * 500)

    reader = _Reader(
        attachments=[("MULTIPDF", "storage:missing.pdf", "application/pdf")],
        storage_dir=storage,
    )
    chosen = reader._scan_storage_for_attachment("MULTIPDF", "application/pdf")
    assert chosen == big


@skip_on_ci
def test_storage_scan_no_match_returns_none(tmp_path):
    storage = tmp_path / "storage"
    attachment_dir = storage / "WRONGSUF"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / "metadata.json").write_text("{}")  # not a PDF
    reader = _Reader(
        attachments=[("WRONGSUF", "storage:missing.pdf", "application/pdf")],
        storage_dir=storage,
    )
    assert reader._scan_storage_for_attachment("WRONGSUF", "application/pdf") is None


@skip_on_ci
def test_extract_returns_none_when_neither_cache_nor_scan_helps(tmp_path):
    """Pure absence of both: cache missing AND scan finds nothing → None."""
    storage = tmp_path / "storage"
    storage.mkdir()
    reader = _Reader(
        attachments=[("ABSENT00", "storage:nope.pdf", "application/pdf")],
        storage_dir=storage,
    )
    assert reader._extract_fulltext_for_item(item_id=1) is None


# ---------------------------------------------------------------------------
# Quality fallback to .zotero-ft-cache for incomplete or garbled PDF parses (#932)
# ---------------------------------------------------------------------------


def _make_pdf_reader(
    tmp_path: Path,
    key: str,
    cache_text: str,
    parsed_doc: ExtractedDoc,
) -> _Reader:
    storage = tmp_path / "storage"
    attachment_dir = storage / key
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text(cache_text, encoding="utf-8")
    pdf = attachment_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    reader = _Reader(
        attachments=[(key, "storage:paper.pdf", "application/pdf")],
        storage_dir=storage,
    )
    reader._resolve_attachment_path = lambda _k, _p: pdf  # type: ignore[assignment]
    reader._extract_doc_from_file = lambda _path: parsed_doc  # type: ignore[assignment]
    return reader


def test_ft_cache_rescues_incomplete_pdf_parse(tmp_path):
    """When our PDF parse loses most of the document (e.g. form XObjects),
    prefer Zotero's complete .zotero-ft-cache (#932)."""
    full_cache = (
        "Introduction to experimental methods and statistical analysis in longitudinal "
        "studies across multiple cohorts and clinical settings. "
    ) * 30
    partial_parse = "Running Header 2010 Journal of Science. Downloaded from publisher."
    reader = _make_pdf_reader(
        tmp_path,
        "PARTIAL1",
        full_cache,
        extracted_doc(partial_parse),
    )

    extraction = reader.extract_fulltext_detailed(item_id=1)
    assert extraction is not None
    assert extraction.source == "zotero-cache"
    assert extraction.text == full_cache
    assert extraction.page_count is None
    assert extraction.truncated is False


def test_ft_cache_rescues_garbled_pdf_parse(tmp_path):
    """When embedded font encoding produces garbled symbols while Zotero's
    cache is readable prose, prefer the cache even if lengths are similar (#932)."""
    garbled_parse = " ".join(["!@#$", "x1y2", "%%^&", "a?b!", "0912", "(#*)"] * 25)
    clean_cache = (
        "Readable academic text extracted cleanly by Zotero with real English words "
        "describing methodology results and discussion. "
    ) * 8
    reader = _make_pdf_reader(
        tmp_path,
        "GARBLED1",
        clean_cache,
        extracted_doc(garbled_parse),
    )

    extraction = reader.extract_fulltext_detailed(item_id=1)
    assert extraction is not None
    assert extraction.source == "zotero-cache"
    assert extraction.text == clean_cache


def test_both_garbled_keeps_parsed_pdf(tmp_path):
    """If both the parse and Zotero's cache are garbled (bad PDF text layer),
    do not switch to the cache."""
    garbled_parse = " ".join(["!@#$", "x1y2", "%%^&", "0912"] * 20)
    garbled_cache = " ".join(["$#@!", "z9q8", "^&%%", "3456"] * 20)
    reader = _make_pdf_reader(
        tmp_path,
        "BOTHBAD1",
        garbled_cache,
        extracted_doc(garbled_parse),
    )

    extraction = reader.extract_fulltext_detailed(item_id=1)
    assert extraction is not None
    assert extraction.source == "pdf"
    assert extraction.text == garbled_parse


def test_page_capped_pdf_is_not_overridden_by_length_ratio(tmp_path):
    """A page-capped read (truncated=True) is intentionally shorter than Zotero's
    full-book cache and must keep its parsed text and truncation metadata (#448)."""
    full_book_cache = (
        "Chapter prose discussing historical institutions and economic outcomes. "
    ) * 100
    first_ten_pages = (
        "## Chapter 1\n\nChapter prose discussing historical institutions and economic outcomes. "
    ) * 10
    capped_doc = ExtractedDoc(
        text=first_ten_pages,
        pages=(first_ten_pages,),
        page_numbers=(0,),
        page_count=400,
        source="pdf",
        truncated=True,
    )
    reader = _make_pdf_reader(tmp_path, "CAPPED01", full_book_cache, capped_doc)

    extraction = reader.extract_fulltext_detailed(item_id=1)
    assert extraction is not None
    assert extraction.source == "pdf"
    assert extraction.text == first_ten_pages
    assert extraction.page_count == 400
    assert extraction.truncated is True


def test_clean_short_parse_does_not_downgrade_to_garbled_cache():
    """Never replace a shorter clean parse with a longer garbled cache."""
    clean_short = "Abstract and concise summary of experimental results in this study."
    garbled_long = " ".join(["!@#$", "x1y2", "%%^&", "0912"] * 80)
    assert _should_prefer_zotero_cache(clean_short, garbled_long) is False


def test_word_share_handles_cjk_and_garbled_text():
    cjk = "深度学习模型在自然语言处理任务中取得了显著进展，实验验证了该方法的有效性。"
    assert _word_share(cjk) >= 0.7
    garbled = "!@# $%^ 123 456 x1y2 a?b! *&^ %"
    assert _word_share(garbled) < 0.5


def test_non_pdf_attachment_does_not_compare_against_ft_cache(tmp_path):
    """Only PDF parses are compared against .zotero-ft-cache."""
    storage = tmp_path / "storage"
    attachment_dir = storage / "HTMLATT1"
    attachment_dir.mkdir(parents=True)
    (attachment_dir / ".zotero-ft-cache").write_text("very long cached text " * 100)
    html = attachment_dir / "snapshot.html"
    html.write_text("<html><body>short page</body></html>", encoding="utf-8")

    reader = _Reader(
        attachments=[("HTMLATT1", "storage:snapshot.html", "text/html")],
        storage_dir=storage,
    )
    reader._resolve_attachment_path = lambda _k, _p: html  # type: ignore[assignment]
    reader._extract_doc_from_file = lambda _p: extracted_doc("short page", source="html")  # type: ignore[assignment]

    extraction = reader.extract_fulltext_detailed(item_id=1)
    assert extraction is not None
    assert extraction.source == "html"
    assert extraction.text == "short page"


def test_parallel_extraction_matches_sequential_on_incomplete_pdf(tmp_path, monkeypatch):
    """Multicore extraction applies the same #932 cache fallback as sequential extraction."""
    from concurrent.futures import Future

    from zotero_mcp import local_db as local_db_mod

    storage = tmp_path / "storage"
    attachment_dir = storage / "PARA0001"
    attachment_dir.mkdir(parents=True)
    full_cache = (
        "Complete Zotero cached text for the article with methodology and results. "
    ) * 20
    (attachment_dir / ".zotero-ft-cache").write_text(full_cache, encoding="utf-8")
    pdf = attachment_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")

    class _InlinePool:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False):
            return None

        def submit(self, _fn, _path, _max_pages):
            fut: Future = Future()
            fut.set_result(("Running header only.", False))
            return fut

    monkeypatch.setattr(local_db_mod, "ProcessPoolExecutor", _InlinePool)

    reader = _Reader(
        attachments=[("PARA0001", "storage:paper.pdf", "application/pdf")],
        storage_dir=storage,
    )
    reader.extraction_workers = 2
    reader.fulltext_cache_enabled = False
    reader._resolve_attachment_path = lambda _k, _p: pdf  # type: ignore[assignment]

    target = ExtractionTarget(
        key="PARA0001",
        path=pdf,
        content_type="application/pdf",
        category="pdf",
        file_stamp="1:16",
        size=16,
    )
    got_targets = dict(reader.extract_targets([target]))
    assert got_targets["PARA0001"] == (full_cache, "zotero-cache")

    got_items = dict(reader.extract_fulltext_for_items([(1, "ITEM1")]))
    assert got_items[1] == (full_cache, "zotero-cache")


def test_extract_target_prefers_ft_cache_for_incomplete_pdf_and_keeps_capped(tmp_path):
    """0.18 indexing calls ``extract_targets`` / ``_extract_target``: an incomplete
    28-char parse next to a 3,000-char cache must fall back to ``zotero-cache``,
    while a page-capped parse (truncated=True) stays ``pdf`` (#932)."""
    storage = tmp_path / "storage"
    full_cache = (
        "Complete academic manuscript extracted cleanly by Zotero with methods, "
        "experiments, tables, and conclusions. "
    ) * 30  # ~3,300 chars

    # Case 1: incomplete 28-char parse next to ~3,300-char cache -> zotero-cache
    short_dir = storage / "SHORT001"
    short_dir.mkdir(parents=True)
    (short_dir / ".zotero-ft-cache").write_text(full_cache, encoding="utf-8")
    short_pdf = short_dir / "paper.pdf"
    short_pdf.write_bytes(b"%PDF-1.4 stand-in")

    reader = _Reader(attachments=[], storage_dir=storage)
    reader.extraction_workers = 1
    reader.fulltext_cache_enabled = False
    reader._extract_doc_from_file = (  # type: ignore[assignment]
        lambda _p: extracted_doc("Running header, page 1 only.")
    )
    short_target = ExtractionTarget(
        key="SHORT001",
        path=short_pdf,
        content_type="application/pdf",
        category="pdf",
        file_stamp="1:16",
        size=16,
    )
    got = dict(reader.extract_targets([short_target]))
    assert got["SHORT001"] == (full_cache, "zotero-cache")

    # Case 2: page-capped read (truncated=True) stays pdf
    cap_dir = storage / "CAP00001"
    cap_dir.mkdir(parents=True)
    (cap_dir / ".zotero-ft-cache").write_text(full_cache, encoding="utf-8")
    cap_pdf = cap_dir / "book.pdf"
    cap_pdf.write_bytes(b"%PDF-1.4 stand-in")
    first_pages = "Chapter 1 prose discussing methods and experiments. " * 10
    reader._extract_doc_from_file = (  # type: ignore[assignment]
        lambda _p: ExtractedDoc(
            text=first_pages,
            pages=(first_pages,),
            page_numbers=(0,),
            page_count=300,
            source="pdf",
            truncated=True,
        )
    )
    cap_target = ExtractionTarget(
        key="CAP00001",
        path=cap_pdf,
        content_type="application/pdf",
        category="pdf",
        file_stamp="1:16",
        size=16,
    )
    got_cap = dict(reader.extract_targets([cap_target]))
    assert got_cap["CAP00001"] == (first_pages, "pdf")


def test_quality_fallback_through_extract_targets_clears_parser_extractor_stamp(
    tmp_path, monkeypatch
):
    """End-to-end #927 check: when ``_extract_target`` falls back to Zotero's
    ``.zotero-ft-cache`` on an incomplete PDF parse, the indexed attachment
    record must NOT carry the PDF parser's fingerprint (``extractor`` is None)
    and records the ``|cache`` stand-in marker so a future parser upgrade retries."""
    import sys

    import pytest

    if sys.version_info >= (3, 14):
        pytest.skip("chromadb needs pydantic v1 paths on 3.14+")

    from test_item_keyed_local_scan import Item
    from test_rekeyed_index_updates import ATT, ITEM, NAME, Reader, World

    from zotero_mcp import fulltext_cache, semantic_search

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)

    storage = tmp_path / "storage"
    att_dir = storage / ATT
    att_dir.mkdir(parents=True)
    full_cache = (
        "Complete article text from Zotero full-text cache covering methods, "
        "datasets, and empirical results. "
    ) * 30
    (att_dir / ".zotero-ft-cache").write_text(full_cache, encoding="utf-8")
    pdf = att_dir / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    st = pdf.stat()
    stamp = f"{st.st_mtime_ns}:{st.st_size}"

    target = ExtractionTarget(
        key=ATT,
        path=pdf,
        content_type="application/pdf",
        category="pdf",
        file_stamp=stamp,
        size=st.st_size,
    )

    real_reader = _Reader(attachments=[], storage_dir=storage)
    real_reader.extraction_workers = 1
    real_reader.fulltext_cache_enabled = False
    real_reader._extract_doc_from_file = (  # type: ignore[assignment]
        lambda _p: extracted_doc("Running header, page 1 only.")
    )

    class _ScanReader(Reader):
        def extraction_fingerprint(self, _path):
            return "pdf;parser=1"

        def extract_targets(self, targets):
            return real_reader.extract_targets(targets)

    world = World(monkeypatch, tmp_path)
    scan_reader = _ScanReader(
        [Item(ITEM, 1)],
        targets={1: [target]},
        dates={ATT: "2024-01-01 00:00:00"},
        rows={1: [[ATT, "storage:paper.pdf", "application/pdf"]]},
    )
    world.update(scan_reader)

    assert world.embedded
    assert any("empirical results" in t for t in world.embedded)
    meta = world.stored(NAME)[ATT][0]
    assert meta.get("extractor") is None
    assert fulltext_cache.known_failures(world.config)[ATT] == f"{stamp}|pdf;parser=1|cache"
