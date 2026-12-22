"""Attachment text extraction — the single place a file becomes text.

Every fulltext path in zotero-mcp funnels through here: the local-storage
reader (``local_db``), the Web API download path (``client``), the
semantic indexer, and ``zotero_read_pdf_pages``. Keeping one seam means
page provenance, OCR routing and engine choice are decided once instead of
drifting across three call sites.

PDFs are parsed by `pdf-inspector <https://github.com/firecrawl/pdf-inspector>`_,
a Rust parser with prebuilt wheels and no Python dependencies. It runs
in-process in roughly a tenth of a second for a journal article, emits
Markdown with real heading structure, and reports which pages carry no text
layer (:attr:`ExtractedDoc.needs_ocr`) — the routing signal an OCR backend
will consume later.

``ExtractedDoc.text`` joins pages with :data:`PAGE_SEPARATOR` so that
character offsets can always be mapped back to a page number. Do not
assemble page-joined text anywhere else.

A change here that changes the text a file gets must bump that kind's
:data:`EXTRACT_REVISION`, or files already in the semantic index keep their
old text.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import sys
import threading
import unicodedata
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

#: Form feed, inserted between pages of :attr:`ExtractedDoc.text`. Chunk
#: provenance in ``semantic_search`` counts these to recover a page number,
#: so the separator must never appear for any other reason.
PAGE_SEPARATOR = "\f"

_HTML_SUFFIXES = frozenset({".html", ".htm", ".xhtml"})

# Extensions / MIME types we can read as plain text. Used by
# :func:`is_extractable` to gate non-PDF/HTML attachments into the fulltext
# extractor. Binary formats (.docx, .pptx, .epub, video, etc.) are
# deliberately excluded — decoding those as text yields garbage, and we
# don't want it in the semantic index.
_TEXTUAL_SUFFIXES = frozenset({
    ".txt", ".vtt", ".srt", ".sbv", ".md", ".markdown", ".rst",
    ".csv", ".tsv", ".json", ".xml", ".log", ".text", ".yaml", ".yml",
})
_TEXTUAL_CONTENT_TYPES = frozenset({
    "text/plain", "text/vtt", "text/markdown", "text/csv",
    "text/tab-separated-values", "text/srt", "application/json",
    "application/xml", "text/xml", "application/yaml",
})

_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_MARKDOWN_CONTENT_TYPES = frozenset({"text/markdown", "text/x-markdown"})

#: Categories an attachment can be sorted into for ``attachment_priority``.
#: ``"other"`` is the catch-all rather than a category anything is labelled
#: with — see :func:`pick_by_priority`.
ATTACHMENT_CATEGORIES = ("pdf", "html", "markdown", "text", "other")

#: Priority applied when nothing is configured: PDF, then HTML snapshot, then
#: whatever else is readable. Listing only these three keeps the historical
#: behaviour exactly, because ``"other"`` sweeps up markdown and plain text
#: together and the larger file wins.
DEFAULT_ATTACHMENT_PRIORITY = ("pdf", "html", "other")

#: A filename stem that names a supplement rather than the article (#895):
#: "paper_SI", "SUPPL-2", "supplementary", "appendix", "paper.ESM1".
_SUPPLEMENT_STEM = re.compile(
    r"(?<![^\W_])(?:si|suppl?|supplement(?:al|ary|s)?|supporting|appendix|appendices|esm)(?:[_-]?\d+)?(?![^\W_])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedDoc:
    """Text extracted from one attachment file.

    ``pages`` is per-page for PDFs and a single entry for everything else,
    so ``page_count`` is 1 for non-paginated sources rather than 0.
    """

    #: Pages joined by :data:`PAGE_SEPARATOR`.
    text: str
    #: Per-page content, in the order requested.
    pages: tuple[str, ...]
    #: 0-indexed source page number for each entry in :attr:`pages`. Empty
    #: for non-paginated sources.
    page_numbers: tuple[int, ...]
    #: Pages in the source document, before any limit was applied.
    page_count: int
    #: Source kind: ``"pdf"``, ``"html"`` or ``"text"``.
    source: str
    #: 0-indexed pages with no usable text layer, per pdf-inspector's
    #: classifier. Always empty for non-PDF sources. An OCR backend routes
    #: on this; nothing reads it yet.
    needs_ocr: tuple[int, ...] = ()
    #: True when a ``max_pages`` limit dropped pages from the tail.
    truncated: bool = False

    def __bool__(self) -> bool:
        """An extraction that produced no text is falsy."""
        return bool(self.text.strip())


def _doc_from_pages(
    pages: list[str],
    *,
    page_count: int,
    source: str,
    page_numbers: tuple[int, ...] = (),
    needs_ocr: tuple[int, ...] = (),
    truncated: bool = False,
) -> ExtractedDoc:
    return ExtractedDoc(
        text=PAGE_SEPARATOR.join(pages),
        pages=tuple(pages),
        page_numbers=page_numbers,
        page_count=page_count,
        source=source,
        needs_ocr=needs_ocr,
        truncated=truncated,
    )


# Parse memo for interactive reads. pdf-inspector's Markdown pass costs about
# the same for one page as for the whole document (3.7-6 s on some 28-page
# papers, and it holds the GIL), so a model reading a paper in chunks would
# pay it on every call. Callers that opt in with ``reuse=True`` share one
# whole-document parse per file, keyed on path, mtime and size so an edited
# file is re-read. Bounded by entry count and by total characters, so a few
# thousand-page books cannot pin memory.
_MEMO_MAX_ENTRIES = 3
_MEMO_MAX_CHARS = 8_000_000

_ParseKey = tuple[str, int, int]
_parse_memo: OrderedDict[_ParseKey, ExtractedDoc] = OrderedDict()
_memo_lock = threading.Lock()
_parse_lock = threading.Lock()


def _parse_key(path: str) -> _ParseKey | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (path, st.st_mtime_ns, st.st_size)


def _memo_get(key: _ParseKey | None) -> ExtractedDoc | None:
    if key is None:
        return None
    with _memo_lock:
        doc = _parse_memo.get(key)
        if doc is not None:
            _parse_memo.move_to_end(key)
        return doc


def _memo_put(key: _ParseKey, doc: ExtractedDoc) -> None:
    if len(doc.text) > _MEMO_MAX_CHARS:
        return
    with _memo_lock:
        _parse_memo[key] = doc
        _parse_memo.move_to_end(key)
        while len(_parse_memo) > _MEMO_MAX_ENTRIES or (
            sum(len(d.text) for d in _parse_memo.values()) > _MEMO_MAX_CHARS
            and len(_parse_memo) > 1
        ):
            _parse_memo.popitem(last=False)


def _extract_pdf_reused(
    path: str, pages: list[int] | None, max_pages: int | None,
) -> ExtractedDoc | None:
    """Serve a page subset from the memoized whole-document parse.

    Returns ``None`` when the whole document cannot be parsed page by page
    (a parse error, or the whole-document text-layer fallback), so the caller
    runs its ordinary subset path and keeps its error and fallback behaviour.
    """
    key = _parse_key(path)
    whole = _memo_get(key)
    if whole is None and key is not None:
        with _parse_lock:
            whole = _memo_get(key)
            if whole is None:
                try:
                    whole = extract_pdf(path)
                except Exception:
                    return None
                # Kept even when it is not page by page (a scanner's text
                # layer): the next read then skips straight to the subset
                # path instead of parsing the whole file a second time.
                _memo_put(key, whole)
    if whole is None or whole.page_numbers != tuple(range(whole.page_count)):
        return None

    total = whole.page_count
    truncated = False
    if pages is not None:
        wanted = [p for p in pages if 0 <= p < total]
    elif max_pages is not None and max_pages > 0:
        wanted = list(range(min(max_pages, total)))
        truncated = len(wanted) < total
    else:
        return whole
    return _doc_from_pages(
        [whole.pages[p] for p in wanted],
        page_count=total,
        source="pdf",
        page_numbers=tuple(wanted),
        needs_ocr=tuple(p for p in wanted if p in whole.needs_ocr),
        truncated=truncated,
    )


#: Largest re-saved PDF kept for the calls that follow on the same file.
_REPAIR_MEMO_MAX_BYTES = 64 * 1024 * 1024
_repair_memo: dict[_ParseKey, bytes] = {}


def _repaired_pdf(path: str) -> bytes | None:
    """The PDF re-saved by PyMuPDF, for a file pdf-inspector cannot parse.

    pdf-inspector gives up with "Invalid PDF structure" on some damage that
    producers write into every file (#563), such as bytes before the header.
    Since 1.x it rebuilds a wrong ``startxref`` or a missing cross-reference
    table itself. PyMuPDF rebuilds the rest, so its copy of the file parses. None when PyMuPDF is not installed or cannot
    open the file either. The last copy is kept, since a read asks for the
    page count and then for the pages.
    """
    key = _parse_key(path)
    with _memo_lock:
        if key in _repair_memo:
            return _repair_memo[key]
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # PyMuPDF 1.24.2
        except ImportError:
            return None
    try:
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:
                return None
            data = pdf.tobytes(garbage=3, clean=True, deflate=True)
    except Exception as exc:
        logger.debug("PyMuPDF could not re-save %s: %s", path, exc)
        return None
    if key is not None and len(data) <= _REPAIR_MEMO_MAX_BYTES:
        with _memo_lock:
            _repair_memo.clear()
            _repair_memo[key] = data
    return data


#: The glyph names of 3B2 / Advent fonts (``AdvTimes``, ``AdvP5958``; journals
#: typeset around 1998 to 2008): ``C`` and the character's code in Adobe's
#: StandardEncoding, sometimes with a suffix (``C40._``).
_NUMBERED_GLYPH = re.compile(r"/C(\d{1,3})(?:\._)?")
#: Only these fonts are known to number their glyphs that way.
_NUMBERED_GLYPH_FONT = re.compile(r"/(?:[A-Z]{6}\+)?Adv")

#: StandardEncoding where it differs from ASCII, without the free-standing accents (193 to 207).
_STANDARD_ENCODING = {
    39: "\u2019", 96: "\u2018", 161: "\u00a1", 162: "\u00a2", 163: "\u00a3", 164: "\u2044", 165: "\u00a5", 166: "\u0192",
    167: "\u00a7", 168: "\u00a4", 169: "'", 170: "\u201c", 171: "\u00ab", 172: "\u2039", 173: "\u203a", 174: "fi",
    175: "fl", 177: "\u2013", 178: "\u2020", 179: "\u2021", 180: "\u00b7", 182: "\u00b6", 183: "\u2022", 184: "\u201a",
    185: "\u201e", 186: "\u201d", 187: "\u00bb", 188: "\u2026", 189: "\u2030", 191: "\u00bf", 208: "\u2014", 225: "\u00c6",
    227: "\u00aa", 232: "\u0141", 233: "\u00d8", 234: "\u0152", 235: "\u00ba", 241: "\u00e6", 245: "\u0131", 248: "\u0142",
    249: "\u00f8", 250: "\u0153", 251: "\u00df",
}

#: A font needs this many different letters among its numbered glyphs to be
#: mapped. The symbol fonts of the same family use the names for other signs
#: (``C35`` is not ``#`` there) and have at most four.
_NUMBERED_GLYPH_MIN_LETTERS = 8


def _numbered_glyph_map(differences: str) -> dict[int, str] | None:
    """Character code to text for a font whose glyphs are all named by number, else None."""
    mapping: dict[int, str] = {}
    code = 0
    for token in re.findall(r"/[^\s/\[\]]+|\d+", differences):
        if token[0] != "/":
            code = int(token)
            continue
        if token != "/.notdef":
            named = _NUMBERED_GLYPH.fullmatch(token)
            if named is None:
                return None
            if code > 255:
                return None
            number = int(named[1])
            mapping[code] = _STANDARD_ENCODING.get(number) or (chr(number) if 32 <= number < 127 else "\ufffd")
        code += 1
    letters = {char for char in mapping.values() if char.isascii() and char.isalpha()}
    return mapping if len(letters) >= _NUMBERED_GLYPH_MIN_LETTERS else None


def _to_unicode_cmap(mapping: dict[int, str]) -> bytes:
    entries = [f"<{code:02x}> <{text.encode('utf-16-be').hex()}>" for code, text in mapping.items()]
    blocks = [entries[start:start + 100] for start in range(0, len(entries), 100)]
    return "\n".join([
        "/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
        "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
        "1 begincodespacerange", "<00> <ff>", "endcodespacerange",
        *(line for block in blocks for line in (f"{len(block)} beginbfchar", *block, "endbfchar")),
        "endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end",
    ]).encode("ascii")


def _with_numbered_glyphs_mapped(path: str) -> bytes | None:
    """The PDF with a Unicode map added to each font that names its glyphs by number.

    Such a font has no map of its own, and neither pdf-inspector nor PyMuPDF
    reads the names: the page comes out as control characters. The names do
    carry the text, so with a map written from them both parsers read the
    page. None when the file has no such font, or PyMuPDF is not installed.
    """
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # PyMuPDF 1.24.2
        except ImportError:
            return None
    try:
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                return None
            mapped = 0
            for xref in range(1, pdf.xref_length()):
                if pdf.xref_get_key(xref, "Type")[1] != "/Font" or pdf.xref_get_key(xref, "ToUnicode")[0] != "null":
                    continue
                if not _NUMBERED_GLYPH_FONT.match(pdf.xref_get_key(xref, "BaseFont")[1]):
                    continue
                kind, encoding = pdf.xref_get_key(xref, "Encoding")
                if kind == "xref":
                    encoding = pdf.xref_object(int(encoding.split()[0]), compressed=True)
                differences = re.search(r"/Differences\s*\[(.*?)\]", encoding, re.DOTALL)
                mapping = differences and _numbered_glyph_map(differences[1])
                if not mapping:
                    continue
                cmap = pdf.get_new_xref()
                pdf.update_object(cmap, "<<>>")
                pdf.update_stream(cmap, _to_unicode_cmap(mapping))
                pdf.xref_set_key(xref, "ToUnicode", f"{cmap} 0 R")
                mapped += 1
            return pdf.tobytes() if mapped else None
    except Exception as exc:
        logger.debug("Could not map the numbered glyphs of %s: %s", path, exc)
        return None


def _read_numbered_glyphs(path: str, result, wanted: list[int] | None):
    """``(result, data)`` after a second read of a file whose fonts name their glyphs by number.

    ``data`` is the copy with the Unicode maps, for the recovery routes to
    read as well; None when the first read stands. A whole read has its fonts
    looked at only when pdf-inspector flagged a page, as it did in every such
    file measured. A read of some pages cannot tell whether another page is
    flagged, so it always looks: a page must read the same alone and in the
    whole.
    """
    if wanted is None and not any(page.needs_ocr for page in result.pages):
        return result, None
    data = _with_numbered_glyphs_mapped(path)
    if data is None:
        return result, None
    try:
        reread = _pdf_inspector().extract_pages_markdown_bytes(data, pages=wanted)
    except Exception as exc:
        logger.debug("pdf-inspector could not read the mapped copy of %s: %s", path, exc)
        return result, None
    if [page.page for page in reread.pages] != [page.page for page in result.pages]:
        return result, None
    return reread, data


def _inspect(function: str, path: str, **kwargs):
    """Call a pdf-inspector function on a file, or on PyMuPDF's repaired copy of it.

    The copy is only made when pdf-inspector rejects the file as it is, and
    the original error is raised when there is no copy or it fails too.
    """
    pdf_inspector = _pdf_inspector()
    try:
        return getattr(pdf_inspector, function)(path, **kwargs)
    except ValueError:
        repaired = _repaired_pdf(path)
        if repaired is None:
            raise
        try:
            result = getattr(pdf_inspector, function + "_bytes")(repaired, **kwargs)
        except Exception:
            result = None
        if result is None:
            raise
        logger.info("pdf-inspector could not parse %s as written; read PyMuPDF's re-saved copy", path)
        return result


def pdf_page_count(file_path: str | Path) -> int:
    """Return the number of pages in a PDF.

    Cheaper than a full extraction (pdf-inspector skips building the page
    content), so callers that need to validate a page range should use this
    rather than extracting and measuring.

    Raises:
        ImportError: pdf-inspector is not installed.
        ValueError: the file is missing, empty, or not a PDF.
    """
    memoized = _memo_get(_parse_key(str(file_path)))
    if memoized is not None:
        return memoized.page_count
    return _inspect("classify_pdf", str(file_path)).page_count


#: Visible words on a page above which it is not checked for a hidden OCR layer.
_OCR_RECOVERY_MAX_WORDS = 150

#: A page's hidden and visible layers are two transcriptions of one text when
#: both have at least this many words and they share this share of the larger
#: one. A download stamp or a heading echoed in the OCR shares less, and so do
#: a few stray hidden glyphs on a born-digital page: those pages keep both layers.
_DUPLICATE_LAYER_MIN_WORDS = 5
_DUPLICATE_LAYER_MIN_SHARE = 0.8

#: On a scan with no OCR layer, visible text of fewer words than this may be
#: only a download stamp (some 10-25 words): it is kept, and the page stays
#: flagged ``needs_ocr``.
_SCAN_STAMP_MAX_WORDS = 40


class _StillScanned(str):
    """Text recovered from a scan's visible layer that may not be the page: it keeps its ``needs_ocr`` flag."""

#: The plain text PyMuPDF reads from a page pdf-inspector flagged is used only
#: when it passes three tests, which reject the corrupt text layers measured on
#: an 860-PDF library sample (fonts whose codes come out as control characters:
#: glyph IDs, or Unicode shifted by 29; fonts shifted into letters and
#: punctuation, ``Q9/fB:F8X:OQf9(Y/``). They test the shape of the text, not
#: that it reads: a font shifted into letters only (``WKH TXLFN``) passes.
#:
#: - Letters (with their combining marks) make up at least half of its
#:   non-space characters, and control or unassigned characters at most 5 %.
#:   ``Cn`` depends on the running Python's Unicode version. Private-use
#:   characters (mostly Adobe small caps) count neither way, up to as many as
#:   the other characters.
#: - Half of the tokens that are not plain numbers are words: letters and
#:   marks, with punctuation only at the edges or single between two parts.
#: - It has at least 20 characters and three words.
_TEXT_LAYER_MIN_LETTER_SHARE = 0.5
_TEXT_LAYER_MAX_CONTROL_SHARE = 0.05
_TEXT_LAYER_MIN_CHARS = 20
_TEXT_LAYER_MIN_WORD_SHARE = 0.5
_TEXT_LAYER_MIN_WORDS = 3

#: Prose averages five or six characters a token. A font whose space glyph
#: maps to a control character reads, once a parser drops the controls, as
#: one long token a line (``6HFRQGWKHIRUPXODWLRQ``): no layer of either kind
#: is taken whose tokens average more than this.
_MAX_MEAN_TOKEN_CHARS = 15

#: The same fonts shift lowercase letters 29 code points down into capitals
#: (``WKH`` for ``the``), so the vowels a e i o u come out as D H L R X. A layer
#: whose cased letters are mostly capitals is taken for that cipher when those
#: five are frequent among the capitals and A E I O U rare. Measured: 0.38 to
#: 0.41 against 0.09 to 0.15 on the cipher pages; capitals that are text (SQL
#: tables, logic formulas) have 0.05 to 0.25 against 0.37 to 0.53. The shift
#: by 39 (``MA>`` for ``the``) puts a to f on ``: ; < = > ?``, so a tenth of its
#: words have one of those inside. The tests read only ASCII words, the
#: cipher's alphabet: other scripts, and text without spaces, are not judged.
#: Short cipher (under 50 letters) and lowercase substitutions still pass.
_MAX_CAPITAL_SHARE = 0.7
_MIN_INNER_PUNCTUATION_SHARE = 0.1
_MIN_CASED_LETTERS = 50
_MIN_SHIFTED_VOWEL_SHARE = 0.3
_MAX_VOWEL_SHARE = 0.2

_OCR_LAYER_NOTE = "*[Plain text from the PDF's OCR layer; layout and headings are not preserved.]*\n\n"
_TEXT_LAYER_NOTE = "*[Plain text from the PDF's text layer; layout and headings are not preserved.]*\n\n"

_NOT_APPLICABLE = object()

#: Characters that separate lines: NEL (U+0085) is one in the layers measured,
#: not a Windows-1252 ellipsis. No gate counts them as controls.
_LINE_BREAKS = "\n\r\f\v\x85"

# C1 control codes that are really Windows-1252 punctuation (0x92 is a right quote).
_C1_AS_WINDOWS_1252 = {}
for _byte in range(0x80, 0xA0):
    try:
        _C1_AS_WINDOWS_1252[chr(_byte)] = bytes([_byte]).decode("cp1252")
    except UnicodeDecodeError:
        pass


def _words(text: str) -> Counter:
    return Counter(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


@dataclass
class _Layers:
    """A page's visible and hidden (render mode 3) text, as words and as PyMuPDF reads them.

    The texts are None when this PyMuPDF does not tell the layers apart in its
    text output (before 1.25, ``char_flags``); the words then come from the
    glyph trace, which carries no spaces.
    """

    visible: Counter
    hidden: Counter
    visible_text: str | None = None
    hidden_text: str | None = None


def _page_layers(page) -> _Layers:
    traced, sizes = _traced_layers(page)
    # The text output costs far more than the glyph trace: read it only where
    # the layers could be duplicates, two with similar numbers of letters
    # (letters do not fuse, and OCR noise is mostly digits and punctuation).
    if not min(sizes) or min(sizes) < max(sizes) * _DUPLICATE_LAYER_MIN_SHARE * 0.75:
        return traced
    lines = {True: [], False: []}
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            parts = {True: [], False: []}
            for span in line["spans"]:
                if "char_flags" not in span:
                    return traced
                parts[bool(span["char_flags"] & 48)].append(span)  # filled or stroked
            for visible, spans in parts.items():
                if spans:
                    lines[visible].append(_join_spans(spans))
    return _Layers(
        visible=_words("\n".join(lines[True])),
        hidden=_words("\n".join(lines[False])),
        visible_text="\n".join(lines[True]),
        hidden_text="\n".join(lines[False]),
    )


def _join_spans(spans) -> str:
    """One line's spans as text, with a space where a gap separates two spans that carry none.

    A font change inside a word leaves no gap and joins; two words placed
    apart are kept apart, so neither the count nor the text fuses them.
    """
    text = spans[0]["text"]
    for before, after in zip(spans, spans[1:]):
        gap = after["bbox"][0] - before["bbox"][2]
        if gap > 0.15 * max(before["size"], after["size"], 1) and not (
            text[-1:].isspace() or after["text"][:1].isspace()
        ):
            text += " "
        text += after["text"]
    return text


def _traced_layers(page) -> tuple[_Layers, tuple[int, int]]:
    """The layers' words from the glyph trace, and how many letters each layer has.

    Clipping text (render mode 7) counts as visible here and as hidden in the
    text output; it is rare, and either way it is not a second transcription.
    """
    trace = page.get_texttrace()
    visible = _trace_text(span for span in trace if span["type"] != 3)
    hidden = _trace_text(span for span in trace if span["type"] == 3)
    return _Layers(visible=_words(visible), hidden=_words(hidden)), (
        sum(map(str.isalpha, visible)),
        sum(map(str.isalpha, hidden)),
    )


def _trace_text(spans) -> str:
    """The glyphs of ``spans`` in order, with a space where two glyphs are placed apart.

    A layer that places each word alone carries no space glyphs; without the
    gap its words would fuse into one, and a duplicate layer would go unseen.
    """
    parts: list[str] = []
    previous = None
    for span in spans:
        size = max(span.get("size") or 0, 1)
        for char in span["chars"]:
            bbox = char[3]
            if previous is not None and (
                bbox[0] - previous[2] > 0.15 * size or abs(bbox[3] - previous[3]) > 0.5 * size
            ):
                parts.append(" ")
            parts.append(chr(char[0]))
            previous = bbox
    return "".join(parts)


def _duplicate_layers(layers: _Layers) -> bool:
    """True when a page's hidden and visible layers are two transcriptions of one text."""
    hidden, visible = sum(layers.hidden.values()), sum(layers.visible.values())
    if min(hidden, visible) < _DUPLICATE_LAYER_MIN_WORDS:
        return False
    return sum((layers.hidden & layers.visible).values()) >= max(hidden, visible) * _DUPLICATE_LAYER_MIN_SHARE


def _one_layer(layers: _Layers) -> str | None:
    """One copy of a page whose two layers carry the same text: the visible one, else the OCR.

    None when this PyMuPDF cannot read the layers apart: the page then stays
    blank rather than doubled.
    """
    if layers.visible_text is not None and (text := _clean_text_layer(layers.visible_text)):
        return _TEXT_LAYER_NOTE + text
    if layers.hidden_text is not None and (text := _clean_ocr_layer(layers.hidden_text)):
        return _OCR_LAYER_NOTE + text
    return None


def _unify_line_breaks(text: str) -> str:
    return re.sub("\r\n|[\r\f\v\x85]", "\n", text)


#: Stray control characters an OCR layer may carry, per non-space character:
#: some scanners leave one to five in a 5 000-character page. A layer denser
#: than this is a font without a usable Unicode map. NUL counts apart, up to
#: 1 %: JSTOR writes one between the lines of its download stamp, as a separator.
_OCR_LAYER_MAX_CONTROL_SHARE = 0.002
_OCR_LAYER_MAX_NUL_SHARE = 0.01


def _is_control(char: str) -> bool:
    return unicodedata.category(char) == "Cc" and char not in _LINE_BREAKS and char != "\t"


def _replace_controls(text: str) -> str:
    """Line breaks unified; any other control becomes its Windows-1252 character or a space.

    A control is never deleted: it may stand for a space, and deleting it joins words.
    """
    return "".join(
        _C1_AS_WINDOWS_1252.get(char, " ") if _is_control(char) else char for char in _unify_line_breaks(text)
    )


def _reads_as_cipher(text: str) -> bool:
    """Text from a font whose codes are shifted: its ASCII words run together, or their capitals are shifted letters."""
    tokens = [token for token in text.split() if token.isascii() and not _is_number(token)]
    if len(tokens) >= _TEXT_LAYER_MIN_WORDS and sum(map(len, tokens)) > len(tokens) * _MAX_MEAN_TOKEN_CHARS:
        return True
    letters = "".join(tokens)
    capitals = [char for char in letters if char.isupper()]
    cased = len(capitals) + sum(map(str.islower, letters))
    if cased < _MIN_CASED_LETTERS or len(capitals) <= cased * _MAX_CAPITAL_SHARE:
        return False
    # A URL or path has a colon inside too; a cipher's "/" would be a shifted "V", rare.
    inner = sum(any(char in ":;<=>?" for char in token[1:-1]) for token in tokens if "/" not in token)
    if inner >= len(tokens) * _MIN_INNER_PUNCTUATION_SHARE:
        return True
    shifted = sum(char in "DHLRX" for char in capitals)
    vowels = sum(char in "AEIOU" for char in capitals)
    return shifted > len(capitals) * _MIN_SHIFTED_VOWEL_SHARE and vowels < len(capitals) * _MAX_VOWEL_SHARE


def _is_garbled(raw: str) -> bool:
    """A whole-document text no route may return: a cipher, or glyph numbers.

    Glyph numbers come out as control characters or, where the parser drops
    those, as what is left of them: punctuation with few letters, digits or
    mathematical signs.
    """
    visible = sum(1 for char in raw if not char.isspace())
    readable = sum(unicodedata.category(char)[0] in "LMN" or unicodedata.category(char) == "Sm" for char in raw)
    if readable < visible * _TEXT_LAYER_MIN_LETTER_SHARE:
        return True
    controls = sum(map(_is_control, raw)) + raw.count("\ufffd")
    return controls > visible * _TEXT_LAYER_MAX_CONTROL_SHARE or _reads_as_cipher(_replace_controls(raw))


def _clean_ocr_layer(raw: str) -> str | None:
    """An OCR layer's text, or None when it carries characters a sound layer lacks."""
    if _reads_as_cipher(_replace_controls(raw)):
        return None
    visible = sum(1 for char in raw if not char.isspace())
    nuls = raw.count("\x00")
    # A replacement character is a glyph without a Unicode map: it counts as a control.
    controls = sum(map(_is_control, raw)) - nuls + raw.count("�")
    if controls > visible * _OCR_LAYER_MAX_CONTROL_SHARE or nuls > visible * _OCR_LAYER_MAX_NUL_SHARE:
        return None
    return _replace_controls(raw).strip() or None


def _is_number(token: str) -> bool:
    """Mostly digits, the rest punctuation (``47``, ``246-247,``, ``3.14``, ``42%``): neither word nor garbage."""
    digits = sum(char.isdigit() for char in token)
    return digits * 2 >= len(token) and all(
        char.isdigit() or unicodedata.category(char)[0] in "PS" for char in token
    )


def _is_word(token: str) -> bool:
    core = token.strip("".join(ch for ch in set(token) if unicodedata.category(ch)[0] in "PS"))
    letters = 0
    previous_joiner = True  # no joiner at the start either
    for char in core:
        category = unicodedata.category(char)
        if category[0] == "L":
            letters += 1
            previous_joiner = False
        elif category[0] == "M":
            previous_joiner = False
        elif char in "-'’." and not previous_joiner:
            previous_joiner = True
        else:
            return False
    return letters >= 2


def _clean_text_layer(raw: str) -> str | None:
    """A flagged page's plain text, or None when it does not read as text.

    Controls are counted in the raw text, and words in the text they are
    replaced in (``it\\x92s`` is the word ``it’s``).
    """
    text = _replace_controls(raw)
    if _reads_as_cipher(text):
        return None
    tokens = [token for token in text.split() if not _is_number(token)]
    words = sum(map(_is_word, tokens))
    if words < _TEXT_LAYER_MIN_WORDS or words < len(tokens) * _TEXT_LAYER_MIN_WORD_SHARE:
        return None
    letters = controls = private = total = 0
    for char in raw:
        category = unicodedata.category(char)
        if char in " \t" or char in _LINE_BREAKS or category in ("Zs", "Zl", "Zp"):
            continue
        if category == "Co":
            private += 1
            continue
        total += 1
        if category[0] in "LM":
            letters += 1
        elif category in ("Cc", "Cn") or char == "�":
            controls += 1
    if (
        total < _TEXT_LAYER_MIN_CHARS
        or private > total
        or letters < total * _TEXT_LAYER_MIN_LETTER_SHARE
        or controls > total * _TEXT_LAYER_MAX_CONTROL_SHARE
    ):
        return None
    return text.strip() or None


class _MuPage:
    """A page as PyMuPDF reads it, for the recovery routes."""

    def __init__(self, page, pymupdf):
        self._page, self._pymupdf = page, pymupdf

    def layers(self) -> _Layers:
        return _page_layers(self._page)

    def is_scan(self, parsed) -> bool:
        """Images cover most of the page. Scanners also store a page as a few strips."""
        page, rect = self._page, self._page.rect
        area = rect.get_area()
        return bool(area) and sum(
            (self._pymupdf.Rect(image["bbox"]) & rect).get_area() for image in page.get_image_info()
        ) >= area * 0.8

    def plain(self) -> str:
        """Both layers together, as PyMuPDF reads a page (the hidden layer and the visible stamps)."""
        return self._page.get_text()


class _InspectorPage:
    """A page as pdf-inspector's positional pass reads it, where PyMuPDF is not installed.

    That pass reads a born-digital page's text and some scanners' hidden
    layers, but not every OCR layer (ocrmypdf's, for one), and gives no page
    size, so a scan is known only by pdf-inspector's own verdict.
    """

    def __init__(self, items):
        self._lines = {True: [], False: []}
        previous = None
        for item in _in_column_order([item for item in items if item.item_type == "text" and item.text]):
            visible = item.render_mode != 3
            if previous and previous[0] is visible and (item.text, item.x, item.y) == (
                previous[1].text, previous[1].x, previous[1].y
            ):
                # One string drawn twice in place in one layer (fill and stroke
                # for a bold look). Only the last item is compared, so a copy
                # in the other layer drawn in between leaves both visible draws.
                continue
            lines = self._lines[visible]
            size = max(item.font_size, previous[1].font_size, 1) if previous else 1
            new_line = (
                previous is None
                or previous[0] is not visible
                or abs(item.y - previous[1].y) > 0.5 * size
                or item.x < previous[1].x + previous[1].width - size  # reading order runs back: another line
                or item.x > previous[1].x + previous[1].width + 3 * size  # a gutter or a table cell apart
            )
            if new_line:
                lines.append(item.text)
            else:
                gap = item.x - (previous[1].x + previous[1].width)
                if gap > 0.15 * max(item.font_size, 1) and not (lines[-1][-1:].isspace() or item.text[:1].isspace()):
                    lines[-1] += " "
                lines[-1] += item.text
            previous = (visible, item)

    def layers(self) -> _Layers:
        visible, hidden = "\n".join(self._lines[True]), "\n".join(self._lines[False])
        return _Layers(visible=_words(visible), hidden=_words(hidden), visible_text=visible, hidden_text=hidden)

    def is_scan(self, parsed) -> bool:
        return getattr(parsed, "ocr_reason", None) == "scanned"

    def plain(self) -> str:
        return "\n".join(self._lines[True] + self._lines[False])


def _in_column_order(items: list) -> list:
    """Items of a two-column page with the left column first.

    Some producers (ABBYY) write each line across both columns; in their
    order the columns would interleave line by line. A page is taken for two
    columns when at least a third of its items end left of its middle and a
    third start right of it; an item across the middle (a title, a heading,
    a footer) ends the columns above it. Columns need a gutter between them, narrower than a
    column, and lines that fill them (half the column's width, as a rule), so
    a form or a table, whose cells are short and far apart, keeps its rows.
    """
    if not items:
        return items
    start, end = min(item.x for item in items), max(item.x + item.width for item in items)
    middle = (start + end) / 2
    left = [item for item in items if item.x + item.width <= middle]
    right = [item for item in items if item.x >= middle]
    if min(len(left), len(right)) * 3 < len(items):
        return items
    size = max(1, sorted(item.font_size for item in items)[len(items) // 2])
    left_end = max(item.x + item.width for item in left)
    gutter = min(item.x for item in right) - left_end
    widths = sorted(item.width for item in left)
    if not 0.5 * size <= gutter <= left_end - start or widths[len(widths) // 2] < 0.5 * (left_end - start):
        return items
    # An item across the middle (a title, a heading, a footer) closes the
    # columns above it: they come out first, left before right.
    ordered: list = []
    band: list = []
    for item in items:
        if item.x < middle < item.x + item.width:
            ordered += sorted(band, key=lambda i: i.x >= middle)  # stable: each column keeps its order
            ordered.append(item)
            band = []
        else:
            band.append(item)
    return ordered + sorted(band, key=lambda i: i.x >= middle)


#: A run of letters longer than nearly every word. pdf-inspector misses the
#: narrow word gaps of some typesetters (``thestrategythatproduces``); a page
#: with this many such runs is compared with PyMuPDF's reading, whatever its length.
_RUN_TOGETHER = re.compile(r"[A-Za-z]{25,}")
_RUN_TOGETHER_MIN_RUNS = 3
#: The page is taken from PyMuPDF when that finds this many times the words in
#: about the same letters (at least this share of them).
_RUN_TOGETHER_MIN_WORD_GAIN = 1.25
_RUN_TOGETHER_MIN_LETTER_SHARE = 0.9

#: A page is incomplete when PyMuPDF reads at least this many times the letters
#: and this many more words, and most of what pdf-inspector read is among them.
#: A publisher's footer of 50 to 70 words, which pdf-inspector leaves out, is
#: not worth a page's headings and tables. Where pdf-inspector read next to
#: nothing, a few words are enough, and the overlap is not asked for: what it
#: did read is then often pieces of words that PyMuPDF splits elsewhere.
_INCOMPLETE_MIN_LETTER_GAIN = 2
_INCOMPLETE_MIN_NEW_WORDS = 100
_INCOMPLETE_MIN_SHARED = 0.6
_NEXT_TO_NOTHING_LETTER_GAIN = 4
_NEXT_TO_NOTHING_MAX_READ = 60
_NEXT_TO_NOTHING_MIN_WORDS = 20
#: One layer must be this many times the size of the other to count as a different text.
_LAYERS_MIN_SIZE_RATIO = 2

#: What pdf-inspector's Markdown adds to a page's text (tags, link targets),
#: and URLs, which are long, and doubled in a Markdown link.
_MARKDOWN_EXTRAS = re.compile(r"</?(?:u|su[bp])>|\]\([^)\s]*\)|https?://[^\s\]]+")


def _runs_together(markdown: str) -> bool:
    return len(set(_RUN_TOGETHER.findall(_MARKDOWN_EXTRAS.sub(" ", markdown)))) >= _RUN_TOGETHER_MIN_RUNS


def _separates_runs(read: str, found: str) -> bool:
    """True when ``found`` has most of the runs in ``read`` as the same letters, in several words."""
    runs = {run.casefold() for run in _RUN_TOGETHER.findall(read)}
    # A long word hyphenated at a line end is one word, not a run with its spaces restored.
    text = re.sub(r"[-\u00ad\u2010]\s*\n\s*", "", unicodedata.normalize("NFKC", found).casefold())
    letters, whole = re.sub(r"[^a-z]", "", text), set(re.findall(r"[a-z]{25,}", text))
    return sum(run in letters and run not in whole for run in runs) * 2 >= len(runs)


def _letter_count(text: str) -> int:
    return sum(map(str.isalpha, text))


def _fuller_text(page, markdown: str, layers: _Layers) -> str | None:
    """PyMuPDF's plain text for a page pdf-inspector read without flagging, when it reads far more.

    Two losses go unflagged: words run together, and text left out (bitmap
    Type 3 fonts, or a hidden OCR layer over an image that does not fill the
    page). Markdown keeps the headings, so it stays wherever it is complete.
    Two layers of similar size may be one text misread, which would come out
    twice: such a page is left alone unless the layers are plain duplicates.
    """
    note = _TEXT_LAYER_NOTE
    if _duplicate_layers(layers):
        text = _one_layer(layers)
        if text and text.startswith(_OCR_LAYER_NOTE):
            note = _OCR_LAYER_NOTE
        text = text and text.removeprefix(_TEXT_LAYER_NOTE).removeprefix(_OCR_LAYER_NOTE)
    else:
        sizes = [sum(len(word) * count for word, count in layer.items()) for layer in (layers.visible, layers.hidden)]
        if min(sizes) * _LAYERS_MIN_SIZE_RATIO > max(sizes):
            return None
        smaller = min(sum(layers.visible.values()), sum(layers.hidden.values()))
        shared = sum((layers.visible & layers.hidden).values())
        if smaller > _NEXT_TO_NOTHING_MAX_READ and shared >= smaller * _DUPLICATE_LAYER_MIN_SHARE:
            return None  # one layer repeats the other and adds to it; a title read twice does no harm
        text = _clean_text_layer(page.plain())
    if not text:
        return None
    read, found = _MARKDOWN_EXTRAS.sub(" ", markdown), _MARKDOWN_EXTRAS.sub(" ", text)
    read_words, words = _words(read), _words(found)
    read_total, total = sum(read_words.values()), sum(words.values())
    read_letters, letters = _letter_count(read), _letter_count(found)
    separated = (
        _runs_together(markdown)
        and _separates_runs(read, found)
        and total >= _RUN_TOGETHER_MIN_WORD_GAIN * read_total
        and letters >= _RUN_TOGETHER_MIN_LETTER_SHARE * read_letters
    )
    if read_total <= _NEXT_TO_NOTHING_MAX_READ and letters >= _NEXT_TO_NOTHING_LETTER_GAIN * read_letters:
        completed = total >= _NEXT_TO_NOTHING_MIN_WORDS
    else:
        completed = (
            letters >= _INCOMPLETE_MIN_LETTER_GAIN * read_letters
            and total >= read_total + _INCOMPLETE_MIN_NEW_WORDS
            and sum((read_words & words).values()) >= _INCOMPLETE_MIN_SHARED * read_total
        )
    return note + text if separated or completed else None


def _recover_page(page, parsed, markdown: str) -> str | None:
    """Text for one page, or None to keep pdf-inspector's Markdown.

    A page pdf-inspector flagged goes through :func:`_recover_flagged_page`;
    one it did not flag is replaced only when PyMuPDF reads far more of it.
    """
    layers = page.layers()
    text = _recover_flagged_page(page, parsed, markdown, layers)
    if text is None and not getattr(parsed, "needs_ocr", False):
        text = _fuller_text(page, markdown, layers)
    return text


def _recover_flagged_page(page, parsed, markdown: str, layers: _Layers) -> str | None:
    """Text for one short page, or None to keep pdf-inspector's Markdown.

    Two routes, tried in order:

    - OCR layer: hidden (render mode 3) text on a scan, or on a page
      pdf-inspector itself calls an invisible text layer (it blanks those
      since 1.23).
    - Text layer: a page pdf-inspector flagged and left blank although it has
      a readable text layer (fonts it suspects of garbling, born-digital pages
      it takes for scans). Only for blank Markdown, so nothing it read is lost,
      and never after the OCR route rejected the page.

    A page whose two layers carry the same text gives one of them.
    """
    primary = _words(markdown)
    blank = not markdown.strip()
    if layers.hidden:
        result = _recover_ocr_layer(page, parsed, primary, layers)
        if result is not _NOT_APPLICABLE:
            return result
    if not (blank and getattr(parsed, "needs_ocr", False)):
        return None
    if not layers.hidden and getattr(parsed, "ocr_reason", None) == "invisible_text_layer":
        # pdf-inspector saw a hidden layer this backend cannot read: what is
        # left is the visible stamp, which would pass for the page.
        return None
    if _duplicate_layers(layers):
        return _one_layer(layers)
    text = _clean_text_layer(page.plain())
    if not text:
        return None
    if page.is_scan(parsed) and len(text.split()) < _SCAN_STAMP_MAX_WORDS:
        # A scan with no OCR layer: a few visible words may be only a
        # download stamp. Keep them, but the page stays flagged for OCR.
        return _StillScanned(_TEXT_LAYER_NOTE + text)
    return _TEXT_LAYER_NOTE + text


def _recover_ocr_layer(page, parsed, primary: Counter, layers: _Layers):
    hidden = layers.hidden
    if getattr(parsed, "ocr_reason", None) != "invisible_text_layer" and not page.is_scan(parsed):
        return _NOT_APPLICABLE
    if not (hidden - primary):
        return None
    # A second multiword transcription would duplicate a short body.
    # Preserve Markdown; a hidden layer of one word (in the glyph trace, an
    # unspaced or fragmented layer reads as one) is exempt.
    if 1 < sum(hidden.values()) <= sum(primary.values()):
        return None
    if _duplicate_layers(layers):
        text = _one_layer(layers)
    else:
        text = _clean_ocr_layer(page.plain())
        text = text and _OCR_LAYER_NOTE + text
    if not text or not (_words(text) - primary - _words(_OCR_LAYER_NOTE + _TEXT_LAYER_NOTE)):
        return None
    return text


#: Files already warned about pages left blank without PyMuPDF (bounded).
_warned_without_pymupdf: set[str] = set()


def _warn_pages_left_blank(path: str, needs_ocr: tuple[int, ...]) -> None:
    """Name, once per file, the pages a read without PyMuPDF leaves blank."""
    if not needs_ocr:
        return
    try:
        import pymupdf  # noqa: F401
        return
    except ImportError:
        try:
            import fitz  # noqa: F401
            return
        except ImportError:
            pass
    with _memo_lock:
        if path in _warned_without_pymupdf:
            return
        if len(_warned_without_pymupdf) > 1000:
            _warned_without_pymupdf.clear()
        _warned_without_pymupdf.add(path)
    from .utils import install_hint

    shown = ", ".join(str(number + 1) for number in needs_ocr[:10]) + (" …" if len(needs_ocr) > 10 else "")
    logger.warning(
        "%d page(s) of %s stay blank (pages %s): pdf-inspector flagged them for OCR and could not "
        "read them itself. PyMuPDF may read their text layer. %s",
        len(needs_ocr), path, shown, install_hint("pdf"),
    )


def _unclip_ocr_layer(pdf, number: int) -> None:
    """Lift the clip OCRmyPDF 17 puts on its own OCR layer, in the open document only.

    It draws the layer as a form named ``OCR-…`` and gives it the page's
    MediaBox as its ``BBox``, though the form is placed through a shift or a
    rotation. On a rotated page, or one whose MediaBox does not start at 0,
    the box then misses the text, and PyMuPDF rightly reads nothing there.
    Only a form with that signature, drawn by the page itself, is changed; the
    page still clips what lies outside it.
    """
    try:
        mediabox = pdf[number].mediabox
        for xref, name, invoker, *_ in pdf.get_page_xobjects(number):
            kind, value = pdf.xref_get_key(xref, "BBox")
            if invoker or not name.startswith("OCR-") or kind != "array":
                continue
            box = [float(side) for side in re.findall(r"-?\d*\.?\d+", value)]
            if len(box) == 4 and all(abs(a - b) < 0.01 for a, b in zip(box, mediabox)):
                pdf.xref_set_key(xref, "BBox", "[-100000 -100000 100000 100000]")
    except Exception as exc:
        logger.debug("Could not check the OCR layer of page %s: %s", number, exc)


def _recover_pages(
    path: str,
    parsed_pages,
    markdown_pages: list[str],
    data: bytes | None = None,
) -> tuple[list[str], set[int]]:
    """Recover text for pages that pdf-inspector left (nearly) empty or ran together.

    Short means under ``_OCR_RECOVERY_MAX_WORDS``: a scan's visible text is a
    download stamp, often with a running head and a footer. PyMuPDF reads
    the pages when it is installed; otherwise pdf-inspector's positional
    pass reads the pages it flagged and left blank, and a warning names the
    pages that stay blank. Each page number is decided once, so a page
    requested twice comes back the same both times. ``data`` is the copy the
    pages were parsed from, when it is not the file. Returns the pages and
    the page numbers recovered.
    """
    candidates = [
        index for index, text in enumerate(markdown_pages)
        if len(text.split()) < _OCR_RECOVERY_MAX_WORDS or _runs_together(text)
    ]
    if not candidates:
        return markdown_pages, set()
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # PyMuPDF 1.24.2
        except ImportError:
            return _recover_pages_without_pymupdf(path, parsed_pages, markdown_pages, candidates)

    out = list(markdown_pages)
    decided: dict[int, str | None] = {}
    try:
        with pymupdf.open(stream=data, filetype="pdf") if data else pymupdf.open(path) as pdf:
            for index in candidates:
                parsed = parsed_pages[index]
                number = parsed.page
                if number not in decided:
                    try:
                        _unclip_ocr_layer(pdf, number)
                        decided[number] = _recover_page(
                            _MuPage(pdf[number], pymupdf), parsed, markdown_pages[index]
                        )
                    except Exception as exc:
                        decided[number] = None
                        logger.warning("Text-layer recovery failed on page %s of %s: %s", number, path, exc)
                if decided[number] is not None:
                    out[index] = decided[number]
    except Exception as exc:
        logger.debug("Text-layer recovery unavailable for %s: %s", path, exc)
    return out, {number for number, text in decided.items() if text is not None and not isinstance(text, _StillScanned)}


def _recover_pages_without_pymupdf(path, parsed_pages, markdown_pages, candidates):
    flagged = [
        index for index in candidates
        if not markdown_pages[index].strip() and getattr(parsed_pages[index], "needs_ocr", False)
    ]
    if not flagged:
        return markdown_pages, set()
    out = list(markdown_pages)
    decided: dict[int, str | None] = {}
    numbers = sorted({parsed_pages[index].page for index in flagged})
    try:
        items = _inspect("extract_text_with_positions", path, pages=[number + 1 for number in numbers])
    except Exception as exc:
        logger.debug("Positional text unavailable for %s: %s", path, exc)
        items = []
    by_page: dict[int, list] = {}
    for item in items:
        by_page.setdefault(item.page - 1, []).append(item)
    for index in flagged:
        parsed = parsed_pages[index]
        number = parsed.page
        if number not in decided:
            try:
                decided[number] = _recover_page(_InspectorPage(by_page.get(number, ())), parsed, "")
            except Exception as exc:
                decided[number] = None
                logger.warning("Text-layer recovery failed on page %s of %s: %s", number, path, exc)
        if decided[number] is not None:
            out[index] = decided[number]
    return out, {number for number, text in decided.items() if text is not None and not isinstance(text, _StillScanned)}


def extract_pdf(
    file_path: str | Path,
    *,
    pages: list[int] | None = None,
    max_pages: int | None = None,
    reuse: bool = False,
) -> ExtractedDoc:
    """Extract Markdown from a PDF.

    Args:
        file_path: Path to the PDF.
        pages: Explicit 0-indexed pages to extract, in the order wanted.
            Out-of-range entries are dropped rather than returned as blank
            pages. Mutually exclusive with ``max_pages``.
        max_pages: Extract only the first N pages. ``None`` or a
            non-positive value means the whole document.
        reuse: Parse the whole document once and serve this and later
            requests for the same unchanged file from a small in-process
            memo. For interactive reads that revisit a file (page-range
            reads, ``zotero_get_item_fulltext``); leave it off for bulk
            indexing, which reads each file once and relies on the cap to
            skip pages.

    Raises:
        ImportError: pdf-inspector is not installed.
        ValueError: the file is missing, empty, or not a PDF.
    """
    if pages is not None and max_pages is not None:
        raise TypeError("pass either pages or max_pages, not both")

    if reuse and (pages is not None or max_pages is not None):
        reused = _extract_pdf_reused(str(file_path), pages, max_pages)
        if reused is not None:
            return reused

    pdf_inspector = _pdf_inspector()
    path = str(file_path)

    # Both limited modes need the true page count first: pdf-inspector
    # returns an empty page rather than an error for an out-of-range index,
    # which would otherwise pad the output and desynchronize page numbering.
    truncated = False
    if pages is not None:
        total = pdf_page_count(path)
        wanted = [p for p in pages if 0 <= p < total]
        if not wanted:
            return _doc_from_pages([], page_count=total, source="pdf")
    elif max_pages is not None and max_pages > 0:
        total = pdf_page_count(path)
        wanted = list(range(min(max_pages, total)))
        truncated = len(wanted) < total
    else:
        wanted = None
        total = None

    # The text-layer fallback is whole-document, so it can't stand in for an
    # explicit subset of pages; a max_pages head is capped proportionally.
    can_fall_back = pages is None or len(set(wanted)) == total

    try:
        result = _inspect("extract_pages_markdown", path, pages=wanted)
    except Exception as exc:
        # Some producers (Ghostscript / PDFCreator) emit content streams the
        # markdown pass rejects while the plain-text pass reads them (#611).
        fallback = can_fall_back and _text_layer_fallback(
            pdf_inspector, path, wanted=wanted, total=total, truncated=truncated,
        )
        if not fallback or _is_garbled(fallback.text):
            raise
        logger.info(
            "pdf-inspector markdown failed for %s (%s); used the text layer",
            path, exc,
        )
        return fallback

    if total is None:
        total = len(result.pages)

    result, data = _read_numbered_glyphs(path, result, wanted)
    page_numbers = tuple(page.page for page in result.pages)
    markdown_pages, recovered = _recover_pages(
        path,
        result.pages,
        [page.markdown or "" for page in result.pages],
        data,
    )

    # Scanner OCR layers (invisible text over a page image, as written by
    # Xerox/ABBYY devices) come back as empty markdown with needs_ocr on every
    # page, although the plain-text pass returns that layer (#611).
    if can_fall_back and result.pages and not any(markdown.strip() for markdown in markdown_pages):
        fallback = _text_layer_fallback(
            pdf_inspector, path, wanted=wanted, total=total, truncated=truncated,
        )
        # A cipher the page gates rejected must not come back this way.
        if fallback is not None and not _is_garbled(fallback.text):
            return fallback
    elif (
        pages is None
        and not truncated
        and not any(page.markdown and page.markdown.strip() for page in result.pages)
        and sum(not markdown.strip() for markdown in markdown_pages) * 2 > len(markdown_pages)
    ):
        # Every page was blank, recovery filled some of them, and most are
        # still blank (without PyMuPDF, pdf-inspector's positional pass reads
        # only some OCR layers). The whole-document text may read far more
        # (a Ghostscript book: 14 of 920 pages, 6 500 words against 91 000):
        # it wins when it reads more than twice the words, passes the same
        # test and holds four fifths of the distinct words the pages recovered (distinct,
        # so words the positional pass ran together cost once, not per use). Only for a read of the whole document with no page list, so a
        # capped or memoized read gives the same pages and a read of named
        # pages keeps them apart.
        recovered_text = _words(
            "\n".join(markdown.removeprefix(_TEXT_LAYER_NOTE).removeprefix(_OCR_LAYER_NOTE) for markdown in markdown_pages)
        )
        recovered_words = sum(recovered_text.values())
        fallback = _text_layer_fallback(
            pdf_inspector, path, wanted=wanted, total=total, truncated=truncated,
        )
        text = fallback and _clean_text_layer(fallback.text)
        if (
            text
            and len(text.split()) > 2 * recovered_words
            and len(recovered_text.keys() & _words(text).keys()) >= 0.8 * len(recovered_text)
        ):
            return _doc_from_pages([text], page_count=total, source="pdf", page_numbers=fallback.page_numbers)

    # Read page indices off the page objects rather than
    # ``pages_needing_ocr``: these stay absolute when a subset was
    # requested, so they remain comparable to ``page_numbers``.
    needs_ocr = tuple(page.page for page in result.pages if page.needs_ocr and page.page not in recovered)
    blank = {page.page for page, markdown in zip(result.pages, markdown_pages) if not markdown.strip()}
    _warn_pages_left_blank(path, tuple(sorted(set(needs_ocr) & blank)))
    return _doc_from_pages(
        markdown_pages,
        page_count=total,
        source="pdf",
        page_numbers=page_numbers,
        needs_ocr=needs_ocr,
        truncated=truncated,
    )


def _text_layer_fallback(
    pdf_inspector, path: str, *, wanted: list[int] | None,
    total: int | None, truncated: bool,
) -> ExtractedDoc | None:
    """Recover a PDF's text layer when the markdown pass yields nothing.

    pdf-inspector's ``extract_text`` is whole-document only (its per-page and
    positional APIs skip invisible text), so the result is one page attributed
    to the first page requested. Under a ``max_pages`` cap the text is cut to
    the same share of the document, so the indexer's limit still holds.
    Returns ``None`` when there is no text layer either.
    """
    try:
        text = pdf_inspector.extract_text(path) or ""
    except Exception:
        return None
    if not text.strip():
        return None
    # The separator must only ever mark page boundaries.
    text = text.replace(PAGE_SEPARATOR, "\n")
    if total is None:
        try:
            total = pdf_page_count(path)
        except Exception:
            total = 1
    if truncated and wanted and total:
        text = text[: len(text) * len(wanted) // total]
    first = wanted[0] if wanted else 0
    return _doc_from_pages(
        [text], page_count=total, source="pdf",
        page_numbers=(first,), truncated=truncated,
    )


def _read_text(file_path: str | Path) -> str:
    """Decode an attachment to text with uniform newlines.

    Newlines are normalized to ``\\n`` so every extraction path emits the
    same thing: pdf-inspector and markdownify already do, and without this a
    CRLF attachment would be the odd one out — putting ``\\r\\n`` into
    embeddings and quoted snippets on Windows but not elsewhere, for the
    same document.
    """
    raw = Path(file_path).read_bytes().decode("utf-8", errors="replace")
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def _inline_image_placeholder(alt: str) -> str:
    """What an embedded ``data:`` image becomes in the Markdown.

    Snapshots saved by the Zotero Connector inline every image as a
    ``data:`` URI, and markdownify copies each one into ``![alt](data:...)``
    verbatim. On one real snapshot that was 6.1M characters of base64 around
    33K characters of text, which no agent can read and no embedding model
    can use.

    A short marker keeps the fact that a figure was there (so an agent can
    say so, or open the PDF) for a few tokens. Brackets are removed from the
    alt text so the marker stays balanced when the image sits inside a link.
    """
    label = " ".join(alt.replace("[", " ").replace("]", " ").split())
    return f"[image: {label}]" if label else "[image]"


def _is_data_uri(value) -> bool:
    return isinstance(value, str) and value.lstrip()[:5].lower() == "data:"


def _html_converter():
    """A markdownify converter that drops embedded ``data:`` URIs.

    markdownify copies a URL into the Markdown from three elements: an
    image's ``src``, a video's ``poster`` or ``src`` (or its first
    ``<source>``), and a link's ``href``. Each is checked here.
    """
    from markdownify import MarkdownConverter

    class _SnapshotConverter(MarkdownConverter):
        def convert_img(self, el, text, parent_tags):
            if _is_data_uri(el.attrs.get("src")):
                return _inline_image_placeholder(el.attrs.get("alt") or "")
            return super().convert_img(el, text, parent_tags)

        def convert_video(self, el, text, parent_tags):
            for attr in ("poster", "src"):
                if _is_data_uri(el.attrs.get(attr)):
                    del el.attrs[attr]
            for source in el.find_all("source"):
                if _is_data_uri(source.attrs.get("src")):
                    source.decompose()
            return super().convert_video(el, text, parent_tags)

        def convert_a(self, el, text, parent_tags):
            if _is_data_uri(el.attrs.get("href")):
                return text
            return super().convert_a(el, text, parent_tags)

    return _SnapshotConverter(heading_style="ATX")


#: A run of four or more empty (or ``---``) table cells is layout scaffolding.
_EMPTY_CELL_RUN = re.compile(r"\|(?:[ \t]*\|){4,}")
_SEPARATOR_RUN = re.compile(r"\|(?: ?-{3,} ?\|){4,}")
#: A separator inside a line with other cells never occurs in a real table row.
_NESTED_SEPARATOR = re.compile(r"\|(?: ?-{3,} ?\|){2,}")


def _collapse_table_scaffolding(markdown: str) -> str:
    """Shorten the runs of empty table cells markdownify emits for layout tables.

    ``html.parser`` does not close an unterminated ``<td>``/``<tr>``, so a
    snapshot whose table omits those end tags (legal HTML) nests every row
    inside the previous one, and markdownify then prints, for each nested
    row, a blank header line and a ``| --- |`` line as wide as the whole
    table. On a 74-row statistics table that was 200K of ``|  |  |`` and
    ``| --- | --- |`` around 17K of data, with a single line of 125K
    characters.

    Only that scaffolding is shortened, so real tables keep their shape: a
    line of nothing but empty cells, a separator line under such a blank
    header, and a line that carries a separator in the middle of its cells.
    A header with text keeps its separator, and a data row keeps its empty
    cells. Every cell with text is kept.
    """
    out = []
    for line in markdown.split("\n"):
        if line.startswith("|"):
            stripped = line.rstrip()
            if _EMPTY_CELL_RUN.fullmatch(stripped):
                line = "|  |"
            elif _SEPARATOR_RUN.fullmatch(stripped):
                if out and out[-1] == "|  |":
                    line = "| --- |"
            elif _NESTED_SEPARATOR.search(line):
                line = _SEPARATOR_RUN.sub("| --- |", _EMPTY_CELL_RUN.sub("|  |", line))
            if line in ("|  |", "| --- |") and out and out[-1] == line:
                continue
        out.append(line)
    return "\n".join(out)
#: Recursion limit for a retry after a snapshot overflowed the default one.
#: markdownify recurses once or twice per nesting level, and html.parser does
#: not close unterminated tags, so a long page of ``<li>`` or ``<td>`` without
#: end tags nests hundreds of levels deep. 5000 covers DOM depths up to about
#: 2000; a page nested deeper than that is generated markup rather than text
#: and keeps failing over to the caller's fallback instead of ballooning (one
#: 3,830-level snapshot converts to 29M characters in 18 s and 1.5 GB).
_DEEP_RECURSION_LIMIT = 5000
#: Stack for the retry thread. CPython before 3.11 spends C stack on every
#: Python call and worker threads can have as little as 512 KB, so the retry
#: gets its own rather than risking a crash at the raised limit.
_DEEP_STACK_BYTES = 64 * 1024 * 1024
_deep_lock = threading.Lock()


def _convert_html(text: str) -> str:
    """Markdown for ``text``, retrying once with more stack for deep pages."""
    try:
        return _html_converter().convert(text)
    except RecursionError as first:
        result: dict[str, object] = {}

        def convert() -> None:
            try:
                result["text"] = _html_converter().convert(text)
            except BaseException as exc:  # handed back to the caller's thread
                result["error"] = exc

        # The recursion limit and the default thread stack size are both
        # process-wide, so one deep conversion at a time, restored afterwards.
        with _deep_lock:
            limit = sys.getrecursionlimit()
            stack = threading.stack_size()
            try:
                sys.setrecursionlimit(max(limit, _DEEP_RECURSION_LIMIT))
                try:
                    threading.stack_size(_DEEP_STACK_BYTES)
                    worker = threading.Thread(target=convert, daemon=True)
                    worker.start()
                except (RuntimeError, ValueError):
                    raise first from None
                finally:
                    threading.stack_size(stack)
                worker.join()
            finally:
                sys.setrecursionlimit(limit)
        if "error" in result:
            raise result["error"]  # type: ignore[misc]
        return result["text"]  # type: ignore[return-value]


def extract_html(file_path: str | Path) -> ExtractedDoc:
    """Convert an HTML snapshot to Markdown, without embedded image data."""
    markdown = _convert_html(_read_text(file_path)).strip()
    return _doc_from_pages(
        [_collapse_table_scaffolding(markdown)],
        page_count=1,
        source="html",
    )


def extract_text_file(file_path: str | Path) -> ExtractedDoc:
    """Read an already-textual attachment (.txt, .md, .vtt, ...)."""
    return _doc_from_pages([_read_text(file_path)], page_count=1, source="text")


def is_extractable(file_path: str | Path, ctype: str | None = None) -> bool:
    """Return True when :func:`extract_file` can get useful text out of a file.

    PDF and HTML have dedicated extractors and are reported separately by
    callers that bucket attachments by kind, so this covers only the plain
    text case: accept iff the MIME type or extension is on the textual
    allowlist, never an arbitrary binary.
    """
    normalized = (ctype or "").lower()
    if normalized.startswith("text/") or normalized in _TEXTUAL_CONTENT_TYPES:
        return True
    return Path(file_path).suffix.lower() in _TEXTUAL_SUFFIXES


def categorize_attachment(file_path: str | Path, ctype: str | None = None) -> str | None:
    """Sort an attachment into an :data:`ATTACHMENT_CATEGORIES` bucket.

    Returns ``None`` for anything we cannot read at all (a .docx, a video),
    so callers can drop it before priority is applied. Never returns
    ``"other"``: that is a catch-all in the priority list, not a label.
    Markdown is reported separately from plain text even though both are
    read the same way, because preferring a hand-converted Markdown copy
    over the original PDF is the whole point of configuring this (#378).
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    normalized = (ctype or "").lower().split(";")[0].strip()

    if normalized == "application/pdf" or suffix == ".pdf":
        return "pdf"
    if normalized.startswith("text/html") or suffix in _HTML_SUFFIXES:
        return "html"
    if normalized in _MARKDOWN_CONTENT_TYPES or suffix in _MARKDOWN_SUFFIXES:
        return "markdown"
    if is_extractable(path, ctype):
        return "text"
    return None


def normalize_attachment_priority(priority) -> tuple[str, ...]:
    """Validate a configured priority list, falling back where it is unusable.

    Unknown names are dropped with a warning rather than raising: a typo in
    a config file should cost the user that one entry, not every fulltext
    lookup. A list that ends up empty falls back to the default entirely.
    """
    if not priority:
        return DEFAULT_ATTACHMENT_PRIORITY
    if isinstance(priority, str):
        priority = [priority]

    cleaned: list[str] = []
    for entry in priority:
        name = str(entry).strip().lower()
        if name not in ATTACHMENT_CATEGORIES:
            logger.warning(
                "Ignoring unknown attachment_priority entry %r (expected one of %s)",
                entry, ", ".join(ATTACHMENT_CATEGORIES),
            )
            continue
        if name not in cleaned:
            cleaned.append(name)

    if not cleaned:
        logger.warning(
            "attachment_priority had no usable entries; using the default %s",
            list(DEFAULT_ATTACHMENT_PRIORITY),
        )
        return DEFAULT_ATTACHMENT_PRIORITY
    return tuple(cleaned)


def pick_by_priority(candidates, priority=DEFAULT_ATTACHMENT_PRIORITY, *, identity=None):
    """Choose one attachment from ``candidates`` by category priority.

    ``candidates`` is an iterable of ``(category, size, value)``. The first
    priority entry with any match wins, and within that bucket the largest
    ``size`` wins — for PDFs that reliably picks the body over a stub or a
    thumbnail. When ``identity(value)`` gives a ``(filename, attachment_key)``
    pair, a supplement-looking filename ranks below every other name first, so
    a large supplement no longer beats the article (#895), and the name and
    key break size ties. Returns the chosen ``value``, or ``None`` if nothing
    matched.

    ``"other"`` matches every category *not named elsewhere* in the list. So
    the default ``("pdf", "html", "other")`` sweeps markdown and plain text
    into one final bucket, while ``("markdown", "pdf", "html", "other")``
    pulls markdown out in front and leaves the rest to the sweep. A category
    that is neither named nor covered by an ``"other"`` entry is never
    chosen, which is how a caller opts out of a format entirely.
    """
    def rank(candidate):
        _, size, value = candidate
        filename, key = identity(value) if identity else ("", "")
        stem = Path(filename.replace("\\", "/")).stem
        return bool(_SUPPLEMENT_STEM.search(stem)), -size, filename.casefold(), filename, key

    candidates = list(candidates)
    if not candidates:
        return None
    named = {entry for entry in priority if entry != "other"}
    for entry in priority:
        if entry == "other":
            bucket = [c for c in candidates if c[0] not in named]
        else:
            bucket = [c for c in candidates if c[0] == entry]
        if bucket:
            return min(bucket, key=rank)[2]
    return None


def select_by_priority(candidates, priority=DEFAULT_ATTACHMENT_PRIORITY, sort_key=str):
    """Like :func:`pick_by_priority`, but return *every* match.

    The first priority entry with any candidate wins and all of that bucket's
    values come back (an item with two PDFs indexes both), ordered by
    ``sort_key`` so the result does not depend on input order. ``"other"``
    keeps its catch-all meaning. ``[]`` when nothing matched.
    """
    candidates = list(candidates)
    named = {entry for entry in priority if entry != "other"}
    for entry in priority:
        if entry == "other":
            bucket = [c for c in candidates if c[0] not in named]
        else:
            bucket = [c for c in candidates if c[0] == entry]
        if bucket:
            return sorted((c[2] for c in bucket), key=sort_key)
    return []


#: Category of an attachment row whose kind is not a readable one (an EPUB): only
#: ``"other"`` in a priority list can select it, and only through its text cache.
UNREADABLE_CATEGORY = "unreadable"


def row_category(path: str | None, ctype: str | None) -> str:
    """The category of an attachment row from what Zotero's database says, without touching the disk."""
    return categorize_attachment(path or "", ctype) or UNREADABLE_CATEGORY


def select_attachment_rows(rows, priority=DEFAULT_ATTACHMENT_PRIORITY) -> list[str]:
    """Keys of the attachments ``priority`` selects among database rows ``[key, path, content type]``.

    The choice ``select_by_priority`` makes among the files on disk, made
    among the rows instead, so a file that is out of reach (an unmounted
    drive, files kept on demand) is still counted. Sorted by key.
    """
    candidates = [(row_category(row[1], row[2]), 0, row[0]) for row in rows]
    return select_by_priority(candidates, priority)


#: Bump a kind's number whenever a change to this module changes the text files
#: of that kind get. The semantic index stores it with each record (in
#: :func:`extraction_fingerprint`) and reads a file again when it differs, so
#: a fix reaches files that are already indexed.
EXTRACT_REVISION = {"pdf": 2, "html": 1, "text": 1}


def _extraction_kind(path: str | Path) -> str:
    """``"pdf"``, ``"html"`` or ``"text"``: which parser :func:`extract_file` runs for ``path``."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in _HTML_SUFFIXES:
        return "html"
    return "text"


@functools.cache
def _dist_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "none"


@functools.lru_cache(maxsize=1)
def _pymupdf_version() -> str:
    """PyMuPDF's version if it imports (as the PDF path imports it), else ``"none"``."""
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # PyMuPDF 1.24.2
        except Exception:
            return "none"
    except Exception:
        # A broken install (a native library that fails to load) is no
        # PyMuPDF to the PDF path either; planning must not fail on it.
        return "none"
    return str(getattr(pymupdf, "VersionBind", None) or _dist_version("pymupdf"))


def extraction_fingerprint(path: str | Path, *, pdf_max_pages: int | None) -> str:
    """What decides the text :func:`extract_file` gives for ``path``, as one string.

    The parser kind, the versions of the libraries that parser uses, this
    module's :data:`EXTRACT_REVISION` for the kind and, for PDFs, the page cap. Two reads
    with the same fingerprint give the same text for the same bytes. Kept per
    kind, so a PDF library upgrade does not touch HTML or text files.
    """
    kind = _extraction_kind(path)
    if kind == "pdf":
        return (
            f"pdf;pdf-inspector={_dist_version('pdf-inspector')};pymupdf={_pymupdf_version()};"
            f"extract={EXTRACT_REVISION['pdf']};maxpages={pdf_max_pages}"
        )
    if kind == "html":
        return (
            f"html;markdownify={_dist_version('markdownify')};beautifulsoup4={_dist_version('beautifulsoup4')};"
            f"extract={EXTRACT_REVISION['html']}"
        )
    return f"text;extract={EXTRACT_REVISION['text']}"


def extract_file(
    file_path: str | Path,
    ctype: str | None = None,
    *,
    max_pages: int | None = None,
    reuse: bool = False,
) -> ExtractedDoc | None:
    """Extract text from an attachment, dispatching on extension.

    The tolerant entry point: unlike the per-format functions it logs and
    returns ``None`` instead of raising, because its callers are walking a
    library where any single unreadable attachment should be skipped rather
    than abort the batch.
    """
    path = Path(file_path)
    kind = _extraction_kind(path)
    try:
        if kind == "pdf":
            return extract_pdf(path, max_pages=max_pages, reuse=reuse)
        if kind == "html":
            return extract_html(path)
        return extract_text_file(path)
    except Exception as exc:
        logger.warning("Extraction failed for %s: %s", path.name, exc)
        return None


def _pdf_inspector():
    """Import pdf-inspector, with an actionable message when it's absent.

    It is a core dependency with prebuilt wheels for every platform we
    support, so a failure here means a broken install rather than a missing
    extra.
    """
    try:
        import pdf_inspector
    except ImportError as exc:  # pragma: no cover - depends on install state
        from .utils import install_hint

        raise ImportError(
            f"pdf-inspector is required for PDF text extraction. {install_hint()}"
        ) from exc
    return pdf_inspector
