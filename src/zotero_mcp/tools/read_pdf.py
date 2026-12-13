"""Tool for reading specific page ranges from PDF attachments."""

import os
import re
import tempfile
import unicodedata
from contextlib import contextmanager
from typing import Literal

from zotero_mcp import client as _client
from zotero_mcp import library as _library
from zotero_mcp import utils as _utils
from zotero_mcp._app import mcp
from zotero_mcp._context import Context, ToolError
from zotero_mcp.config import load_config
from zotero_mcp.extract import _read_text, categorize_attachment, extract_epub, extract_pdf, pdf_page_count
from zotero_mcp.tools import _helpers

_TMPDIR_PREFIX = "zotero_pdf_"


class PdfReadError(ToolError):
    """A page read that did not produce pages.

    This tool used to *return* its failures as prose -- "No PDF attachment
    found for item: ...", "Could not read PDF for item ...". A return value is
    indistinguishable from content, so every caller treated a failed read as a
    successful one: ``zotero-cli --json read`` wrapped the message in an
    ``ok: true`` envelope and exited 0, and the MCP tool answered with
    ``isError: false``. A pipeline consuming either could not tell "here are
    the pages" from "there are no pages" without parsing English.

    Raising fixes both surfaces at once, because both already know how to
    report an exception: FastMCP marks the tool result as an error, and
    ``cli_standalone.main`` turns it into an ``ok: false`` envelope with a
    nonzero exit code. Neither needed a change.

    Subclasses ``ToolError`` so FastMCP treats it as a tool error rather than
    an internal crash, and carries ``code`` so the envelope's ``error.code``
    is a stable value a caller can branch on instead of the class name.
    """

    def __init__(self, message: str, code: str = "pdf_read_failed"):
        super().__init__(message)
        self.code = code


def _cleanup_path(file_path: str) -> None:
    """Remove a PDF this module downloaded, along with the directory it made.

    Deletes the file's *parent directory*, so it must only ever be handed a
    path inside a directory this module created with ``mkdtemp``. Two things
    are checked before removing anything, both of which have bitten:

    - The directory's name must carry our ``zotero_pdf_`` prefix. A bare
      "is it under the temp dir" test is not enough: on Linux
      ``gettempdir()`` is ``/tmp``, so a path like ``/tmp/paper.pdf`` has
      ``/tmp`` as its parent and passes that test, and the call then wipes
      the entire system temp directory. (This is not hypothetical; a test
      stub returning ``/tmp/test.pdf`` did exactly that on CI, which
      presented as unrelated tests failing with FileNotFoundError on
      pytest's own temp root.) macOS hides the bug, because there
      ``gettempdir()`` is under ``/var/folders`` and the prefix never
      matches ``/tmp``.
    - The directory must still be a strict subdirectory of the temp root, so
      the root itself can never be the target.

    A file resolved out of the user's Zotero storage must never be passed
    here: deleting its parent takes the user's own copy of the PDF with it.
    """
    try:
        parent = os.path.dirname(os.path.abspath(file_path))
        temp_root = os.path.abspath(tempfile.gettempdir())
        if not os.path.isdir(parent):
            return
        if os.path.samefile(parent, temp_root):
            return
        if os.path.commonpath([parent, temp_root]) != temp_root:
            return
        if not os.path.basename(parent).startswith(_TMPDIR_PREFIX):
            return
        import shutil

        shutil.rmtree(parent, ignore_errors=True)
    except Exception:
        pass


def _get_pdf_path(item_key: str, ctx: Context) -> tuple[str, str, bool] | None:
    """Resolve a PDF attachment and return ``(file_path, title, is_temp)``.

    Tries local storage first (via LocalZoteroReader), then downloads via API.
    Returns None if no PDF attachment is found; raises
    ``attachment_file_missing`` when one is found but its file cannot be fetched.

    ``is_temp`` says whether the caller owns the file. It is True only for a
    file downloaded into a directory this function created, which the caller
    must clean up. It is False for a file resolved out of the user's Zotero
    storage, which must be left alone: those paths point into the real
    library, and deleting one takes the user's copy of the PDF with it.

    Raises ``_TextAttachment`` when the key names a Markdown, plain-text or
    EPUB attachment, so the item is looked up once for either kind of file,
    and when an item in local storage has an EPUB and no PDF.
    """
    item = _library.get_library_backend().get_item(item_key)
    text = _text_attachment(item_key, item)
    if text:
        raise _TextAttachment(item_key, *text)

    # Try local storage first (persists on disk — no cleanup needed)
    book = missing_epub = None
    try:
        from zotero_mcp.local_db import LocalZoteroReader

        if _utils.is_local_mode():
            with LocalZoteroReader(db_path=load_config().resolve_zotero_db_path()) as reader:
                # The key may name the PDF attachment itself. Attachments have
                # no children, so the parent scan below comes up empty and we
                # would wrongly report "No PDF attachment found" (#372).
                attachment = reader.get_attachment_by_key(item_key)
                if attachment and "pdf" in (attachment["content_type"] or "").lower():
                    resolved = reader.resolve_attachment_file(item_key)
                    if resolved:
                        return str(resolved), attachment["title"] or item_key, False

                local_item = reader.get_item_by_key(item_key)
                if local_item:
                    attachments = list(reader._iter_parent_attachments(local_item.item_id))
                    for att_key, _path, ctype in attachments:
                        if ctype == "application/pdf":
                            resolved = reader.resolve_attachment_file(att_key)
                            if resolved:
                                return str(resolved), local_item.title or item_key, False
                    # A book often has only an EPUB. An item that also has a PDF, even
                    # one with no content type or not on disk, still reads the PDF.
                    if not any(ctype == "application/pdf" or (path or "").lower().endswith(".pdf")
                               for _key, path, ctype in attachments):
                        epubs = [key for key, path, ctype in attachments if _is_epub(path or "", ctype)]
                        found = next(filter(None, map(reader.resolve_attachment_file, epubs)), None)
                        if found:
                            book = str(found), local_item.title or item_key
                        elif epubs:
                            missing_epub = epubs[0]
    except Exception:
        pass
    if book:
        raise _TextAttachment(item_key, *book, epub=True)
    if missing_epub:
        raise PdfReadError(f"EPUB attachment {missing_epub} of {item_key} could not be resolved to a file on disk.",
                           code="attachment_file_missing")

    # Fallback: resolve via the multi-source downloader (local -> WebDAV ->
    # Zotero cloud) so WebDAV-backed attachments work, not just cloud storage.
    # PDF only: this tool renders page ranges, so a markdown-first
    # attachment_priority must not hand it a file it cannot paginate.
    # Everything below is the download fallback, reached only when the file
    # is not in local storage. The API client is built here so a PDF already
    # on disk never needs one.
    zot = _client.get_zotero_client()
    attachment = _client.get_attachment_details(zot, item, priority=("pdf",))
    if not attachment:
        return None

    pdf_extensions = {".pdf", ".PDF"}
    filename = attachment.filename or f"{attachment.key}.pdf"
    if not any(filename.endswith(ext) for ext in pdf_extensions):
        content_type = attachment.content_type or ""
        if "pdf" not in content_type.lower():
            return None

    tmpdir = tempfile.mkdtemp(prefix="zotero_pdf_")
    probe = os.path.join(tmpdir, os.path.basename(filename))
    try:
        download = _client.download_attachment_file(
            attachment.key,
            tmpdir,
            os.path.basename(filename),
            local_client=_client.get_local_zotero_client(),
            web_client=None if _utils.is_local_mode() else zot,
        )
    except Exception:
        _cleanup_path(probe)
        raise

    if download.path and download.path.exists() and download.path.stat().st_size > 0:
        return str(download.path), attachment.title, True

    _cleanup_path(probe)
    # The item has a PDF; its file could not be fetched. Say so, and why (#917).
    raise PdfReadError(
        f"PDF attachment {attachment.key} of {item_key} has no file that could be retrieved"
        + (": " + "; ".join(download.errors) if download.errors else "."),
        code="attachment_file_missing",
    )


#: Most pages one text read returns.
_TEXT_MAX_PAGES = 50
#: A Markdown or plain-text attachment has no pages: ``read`` takes it in
#: blocks of this many lines, numbered like pages, so page ranges, --find and
#: zotero_read_pdf_pages work on it unchanged.
_TEXT_BLOCK_LINES = 50
#: Most pages one image read returns. A page image costs a vision model a few
#: thousand tokens, so an image read is for the pages that need one.
_IMAGE_MAX_PAGES = 10
#: Long edge of a rendered image in pixels. Vision models downscale anything
#: larger, so rendering past it only makes the response heavier.
_IMAGE_MAX_EDGE = 1568
#: Cap on magnification, so a crop of a few words is not blown up to mush.
_IMAGE_MAX_ZOOM = 4.0
#: Inline math characters on a page before its text is flagged as garbled.
#: A few variable names survive extraction; dense notation does not.
_INLINE_MATH_FLAG = 25

_IMAGE_HINTS = {
    "mcp": (
        "*Flagged pages have math, figures or tables that text extraction garbles. "
        "Read them with format='image'; add rect=[x, y, width, height] from "
        "zotero_get_page_layout to zoom into one of them.*"
    ),
    "cli": (
        "*Flagged pages have math, figures or tables that text extraction garbles. "
        "View them with `zotero-cli read {item_key} --start-page N --format image`; add "
        "--rect x,y,width,height from `zotero-cli layout ATTACHMENT_KEY` to zoom into one of them.*"
    ),
}


class _TextAttachment(PdfReadError):
    """The key names a Markdown, plain-text or EPUB file, not a PDF.

    Raised by ``_get_pdf_path``. Text reads and ``--find`` catch it and read
    the file in blocks of lines, or an EPUB by chapter; page images let it
    surface as ``not_a_pdf``.
    """

    def __init__(self, item_key: str, path: str, title: str, epub: bool = False):
        super().__init__(
            f"{item_key} is an EPUB: it has no page images. Read it as text." if epub else
            f"{item_key} is a Markdown or text attachment: it has no page images. "
            "Read it as text, or render its parent item's PDF.", code="not_a_pdf")
        self.path, self.title, self.epub = path, title, epub
        self.unit = "chapter" if epub else "block"


def _is_epub(name: str, content_type: str | None) -> bool:
    """Whether an attachment is an EPUB, by its content type or a .epub file name (a linked file may have no type)."""
    return (content_type or "").lower() == "application/epub+zip" or name.lower().endswith(".epub")


def _text_attachment(item_key: str, item: dict | None) -> tuple[str, str, bool] | None:
    """``(path, title, is_epub)`` when ``item`` (from ``backend.get_item``) is a
    Markdown, plain-text or EPUB attachment in local mode, else None.

    Decided from the item already loaded, so a PDF read opens no extra
    reader. Only a key that names the attachment itself: a parent item means
    its PDF, or its EPUB when it has no PDF (``_get_pdf_path``).
    """
    data = (item or {}).get("data") or {}
    if not _utils.is_local_mode() or data.get("itemType") != "attachment":
        return None
    # The API gives a stored file's ``filename`` and a linked file's ``path``.
    name = data.get("filename") or data.get("path") or ""
    epub = _is_epub(name, data.get("contentType"))
    if not epub and categorize_attachment(name, data.get("contentType")) not in ("markdown", "text"):
        return None
    from zotero_mcp.local_db import LocalZoteroReader

    with LocalZoteroReader(db_path=load_config().resolve_zotero_db_path()) as reader:
        resolved = reader.resolve_attachment_file(item_key)
    if resolved is None:
        raise PdfReadError(f"{'EPUB' if epub else 'Text'} attachment {item_key} could not be resolved "
                           "to a file on disk.", code="attachment_file_missing")
    return str(resolved), data.get("title") or item_key, epub


def _line_blocks(path: str) -> tuple[list[str], int]:
    """The file's text in blocks of ``_TEXT_BLOCK_LINES`` lines, and its number of lines."""
    lines = _read_text(path).splitlines()
    if not any(line.strip() for line in lines):
        raise PdfReadError("This text attachment is empty.", code="empty_text_attachment")
    return ["\n".join(lines[i:i + _TEXT_BLOCK_LINES])
            for i in range(0, len(lines), _TEXT_BLOCK_LINES)], len(lines)


def _block_lines(block: int, total_lines: int) -> str:
    """The line range of 1-based block ``block``, e.g. "lines 51-100"; the last block ends at the last line."""
    return f"lines {(block - 1) * _TEXT_BLOCK_LINES + 1}-{min(block * _TEXT_BLOCK_LINES, total_lines)}"


def _check_pages(start_page: int | None, end_page: int | None) -> None:
    """Reject a page below 1 or an end before the start, before any file is opened.

    0 or a negative end page is an error, not "no end page" (#917).
    """
    for name, page in (("Start", start_page), ("End", end_page)):
        if page is not None and page < 1:
            raise PdfReadError(f"{name} page {page} is out of range: pages are numbered from 1.",
                               code="page_out_of_range")
    if start_page is not None and end_page is not None and end_page < start_page:
        raise PdfReadError("Error: end_page must be greater than or equal to start_page.",
                           code="invalid_page_range")


def _epub_doc(item_key: str, path: str, pages: list[int]):
    """``extract_epub`` of 0-indexed ``pages``; ``[]`` only counts the chapters.

    A file that is not a readable EPUB raises ``epub_unreadable``.
    """
    try:
        return extract_epub(path, pages=pages)
    except Exception as exc:
        raise PdfReadError(f"Could not read EPUB for item {item_key}: {exc}", code="epub_unreadable") from exc


def _chapters_decode_warning(doc) -> str | None:
    """A note naming the EPUB chapters with bytes that did not decode, as ``_decode_warning`` does for a file."""
    if doc.undecodable:
        return ("*Chapters with bytes that could not be decoded, shown as �: "
                + ", ".join(str(p + 1) for p in doc.undecodable) + ".*")
    return None


def _check_start(text: _TextAttachment, start_page: int, total: int) -> None:
    """Reject a start page past the last block or chapter, as a PDF read does past its last page."""
    if start_page > total:
        size = (f"EPUB has {total} chapters" if text.epub
                else f"text attachment has {total} blocks of {_TEXT_BLOCK_LINES} lines")
        raise PdfReadError(f"Start page {start_page} is out of range. This {size} (1-{total}).",
                           code="page_out_of_range") from None


def _read_text_attachment(item_key: str, text: _TextAttachment, start_page: int, end_page: int | None,
                          info: dict | None = None) -> str:
    """``read_pdf_text`` for a text attachment or an EPUB: blocks or chapters start_page..end_page."""
    _check_pages(start_page, end_page)
    if text.epub:
        total = _epub_doc(item_key, text.path, []).page_count
    else:
        blocks, total_lines = _line_blocks(text.path)
        total = len(blocks)
    _check_start(text, start_page, total)
    end = min(end_page or start_page, total)
    if end - start_page + 1 > _TEXT_MAX_PAGES:
        raise PdfReadError(
            f"Requested {end - start_page + 1} {text.unit}s (max {_TEXT_MAX_PAGES}). Please narrow your range.",
            code="page_limit_exceeded")
    if info is not None:
        info.update(pages_read=[start_page, end], total_pages=total)
    if text.epub:
        doc = _epub_doc(item_key, text.path, list(range(start_page - 1, end)))
        span = f"chapters {start_page}-{end} of {total}"
        about = f"**EPUB:** {total} chapters, its spine documents in reading order; page numbers count chapters"
        sections = [(f"Chapter {n + 1}", body or "*[No text in this chapter]*")
                    for n, body in zip(doc.page_numbers, doc.pages)]
        warning = _chapters_decode_warning(doc)
    else:
        span = (f"lines {(start_page - 1) * _TEXT_BLOCK_LINES + 1}-"
                f"{min(end * _TEXT_BLOCK_LINES, total_lines)} of {total_lines}")
        about = f"**Text attachment:** {total} blocks of {_TEXT_BLOCK_LINES} lines; page numbers count blocks"
        sections = [(f"Block {block} ({_block_lines(block, total_lines)})", blocks[block - 1])
                    for block in range(start_page, end + 1)]
        warning = _decode_warning(text.path)
    output = [f"# {text.title}, {span}", f"**Item Key:** {item_key}", about, ""]
    if end_page is not None and end_page > total:
        output += [f"*End {text.unit} {end_page} is past the last {text.unit}; "
                   f"read through {text.unit} {total}.*", ""]
    if warning:
        output += [warning, ""]
    for heading, body in sections:  # not stripped: indentation can be Markdown (a code block)
        output += [f"## {heading}", "", body, ""]
    return "\n".join(output)


def _decode_warning(path: str) -> str | None:
    """A note when the file is not valid UTF-8, whose undecodable bytes ``_read_text`` shows as U+FFFD."""
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return (f"*This file is not valid UTF-8 (first bad byte at offset {exc.start}); "
                "characters that could not be decoded show as \ufffd.*")
    return None


@mcp.tool(
    name="zotero_read_pdf_pages",
    description=(
        "Read chosen pages of an item's PDF, e.g. after "
        "zotero_get_pdf_outline. item_key: the paper or its PDF attachment. "
        "Reads start_page through end_page (1-indexed; omit end_page for one "
        "page). format='text' (default) returns Markdown and flags pages "
        "whose equations, figures or tables the text garbles; format='image' "
        "returns PNG page images (up to 10) to read those exactly. rect=[x, "
        "y, width, height] (normalized 0-1, e.g. from zotero_get_page_layout) "
        "returns just that region of start_page, zoomed in. item_key may also "
        "name a Markdown, plain-text or EPUB attachment (local mode, text only): "
        "pages are then blocks of 50 lines or chapters."
    ),
    # Text or a list of text and images, so no single structured schema fits.
    output_schema=None,
)
def read_pdf_pages(
    item_key: str,
    start_page: int,
    end_page: int | None = None,
    format: Literal["text", "image"] = "text",
    rect: list[float] | str | None = None,
    *,
    ctx: Context,
) -> str | list:
    """Read a page range of an item's PDF as Markdown, or as page images.

    Args:
        item_key: Zotero item key/ID of the paper or its PDF attachment.
        start_page: First page to read (1-indexed).
        end_page: Last page to read (1-indexed). If omitted, reads only start_page.
        format: "text" for Markdown, "image" for PNG page images.
        rect: With format="image", crop start_page to [x, y, width, height].
        ctx: MCP context.
    """
    if format == "image":
        from fastmcp.utilities.types import Image

        header, pages = render_pdf_pages(item_key, start_page, end_page, rect=rect, ctx=ctx)
        return [header, *(Image(data=page["png"], format="png") for page in pages)]
    if format != "text":
        raise PdfReadError(f"format must be 'text' or 'image', got {format!r}", code="bad_format")
    return read_pdf_text(item_key, start_page, end_page, ctx=ctx)


@contextmanager
def _page_range(
    item_key: str,
    start_page: int,
    end_page: int | None,
    *,
    max_pages: int,
    ctx: Context,
):
    """Validate a page range against an item's PDF.

    Yields ``(pdf_path, title, total_pages, end_page, clamped_note)`` and
    removes a downloaded working copy afterwards, never a file in the user's
    library. The range is checked before anything is resolved (#528).
    """
    if not item_key or not item_key.strip():
        raise PdfReadError("Error: item_key cannot be empty.", code="empty_item_key")
    _check_pages(start_page, end_page)

    ctx.info(f"Reading PDF pages {start_page}-{end_page or start_page} for item {item_key}")

    result = _get_pdf_path(item_key, ctx)
    if result is None:
        raise PdfReadError(
            f"No PDF attachment found for item: {item_key}",
            code="no_pdf_attachment",
        )
    pdf_path, title, is_temp = result

    try:
        try:
            total_pages = pdf_page_count(pdf_path)
        except Exception as exc:
            raise PdfReadError(
                f"Could not read PDF for item {item_key}: {exc}",
                code="pdf_unreadable",
            ) from exc

        if start_page > total_pages:
            raise PdfReadError(
                f"Start page {start_page} is out of range. PDF has {total_pages} pages (1-{total_pages}).",
                code="page_out_of_range",
            )
        # A caller rarely knows the page count before the first read, and
        # "read to the end" is the usual intent behind an end page that is too
        # large. Clamp and say so instead of failing the whole read.
        actual_end = end_page if end_page is not None else start_page
        clamped_note = None
        if actual_end > total_pages:
            clamped_note = (
                f"*End page {actual_end} is past the last page; "
                f"read through page {total_pages}.*"
            )
            actual_end = total_pages

        requested = actual_end - start_page + 1
        if requested > max_pages:
            raise PdfReadError(
                f"Requested {requested} pages (max {max_pages}). Please narrow your page range.",
                code="page_limit_exceeded",
            )

        yield pdf_path, title, total_pages, actual_end, clamped_note
    finally:
        if is_temp:
            _cleanup_path(pdf_path)


def read_pdf_text(
    item_key: str,
    start_page: int,
    end_page: int | None = None,
    *,
    ctx: Context,
    surface: Literal["mcp", "cli"] = "mcp",
    info: dict | None = None,
) -> str:
    """Markdown for a page range, with pages the text garbles flagged.

    ``surface`` picks the wording for image and size-warning advice.
    A key naming a Markdown or plain-text attachment reads that file in
    blocks of ``_TEXT_BLOCK_LINES`` lines, and an EPUB by chapter. A dict
    passed as ``info`` gets ``pages_read`` ([first, last] actually read) and
    ``total_pages``.
    """
    try:
        with _page_range(item_key, start_page, end_page,
                         max_pages=_TEXT_MAX_PAGES, ctx=ctx) as (pdf_path, title, total_pages,
                                                                 actual_end, clamped_note):
            try:
                # extract_pdf takes 0-indexed pages; the tool's API is 1-indexed.
                doc = extract_pdf(
                    pdf_path, pages=list(range(start_page - 1, actual_end)), reuse=True,
                )
            except Exception as exc:
                raise PdfReadError(
                    f"Could not read PDF for item {item_key}: {exc}",
                    code="pdf_unreadable",
                ) from exc
            flags = _garbled_content_flags(pdf_path, doc)
        if info is not None:
            info.update(pages_read=[start_page, actual_end], total_pages=total_pages)

        output = [
            f"# PDF Pages {start_page}-{actual_end} of {title}",
            f"**Item Key:** {item_key}",
            f"**Total pages in PDF:** {total_pages}",
            "",
        ]
        if clamped_note:
            output.extend([clamped_note, ""])

        for page_index, markdown in zip(doc.page_numbers, doc.pages):
            output.append(f"## Page {page_index + 1}")
            output.append("")
            if markdown.strip():
                output.append(markdown.strip())
            elif page_index in doc.needs_ocr:
                output.append("*[No text layer on this page — it is a scanned image]*")
            else:
                output.append("*[No extractable text on this page]*")
            output.append("")
            if page_index in flags:
                output.extend([flags[page_index], ""])
        if flags:
            output.append(_IMAGE_HINTS[surface].format(item_key=item_key))
        search = "`zotero-cli search --mode semantic`" if surface == "cli" else "zotero_semantic_search"
        return _helpers._prepend_size_warning(
            "\n".join(output),
            f"Consider using {search} to find specific content instead of reading full pages.",
        )

    except _TextAttachment as text:
        return _helpers._prepend_size_warning(
            _read_text_attachment(item_key, text, start_page, end_page, info),
            f"Read fewer {text.unit}s at a time.")
    except PdfReadError:
        # Already carries the specific code; re-wrapping it here would bury
        # that under the generic one and repeat the message.
        raise
    except Exception as e:
        ctx.error(f"Error reading PDF pages: {str(e)}")
        raise PdfReadError(f"Error reading PDF pages: {str(e)}") from e

# ---------------------------------------------------------------------------
# Locate: which pages mention a phrase, without returning the pages
# ---------------------------------------------------------------------------

_FIND_MAX_PAGES = 10
_FIND_MAX_SNIPPETS = 3
_ALNUM_RUN = re.compile(r"[^\W_]+")
_COMBINING = re.compile(r"[\u0300-\u036f]*")
# A soft hyphen always continues the word. A hard hyphen does so only when it
# follows a letter and the whitespace after it contains a newline
# ("robust-\nness"): a bullet ("\n- word") or a spaced dash ("patients - drug")
# starts a word.
_SOFT_HYPHEN_BREAK = re.compile(r"\u00ad\s*$")
# Line breaks other than LF: CR, VT, FF, the file/group/record separators,
# NEL, and the Unicode line and paragraph separators.
_LINE_BREAK = r"[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]"
_HARD_HYPHEN_BREAK = re.compile(rf"[-\u2010\u2011](?=\s*{_LINE_BREAK})\s+$")
_JOIN_HYPHEN = re.compile(r"(?:[-\u2010\u2011]\s*\n\s*|\u00ad\s*)")
_MARKDOWN = re.compile(r"[*#|`]")


def _alnum_key(text: str) -> tuple[str, list[int]]:
    """Letters and digits of ``text``, lowercased, and where each came from.

    Compatibility-decomposed (NFKD), so ligatures expand ("fi" for the fi
    ligature) and accents drop; the same fold is applied to the query. The
    list maps every key character back to its index in ``text``.
    """
    key: list[str] = []
    idx: list[int] = []
    for run in _ALNUM_RUN.finditer(text):
        piece = run.group()
        if not piece.isascii():
            for offset, char in enumerate(piece):
                for folded in unicodedata.normalize("NFKD", char):
                    if folded.isalnum():
                        key.append(folded.lower())
                        idx.append(run.start() + offset)
            continue
        key.append(piece.lower())
        idx.extend(range(run.start(), run.end()))
    return "".join(key), idx


def _midword_hyphen(text: str, prev: int, nxt: int) -> bool:
    """True when the letters at ``nxt`` continue the word ending at ``prev``.

    A soft hyphen always joins. A hard hyphen joins only when it follows a
    letter and the whitespace after it contains a newline.
    """
    gap = text[prev + 1:nxt]
    if _SOFT_HYPHEN_BREAK.search(gap):
        return True
    match = _HARD_HYPHEN_BREAK.search(gap)
    if not match:
        return False
    before = prev + match.start()  # the character immediately before the hyphen
    # Step back over combining marks, including spacing ones such as the
    # Devanagari vowel signs, which unicodedata.combining() reports as 0.
    while before > 0 and unicodedata.category(text[before]).startswith("M"):
        before -= 1
    return text[before].isalpha()


def _word_start_hits(text: str, key: str, idx: list[int], needle: str) -> list[int]:
    """Key positions where ``needle`` occurs starting at a word start."""
    hits, pos = [], key.find(needle)
    while pos != -1:
        if pos == 0:
            ok = True
        else:
            prev, nxt = idx[pos - 1], idx[pos]
            gap = text[prev + 1:nxt]
            ok = bool(gap) and not _COMBINING.fullmatch(gap) and not _midword_hyphen(text, prev, nxt)
        if ok:
            hits.append(pos)
        pos = key.find(needle, pos + 1)
    return hits


def _clean(text: str) -> str:
    return _MARKDOWN.sub(" ", _JOIN_HYPHEN.sub("", text))


def _snippet(text: str, start: int, end: int, context: int) -> str:
    """``context`` words either side of ``text[start:end]``, cleaned for display.

    A prefix match extends to the whole word ("check" shows "checks"). The
    matched text, as displayed, is capped at the same number of characters as
    the context window on one side and the cut is marked with "…", the same
    mark a snippet uses when the page continues past it.
    """
    word_end = end
    while word_end < len(text) and not text[word_end].isspace():
        word_end += 1
    span = context * 40  # characters of context on a side; also the match cap
    lo, hi = max(0, start - span), min(len(text), word_end + span)
    before = _clean(text[lo:start]).split()
    after = _clean(text[word_end:hi]).split()
    cut_before = lo > 0 and not text[lo - 1].isspace()
    cut_after = hi < len(text) and not text[hi].isspace()
    if cut_before:
        before = before[1:]
    if cut_after:
        after = after[:-1]
    more_before = lo > 0 or len(before) > context
    more_after = hi < len(text) or len(after) > context
    center_text = " ".join(_clean(text[start:word_end]).split())
    match_cut = len(center_text) > span
    if match_cut:
        center_text = center_text[:span].rstrip() + "…"
    center = center_text.split()
    words = before[-context:] + center + after[:context]
    body = " ".join(words)
    # One marker is enough when the match cut and the page continuation meet.
    suffix = "…" if more_after and not (match_cut and not after[:context]) else ""
    return ("…" if more_before else "") + body + suffix


def find_in_pages(
    page_numbers, pages, query: str, *, context: int = 12, has_text: bool = False,
) -> dict:
    """Rank the pages that mention ``query``, with a few snippets each.

    Matching ignores case, whitespace, punctuation, ligatures, accents and
    line-break hyphenation, and a match must begin at a word start (prefix
    matches count: "check" finds "checks", "art" does not find "start").
    A phrase is tried first; if no page has it and the query has several
    words, pages holding all the words are returned instead (``mode`` says
    which). ``page_numbers`` are 0-based, as ``ExtractedDoc`` carries them.
    Blank pages are a scan unless ``has_text`` says the document has text
    elsewhere: then they simply have no hits (#917).
    """
    words = _query_words(query)
    if not has_text and not any(p.strip() for p in pages):
        raise PdfReadError("This PDF has no text layer to search (it looks scanned).",
                           code="no_text_layer")
    pages = list(zip(page_numbers, pages))
    mode, found = "phrase", []
    for number, text in pages:
        spans = _phrase_spans(text, words)
        if spans:
            found.append((number + 1, len(spans), text, spans, None))
    if not found and len(words) > 1:
        mode = "words"
        for number, text in pages:
            hit = _all_words(text, words)
            if hit:
                found.append((number + 1, hit[0], text, hit[1], None))
    return _ranked(query, mode, len(pages), found, context)


def _find_in_blocks(blocks: list[str], first: int, last: int, query: str, context: int) -> dict:
    """``find_in_pages`` for blocks ``first``..``last`` of a text attachment.

    Blocks are not pages: a phrase is searched in the requested blocks'
    joined text, so it may cross a block boundary, and it counts for the block
    where it starts. The all-words fallback stays per block. Each match gives
    the line span of each snippet. A blank range has no hits; "no text layer"
    is a PDF's answer.
    """
    words = _query_words(query)
    joined = "\n".join(blocks[first - 1:last])
    by_block: dict[int, list[tuple[int, int]]] = {}
    for start, end in _phrase_spans(joined, words):
        by_block.setdefault(first + joined.count("\n", 0, start) // _TEXT_BLOCK_LINES, []).append((start, end))
    base = (first - 1) * _TEXT_BLOCK_LINES + 1
    mode, found = "phrase", [(block, len(spans), joined, spans, base) for block, spans in by_block.items()]
    if not found and len(words) > 1:
        mode = "words"
        for block in range(first, last + 1):
            hit = _all_words(blocks[block - 1], words)
            if hit:
                found.append((block, hit[0], blocks[block - 1], hit[1], (block - 1) * _TEXT_BLOCK_LINES + 1))
    return _ranked(query, mode, last - first + 1, found, context)


def _query_words(query: str) -> list[str]:
    """The query's words as match keys; an error if it has no letters or digits."""
    words = [w for w in (_alnum_key(w)[0] for w in query.split()) if w]
    if not words:
        raise PdfReadError("Error: the search text has no letters or digits.", code="empty_query")
    return words


def _phrase_spans(text: str, words: list[str]) -> list[tuple[int, int]]:
    """``(start, end)`` in ``text`` of each match of the words as one phrase."""
    key, idx = _alnum_key(text)
    phrase = "".join(words)
    return [(idx[p], idx[p + len(phrase) - 1] + 1) for p in _word_start_hits(text, key, idx, phrase)]


def _all_words(text: str, words: list[str]) -> tuple[int, list[tuple[int, int]]] | None:
    """Hits of all ``words`` in ``text`` and the spans of the rarest; None if one is missing."""
    # A repeated query word ("renal renal") is one word, so it counts once.
    words = list(dict.fromkeys(words))
    key, idx = _alnum_key(text)
    per_word = [_word_start_hits(text, key, idx, w) for w in words]
    if not all(per_word):
        return None
    rarest = min(range(len(words)), key=lambda i: len(per_word[i]))
    size = len(words[rarest])
    return sum(map(len, per_word)), [(idx[p], idx[p + size - 1] + 1) for p in per_word[rarest]]


def _ranked(query: str, mode: str, searched: int, found: list, context: int) -> dict:
    """The find result from ``found`` = ``[(page, hits, text, spans, first line)]``.

    Pages are ranked by hits, with a few snippets each. ``first line`` is the
    line number of ``text``'s first line for a text attachment (each match
    then lists its snippets' line spans), None for a PDF page.
    """
    context = max(1, min(60, context))
    found.sort(key=lambda f: (-f[1], f[0]))
    matches = []
    for number, hits, text, spans, base in found[:_FIND_MAX_PAGES]:
        shown = spans[:_FIND_MAX_SNIPPETS]
        match = {"page": number, "hits": hits, "snippets": [_snippet(text, s, e, context) for s, e in shown]}
        if base is not None:
            match["lines"] = [[base + text.count("\n", 0, s), base + text.count("\n", 0, e - 1)] for s, e in shown]
        matches.append(match)
    return {
        "query": query, "mode": mode, "pages_searched": searched,
        "hits": sum(f[1] for f in found), "matches": matches,
        "more_pages": sorted(f[0] for f in found[_FIND_MAX_PAGES:]),
    }


def _hits(n: int) -> str:
    return f"{n} hit" + ("" if n == 1 else "s")


def format_find(result: dict) -> str:
    """The compact Markdown answer for a ``find_in_pdf`` result."""
    query, key, title = result["query"], result["item_key"], result["title"]
    total, searched = result["total_pages"], result["pages_searched"]
    if "block_lines" in result:
        unit, where = f"blocks of {result['block_lines']} lines", lambda page: _block_lines(page, result["text_lines"])
    elif result.get("unit") == "chapters":
        unit, where = "chapters", lambda page: f"ch.{page}"
    else:
        unit, where = "pages", lambda page: f"p.{page}"
    text_file = unit != "pages"
    scope = f"{total} {unit}" if searched == total else f"{searched} of {total} {unit}"
    warning = [result["warning"]] if result.get("warning") else []
    if not result["matches"]:
        return "\n".join([f'No match for "{query}" in {title} ({scope}).', *warning])
    shown = result["matches"]
    pages_hit = len(shown) + len(result["more_pages"])
    how = "" if result["mode"] == "phrase" else "no exact phrase; pages with all words: "
    lines = [f'# "{query}" in {title} ({key}): {how}{_hits(result["hits"])} on {pages_hit} of {scope}', *warning]
    for match in shown:
        snippets = match["snippets"]
        if "lines" in match:
            snippets = [f"{_line_span(a, b)} {s}" for (a, b), s in zip(match["lines"], snippets)]
        lines.append(f'{where(match["page"])} ({_hits(match["hits"])}): ' + " | ".join(snippets))
    if result["more_pages"]:
        lines.append(("Also in " + ", ".join(map(where, result["more_pages"]))) if text_file
                     else "Also on pages " + ", ".join(map(str, result["more_pages"])))
    read = f"zotero-cli read {key} --start-page {shown[0]['page']}"
    if "lines" in shown[0]:  # a phrase that runs into the next block: read both
        last = (shown[0]["lines"][0][1] - 1) // result["block_lines"] + 1
        if last > shown[0]["page"]:
            read += f" --end-page {last}"
    lines.append(f"Read one: {read}")
    return "\n".join(lines)


def _line_span(first: int, last: int) -> str:
    return f"line {first}" if first == last else f"lines {first}-{last}"


def find_in_pdf(
    item_key: str,
    query: str,
    start_page: int | None = None,
    end_page: int | None = None,
    *,
    context: int = 12,
    ctx: Context,
) -> dict:
    """Locate ``query`` in an item's PDF (optionally within a page range).

    One extraction of the requested pages, then ``find_in_pages``. The result
    carries ``item_key``, ``title`` and ``total_pages`` for ``format_find``.
    """
    if not item_key or not item_key.strip():
        raise PdfReadError("Error: item_key cannot be empty.", code="empty_item_key")
    _check_pages(start_page, end_page)
    try:
        resolved = _get_pdf_path(item_key, ctx)
    except _TextAttachment as text:
        if text.epub:
            total = _epub_doc(item_key, text.path, []).page_count
        else:
            blocks, total_lines = _line_blocks(text.path)
            total = len(blocks)
        first = start_page or 1
        _check_start(text, first, total)
        last = total if end_page is None else min(end_page, total)
        if text.epub:
            # Chapters are real breaks, like PDF pages, so a phrase is not searched across them.
            doc = _epub_doc(item_key, text.path, list(range(first - 1, last)))
            result = find_in_pages(doc.page_numbers, doc.pages, query, context=context, has_text=True)
            return {"item_key": item_key, "title": text.title, "total_pages": total, "unit": "chapters",
                    "warning": _chapters_decode_warning(doc), **result}
        result = _find_in_blocks(blocks, first, last, query, context)
        return {"item_key": item_key, "title": text.title, "total_pages": total,
                "block_lines": _TEXT_BLOCK_LINES, "text_lines": total_lines,
                "warning": _decode_warning(text.path), **result}
    if resolved is None:
        raise PdfReadError(f"No PDF attachment found for item: {item_key}", code="no_pdf_attachment")
    pdf_path, title, is_temp = resolved
    has_text = False
    try:
        try:
            if start_page is None and end_page is None:
                doc = extract_pdf(pdf_path)
            else:
                total = pdf_page_count(pdf_path)
                first = start_page or 1
                if first > total:
                    raise PdfReadError(
                        f"Start page {first} is out of range. PDF has {total} pages (1-{total}).",
                        code="page_out_of_range")
                last = total if end_page is None else min(end_page, total)
                doc = extract_pdf(pdf_path, pages=list(range(first - 1, last)))
                # Blank pages in a range are a scan only if the whole PDF is.
                if not any(p.strip() for p in doc.pages):
                    has_text = any(p.strip() for p in extract_pdf(pdf_path).pages)
        except PdfReadError:
            raise
        except Exception as exc:
            raise PdfReadError(f"Could not read PDF for item {item_key}: {exc}",
                               code="pdf_unreadable") from exc
    finally:
        if is_temp:
            _cleanup_path(pdf_path)
    result = find_in_pages(doc.page_numbers, doc.pages, query, context=context, has_text=has_text)
    return {"item_key": item_key, "title": title, "total_pages": doc.page_count, **result}


def _garbled_content_flags(pdf_path: str, doc) -> dict[int, str]:
    """A note per page (0-indexed) naming what its extracted text cannot carry.

    Display equations and dense inline math come from the page's fonts
    (``pdf_layout.scan_math``); figures and tables from their captions in the
    extracted Markdown, which is already in hand. A page with none of these
    gets no note. Best effort: without PyMuPDF, or on a file it cannot open,
    the read simply carries no flags.
    """
    try:
        from zotero_mcp._pymupdf import fitz
        from zotero_mcp.pdf_layout import _parse_caption_block, scan_math

        pdf = fitz.open(pdf_path)
    except Exception:
        return {}

    flags: dict[int, str] = {}
    try:
        for page_index, markdown in zip(doc.page_numbers, doc.pages):
            equations, inline_math = scan_math(pdf[page_index])
            numbered = [eq["label"] for eq in equations if eq["label"]]
            unnumbered = len(equations) - len(numbered)
            items = []
            if numbered:
                items.append(("Equation " if len(numbered) == 1 else "Equations ") + ", ".join(numbered))
            if unnumbered:
                items.append(f"{unnumbered} unnumbered equation{'s' if unnumbered > 1 else ''}")
            for line in markdown.splitlines():
                caption = _parse_caption_block(line.strip().lstrip("#*_ ").strip())
                if caption and caption["label"] not in items:
                    items.append(caption["label"])
            if inline_math >= _INLINE_MATH_FLAG:
                items.append("inline math")
            if items:
                flags[page_index] = f"> **Garbled in this text:** {', '.join(items)}"
    except Exception:
        return {}
    finally:
        pdf.close()
    return flags


def render_pdf_pages(
    item_key: str,
    start_page: int,
    end_page: int | None = None,
    *,
    rect: list[float] | str | None = None,
    grid: bool = False,
    ctx: Context,
    info: dict | None = None,
) -> tuple[str, list[dict]]:
    """Render a page range, or one region of ``start_page``, to PNG.

    ``grid`` draws lines every 0.05 and labels every 0.1 in whole-page
    normalized coordinates (also on a zoomed region), the ones ``rect`` takes.
    A dict passed as ``info`` gets ``pages_read``, ``total_pages`` and ``rect``.

    Returns:
        (header, pages): a Markdown header naming what was rendered, and one
        ``{"page", "png", "width", "height"}`` per image.
    """
    box = None
    if rect is not None:
        box = _helpers._normalize_float_list_input(rect, 4, "rect")
        if (
            box is None
            or not all(0 <= value <= 1 for value in box)
            or box[2] <= 0 or box[3] <= 0
            or box[0] + box[2] > 1.0001 or box[1] + box[3] > 1.0001
        ):
            raise PdfReadError(
                f"rect must be [x, y, width, height] within the page, normalized to 0-1; got {rect!r}",
                code="bad_rect",
            )
        if end_page not in (None, start_page):
            raise PdfReadError(
                "rect crops a single page; omit end_page or set it to start_page.",
                code="invalid_page_range",
            )
    try:
        from zotero_mcp._pymupdf import fitz
        from zotero_mcp.pdf_render import render_page
    except ImportError as exc:
        raise PdfReadError(
            f"Rendering pages requires PyMuPDF. {_utils.install_hint('pdf')}",
            code="missing_dependency",
        ) from exc

    with _page_range(item_key, start_page, end_page,
                     max_pages=_IMAGE_MAX_PAGES, ctx=ctx) as (pdf_path, title, total_pages,
                                                              actual_end, clamped_note):
        pdf = fitz.open(pdf_path)
        try:
            pages = []
            for number in range(start_page, actual_end + 1):
                page = pdf[number - 1]
                clip = page.rect
                if box is not None:
                    x, y, w, h = box
                    clip = fitz.Rect(
                        clip.x0 + x * clip.width, clip.y0 + y * clip.height,
                        clip.x0 + (x + w) * clip.width, clip.y0 + (y + h) * clip.height,
                    )
                short = min(clip.width, clip.height)
                zoom = min(_IMAGE_MAX_EDGE / max(clip.width, clip.height), _IMAGE_MAX_ZOOM) if short > 0 else 0
                if short * zoom < 1:
                    raise PdfReadError(
                        f"rect {rect!r} is smaller than one pixel of the rendered page; widen it.",
                        code="bad_rect",
                    )
                image = render_page(page, scale=zoom, clip=box, grid=grid)
                pages.append({"page": number, "png": image["png"],
                              "width": image["width"], "height": image["height"]})
        finally:
            pdf.close()
    if info is not None:
        info.update(pages_read=[start_page, actual_end], total_pages=total_pages, rect=box)

    what = (
        f"Region [{', '.join(f'{v:.4f}' for v in box)}] of page {start_page}"
        if box is not None else f"Pages {start_page}-{actual_end}"
    )
    header = [f"# {what} of {title}", f"**Item Key:** {item_key}",
              f"**Total pages in PDF:** {total_pages}"]
    if clamped_note:
        header.append(clamped_note)
    return "\n".join(header), pages
