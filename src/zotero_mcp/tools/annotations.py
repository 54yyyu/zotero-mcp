"""Annotation and note tool functions for the Zotero MCP server."""

import json
import os
import re
import tempfile
import uuid
from typing import Literal

import requests
from pyzotero.zotero_errors import ResourceNotFoundError

from zotero_mcp import client as _client
from zotero_mcp import library as _library
from zotero_mcp import note_html as _note_html
from zotero_mcp import utils as _utils
from zotero_mcp._app import mcp
from zotero_mcp._context import Context, ToolError
from zotero_mcp.better_bibtex_client import get_color_category
from zotero_mcp.client import with_zotero_api_lock
from zotero_mcp.tools import _helpers

_WEB_API_ENV_VARS = (
    "- ZOTERO_API_KEY: Your Zotero API key (from zotero.org/settings/keys)\n"
    "- ZOTERO_LIBRARY_ID: Your library ID\n"
    "- ZOTERO_LIBRARY_TYPE: 'user' or 'group'"
)



def _page_index(data: dict) -> int | None:
    """Return the 0-based page index of an annotation, whatever its source.

    ``_pdf_page`` (Better BibTeX, direct PDF extraction) is a 1-based page
    number, while the Zotero API's ``annotationPosition.pageIndex`` is already
    0-based. Both are normalized to 0-based here so the field means the same
    thing no matter which source produced the annotation.
    """
    pdf_page = data.get("_pdf_page")
    if pdf_page is not None:
        try:
            return max(int(pdf_page) - 1, 0)
        except (TypeError, ValueError):
            return None

    position = data.get("annotationPosition")
    if isinstance(position, str):
        try:
            position = json.loads(position)
        except json.JSONDecodeError:
            return None
    if isinstance(position, dict):
        index = position.get("pageIndex")
        return index if isinstance(index, int) else None
    return None


def _annotation_to_record(
    annotation: dict,
    parent_context: dict[str, str | None] | None = None,
) -> dict:
    """Normalize an annotation from any supported source into a JSON record."""
    data = annotation.get("data", {})
    context = parent_context or {}

    # page is always the human-facing label string, page_index always the
    # 0-based number — downstream tooling can rely on both types.
    page_index = _page_index(data)
    page = data.get("_pageLabel") or data.get("annotationPageLabel") or None
    if page is None and page_index is not None:
        page = str(page_index + 1)

    color = data.get("annotationColor") or ""

    if data.get("_from_better_bibtex"):
        source = "better_bibtex"
    elif data.get("_from_pdf_extraction"):
        source = "pdf_extraction"
    else:
        source = "zotero"

    tags = [
        tag["tag"]
        for tag in _helpers._normalize_item_tags(data.get("tags"))
    ]

    return {
        "annotation_key": annotation.get("key") or None,
        "item_key": context.get("item_key"),
        "attachment_key": context.get("attachment_key"),
        "parent_title": context.get("parent_title"),
        "attachment_title": (
            context.get("attachment_title")
            or data.get("_attachment_title")
            or None
        ),
        "type": data.get("annotationType") or None,
        "page": page,
        "page_index": page_index,
        "text": data.get("annotationText") or "",
        "comment": data.get("annotationComment") or "",
        "color": color or None,
        # Only the Better BibTeX path precomputes this; derive it for the
        # other sources so the field isn't null for most records.
        "color_category": data.get("_color_category") or get_color_category(color) or None,
        "tags": tags,
        "created": data.get("dateAdded") or None,
        "modified": data.get("dateModified") or None,
        "source": source,
    }


def _add_positions(records: list[dict], annotations: list[dict], ctx: Context) -> None:
    """Add ``position`` to each record from the annotation's stored position.

    ``position`` holds ``page_index``, ``rects`` (the stored boxes, PDF points
    from the bottom-left) and ``rect``: one ``[x, y, w, h]`` covering them,
    normalized from the top-left of the page as displayed. That is the
    convention ``create``, ``batch`` and ``update --rect`` take, so a listed
    box can be passed straight back. ``rect`` needs the PDF page geometry, so
    each attachment's file is read once; when it cannot be, ``rect`` is null
    and ``position_note`` says why.
    """
    from zotero_mcp.pdf_utils import open_pdf, union_box, zotero_rects_to_shown

    by_attachment: dict[str, list[tuple[dict, dict]]] = {}
    for record, annotation in zip(records, annotations):
        raw = annotation.get("data", {}).get("annotationPosition")
        try:
            stored = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            stored = None
        if not isinstance(stored, dict) or not isinstance(stored.get("pageIndex"), int):
            record["position"] = None
            continue
        rects = stored.get("rects") or []
        record["position"] = {"page_index": stored["pageIndex"], "rects": rects, "rect": None}
        if rects and record.get("attachment_key"):
            by_attachment.setdefault(record["attachment_key"], []).append((record, stored))

    for attachment_key, pairs in by_attachment.items():
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path, _name, _type, error = _fetch_attachment_file(
                attachment_key, tmpdir, ctx=ctx, prefer_disk=True)
            if error:
                for record, _stored in pairs:
                    record["position_note"] = error.strip().splitlines()[0]
                continue
            with open_pdf(file_path) as doc:
                for record, stored in pairs:
                    if stored["pageIndex"] < len(doc):
                        record["position"]["rect"] = union_box(
                            zotero_rects_to_shown(doc[stored["pageIndex"]], stored["rects"]))


def _download_attachment_for_processing(
    attachment_key: str,
    filename: str,
    tmpdir: str,
    *,
    local_client,
    web_client,
    ctx: Context,
) -> tuple[str | None, str | None]:
    """Download an attachment for PDF/EPUB processing and return (path, error)."""
    download = _client.download_attachment_file(
        attachment_key,
        tmpdir,
        filename,
        local_client=local_client,
        web_client=web_client,
        # Annotation and layout code only read the file.
        in_place=True,
    )
    if download.path and download.path.exists():
        ctx.info(f"Attachment downloaded via {download.source}")
        return str(download.path), None

    error_details = "\n".join(f"  - {err}" for err in download.errors) or "  - No download source succeeded"
    return (
        None,
        "Error: Could not download attachment.\n\n"
        f"Attempted sources:\n{error_details}\n\n"
        "Possible solutions:\n"
        "- **Zotero Cloud Storage**: Ensure file syncing is enabled in Zotero preferences\n"
        "- **WebDAV Storage**: Configure ZOTERO_WEBDAV_URL, ZOTERO_WEBDAV_USERNAME, and "
        "ZOTERO_WEBDAV_PASSWORD in the MCP env file, or run local Zotero with remote access enabled\n"
        "- **Linked files**: Linked attachments are readable only from the machine holding "
        "the file — set ZOTERO_LOCAL=true so they can be resolved from local Zotero storage"
    )


def _create_note_via_connector(item_key, parent_title, html_content, tags):
    """Last-resort note creation through Zotero's connector endpoint.

    Only reachable in local mode with no writable API backend: a Zotero older
    than 10 (no local write endpoints) and no web credentials. The connector
    ignores parentItem, so the note lands standalone — worth having, since the
    alternative for those users is no note at all, but the caller must not
    present it as a child note.

    Returns a message on success, or None so the caller can fall back to its
    own error.
    """
    if not _utils.is_local_mode():
        return None
    port = os.getenv("ZOTERO_LOCAL_PORT", "23119")
    payload = {
        "items": [
            {
                "itemType": "note",
                "note": html_content,
                "tags": list(tags or []),
                "parentItem": item_key,
            }
        ],
        "uri": "about:blank",
    }
    try:
        resp = requests.post(
            f"http://127.0.0.1:{port}/connector/saveItems",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
    except Exception:
        return None
    if resp.status_code != 201:
        return None
    return (
        f"Note created for \"{parent_title}\" but it is a standalone note, not "
        f"attached to the paper.\n\n"
        "To create properly attached child notes, either run "
        "`zotero-mcp authorize-local` (Zotero 10 or newer), or add these "
        "environment variables alongside ZOTERO_LOCAL=true:\n"
        + _WEB_API_ENV_VARS
    )


def _get_note_write_client(op_description: str):
    """Return (client, None) or (None, error_msg) for note-write operations.

    Keeps the two-value contract its callers expect while delegating the
    actual choice of backend to the one resolver every write goes through.
    """
    try:
        _read_zot, write_zot, _mode = _helpers.resolve_write_client(
            op_description=op_description
        )
        return write_zot, None
    except ValueError as e:
        return None, f"Error: {e}"


@mcp.tool(
    name="zotero_get_annotations",
    description=(
        "Get PDF/EPUB annotations (highlights and their comments) for one "
        "item, or for the whole active library when item_key is omitted (can "
        "be thousands, so pass item_key when you know it). item_key: the "
        "parent item or an attachment. use_pdf_extraction=True parses the PDF "
        "itself when Zotero has no stored annotations (e.g. ones made in "
        "another reader). limit: default all. format: 'markdown' (default) or "
        "'json' (normalized records)."
    )
)
def get_annotations(
    item_key: str | None = None,
    use_pdf_extraction: bool = False,
    limit: int | str | None = None,
    format: Literal["markdown", "json"] = "markdown",
    *,
    ctx: Context
) -> str:
    return list_annotations(item_key, use_pdf_extraction, limit, format, ctx=ctx)


@with_zotero_api_lock
def list_annotations(
    item_key: str | None = None,
    use_pdf_extraction: bool = False,
    limit: int | str | None = None,
    format: Literal["markdown", "json"] = "markdown",
    positions: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Get annotations from your Zotero library.

    Args:
        item_key: Optional Zotero item key/ID to filter annotations by parent item
        use_pdf_extraction: Whether to attempt direct PDF extraction as a fallback
        limit: Maximum number of annotations to return
        format: ``markdown`` for human-readable output or ``json`` for
            normalized structured records.
        positions: With ``format="json"``, add each annotation's stored
            ``position`` (see ``_add_positions``). The MCP tool leaves this
            out; the CLI's ``annotations list --positions`` sets it.
        ctx: MCP context

    Returns:
        Markdown-formatted annotations or a JSON array of normalized records.
    """
    try:
        backend = _library.get_library_backend()

        # The pyzotero client is only needed by the paths below that have no
        # local equivalent (library-wide listing, PDF download). Built on
        # demand so a read the backend can serve never constructs one — with
        # Zotero closed, constructing it eagerly failed the whole tool.
        _zot_cache = []

        def _api_client():
            if not _zot_cache:
                _zot_cache.append(_client.get_zotero_client())
            return _zot_cache[0]

        # Prepare annotations list
        annotations = []
        parent_title = "Untitled Item"

        # If an item key is provided, use specialized retrieval
        if item_key:
            # First, verify the item exists and get its details
            parent = backend.get_item(item_key)
            if parent is None:
                return f"Error: No item found with key: {item_key}"
            parent_title = parent["data"].get("title", "Untitled Item")
            ctx.info(f"Fetching annotations for item: {parent_title}")

            # Determine whether item_key is an attachment or a parent item.
            # In the Zotero API, annotations are children of attachments, not of
            # the parent item (two-hop: parent → attachment → annotation).
            # We need to know this for both the API annotations path and the PDF fallback.
            _item_data = parent.get("data", {})
            _is_attachment = _item_data.get("itemType") == "attachment"

            # parent_item_key is used by the PDF fallback to find PDF attachments.
            # If the caller passed an attachment key, resolve up to the parent item.
            parent_item_key = (
                _item_data.get("parentItem", item_key)
                if _is_attachment
                else item_key
            )

            # Initialize annotation sources
            better_bibtex_annotations = []
            zotero_api_annotations = []
            pdf_annotations = []
            all_children = None

            # Try Better BibTeX method (local Zotero only)
            if os.environ.get("ZOTERO_LOCAL", "").lower() in ["true", "yes", "1"]:
                try:
                    # Import Better BibTeX dependencies
                    from zotero_mcp.better_bibtex_client import (
                        ZoteroBetterBibTexAPI,
                        process_annotation,
                    )

                    # Initialize Better BibTeX client
                    bibtex = ZoteroBetterBibTexAPI()

                    # Check if Zotero with Better BibTeX is running
                    if bibtex.is_zotero_running():
                        # The item's citation key: the native field, else what
                        # Better BibTeX holds for this item key (it looks a
                        # bare key up in My Library only), else a line in
                        # Extra. Searching Better BibTeX by title, as this
                        # used to, took the first hit's key, whichever paper
                        # that was.
                        citation_key = parent["data"].get("citationKey") or None
                        if not citation_key and not _client.get_active_group_id():
                            try:
                                citation_key = bibtex.citation_key(parent_item_key)
                            except Exception as e:
                                ctx.warning(f"Error asking Better BibTeX for the citation key: {e}")
                        if not citation_key:
                            match = re.search(r"^\s*citation ?key\s*:\s*(\S+)",
                                              parent["data"].get("extra") or "", re.IGNORECASE | re.MULTILINE)
                            citation_key = match.group(1) if match else None

                        # Process annotations if citation key found
                        if citation_key:
                            try:
                                group_id = _client.get_active_group_id()
                                library_prefix = f"groups/{group_id}" if group_id else "library"
                                attachment_prefix = f"zotero://open-pdf/{library_prefix}/items/"
                                attachments = bibtex.get_attachments(citation_key, group_id or None)
                                if attachments and not _is_attachment:
                                    all_children = backend.get_children([item_key]).get(item_key, [])
                                attachment_keys = {item_key} if _is_attachment else {
                                    child["key"] for child in (all_children or [])
                                    if child.get("data", {}).get("itemType") == "attachment"
                                }

                                # Process annotations from attachments
                                for attachment in attachments:
                                    # Citekeys and item keys can repeat across libraries.
                                    # The reader link identifies both the library and the attachment.
                                    reader_link = attachment.get("open")
                                    if not isinstance(reader_link, str) or not reader_link.startswith(attachment_prefix):
                                        continue
                                    attachment_key = reader_link.removeprefix(attachment_prefix)
                                    if attachment_key not in attachment_keys:
                                        continue
                                    annotations = bibtex.get_annotations_from_attachment(attachment)

                                    for anno in annotations:
                                        processed = process_annotation(anno, attachment)
                                        if processed:
                                            # Create Zotero-like annotation object
                                            bibtex_anno = {
                                                "key": processed.get("id", ""),
                                                "data": {
                                                    "itemType": "annotation",
                                                    "annotationType": processed.get("type", "highlight"),
                                                    "annotationText": processed.get("annotatedText", ""),
                                                    "annotationComment": processed.get("comment", ""),
                                                    "annotationColor": processed.get("color", ""),
                                                    "parentItem": attachment_key,
                                                    # Better BibTeX hands tags back as
                                                    # bare strings; normalize to Zotero's
                                                    # {"tag": ...} shape so they render (#377).
                                                    "tags": _helpers._normalize_item_tags(
                                                        processed.get("tags") or anno.get("tags")
                                                    ),
                                                    # Carry timestamps through so
                                                    # JSON records aren't null-dated
                                                    # on the local BBT path.
                                                    "dateAdded": anno.get("dateAdded", ""),
                                                    "dateModified": anno.get("dateModified", ""),
                                                    "_pdf_page": processed.get("page", 0),
                                                    "_pageLabel": processed.get("pageLabel", ""),
                                                    "_attachment_title": attachment.get("title", ""),
                                                    "_color_category": get_color_category(processed.get("color", "")),
                                                    "_from_better_bibtex": True
                                                }
                                            }
                                            better_bibtex_annotations.append(bibtex_anno)

                                ctx.info(f"Retrieved {len(better_bibtex_annotations)} annotations via Better BibTeX")
                            except Exception as e:
                                ctx.warning(f"Error processing Better BibTeX annotations: {e}")
                except Exception as bibtex_error:
                    ctx.warning(f"Error initializing Better BibTeX: {bibtex_error}")

            # Fallback to Zotero API annotations.
            #
            # In Zotero's data model annotations are children of the PDF
            # attachment, not the parent paper. So if item_key points to a
            # paper we need to descend through its attachment children.
            # If item_key is itself an attachment, its annotations are
            # returned directly. We do both and dedupe by key for safety.
            if not better_bibtex_annotations:
                try:
                    if _is_attachment:
                        # item_key is already a PDF attachment -- annotations
                        # are its direct children.
                        zotero_api_annotations = backend.get_children(
                            [item_key], item_type="annotation"
                        ).get(item_key, [])
                    else:
                        # item_key is a parent item. Annotations live under
                        # attachments (parent -> attachment -> annotation).
                        # Only PDF, EPUB, and snapshot attachments carry annotations.
                        _annotatable = {"application/pdf", "application/epub+zip", "text/html"}
                        if all_children is None:
                            all_children = backend.get_children([item_key]).get(item_key, [])
                        att_keys = [
                            c["key"] for c in all_children
                            if c.get("data", {}).get("itemType") == "attachment"
                            and c.get("data", {}).get("contentType") in _annotatable
                        ]
                        # One call for every attachment, not one per
                        # attachment — the second hop used to be N+1.
                        seen = set()
                        for children in backend.get_children(
                            att_keys, item_type="annotation"
                        ).values():
                            for a in children:
                                k = a.get("key")
                                if k and k not in seen:
                                    seen.add(k)
                                    zotero_api_annotations.append(a)
                    ctx.info(f"Retrieved {len(zotero_api_annotations)} annotations via Zotero API")
                except Exception as api_error:
                    ctx.warning(f"Error retrieving Zotero API annotations: {api_error}")

            # PDF Extraction fallback
            if use_pdf_extraction and not (better_bibtex_annotations or zotero_api_annotations):
                try:
                    from zotero_mcp.pdfannots_helper import extract_annotations_from_pdf, ensure_pdfannots_installed

                    # Ensure PDF annotation tool is installed
                    if ensure_pdfannots_installed():
                        # Get PDF attachments via the resolved parent key
                        children = backend.get_children([parent_item_key]).get(parent_item_key, [])
                        pdf_attachments = [
                            item for item in children
                            if item.get("data", {}).get("contentType") == "application/pdf"
                        ]

                        # Extract annotations from PDFs
                        for attachment in pdf_attachments:
                            with tempfile.TemporaryDirectory() as tmpdir:
                                att_key = attachment.get("key", "")
                                # pdfannots only reads the PDF (its output goes
                                # to tmpdir), so a file on disk is used in place.
                                local_pdf = _library.attachment_path_for(att_key)
                                if local_pdf is not None:
                                    file_path = str(local_pdf)
                                else:
                                    file_path = os.path.join(tmpdir, f"{att_key}.pdf")
                                    _api_client().dump(
                                        att_key,
                                        filename=os.path.basename(file_path),
                                        path=tmpdir,
                                    )

                                if os.path.exists(file_path):
                                    extracted = extract_annotations_from_pdf(file_path, tmpdir)

                                    for ext in extracted:
                                        # Skip empty annotations
                                        if not ext.get("annotatedText") and not ext.get("comment"):
                                            continue

                                        # Create Zotero-like annotation object
                                        pdf_anno = {
                                            "key": f"pdf_{att_key}_{ext.get('id', uuid.uuid4().hex[:8])}",
                                            "data": {
                                                "itemType": "annotation",
                                                "annotationType": ext.get("type", "highlight"),
                                                "annotationText": ext.get("annotatedText", ""),
                                                "annotationComment": ext.get("comment", ""),
                                                "annotationColor": ext.get("color", ""),
                                                "parentItem": att_key,
                                                # pdfannots2json only emits tags for some
                                                # annotation kinds; carry them when present (#377).
                                                "tags": _helpers._normalize_item_tags(ext.get("tags")),
                                                "dateModified": ext.get("date", ""),
                                                "_pdf_page": ext.get("page", 0),
                                                "_from_pdf_extraction": True,
                                                "_attachment_title": attachment.get("data", {}).get("title", "PDF")
                                            }
                                        }

                                        # Handle image annotations
                                        if ext.get("type") == "image" and ext.get("imageRelativePath"):
                                            pdf_anno["data"]["_image_path"] = os.path.join(tmpdir, ext.get("imageRelativePath"))

                                        pdf_annotations.append(pdf_anno)

                        ctx.info(f"Retrieved {len(pdf_annotations)} annotations via PDF extraction")
                except Exception as pdf_error:
                    ctx.warning(f"Error during PDF annotation extraction: {pdf_error}")

            # Combine annotations from all sources
            annotations = better_bibtex_annotations + zotero_api_annotations + pdf_annotations

        else:
            limit = _helpers._normalize_limit(limit, default=100)
            annotations = backend.list_items("annotation", limit=limit)

        # Handle no annotations found
        if not annotations:
            if format == "json":
                return "[]"
            return f"No annotations found{f' for item: {parent_title}' if item_key else ''}."

        # Structured output and library-wide Markdown need attachment -> paper
        # context. Item-scoped Markdown keeps its existing no-extra-lookup path.
        parent_keys = set()
        if format == "json" or not item_key:
            parent_keys = {
                parent_key
                for anno in annotations
                if (parent_key := anno.get("data", {}).get("parentItem"))
            }
        parent_contexts = (
            _batch_resolve_annotation_contexts(backend, parent_keys, ctx)
            if parent_keys
            else {}
        )
        parent_titles = {
            key: context["parent_title"] or f"(parent key: {key})"
            for key, context in parent_contexts.items()
        }

        if format == "json":
            def _fallback_context(parent_key: str | None) -> dict[str, str | None]:
                """Context for an attachment we couldn't re-resolve.

                Falls back to what the caller already told us rather than
                passing the attachment key off as the paper key.
                """
                return {
                    "item_key": parent_item_key if item_key else None,
                    "attachment_key": parent_key,
                    "parent_title": parent_title if item_key else None,
                    "attachment_title": None,
                }

            records = []
            for anno in annotations:
                parent_key = anno.get("data", {}).get("parentItem")
                context = (
                    parent_contexts.get(parent_key) or _fallback_context(parent_key)
                )
                records.append(_annotation_to_record(anno, context))
            if positions:
                _add_positions(records, annotations, ctx)
            return json.dumps(records, ensure_ascii=False, indent=2)

        # Generate markdown output
        output = [f"# Annotations{f' for: {parent_title}' if item_key else ''}", ""]

        for i, anno in enumerate(annotations, 1):
            data = anno.get("data", {})

            # Annotation details
            anno_type = data.get("annotationType", "Unknown type")
            anno_text = data.get("annotationText", "")
            anno_comment = data.get("annotationComment", "")
            anno_color = data.get("annotationColor", "")
            anno_key = anno.get("key", "")

            # Parent item context for library-wide retrieval
            parent_info = ""
            if not item_key and (parent_key := data.get("parentItem")):
                resolved_title = parent_titles.get(parent_key, f"(parent key: {parent_key})")
                parent_info = f" (from \"{resolved_title}\")"

            # Annotation source details
            source_info = ""
            if data.get("_from_better_bibtex", False):
                source_info = " (extracted via Better BibTeX)"
            elif data.get("_from_pdf_extraction", False):
                source_info = " (extracted directly from PDF)"

            # Attachment context
            attachment_info = ""
            if "_attachment_title" in data and data["_attachment_title"]:
                attachment_info = f" in {data['_attachment_title']}"

            # Build markdown annotation entry
            output.append(f"## Annotation {i}{parent_info}{attachment_info}{source_info}")
            output.append(f"**Type:** {anno_type}")
            output.append(f"**Key:** {anno_key}")

            # Color information
            if anno_color:
                output.append(f"**Color:** {anno_color}")
                if "_color_category" in data and data["_color_category"]:
                    output.append(f"**Color Category:** {data['_color_category']}")

            # Page information
            if "_pdf_page" in data:
                label = data.get("_pageLabel", str(data["_pdf_page"]))
                output.append(f"**Page:** {data['_pdf_page']} (Label: {label})")
            elif data.get("annotationPageLabel"):
                page_label = data["annotationPageLabel"]
                page_index = None
                position_raw = data.get("annotationPosition", "")
                if position_raw:
                    try:
                        position = json.loads(position_raw) if isinstance(position_raw, str) else position_raw
                        if "pageIndex" in position:
                            page_index = position["pageIndex"]
                    except (json.JSONDecodeError, TypeError):
                        pass
                if page_index is not None:
                    output.append(f"**Page:** {page_label} (index: {page_index})")
                else:
                    output.append(f"**Page:** {page_label}")

            # Annotation content
            if anno_text:
                output.append(f"**Text:** {anno_text}")

            if anno_comment:
                output.append(f"**Comment:** {anno_comment}")

            # Image annotation
            if "_image_path" in data and os.path.exists(data["_image_path"]):
                output.append("**Image:** This annotation includes an image (not displayed in this interface)")

            # Tags (normalized so a non-web-API source can't KeyError here)
            if tags := _helpers._normalize_item_tags(data.get("tags")):
                tag_list = [f"`{t['tag']}`" for t in tags]
                output.append(f"**Tags:** {' '.join(tag_list)}")

            output.append("")  # Empty line between annotations

        result = "\n".join(output)
        # Warn about large responses for library-wide queries
        if not item_key:
            result = _helpers._prepend_size_warning(
                result,
                "Pass item_key to get annotations for a specific item instead of library-wide."
            )
        return result

    except Exception as e:
        ctx.error(f"Error fetching annotations: {str(e)}")
        return f"Error fetching annotations: {_helpers.format_zotero_error(e)}"


# Alias kept for backward compatibility (imported by server.py).
_get_annotations = get_annotations


@with_zotero_api_lock
def get_notes(
    item_key: str | None = None,
    limit: int | str | None = 20,
    truncate: bool = True,
    raw_html: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Retrieve notes from your Zotero library.

    Args:
        item_key: Optional Zotero item key/ID to filter notes by parent item
        limit: Maximum number of notes to return
        truncate: Whether to truncate long notes for display
        raw_html: If True, return the note's raw HTML instead of stripped text.
            Useful for fetching exact content to pass back for an update.
        ctx: MCP context

    Returns:
        Markdown-formatted list of notes
    """
    try:
        ctx.info(f"Fetching notes{f' for item {item_key}' if item_key else ''}")
        backend = _library.get_library_backend()

        limit = _helpers._normalize_limit(limit, default=20)

        notes = []
        if item_key:
            notes = backend.get_children([item_key], item_type="note").get(item_key, [])[:limit]
        else:
            notes = backend.list_items("note", limit=limit)

        if not notes and item_key:
            # `item_key` may name a note itself rather than its parent. A note
            # has no children, so the query above finds nothing and the tool
            # reported "No notes found" for a note that plainly exists —
            # leaving no way to read one whose key you already hold (#447).
            candidate = backend.get_item(item_key)
            if candidate and candidate.get("data", {}).get("itemType") == "note":
                notes = [candidate]

        if not notes:
            return f"No notes found{f' for item {item_key}' if item_key else ''}."

        # Batch-resolve parent titles (Fix 2)
        note_parent_titles = {}
        note_parent_keys = set()
        for note in notes:
            pk = note.get("data", {}).get("parentItem")
            if pk:
                note_parent_keys.add(pk)
        if note_parent_keys:
            note_parent_titles = _batch_resolve_parent_titles(backend, note_parent_keys, ctx)

        # Generate markdown output
        output = [f"# Notes{f' for Item: {item_key}' if item_key else ''}", ""]

        for i, note in enumerate(notes, 1):
            data = note.get("data", {})
            note_key = note.get("key", "")

            # Parent item context
            parent_info = ""
            if parent_key := data.get("parentItem"):
                resolved_title = note_parent_titles.get(parent_key, f"(parent key: {parent_key})")
                parent_info = f" (from \"{resolved_title}\")"

            # Prepare note text
            note_text = data.get("note", "")

            if not raw_html:
                note_text = _utils.clean_html(note_text)

            # Limit note length for display
            if truncate and len(note_text) > 500:
                note_text = note_text[:500] + "..."

            # Build markdown entry
            output.append(f"## Note {i}{parent_info}")
            output.append(f"**Key:** {note_key}")

            # Tags
            if tags := data.get("tags"):
                tag_list = [f"`{t['tag']}`" for t in tags]
                if tag_list:
                    output.append(f"**Tags:** {' '.join(tag_list)}")

            output.append(f"**Content:**\n{note_text}")
            output.append("")  # Empty line between notes

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error fetching notes: {str(e)}")
        return f"Error fetching notes: {_helpers.format_zotero_error(e)}"


# ---------------------------------------------------------------------------
# Helpers for search_notes
# ---------------------------------------------------------------------------

@with_zotero_api_lock
def _batch_resolve_parent_titles(
    backend, parent_keys: set[str], ctx: Context
) -> dict[str, str]:
    """Parent item titles for a set of keys, resolved in one batch.

    The backend does its own batching (the API one still chunks at the
    Zotero itemKey limit, the SQLite one answers in a single query), so
    there is no chunk loop or per-key fallback left here.
    """
    keys_list = list(parent_keys)
    try:
        items = backend.get_items(keys_list)
    except Exception as e:
        ctx.warning(f"Batch parent lookup failed: {e}")
        items = {}
    return {
        key: items[key].get("data", {}).get("title", "Untitled")
        if key in items else f"(parent key: {key})"
        for key in keys_list
    }


@with_zotero_api_lock
def _batch_resolve_annotation_contexts(
    backend, parent_keys: set[str], ctx: Context
) -> dict[str, dict[str, str | None]]:
    """Resolve annotation parent keys to paper and attachment metadata.

    Annotations are children of PDF attachments, which are children of papers.
    This does a two-hop lookup: annotation → attachment → paper. Parents that
    aren't attachments degrade to a one-hop context; parents that couldn't be
    fetched at all are omitted so the caller can supply its own fallback.

    Two backend calls total, one per hop. The chunk loops and per-key
    fallbacks this replaced belonged to the API's 50-key itemKey limit,
    which the backend now handles on its own side.
    """
    try:
        attachment_data = backend.get_items(list(parent_keys))
    except Exception as e:
        ctx.info(f"Batch attachment lookup failed: {e}")
        attachment_data = {}

    grandparent_keys = {
        gp_key
        for item in attachment_data.values()
        if item.get("data", {}).get("itemType") == "attachment"
        and (gp_key := item.get("data", {}).get("parentItem"))
    }

    grandparent_titles: dict[str, str] = {}
    if grandparent_keys:
        try:
            grandparent_titles = {
                key: item.get("data", {}).get("title", "Untitled")
                for key, item in backend.get_items(list(grandparent_keys)).items()
            }
        except Exception as e:
            ctx.info(f"Batch grandparent lookup failed: {e}")

    # Step 3: Map immediate parent keys to stable paper/attachment context.
    # Keys we couldn't fetch are left out so callers can apply their own
    # fallback instead of receiving a placeholder that looks resolved.
    result: dict[str, dict[str, str | None]] = {}
    for parent_key, parent_item in attachment_data.items():
        data = parent_item.get("data", {})
        is_attachment = data.get("itemType") == "attachment"
        gp_key = data.get("parentItem") if is_attachment else None
        if gp_key:
            result[parent_key] = {
                "item_key": gp_key,
                "attachment_key": parent_key,
                "parent_title": (
                    grandparent_titles.get(gp_key)
                    or data.get("title")
                    or f"(key: {gp_key})"
                ),
                "attachment_title": data.get("title") or None,
            }
        else:
            result[parent_key] = {
                "item_key": parent_key,
                "attachment_key": parent_key if is_attachment else None,
                "parent_title": data.get("title") or f"(key: {parent_key})",
                "attachment_title": data.get("title") if is_attachment else None,
            }

    return result


@with_zotero_api_lock
def _batch_resolve_grandparent_titles(
    backend, parent_keys: set[str], ctx: Context
) -> dict[str, str]:
    """Backward-compatible title-only view of annotation parent contexts."""
    contexts = _batch_resolve_annotation_contexts(backend, parent_keys, ctx)
    return {
        key: context["parent_title"] or f"(parent key: {key})"
        for key, context in contexts.items()
    }


@with_zotero_api_lock
def _format_search_results(
    query: str,
    note_results: list[dict],
    annotation_results: list[dict],
    raw_html: bool = False,
) -> str:
    """Format note and annotation search results as consistent markdown."""
    all_results = note_results + annotation_results
    if not all_results:
        return f"No results found for '{query}'"

    output = [f"# Search Results for '{query}'", ""]
    for i, result in enumerate(all_results, 1):
        parent_title = result.get("parent_title")
        parent_info = f' (from "{parent_title}")' if parent_title else ""
        key = result.get("key", "")

        if result.get("type") == "note":
            note_html = result.get("text", "")
            if raw_html:
                # Contextual windowing requires plain-text positions, so in
                # raw mode just emit the full HTML (optionally head-truncated).
                note_text = note_html if len(note_html) <= 2000 else note_html[:2000] + "..."
            else:
                note_text = _utils.clean_html(note_html)
                # Show context around match
                pos = note_text.lower().find(query.lower())
                if pos >= 0:
                    start = max(0, pos - 100)
                    end = min(len(note_text), pos + len(query) + 200)
                    note_text = note_text[start:end] + "..."
                else:
                    note_text = note_text[:500] + "..."

            output.append(f"## Note {i}{parent_info}")
            output.append(f"**Key:** {key}")
            if tags := result.get("tags"):
                tag_list = [f"`{t}`" for t in tags]
                output.append(f"**Tags:** {' '.join(tag_list)}")
            output.append(f"**Content:**\n{note_text}")
            output.append("")

        elif result.get("type") == "annotation":
            anno_type = result.get("annotation_type", "highlight")
            anno_text = result.get("text", "")
            anno_comment = result.get("comment", "")
            page_label = result.get("page_label")
            output.append(f"## Annotation {i}{parent_info}")
            output.append(f"**Type:** {anno_type}")
            output.append(f"**Key:** {key}")
            if page_label:
                output.append(f"**Page:** {page_label}")
            if anno_text:
                output.append(f"**Text:** {anno_text}")
            if anno_comment:
                output.append(f"**Comment:** {anno_comment}")
            output.append("")

    return "\n".join(output)


@with_zotero_api_lock
def search_notes(
    query: str,
    limit: int | str | None = 20,
    raw_html: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Search for notes and annotations in your Zotero library.

    Args:
        query: Search query string
        limit: Maximum number of results to return
        raw_html: If True, return matching notes as raw HTML instead of
            stripped text. Query matching still uses stripped text.
        ctx: MCP context

    Returns:
        Markdown-formatted search results
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty"

    ctx.info(f"Searching Zotero notes for '{query}'")

    limit = _helpers._normalize_limit(limit, default=20)

    note_results: list[dict] = []
    annotation_results: list[dict] = []

    # ---------- Local mode: fast SQLite queries ----------
    if _utils.is_local_mode():
        try:
            from zotero_mcp.local_db import get_local_zotero_reader
            reader = get_local_zotero_reader()
            if reader:
                # Same scope as the API path: the active library only.
                group_id = _client.get_active_group_id()
                local_notes = local_annotations = None
                try:
                    local_notes = reader.search_notes_local(query, limit, group_id=group_id)
                except Exception as e:
                    local_notes = []
                    ctx.warning(f"Local note search failed: {e}")

                try:
                    local_annotations = reader.search_annotations_local(
                        query, limit, group_id=group_id
                    )
                except Exception as e:
                    local_annotations = []
                    ctx.warning(f"Local annotation search failed: {e}")
                finally:
                    reader.close()

                # None: the active library isn't in the local database (e.g.
                # a group not synced here); let the API path answer instead.
                if local_notes is not None and local_annotations is not None:
                    ctx.info(f"Local note search: {len(local_notes)} results")
                    ctx.info(f"Local annotation search: {len(local_annotations)} results")
                    return _format_search_results(
                        query, local_notes, local_annotations, raw_html=raw_html
                    )
        except Exception as e:
            ctx.warning(f"Local search unavailable, falling back to API: {e}")

    # ---------- API mode: separate try/except blocks ----------
    zot = _client.get_zotero_client()
    # The batch resolvers below speak the backend port, not raw pyzotero, so
    # wrap this client rather than reaching past the port with it.
    api_backend = _library.ApiBackend(zot)

    # Notes — always try (this works since upstream PR #136)
    try:
        zot.add_parameters(q=query, qmode="everything", itemType="note", limit=limit)
        notes = zot.items()

        # Batch-resolve parent titles
        parent_keys = {n.get("data", {}).get("parentItem") for n in notes
                       if n.get("data", {}).get("parentItem")}
        parent_titles = _batch_resolve_parent_titles(api_backend, parent_keys, ctx) if parent_keys else {}

        query_lower = query.lower()
        for note in notes:
            data = note.get("data", {})
            note_html = data.get("note", "")
            clean_text = _utils.clean_html(note_html)
            if query_lower not in clean_text.lower():
                continue

            parent_key = data.get("parentItem")
            tags = [t["tag"] for t in data.get("tags", [])]
            note_results.append({
                "type": "note",
                "key": note.get("key", ""),
                "text": note_html,
                "tags": tags,
                "parent_key": parent_key,
                "parent_title": parent_titles.get(parent_key) if parent_key else None,
            })
        ctx.info(f"API note search: {len(note_results)} results")
    except Exception as e:
        ctx.warning(f"Note search failed: {e}")

    # Annotations — separate block so note results survive if this crashes
    try:
        # Use _paginate helper for consistent pagination
        annotations = _helpers._paginate(zot.items, max_items=limit, itemType="annotation")

        # Batch-resolve parent titles for annotations
        anno_parent_keys = set()
        for anno in annotations:
            pk = anno.get("data", {}).get("parentItem")
            if pk:
                anno_parent_keys.add(pk)
        anno_parent_titles = _batch_resolve_grandparent_titles(api_backend, anno_parent_keys, ctx) if anno_parent_keys else {}

        query_lower = query.lower()
        for anno in annotations:
            data = anno.get("data", {})
            anno_text = data.get("annotationText", "")
            anno_comment = data.get("annotationComment", "")
            if query_lower not in (anno_text + " " + anno_comment).lower():
                continue

            parent_key = data.get("parentItem")
            annotation_results.append({
                "type": "annotation",
                "key": anno.get("key", ""),
                "text": anno_text,
                "comment": anno_comment,
                "annotation_type": data.get("annotationType", "highlight"),
                "page_label": data.get("annotationPageLabel"),
                "parent_key": parent_key,
                "parent_title": anno_parent_titles.get(parent_key) if parent_key else None,
            })
        ctx.info(f"API annotation search: {len(annotation_results)} results")
    except Exception as e:
        ctx.warning(f"Annotation search failed: {e}")

    return _format_search_results(query, note_results, annotation_results, raw_html=raw_html)


@mcp.tool(
    name="zotero_get_notes",
    description=(
        "Read notes in the active library. Without query it LISTS notes: an "
        "item's child notes with item_key, else notes library-wide. With "
        "query it SEARCHES note and annotation text (case-insensitive "
        "substring, library-wide, so not with item_key). limit: default 20. "
        "truncate=False returns whole bodies (list mode). raw_html=True "
        "returns the note's HTML, for editing and passing back to "
        "zotero_manage_note(action='update')."
    )
)
def get_notes_tool(
    item_key: str | None = None,
    query: str | None = None,
    limit: int | str | None = 20,
    truncate: bool = True,
    raw_html: bool = False,
    *,
    ctx: Context
) -> str:
    """Dispatch the note-read surface to listing or full-text search."""
    if query is not None and query.strip():
        if item_key:
            return (
                "Error: query and item_key cannot be combined — note search "
                "is library-wide. Call with item_key alone to list one "
                "item's notes, or with query alone to search the library."
            )
        return search_notes(query=query, limit=limit, raw_html=raw_html, ctx=ctx)

    if query is not None:
        return "Error: Search query cannot be empty"

    return get_notes(
        item_key=item_key,
        limit=limit,
        truncate=truncate,
        raw_html=raw_html,
        ctx=ctx,
    )


@mcp.tool(
    name="zotero_manage_note",
    description=(
        "Create, update or trash a note. item_key: the PARENT item for "
        "action='create'; the NOTE's own key for 'update' and 'delete' "
        "(zotero_get_notes finds it). note_text: Markdown with $math$ plus "
        "<u> <s> <sub> <sup> <mark> <span style=\"color:red\"> (or "
        "background-color), or note HTML (sanitized). note_title becomes a "
        "heading and tags are optional (create). update REPLACES the body "
        "unless append=True; to keep formatting, edit the HTML from "
        "zotero_get_notes(raw_html=True) and pass it back whole. delete moves "
        "the note to the Trash (recoverable). Notes only: other items go "
        "through zotero_delete_item."
    )
)
def manage_note(
    action: Literal["create", "update", "delete"],
    item_key: str,
    note_text: str | None = None,
    note_title: str | None = None,
    tags: list[str] | str | None = None,
    append: bool = False,
    *,
    ctx: Context
) -> str:
    """Dispatch the note-write surface to create/update/delete."""
    if action == "create":
        if not note_text:
            return (
                "Error: action='create' requires note_text (the note body). "
                "item_key must be the parent item the note is attached to."
            )
        return create_note(
            item_key=item_key,
            note_title=note_title or "",
            note_text=note_text,
            tags=tags,
            ctx=ctx,
        )

    if action == "update":
        if note_text is None:
            raise ToolError(
                "Error: action='update' requires note_text (the new HTML "
                "body). item_key must be the note's own key."
            )
        return update_note(
            item_key=item_key, note_text=note_text, append=append, ctx=ctx
        )

    if action == "delete":
        if note_text is not None:
            return (
                "Error: action='delete' takes only item_key (the note's own "
                "key); note_text is not applicable. Use action='update' to "
                "change a note's content."
            )
        return delete_note(item_key=item_key, ctx=ctx)

    return (
        f"Error: unknown action '{action}'. "
        "Expected one of: create, update, delete."
    )


@with_zotero_api_lock
def create_note(
    item_key: str,
    note_title: str,
    note_text: str,
    tags: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    """
    Create a new note for a Zotero item.

    Args:
        item_key: Zotero item key/ID to attach the note to
        note_title: Title for the note
        note_text: Markdown (with $math$ and the colour/underline/sub/sup tag subset) or note HTML
        tags: List of tags to apply to the note
        ctx: MCP context

    Returns:
        Confirmation message with the new note key
    """
    try:
        ctx.info(f"Creating note for item {item_key}")
        # Normalize tags (LLMs often pass JSON strings instead of lists)
        tags = _helpers._normalize_str_list_input(tags, "tags") if tags is not None else []
        try:
            read_zot, write_zot, _mode = _helpers.resolve_write_client(
                op_description="creating notes"
            )
            err = None
        except ValueError as e:
            read_zot, write_zot, err = _client.get_zotero_client(), None, f"Error: {e}"

        # First verify the parent item exists, through the client the write's
        # own reads use. With Zotero closed that is the web API, which already
        # has an item added there a moment ago; zotero.sqlite has it only once
        # Zotero has synced, and the local API would refuse the connection.
        try:
            parent = read_zot.item(item_key)
            parent_title = parent["data"].get("title", "Untitled Item")
        except Exception:
            return f"Error: No item found with key: {item_key}"

        # Markdown (or HTML) to the note editor's own HTML, sanitized either way.
        html_content = _note_html.to_note_html(note_text)

        # Use note_title as a visible heading so the argument is not ignored.
        clean_title = (note_title or "").strip()
        if clean_title:
            safe_title = (
                clean_title.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            html_content = _note_html.append_note_html(f"<h1>{safe_title}</h1>", html_content, at_start=True)

        # Prepare the note data
        note_data = {
            "itemType": "note",
            "parentItem": item_key,
            "note": html_content,
            "tags": [{"tag": tag} for tag in (tags or [])]
        }

        if err:
            # Nothing can write through the API. On a Zotero build without the
            # local write endpoints and without web credentials, the connector
            # is the only thing left — but it ignores parentItem, so the note
            # arrives standalone. Say so rather than pretending it worked.
            return _create_note_via_connector(
                item_key, parent_title, html_content, tags
            ) or err

        result = write_zot.create_items([note_data])
        if "success" in result and result["success"]:
            successful = result["success"]
            if len(successful) > 0:
                note_key = next(iter(successful.values()))
                return f"Successfully created note for \"{parent_title}\"\n\nNote key: {note_key}"
            return f"Note creation response was successful but no key was returned: {result}"
        return f"Failed to create note: {result.get('failed', 'Unknown error')}"

    except Exception as e:
        ctx.error(f"Error creating note: {str(e)}")
        return f"Error creating note: {_helpers.format_zotero_error(e)}"


def update_note(
    item_key: str,
    note_text: str,
    append: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Update an existing Zotero note.

    Args:
        item_key: Zotero item key/ID of the note to update
        note_text: New content: Markdown or note HTML, as for create_note
        append: If True, add note_text at the end of the existing note;
            if False (default), replace existing content.
        ctx: MCP context

    Returns:
        Confirmation message
    """
    try:
        ctx.info(f"Updating note {item_key} (append={append})")

        zot, err = _get_note_write_client("updating notes")
        if err:
            raise ToolError(err)

        try:
            item = zot.item(item_key)
        except ResourceNotFoundError as e:
            raise ToolError(f"Error: No item found with key: {item_key}") from e

        data = item.get("data", {})
        if data.get("itemType") != "note":
            raise ToolError(f"Error: Item {item_key} is not a note (itemType={data.get('itemType')})")

        html = _note_html.to_note_html(note_text)
        data["note"] = _note_html.append_note_html(data.get("note", ""), html) if append else html

        resp = zot.update_item(item)
        if _helpers._handle_write_response(resp, ctx):
            return f"Successfully updated note {item_key}"
        raise ToolError(f"Failed to update note {item_key}")

    except ToolError:
        raise
    except Exception as e:
        ctx.error(f"Error updating note: {str(e)}")
        raise ToolError(f"Error updating note: {_helpers.format_zotero_error(e)}") from e


def delete_note(
    item_key: str,
    *,
    ctx: Context
) -> str:
    """
    Move a Zotero note to the Trash.

    Args:
        item_key: Zotero item key/ID of the note to trash
        ctx: MCP context

    Returns:
        Confirmation message
    """
    try:
        ctx.info(f"Trashing note {item_key}")

        zot, err = _get_note_write_client("deleting notes")
        if err:
            return err

        try:
            item = zot.item(item_key)
        except Exception:
            return f"Error: No item found with key: {item_key}"

        data = item.get("data", {})
        if data.get("itemType") != "note":
            return f"Error: Item {item_key} is not a note (itemType={data.get('itemType')})"

        # pyzotero's delete_item() permanently destroys items, and update_item()
        # strips the "deleted" field, so trashing is a direct PATCH with
        # {"deleted": 1} — recoverable by the user.
        ok, detail = _helpers.trash_item(zot, item)
        if ok:
            return f"Successfully trashed note {item_key} (recoverable from Zotero's Trash)"
        return f"Failed to trash note {item_key}: {detail}"

    except Exception as e:
        ctx.error(f"Error trashing note: {str(e)}")
        return f"Error trashing note: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_create_annotation",
    description=(
        "Annotate a PDF (EPUB: highlights and underlines only). One mode per "
        "call: text= highlights that exact text (underline=True underlines it), "
        "matched against the text layer (scanned PDFs will not match); rect=[x, y, width, height] draws an area box "
        "over a figure or table; note=[x, y] places a sticky note at that "
        "point, its text in comment. rect and note are PDF only, normalized "
        "0-1 from the page's top-left: take boxes from zotero_get_page_layout "
        "instead of guessing. attachment_key: the attachment, NOT the parent "
        "item (zotero_get_item_children lists it). page: 1-indexed (EPUB: "
        "chapter). comment, color (hex, default '#ffd400') and tags are "
        "optional. Needs PyMuPDF (the [pdf] extra). Example: "
        "(attachment_key='NHZFE5A7', page=7, rect=[0.15, 0.22, 0.6, 0.35], "
        "comment='Figure 3')."
    )
)
def create_annotation(
    attachment_key: str,
    page: int,
    text: str | None = None,
    rect: list[float] | str | None = None,
    comment: str | None = None,
    color: str = "#ffd400",
    tags: list[str] | str | None = None,
    note: list[float] | str | None = None,
    underline: bool = False,
    *,
    ctx: Context
) -> str:
    """Dispatch to the highlight, area or sticky-note implementation.

    Area mode is selected by the presence of ``rect``. Geometry is mutually
    exclusive with ``text``: Zotero stores highlights and image annotations
    as different annotationTypes with different position semantics, so a
    call carrying both is ambiguous rather than additive.
    """
    has_text = text is not None and text != ""

    if underline and not has_text:
        return "Error: underline applies to text; pass text= with the exact words to underline."

    if note is not None:
        if rect is not None or has_text:
            return "Error: pass only one of text (highlight), rect (area box) or note (sticky note)."
        spec = {"page": page, "note": note, "comment": comment, "color": color, "tags": tags}
        (result,) = create_annotations(attachment_key, [spec], ctx=ctx)
        if not result["ok"]:
            return result["error"]
        return "\n".join([
            "Successfully created sticky note",
            "",
            f"**Annotation Key:** {result['annotation_key']}",
            f"**Page:** {result['page_label']}",
            f"**Color:** {color}",
            f"**Comment:** {comment}",
        ])

    if rect is not None and has_text:
        return (
            "Error: pass either text (highlight mode) or rect (area mode), "
            "not both. Highlights anchor to the text layer; area "
            "annotations anchor to a page rectangle."
        )

    if rect is not None:
        # MCP clients that stringify untyped params (same as the sibling
        # `tags` parameter, see _helpers._normalize_str_list_input) may send
        # rect as JSON text rather than a list.
        normalized_rect = _helpers._normalize_float_list_input(rect, 4, "rect")
        if normalized_rect is None:
            return (
                "Error: rect must be exactly four numbers, "
                "[x, y, width, height], normalized to 0-1. "
                f"Got: {rect!r}"
            )
        x, y, width, height = normalized_rect
        return create_area_annotation(
            attachment_key=attachment_key,
            page=page,
            x=x,
            y=y,
            width=width,
            height=height,
            comment=comment,
            color=color,
            tags=tags,
            ctx=ctx,
        )

    if not has_text:
        return _helpers._format_hint(
            ctx,
            "Error: nothing to annotate. Pass text= with the exact text to "
            "highlight, or rect=[x, y, width, height] (normalized 0-1) to "
            "draw an area box — zotero_get_page_layout returns usable "
            "coordinates.",
            cli="Error: nothing to annotate. Pass --text with the exact text to highlight, "
                "or --rect x,y,width,height (normalized 0-1) to draw an area box. "
                "`zotero-cli layout ATTACHMENT_KEY` returns usable coordinates.",
        )

    return _create_highlight_annotation(
        attachment_key=attachment_key,
        page=page,
        text=text,
        comment=comment,
        color=color,
        tags=tags,
        underline=underline,
        ctx=ctx,
    )


@with_zotero_api_lock
def _create_highlight_annotation(
    attachment_key: str,
    page: int,
    text: str,
    comment: str | None = None,
    color: str = "#ffd400",
    tags: list[str] | str | None = None,
    underline: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Create a highlight or underline annotation on a PDF or EPUB attachment.

    Args:
        attachment_key: Attachment key (e.g., "NHZFE5A7")
        page: For PDF: 1-indexed page number. For EPUB: 1-indexed chapter number.
        text: Exact text to highlight (used to find coordinates/CFI)
        comment: Optional comment on the annotation
        color: Highlight color in hex format (default: "#ffd400" yellow)
        underline: Underline the text instead of highlighting it
        ctx: MCP context

    Returns:
        Confirmation message with the new annotation key
    """
    spec = {"page": page, "text": text, "comment": comment, "color": color, "tags": tags,
            "underline": underline}
    (result,) = create_annotations(attachment_key, [spec], ctx=ctx, allow_epub=True)
    if not result["ok"]:
        return result["error"]

    location = "Chapter" if result["file_type"] == "epub" else "Page"
    response = [
        f"Successfully created {result['type']} annotation",
        "",
        f"**Annotation Key:** {result['annotation_key']}",
        f"**{location}:** {result['page_label']}",
    ]
    if result.get("chapter_found") not in (None, page):
        response.append(
            f"**Note:** Text was found in chapter {result['chapter_found']} (you specified {page})"
        )
    if result.get("continues_on_page"):
        response.append(f"**Note:** The text continues on page {result['continues_on_page']}; "
                        "the highlight covers both parts")
    response.append(f"**Text:** \"{text[:100]}{'...' if len(text) > 100 else ''}\"")
    if comment:
        response.append(f"**Comment:** {comment}")
    response.append(f"**Color:** {color}")
    return "\n".join(response)


def create_area_annotation(
    attachment_key: str,
    page: int,
    x: float,
    y: float,
    width: float,
    height: float,
    comment: str | None = None,
    color: str = "#ffd400",
    tags: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    """
    Create an area/image annotation on a PDF attachment.

    Args:
        attachment_key: PDF attachment key (e.g., "NHZFE5A7")
        page: 1-indexed PDF page number
        x: Normalized left coordinate (0..1)
        y: Normalized top coordinate (0..1)
        width: Normalized width (0..1)
        height: Normalized height (0..1)
        comment: Optional comment on the annotation
        color: Annotation color in hex format
        ctx: MCP context

    Returns:
        Confirmation message with the new annotation key
    """
    error = _rect_error(x, y, width, height)
    if error:
        return error

    spec = {"page": page, "rect": [x, y, width, height], "comment": comment,
            "color": color, "tags": tags}
    (result,) = create_annotations(attachment_key, [spec], ctx=ctx)
    if not result["ok"]:
        return result["error"]

    response = [
        "Successfully created area annotation",
        "",
        f"**Annotation Key:** {result['annotation_key']}",
        f"**Page:** {result['page_label']}",
        f"**Rect (normalized):** x={x:.4f}, y={y:.4f}, width={width:.4f}, height={height:.4f}",
        f"**Color:** {color}",
    ]
    if comment:
        response.append(f"**Comment:** {comment}")
    return "\n".join(response)


#: Annotations sent per create_items call; the Zotero API takes 50 items a request.
_CREATE_BATCH_SIZE = 50
_PDF_ONLY = {"application/pdf": "pdf"}
_PDF_OR_EPUB = {"application/pdf": "pdf", "application/epub+zip": "epub"}


@with_zotero_api_lock
def create_annotations(
    attachment_key: str,
    specs: list[dict],
    *,
    ctx: Context,
    dry_run: bool = False,
    allow_epub: bool = False,
    render_dir: str | None = None,
    existing: Literal["skip", "replace"] | None = None,
) -> list[dict]:
    """Create highlights and area boxes on one attachment, written together.

    Each spec is ``{"page", "text"}`` for a highlight (with
    ``"underline": true``, an underline) or
    ``{"page", "rect": [x, y, width, height]}`` for an area box, or
    ``{"page", "note": [x, y], "comment"}`` for a sticky note, with optional
    ``comment``, ``color`` and ``tags``.

    Work that belongs to the attachment happens once: reading its metadata,
    fetching and verifying the file, reading page labels. Annotations are
    then written up to 50 per request. Creating them one call at a time had
    repeated all of that per annotation.

    With ``dry_run`` nothing is written and no write access is needed; each
    placed highlight reports ``matched_text``, the words its rects cover, so a
    caller can check placement first. ``render_dir`` (PDFs only) also draws
    every placed annotation on its page and writes the PNGs there, each
    result naming its page's image under ``rendered``. The boxes are drawn
    from the position that would be stored, read back through the inverse of
    the writer's transform, never from the coordinates in the spec.

    ``existing`` makes a re-run safe. An entry whose page, type and first 40
    characters of comment (of the highlighted text when there is no comment;
    of its box when there is neither) match an annotation already on the
    attachment is left alone with ``existing="skip"`` (the result says
    ``skipped`` and names the key that is there), or with ``"replace"`` is
    created and only then the old one permanently deleted (``replaced``
    names it). See ``_match_existing`` for the ambiguous case. A dry run
    reports what it would do.

    Returns:
        One dict per spec, in order: ``index`` (1-based), ``page``, ``type``,
        ``ok``, and either ``error`` or ``annotation_key`` (not in a dry run),
        ``page_label``, ``file_type`` and, for highlights and underlines, ``page_found``
        (PDF) or ``chapter_found`` (EPUB).
    """
    results = [
        {"index": index, "page": spec.get("page"), "ok": False,
         "type": _spec_type(spec)}
        for index, spec in enumerate(specs, start=1)
    ]

    def fail_all(message: str) -> list[dict]:
        for result in results:
            result["error"] = message
        return results

    try:
        write_client = None
        if not dry_run:
            write_client, err = _get_note_write_client("creating annotations")
            if err:
                return fail_all(err)

        pending: list[tuple[dict, dict]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path, _filename, file_type, error = _fetch_attachment_file(
                attachment_key, tmpdir, ctx=ctx, meta_client=write_client,
                content_types=_PDF_OR_EPUB if allow_epub else _PDF_ONLY,
                **({"prefer_disk": True} if dry_run else {}),
            )
            if error:
                return fail_all(error)
            # A PDF is opened once and shared by every spec; opening it is
            # also the check that the file is a PDF at all.
            if file_type == "pdf":
                try:
                    from zotero_mcp._pymupdf import fitz
                except ImportError:
                    return fail_all(f"Error: PDF annotations need PyMuPDF. {_utils.install_hint('pdf')}")
                from zotero_mcp.pdf_utils import PageCache

                try:
                    source = fitz.open(file_path)
                    valid = bool(source.is_pdf)
                except Exception:
                    source, valid = None, False
                # What each page (or, for an EPUB, each chapter) holds is read
                # once for the whole batch, not once per annotation.
                cache = PageCache()
            else:
                from zotero_mcp.epub_utils import verify_epub_attachment

                source, valid = file_path, verify_epub_attachment(file_path)
                cache = {}
            if not valid:
                if file_type == "pdf" and source is not None:
                    source.close()
                return fail_all(f"Error: Downloaded file is not a valid {file_type.upper()}")

            try:
                page_labels: dict[int, str] = {}
                asked = [(spec.get("page"), _asked_box(spec)) for spec in specs]
                for position, (result, spec) in enumerate(zip(results, specs)):
                    result["file_type"] = file_type
                    try:
                        payload, details = _annotation_payload(
                            source, file_type, attachment_key, spec, page_labels,
                            with_text=dry_run, cache=cache,
                            avoid=[box for other, (page, box) in enumerate(asked)
                                   if other != position and box and page == spec.get("page")],
                        )
                    except Exception as e:
                        payload, details = None, {"error": f"Error creating annotation: {e}"}
                    result.update(details)
                    if payload is not None:
                        pending.append((result, payload))
                if existing and pending:
                    error = _match_existing(attachment_key, pending, existing)
                    if error:
                        return fail_all(error)
                if render_dir and file_type == "pdf" and pending:
                    _render_planned(source, pending, attachment_key, render_dir)
            finally:
                if file_type == "pdf":
                    source.close()

        if dry_run:
            for result, _payload in pending:
                result["ok"] = True
            return results

        for start in range(0, len(pending), _CREATE_BATCH_SIZE):
            chunk = pending[start:start + _CREATE_BATCH_SIZE]
            ctx.info(f"Creating {len(chunk)} annotation(s)...")
            response = write_client.create_items([payload for _result, payload in chunk])
            success = response.get("success") or {}
            failed = response.get("failed") or {}
            for offset, (result, _payload) in enumerate(chunk):
                key = success.get(str(offset))
                if key:
                    result.update(ok=True, annotation_key=key)
                    # The new annotation is in; only now is the old one removed.
                    for old_key in result.get("replaced", []):
                        try:
                            old = write_client.item(old_key)
                            old_data = old.get("data", {})
                            if (old_data.get("itemType") != "annotation"
                                    or old_data.get("parentItem") != attachment_key):
                                raise LookupError("it is no longer an annotation on this attachment")
                            write_client.delete_item(old)
                        except Exception as e:
                            result["warning"] = (f"created, but the old {old_key} was not deleted ({e}); "
                                                 "delete it by hand")
                else:
                    reason = failed.get(str(offset)) or failed or response
                    result["error"] = f"Failed to create annotation: {reason}"
        return results

    except Exception as e:
        ctx.error(f"Error creating annotations: {str(e)}")
        message = f"Error creating annotation: {_helpers.format_zotero_error(e)}"
        for result in results:
            if not result["ok"] and "error" not in result:
                result["error"] = message
        return results


def _identity(data: dict) -> tuple | None:
    """(page index, type, first 40 characters of comment or text) of an annotation.

    A box or note with neither is told apart by its rects, rounded to whole
    points. ``data`` is a Zotero annotation's fields or a payload built for
    one. None means there is nothing to tell it apart by.
    """
    try:
        position = json.loads(data.get("annotationPosition") or "")
        page_index = position["pageIndex"]
    except (ValueError, KeyError, TypeError):
        return None
    kind = data.get("annotationType")
    words = " ".join((data.get("annotationComment") or data.get("annotationText") or "").split())
    if words:
        return page_index, kind, words[:40]
    rects = position.get("rects") or []
    return (page_index, kind, tuple(round(v) for rect in rects for v in rect)) if rects else None


def _existing_annotations(attachment_key: str) -> dict[tuple[int, str], list[str]]:
    """Annotation keys already on an attachment, by ``_identity``."""
    found: dict[tuple[int, str], list[str]] = {}
    children = _library.get_library_backend().get_children([attachment_key], item_type="annotation")
    for annotation in children.get(attachment_key, []):
        identity = _identity(annotation.get("data", {}))
        if identity:
            found.setdefault(identity, []).append(annotation["key"])
    return found


def _match_existing(attachment_key: str, pending: list[tuple[dict, dict]],
                    existing: str) -> str | None:
    """Apply ``existing`` (see create_annotations) to ``pending`` in place.

    Each annotation on file is matched to at most one entry. With "replace",
    an entry whose identity matches more annotations on file than there are
    entries with it is ambiguous: it fails and nothing is deleted for it.
    Returns an error when the annotations on file cannot be read.
    """
    try:
        on_file = _existing_annotations(attachment_key)
    except Exception as e:
        return ("Error: could not read the annotations already on this attachment, which "
                f"--on-existing needs (is Zotero running?): {_helpers.format_zotero_error(e)}")
    wanted: dict = {}
    for _result, payload in pending:
        wanted[_identity(payload)] = wanted.get(_identity(payload), 0) + 1
    for result, payload in list(pending):
        identity = _identity(payload)
        keys = on_file.get(identity)
        if not keys:
            continue
        if existing == "replace" and len(keys) > wanted[identity]:
            pending.remove((result, payload))
            result["error"] = (f"Error: {len(keys)} annotations on this page match this entry "
                               f"({', '.join(keys)}), so which to replace is unclear; nothing was "
                               "written for it. Delete the stale ones by hand, or reword the comment.")
            continue
        key = keys.pop(0)
        if existing == "skip":
            result.update(ok=True, skipped=True, annotation_key=key)
            pending.remove((result, payload))
        else:
            result["replaced"] = [key]
    return None


def _render_planned(source, pending: list[tuple[dict, dict]], attachment_key: str,
                    render_dir: str) -> None:
    """Draw planned annotations from their would-be stored positions (see create_annotations)."""
    from zotero_mcp.pdf_render import render_annotated_pages

    items = []
    for result, payload in pending:
        position = payload["annotationPosition"]
        items.append({
            "page_index": json.loads(position)["pageIndex"],
            "position": position,
            "color": payload["annotationColor"],
            "label": f"#{result['index']} {payload['annotationComment'][:20]}".strip(),
            "kind": payload["annotationType"],
            "result": result,
        })
    for image in render_annotated_pages(source, items, render_dir, attachment_key):
        for item in items:
            if item["page_index"] == image["page"] - 1:
                item["result"]["rendered"] = image["path"]


@with_zotero_api_lock
def preview_annotations(
    attachment_key: str,
    pages: list[int] | None,
    out_dir: str,
    scale: float = 1.5,
    *,
    ctx: Context,
) -> tuple[list[dict], str | None]:
    """Draw an attachment's stored annotations on PNGs of its pages.

    Reads what Zotero holds (the stored ``annotationPosition`` of every area
    box, highlight, underline and note) and draws it through the inverse of
    the writer's coordinate transform, so a box written to the wrong place
    looks wrong here. Each box is labelled with the start of its comment.

    ``pages`` are 1-indexed; None means every page that has an annotation.

    Returns:
        (images, error): one ``{"page", "path", "annotations", ...}`` per PNG.
    """
    from zotero_mcp.pdf_render import render_annotated_pages
    from zotero_mcp.pdf_utils import open_pdf

    try:
        stored = _library.get_library_backend().get_children(
            [attachment_key], item_type="annotation").get(attachment_key, [])
    except Exception as e:
        return [], f"Error reading annotations: {_helpers.format_zotero_error(e)}"

    items = []
    for annotation in stored:
        data = annotation.get("data", {})
        try:
            position = json.loads(data.get("annotationPosition") or "")
        except ValueError:
            continue
        if not isinstance(position, dict) or not isinstance(position.get("pageIndex"), int):
            continue
        comment = (data.get("annotationComment") or "").strip()
        items.append({
            "page_index": position["pageIndex"],
            "position": position,
            "color": data.get("annotationColor"),
            "label": comment[:24] or annotation.get("key", ""),
            "kind": data.get("annotationType"),
        })
    if not items and pages is None:
        return [], f"No annotations with a stored position on attachment {attachment_key}."

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path, _name, _type, error = _fetch_attachment_file(
            attachment_key, tmpdir, ctx=ctx, prefer_disk=True)
        if error:
            return [], error
        with open_pdf(file_path) as doc:
            if pages and max(pages) > len(doc):
                return [], f"Error: page {max(pages)} out of range (PDF has {len(doc)} pages)"
            return render_annotated_pages(doc, items, out_dir, attachment_key,
                                          pages=pages, scale=scale), None


def _annotation_payload(
    source,
    file_type: str,
    attachment_key: str,
    spec: dict,
    page_labels: dict[int, str],
    *,
    with_text: bool = False,
    cache=None,
    avoid=None,
) -> tuple[dict | None, dict]:
    """Zotero annotation data for one spec, and what to report about it.

    ``source`` is the open PDF document, or the EPUB's path. ``cache`` is
    what the specs of one file share: a ``pdf_utils.PageCache`` for a PDF, a
    dict for an EPUB. ``avoid`` is the boxes the other specs ask for on the
    same page, which ``rect: "auto"`` must not reach into.

    Returns:
        (payload, details). ``payload`` is None when the spec cannot be
        placed, and ``details`` then carries ``error``. ``page_labels`` caches
        labels across the specs of one file.
    """
    from zotero_mcp.pdf_utils import (
        build_annotation_position,
        build_area_position_data,
        build_note_position_data,
        find_text_position,
        get_page_label,
        text_in_rects,
    )

    page = spec.get("page")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        return None, {"error": "Error: page must be a positive integer"}

    text, rect, note = spec.get("text"), spec.get("rect"), spec.get("note")
    if sum(v is not None and v != "" for v in (text, rect, note)) > 1:
        return None, {"error": "Error: pass only one of text (highlight), rect (area box) or note (sticky note)"}
    underline = spec.get("underline", False)
    if not isinstance(underline, bool):
        return None, {"error": f"Error: underline must be true or false. Got: {underline!r}"}
    if underline and not text:
        return None, {"error": "Error: underline applies to text; give the exact words to underline"}

    tags = spec.get("tags")
    tag_list = _helpers._normalize_str_list_input(tags, "tags") if tags is not None else []

    def annotation(annotation_type: str, **fields) -> dict:
        # Zotero refuses the item unless annotationType precedes every other
        # annotation property ("annotationType must be set before other
        # annotation properties"), so this key order is load-bearing.
        return {
            "itemType": "annotation",
            "parentItem": attachment_key,
            "annotationType": annotation_type,
            **fields,
            "annotationComment": spec.get("comment") or "",
            "annotationColor": spec.get("color") or "#ffd400",
            "tags": [{"tag": t} for t in tag_list],
        }

    def label_of(number: int) -> str:
        if number not in page_labels:
            page_labels[number] = get_page_label(source, number)
        return page_labels[number]

    if rect is not None:
        if file_type != "pdf":
            return None, {"error": "Error: area annotations need a PDF attachment"}
        auto = None
        if isinstance(rect, str) and rect.strip().lower() == "auto":
            rect, auto, error = _fit_box(source, page, spec.get("near"), avoid)
            if error:
                return None, {"error": error}
        box = _helpers._normalize_float_list_input(rect, 4, "rect")
        if box is None:
            return None, {"error": (
                "Error: rect must be exactly four numbers, [x, y, width, height], "
                f"normalized to 0-1. Got: {rect!r}"
            )}
        error = _rect_error(*box)
        if error:
            return None, {"error": error}
        position = build_area_position_data(source, page, *box, cache=cache)
        if "error" in position:
            return None, {"error": f"Error: {position['error']}"}
        label = label_of(page)
        payload = annotation(
            "image",
            annotationSortIndex=position["sort_index"],
            annotationPosition=build_annotation_position(position["pageIndex"], position["rects"]),
            annotationPageLabel=label,
        )
        return payload, {"page_label": label, **({"auto": auto} if auto else {})}

    if note is not None:
        if file_type != "pdf":
            return None, {"error": "Error: sticky notes need a PDF attachment"}
        point = _helpers._normalize_float_list_input(note, 2, "note")
        if point is None or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in point):
            return None, {"error": (
                "Error: note must be a point [x, y], normalized to 0-1 from the "
                f"page's top-left. Got: {note!r}"
            )}
        if not spec.get("comment"):
            return None, {"error": "Error: a sticky note needs a comment (its text)"}
        position = build_note_position_data(source, page, *point, cache=cache)
        if "error" in position:
            return None, {"error": f"Error: {position['error']}"}
        label = label_of(page)
        payload = annotation(
            "note",
            annotationSortIndex=position["sort_index"],
            annotationPosition=build_annotation_position(position["pageIndex"], position["rects"]),
            annotationPageLabel=label,
        )
        return payload, {"page_label": label}

    if not text:
        return None, {"error": "Error: nothing to annotate. Pass text (highlight), rect (area box) or note (sticky note)."}

    if file_type == "epub":
        from zotero_mcp.epub_utils import find_text_in_epub

        position = find_text_in_epub(source, page, text, cache=cache)
        if "error" in position:
            return None, {"error": _describe_text_miss(position, text, file_type)}
        chapter = position["chapter_found"]
        # The sort index Zotero's reader writes: the 0-based spine position,
        # then the characters of that chapter before the highlight. Zotero's
        # own EPUB annotations leave pageLabel empty, and navigation needs that.
        payload = annotation(
            "underline" if underline else "highlight",
            annotationText=text,
            annotationSortIndex=f"{position['spine_index']:05d}|{position['char_position']:08d}",
            annotationPosition=position["annotation_position"],
        )
        details = {"page_label": "", "chapter_found": chapter}
        if with_text:
            details["matched_text"] = position.get("matched_text", text)
        return payload, details

    position = find_text_position(source, page, text, cache=cache)
    if position.get("unreadable"):
        return None, {"error": f"Error: {position['error']}", "unreadable_text": True}
    if "error" in position:
        return None, {"error": _describe_text_miss(position, text, file_type),
                      "candidates": position.get("candidates") or []}
    # The text may sit on a neighbouring page; label the page it was found on.
    page_found = position["pageIndex"] + 1
    label = label_of(page_found)
    payload = annotation(
        "underline" if underline else "highlight",
        annotationText=text,
        annotationSortIndex=position["sort_index"],
        annotationPosition=build_annotation_position(
            position["pageIndex"], position["rects"], position.get("nextPageRects")),
        annotationPageLabel=label,
    )
    details = {"page_label": label, "page_found": page_found}
    if position.get("nextPageRects"):
        # The quote runs across a page break; one annotation holds both parts.
        details["continues_on_page"] = page_found + 1
    if with_text:
        from zotero_mcp.pdf_utils import zotero_rects_to_shown

        details["matched_text"] = text_in_rects(source, position["pageIndex"], position["rects"])
        # The boxes covered, as [x, y, w, h] on the page as shown (the form
        # --rect, candidates and `list --positions` use), to check coverage
        # without rendering.
        details["rects"] = zotero_rects_to_shown(source[position["pageIndex"]], position["rects"])
        if position.get("nextPageRects"):
            details["matched_text"] += " " + text_in_rects(
                source, position["pageIndex"] + 1, position["nextPageRects"])
            details["next_page_rects"] = zotero_rects_to_shown(
                source[position["pageIndex"] + 1], position["nextPageRects"])
    return payload, details


def _fit_box(source, page: int, near, avoid=None) -> tuple[list[float] | None, dict | None, str | None]:
    """Resolve ``"rect": "auto"``: (rect, how it was chosen, error).

    ``near`` is the optional ``[x, y, w, h]`` hint, ``avoid`` the boxes other
    entries ask for on the page. See ``pdf_layout.auto_box``.
    """
    from zotero_mcp import pdf_layout

    if near is not None:
        near = _helpers._normalize_float_list_input(near, 4, "near")
        if near is None or _rect_error(*near):
            return None, None, "Error: near must be four numbers x,y,width,height, normalized to 0-1"
    found = pdf_layout.auto_box(source, page, near, avoid)
    if "error" in found:
        return None, None, f"Error: rect auto: {found['error']}"
    rect = [round(v, 4) for v in found["rect"]]
    return rect, {"rect": rect, "source": found["source"], "confidence": found["confidence"],
                  "note": found["note"]}, None


def _asked_box(spec: dict) -> list[float] | None:
    """The ``[x, y, w, h]`` box an area spec asks for: its rect, or for ``auto`` its hint."""
    rect = spec.get("rect")
    box = spec.get("near") if isinstance(rect, str) else rect
    return _helpers._normalize_float_list_input(box, 4, "rect") if box is not None else None


def _spec_type(spec: dict) -> str:
    if spec.get("rect") is not None:
        return "area"
    if spec.get("note") is not None:
        return "note"
    return "underline" if spec.get("underline") is True else "highlight"


def _rect_error(x, y, width, height) -> str | None:
    """The first problem with a normalized [x, y, width, height] box, or None."""
    from math import isfinite

    for name, value in {"x": x, "y": y, "width": width, "height": height}.items():
        if not isinstance(value, (int, float)) or not isfinite(value):
            return f"Error: {name} must be a finite number"
    if x < 0 or x > 1:
        return "Error: x must be between 0 and 1"
    if y < 0 or y > 1:
        return "Error: y must be between 0 and 1"
    if width <= 0 or width > 1:
        return "Error: width must be greater than 0 and at most 1"
    if height <= 0 or height > 1:
        return "Error: height must be greater than 0 and at most 1"
    if x + width > 1:
        return "Error: Rectangle must fit within the page width (x + width must be <= 1)"
    if y + height > 1:
        return "Error: Rectangle must fit within the page height (y + height must be <= 1)"
    return None


def _describe_text_miss(position_data: dict, text: str, file_type: str) -> str:
    """Why a highlight's text was not found, with the nearest match if any."""
    location_type = "page" if file_type == "pdf" else "chapter"
    lines = [
        f"Error: {position_data['error']}",
        "",
        f"Text searched: \"{text[:100]}{'...' if len(text) > 100 else ''}\"",
    ]

    best_score = position_data.get("best_score", 0)
    best_match = position_data.get("best_match")
    candidates = position_data.get("candidates") or []

    if candidates:
        lines.extend(["", "NEAREST MATCHES (page, similarity, text, then its box x,y,w,h on the page):"])
        for candidate in candidates:
            x, y, w, h = candidate["rect"]
            lines.append(f'  p{candidate["page"]}  {candidate["score"]:.0%}  '
                         f'"{candidate["best_match"][:120]}"  [{x:.4f},{y:.4f},{w:.4f},{h:.4f}]')
        lines.extend(["", "TIP: copy the exact words of the closest one, or shorten the phrase until it matches."])
    elif best_score >= 0.5 and best_match:
        suggestion = best_match[:150].strip()
        if len(best_match) > 150:
            suggestion += "..."
        lines.extend(["", "=" * 50, f"DID YOU MEAN (score: {best_score:.0%}):", "",
                      f'  "{suggestion}"', ""])
        if position_data.get("page_found"):
            lines.append(f"  (Found on page {position_data['page_found']})")
        lines.extend(["=" * 50, "", "TIP: Copy the exact text from the PDF instead of paraphrasing."])
    elif best_score > 0:
        lines.extend(["", "Debug info:", f"  Best match score: {best_score:.2f} (too low for suggestion)"])
        if best_match:
            lines.append(f"  Best match text: \"{best_match[:80]}...\"")
        found_location = position_data.get("page_found") or position_data.get("chapter_found")
        if found_location:
            lines.append(f"  Found in {location_type}: {found_location}")

    searched = position_data.get("pages_searched") or position_data.get("chapters_searched")
    if searched:
        lines.append(f"  {location_type.title()}s searched: {searched}")

    if best_score < 0.5 and not candidates:
        lines.extend([
            "",
            "Tips:",
            f"- Copy the exact text from the {file_type.upper()} (don't paraphrase)",
            "- Try a shorter, unique phrase from the beginning",
            f"- Check that the {location_type} number is correct",
        ])
    return "\n".join(lines)


def _format_page_layout(
    layout: dict,
    attachment_key: str,
    page: int,
    filename: str,
    hint_style: Literal["mcp", "cli"] = "mcp",
) -> str:
    """Render detect_page_regions output as markdown for the LLM.

    ``hint_style`` picks how the closing example is written: as an MCP tool
    call, or as the zotero-cli command a shell user can paste.
    """
    regions = layout["regions"]
    warnings = layout.get("warnings", [])
    page_label = layout.get("pageLabel", str(page))

    lines = [
        f"# Page layout: {filename}, page {page} (label: {page_label})",
        "",
    ]

    for warning in warnings:
        lines.append(f"**Warning:** {warning}")
    if warnings:
        lines.append("")

    if not regions:
        lines.append(
            f"No figure/table regions detected on page {page}. "
            "The page may be text-only or a scanned image. "
            "You can still create an area annotation by passing explicit coordinates."
        )
        return "\n".join(lines)

    plural = "s" if len(regions) != 1 else ""
    lines.extend([
        f"**{len(regions)} region{plural} detected.**",
        "",
        "| # | source | x | y | width | height | caption | confidence |",
        "|---|--------|---|---|-------|--------|---------|------------|",
    ])

    for region in regions:
        x, y, width, height = region["bbox"]
        caption = region.get("caption_text") or "(none)"
        if len(caption) > 80:
            caption = caption[:77] + "..."
        caption = caption.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {region['region_id']} | {region['source']} | {x:.4f} | {y:.4f} "
            f"| {width:.4f} | {height:.4f} | {caption} | {region['confidence']} |"
        )

    first_x, first_y, first_w, first_h = regions[0]["bbox"]
    if hint_style == "cli":
        lines.extend([
            "",
            "To box a region, pass its bbox as --rect — e.g. for region 1:",
            "```",
            f"zotero-cli annotations create --attachment-key {attachment_key} "
            f"--page {page} --rect {first_x:.4f},{first_y:.4f},{first_w:.4f},{first_h:.4f} "
            "--comment '...'",
            "```",
        ])
    elif hint_style == "mcp":
        lines.extend([
            "",
            "To annotate a region, pass its bbox to zotero_create_annotation "
            "as rect — e.g. for region 1:",
            "```",
            f"zotero_create_annotation(attachment_key='{attachment_key}', "
            f"page={page}, rect=[{first_x:.4f}, {first_y:.4f}, "
            f"{first_w:.4f}, {first_h:.4f}], comment='...')",
            "```",
        ])

    return "\n".join(lines)


def detect_layouts(
    attachment_key: str,
    pages: list[int] | None,
    *,
    panels: bool = False,
    ctx: Context,
) -> tuple[list[dict], str, str | None]:
    """Detect figure/table regions on several pages of one PDF attachment.

    The attachment is fetched once for all pages. ``pages=None`` means every
    page. Shared by the MCP tool (one page) and ``zotero-cli layout`` (any
    number of pages). ``panels`` also splits figures at their panel letters.

    Returns:
        (layouts, filename, error). Each layout is detect_page_regions output
        plus a 1-indexed ``page``. On failure ``error`` is the message and
        ``layouts`` is empty.
    """
    from contextlib import ExitStack

    from zotero_mcp import pdf_layout
    from zotero_mcp.pdf_utils import open_pdf

    layouts = []
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path, filename, _file_type, error_message = _fetch_attachment_file(attachment_key, tmpdir, ctx=ctx)
        if error_message:
            return [], filename, error_message

        # One open document for every page, rather than reopening per page.
        # A file that will not open is handed over by path instead, so
        # detection reports it ("Could not open PDF") rather than raising.
        with ExitStack() as stack:
            try:
                source = stack.enter_context(open_pdf(file_path))
                page_count = len(source)
            except Exception:
                source, page_count = file_path, 1
            if pages is None:
                pages = list(range(1, page_count + 1))
            for page in pages:
                ctx.info(f"Detecting regions on page {page}...")
                layout = pdf_layout.detect_page_regions(source, page, **({"panels": True} if panels else {}))
                if "error" in layout:
                    return [], filename, f"Error: {layout['error']}"
                layouts.append({**layout, "page": page})

    return layouts, filename, None


def _download_clients():
    """(local API client, web API client) for fetching an attachment's file."""
    web_client = _client.get_web_zotero_client()
    if web_client:
        _helpers.apply_library_override(web_client, _client.get_active_library())
    return _client.get_local_zotero_client(), web_client


def _fetch_attachment_file(
    attachment_key: str,
    tmpdir: str,
    *,
    ctx: Context,
    meta_client=None,
    content_types: dict[str, str] = _PDF_ONLY,
    prefer_disk: bool = False,
) -> tuple[str | None, str, str, str | None]:
    """Resolve a PDF (or EPUB) attachment and put a readable copy in ``tmpdir``.

    ``meta_client`` is where the attachment's metadata is read; a writer
    passes its write client, so a hybrid setup checks the library it is about
    to write to. ``content_types`` maps accepted MIME types to file types.
    ``prefer_disk`` uses the file Zotero already holds on this machine, found
    through zotero.sqlite, before asking any client; a caller that only reads
    the file (a dry run) then works with Zotero closed.

    Returns:
        (file_path, filename, file_type, error). ``error`` is a user-facing
        message and ``file_path`` is None when the attachment is missing, of
        the wrong type, or could not be fetched.
    """
    # In local mode zotero.sqlite answers both questions, the attachment's
    # metadata and where its file is, so the API clients are built only when
    # the file is not on this machine. A writer passes meta_client and keeps
    # the API path.
    if prefer_disk:
        try:
            on_disk = _library.attachment_path_for(attachment_key, own_only=True)
        except Exception:
            on_disk = None
        file_type = {"pdf": "pdf", "epub": "epub"}.get(on_disk.suffix.lower().lstrip(".")) if on_disk else None
        if file_type in content_types.values() and on_disk.stat().st_size > 0:
            return str(on_disk), on_disk.name, file_type, None

    from_sqlite = meta_client is None and _utils.is_local_mode()
    if not from_sqlite:
        local_client, web_client = _download_clients()
        if meta_client is None:
            # Not local mode, so a group library is reached through the web client.
            meta_client = web_client if web_client is not None else local_client
            if meta_client is None:
                return None, "", "", (
                    "Error: No Zotero client configured.\n\n"
                    "Configure either local Zotero (with 'Allow other applications "
                    "on this computer to communicate with Zotero' enabled) or Web "
                    "API credentials:\n" + _WEB_API_ENV_VARS
                )

    try:
        if from_sqlite:
            item = _library.get_library_backend().get_item(attachment_key)
            if item is None:
                raise LookupError("not in zotero.sqlite")
        else:
            item = meta_client.item(attachment_key)
        attachment_data = item.get("data", {})
        if attachment_data.get("itemType") != "attachment":
            return None, "", "", f"Error: Item {attachment_key} is not an attachment"
        content_type = attachment_data.get("contentType", "")
        file_type = content_types.get(content_type)
        if file_type is None:
            wanted = "a PDF attachment" if content_types is _PDF_ONLY else "a PDF or EPUB"
            return None, "", "", (
                f"Error: Attachment {attachment_key} is not {wanted} (type: {content_type})"
            )
        filename = attachment_data.get("filename", f"{attachment_key}.{file_type}")
    except Exception as e:
        return None, "", "", f"Error: No attachment found with key: {attachment_key} ({e})"

    if from_sqlite:
        local_path = _library.attachment_path_for(attachment_key)
        if local_path is not None and local_path.stat().st_size > 0:
            return str(local_path), filename, file_type, None
        local_client, web_client = _download_clients()

    file_path, error_message = _download_attachment_for_processing(
        attachment_key,
        filename,
        tmpdir,
        local_client=local_client,
        web_client=web_client,
        ctx=ctx,
    )
    if error_message:
        return None, filename, file_type, error_message
    return file_path, filename, file_type, None


@mcp.tool(
    name="zotero_get_page_layout",
    description=(
        "Detect figure, table and display-equation regions on one PDF page "
        "and return their boxes (x, y, width, height, normalized 0-1), each "
        "with its caption or equation number, a confidence and a ready-made "
        "zotero_create_annotation call. Use it before an area annotation "
        "instead of guessing coordinates. Boxes cover the graphic itself: "
        "labels inside a figure or unruled table headers can fall outside, "
        "and confidence reflects caption matching, not box completeness. "
        "attachment_key: the PDF attachment, NOT the parent item "
        "(zotero_get_item_children lists it). page: 1-indexed. PDFs only."
    )
)
def get_page_layout(
    attachment_key: str,
    page: int,
    *,
    ctx: Context
) -> str:
    """
    Detect figure/table regions on a PDF page for area annotation grounding.

    Args:
        attachment_key: PDF attachment key (e.g., "NHZFE5A7")
        page: 1-indexed PDF page number
        ctx: MCP context

    Returns:
        Markdown table of detected regions with normalized bounding boxes
    """
    try:
        ctx.info(f"Detecting page layout on attachment {attachment_key}, page {page}")

        if not isinstance(page, int) or page < 1:
            return "Error: page must be a positive 1-indexed page number"

        layouts, filename, error_message = detect_layouts(attachment_key, [page], ctx=ctx)
        if error_message:
            return error_message

        return _format_page_layout(layouts[0], attachment_key, page, filename)

    except Exception as e:
        ctx.error(f"Error detecting page layout: {str(e)}")
        return f"Error detecting page layout: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_update_annotation",
    description=(
        "Update an existing Zotero annotation. Editable fields: text (highlight text), "
        "comment, color (hex like '#ffd400'), and tags. "
        "Tags can be replaced wholesale via `tags`, or edited incrementally via "
        "`add_tags`/`remove_tags` (mutually exclusive with `tags`). "
        "Position/page/sortIndex are anchored to the PDF/EPUB geometry and are not editable."
    )
)
def update_annotation(
    annotation_key: str,
    text: str | None = None,
    comment: str | None = None,
    color: str | None = None,
    tags: list[str] | str | None = None,
    add_tags: list[str] | str | None = None,
    remove_tags: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    return change_annotation(
        annotation_key, text=text, comment=comment, color=color, tags=tags,
        add_tags=add_tags, remove_tags=remove_tags, ctx=ctx,
    )


def _annotation_type_first(data: dict) -> dict:
    """``data`` with annotationType ahead of every other annotation* key.

    Zotero refuses an annotation write unless annotationType comes before the
    other annotation properties, and an item read back from the API gives no
    such promise, so every update puts the key first.
    """
    if "annotationType" not in data:
        return data
    ordered, placed = {}, False
    for key, value in data.items():
        if key == "annotationType":
            continue
        if key.startswith("annotation") and not placed:
            ordered["annotationType"], placed = data["annotationType"], True
        ordered[key] = value
    ordered.setdefault("annotationType", data["annotationType"])
    return ordered


def _move_area_annotation(zot, data: dict, rect, page, ctx) -> tuple[str | None, str | None]:
    """Point an area annotation's stored position at a new box or page.

    Goes through the same ``_annotation_payload`` that ``create`` uses, so the
    position, sort index and page label are written exactly as a new box's
    would be, rotated pages included. Returns ``(change line, error)``.
    """
    from zotero_mcp.pdf_utils import open_pdf, union_box, zotero_rects_to_shown

    if data.get("annotationType") != "image":
        return None, (
            "Error: only area (image) annotations can be moved or resized; a highlight "
            "follows its text. Delete it and create it again."
        )
    attachment_key = data.get("parentItem")
    try:
        stored = json.loads(data.get("annotationPosition") or "{}")
    except (TypeError, ValueError):
        stored = {}
    if not attachment_key or not isinstance(stored.get("pageIndex"), int) or not stored.get("rects"):
        return None, "Error: this annotation has no stored position to move."

    with tempfile.TemporaryDirectory() as tmpdir:
        file_path, _name, _type, error = _fetch_attachment_file(
            attachment_key, tmpdir, ctx=ctx, meta_client=zot)
        if error:
            return None, error
        with open_pdf(file_path) as doc:
            target = page if page is not None else stored["pageIndex"] + 1
            if rect is None:
                # Page only: the box keeps its place on the page.
                if stored["pageIndex"] >= len(doc):
                    return None, "Error: the annotation's page is not in this PDF."
                rect = union_box(zotero_rects_to_shown(doc[stored["pageIndex"]], stored["rects"]))
            payload, details = _annotation_payload(
                doc, "pdf", attachment_key, {"page": target, "rect": rect}, {})
    if payload is None:
        return None, details["error"]
    for key in ("annotationPosition", "annotationSortIndex", "annotationPageLabel"):
        data[key] = payload[key]
    x, y, w, h = rect
    return f"- **position**: page {target}, x={x:.4f}, y={y:.4f}, width={w:.4f}, height={h:.4f}", None


def change_annotation(
    annotation_key: str,
    text: str | None = None,
    comment: str | None = None,
    color: str | None = None,
    tags: list[str] | str | None = None,
    add_tags: list[str] | str | None = None,
    remove_tags: list[str] | str | None = None,
    rect: list[float] | None = None,
    page: int | None = None,
    *,
    ctx: Context
) -> str:
    """Update an annotation; the MCP tool leaves ``rect`` and ``page`` out.

    ``rect`` is ``[x, y, width, height]`` normalized to the page as displayed,
    the convention ``create`` takes, and ``page`` is 1-indexed. Either moves
    an area box in place and keeps its key.
    """
    try:
        if tags is not None and (add_tags is not None or remove_tags is not None):
            return (
                "Error: Cannot use 'tags' (replace all) together with "
                "'add_tags'/'remove_tags' (incremental). Use one approach or the other."
            )

        ctx.info(f"Updating annotation {annotation_key}")

        zot, err = _get_note_write_client("updating annotations")
        if err:
            return err

        try:
            item = zot.item(annotation_key)
        except Exception:
            return f"Error: No item found with key: {annotation_key}"

        data = item.get("data", {})
        if data.get("itemType") != "annotation":
            return (
                f"Error: Item {annotation_key} is not an annotation "
                f"(itemType={data.get('itemType')})"
            )

        changes = []
        if text is not None:
            data["annotationText"] = text
            changes.append("- **text**: updated")
        if comment is not None:
            data["annotationComment"] = comment
            changes.append("- **comment**: updated")
        if color is not None:
            data["annotationColor"] = color
            changes.append(f"- **color**: {color}")

        if tags is not None:
            tag_list = _helpers._normalize_str_list_input(tags, "tags")
            data["tags"] = [{"tag": t} for t in tag_list]
            changes.append(f"- **tags**: replaced with {tag_list}")
        elif add_tags is not None or remove_tags is not None:
            to_add = _helpers._normalize_str_list_input(add_tags, "add_tags")
            to_remove = set(_helpers._normalize_str_list_input(remove_tags, "remove_tags"))
            data["tags"] = _helpers._apply_tag_changes(
                data.get("tags", []), [{"tag": t} for t in to_add], to_remove
            )
            if add_tags is not None:
                changes.append(f"- **tags**: added {to_add}")
            if remove_tags is not None:
                changes.append(f"- **tags**: removed {list(to_remove)}")

        if rect is not None or page is not None:
            if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
                return "Error: page must be a positive integer"
            if rect is not None:
                error = _rect_error(*rect)
                if error:
                    return error
            change, error = _move_area_annotation(zot, data, rect, page, ctx)
            if error:
                return error
            changes.append(change)

        if not changes:
            return "No changes to apply."

        item["data"] = _annotation_type_first(data)
        resp = zot.update_item(item)
        if _helpers._handle_write_response(resp, ctx):
            return (
                f"Successfully updated annotation `{annotation_key}`:\n\n"
                + "\n".join(changes)
            )
        return f"Failed to update annotation {annotation_key}"

    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        ctx.error(f"Error updating annotation: {e}")
        return f"Error updating annotation: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_delete_annotation",
    description=(
        "Permanently delete a Zotero annotation. This cannot be undone. Annotations "
        "are deleted outright, as Zotero's own PDF reader does: a trashed annotation "
        "stays visible in the reader with no way to remove it there."
    )
)
def delete_annotation(
    annotation_key: str,
    *,
    ctx: Context
) -> str:
    try:
        ctx.info(f"Deleting annotation {annotation_key}")

        zot, err = _get_note_write_client("deleting annotations")
        if err:
            return err

        try:
            item = zot.item(annotation_key)
        except Exception:
            return f"Error: No item found with key: {annotation_key}"

        data = item.get("data", {})
        if data.get("itemType") != "annotation":
            return (
                f"Error: Item {annotation_key} is not an annotation "
                f"(itemType={data.get('itemType')})"
            )

        # pyzotero raises on a refused write and returns True otherwise.
        zot.delete_item(item)
        return f"Successfully deleted annotation {annotation_key}"

    except Exception as e:
        ctx.error(f"Error deleting annotation: {str(e)}")
        return f"Error deleting annotation: {_helpers.format_zotero_error(e)}"
