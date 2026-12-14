"""Write / mutation tool functions for the Zotero MCP server."""

import contextlib
import copy
import difflib
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
import time as _time
import xml.etree.ElementTree as ET
from typing import Literal, NamedTuple
from urllib.parse import unquote, urljoin, urlparse

import requests
from pyzotero.zotero_errors import TooManyRequestsError, TooManyRetriesError
from unidecode import unidecode

from zotero_mcp import citation_import as _citation_import
from zotero_mcp import client as _client
from zotero_mcp import library as _library
from zotero_mcp import schema as _schema
from zotero_mcp import utils as _utils
from zotero_mcp._app import mcp
from zotero_mcp._context import Context
from zotero_mcp.client import (
    ZoteroApiBusyError,
    with_zotero_api_lock,
    zotero_api_lock,
)
from zotero_mcp.html_metadata import (
    EmbeddedMetadata,
    extract_embedded_metadata,
)
from zotero_mcp.identifiers import doi_match_key, metadata_match_keys
from zotero_mcp.tools import _helpers

# Accessed as _helpers.X so that monkeypatch/mock on the module attribute works.
CROSSREF_TYPE_MAP = _helpers.CROSSREF_TYPE_MAP

# New-item document imports only. Existing-item attachments accept any regular
# file; URL attach mode remains PDF-only. Keep .json out so `add x.json`
# remains a CSL-JSON import (#703).
_FILE_IMPORT_EXTS = {".pdf", ".epub", ".djvu", ".doc", ".docx", ".odt", ".rtf",
                        ".md", ".yaml", ".yml"}


def _resolve_collections_arg(
    read_zot,
    collections,
    ctx,
    *,
    create_missing: bool = False,
    write_zot=None,
) -> list[str]:
    """Normalize the caller's ``collections`` argument and resolve every spec
    (key, name, or '/'-path) to a live collection key.

    Raises ValueError with a user-facing message on unknown or ambiguous
    specs — callers should fail the add *before* creating an item, so a typo
    can't produce an unfiled or invisibly-filed item.
    """
    specs = _helpers._normalize_str_list_input(collections, "collections")
    if not specs:
        return []
    return _helpers.resolve_collection_specs(
        read_zot, specs,
        create_missing=create_missing, write_zot=write_zot, ctx=ctx,
    )


def _split_multi_value(raw, field_name: str, validator) -> list[str]:
    """Split a batch-identifier argument (DOI/URL/ISBN) into tokens.

    Structured input — a list, or a string that opens with ``[``/``{`` —
    goes to ``_normalize_str_list_input`` unchanged: the caller shaped it
    deliberately, so a JSON array is a batch and a JSON object is the error
    that helper already reports.

    A plain string splits on newlines unconditionally, since no identifier
    can contain one. Commas are the ambiguous case — they are ordinary
    characters inside these identifiers, as query strings routinely show
    and as ``_normalize_doi``'s own ``10.\\d{4,9}/\\S+`` allows — so a line
    splits on commas unless doing so would break an identifier that works
    as it stands. Concretely, it splits when either:

    * every comma-token is independently valid, so the reading is
      unambiguous (``10.1/a,10.2/b``, or two ISBNs — a comma can never
      occur inside a valid ISBN, so those always split); or
    * the whole line is *not* a valid identifier, so there is nothing to
      protect and splitting is the only reading that can produce anything
      (``9780199735815, 9781234567890`` where the second fails its
      checksum — one bad token must not cost its neighbours).

    It keeps the line whole only when the tokens don't all validate *and*
    the line itself does — ``https://example.com/p?ids=1,2``, which
    unconditional splitting turned into a truncated page plus a junk
    sibling item titled ``2``.

    Applying this per line rather than to the whole string keeps the mixed
    case right: in ``"https://a.com/x?ids=1,2\\nhttps://b.com"`` the newline
    separates and the comma does not.

    ``validator`` is the same normalizer ``detect_source_type`` uses for
    this identifier type, so detection and splitting agree by construction
    rather than by keeping two copies of the rule in step.
    """
    if not isinstance(raw, str):
        return _helpers._normalize_str_list_input(raw, field_name)

    stripped = raw.strip()
    if stripped[:1] in ("[", "{"):
        return _helpers._normalize_str_list_input(stripped, field_name)

    tokens: list[str] = []
    for line in stripped.split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) > 1 and (
            all(validator(p) for p in parts) or not validator(line)
        ):
            tokens.extend(parts)
        else:
            tokens.append(line)
    return tokens


def _dedupe_multi_tokens(tokens: list[str], key_fn):
    """Collapse tokens naming the same identifier into one unit of work.

    Returns ``(canonical_indices, duplicate_of)``: the positions to actually
    process, in first-occurrence order, and a map from each remaining
    position to the position it repeats.

    Dedup against the *library* runs in phase 1, before anything has been
    created, so it cannot see items this same call is about to add — a DOI
    listed twice was created twice even under ``if_exists='skip'``. Removing
    the repeat before any work starts is cheaper than teaching every later
    phase about items created mid-call, and it also saves the redundant
    CrossRef and Zotero round-trips.

    ``key_fn`` returns the identity to compare on, or None for a token it
    can't normalize — those stay separate so each still gets its own error.
    """
    canonical: list[int] = []
    duplicate_of: dict[int, int] = {}
    seen: dict[object, int] = {}
    for i, tok in enumerate(tokens):
        key = key_fn(tok)
        if key is None:
            canonical.append(i)
            continue
        if key in seen:
            duplicate_of[i] = seen[key]
        else:
            seen[key] = i
            canonical.append(i)
    return canonical, duplicate_of


def _doi_dedup_key(tok: str):
    """DOIs are case-insensitive, and CrossRef echoes canonical case."""
    normalized = _helpers._normalize_doi(tok)
    return normalized.lower() if normalized else None


def _isbn_dedup_key(tok: str):
    """_normalize_isbn returns ISBN-13, so both spellings of one book
    collapse to the same key."""
    return _helpers._normalize_isbn(tok)


def _url_dedup_key(tok: str):
    """Exact match after stripping. There is no URL normalizer, and
    inventing equivalence rules (trailing slash, case, query order) here
    would silently drop URLs a user meant to add separately."""
    return (tok or "").strip() or None


class _AddResult(str):
    """An adder's rendered result, which also says what became of the item.

    ``key`` is the item the call left in the library (created or reused), or
    None when there is none; ``status`` is ``created``, ``reused``,
    ``failed``, or in a batch ``duplicate`` (a repeat of an earlier token). A caller that has to act on the outcome reads these instead
    of the wording: ``Error: item created (key: ...) but attach_mode=
    'required' found no open-access PDF`` begins like a failure, and
    add_by_url, taking it for one, created the item a second time.
    """

    def __new__(cls, text, key=None, status="failed"):
        self = super().__new__(cls, text)
        self.key = key
        self.status = status
        return self


def _duplicate_of_message(kind: str, position: int) -> str:
    """Rendered in place of a result for a token repeated within one call."""
    return _AddResult(f"Same {kind} as entry {position} in this request — "
                      "added once, not duplicated.", status="duplicate")


def _summarize_multi_results(results: list[str]) -> dict[str, int]:
    """Count outcomes across a batch's per-token results, from the status
    each carries (see _AddResult); a plain string is an error message."""
    counts = {"created": 0, "reused": 0, "duplicate": 0, "failed": 0}
    for res in results:
        counts[getattr(res, "status", "failed")] += 1
    return counts


def _add_each(kind: str, tokens: list[str], key_fn, add_one) -> str:
    """Run a single-item adder over a batch of identifiers.

    A token repeating an earlier one is not added again: the adder's library
    lookup runs before anything is created, so it could not see the item
    this same call just made.
    """
    canonical, duplicate_of = _dedupe_multi_tokens(tokens, key_fn)
    results: list[str] = [None] * len(tokens)
    for i in canonical:
        results[i] = add_one(tokens[i])
    for i, canon_i in duplicate_of.items():
        results[i] = _duplicate_of_message(kind, canon_i + 1)
    return _format_multi_result(kind, tokens, results)


def _create_item(write_zot, item_data: dict, coll_keys, ctx):
    """Create one item and make sure it is filed. Returns ``(key, collections
    it could not be filed in)``, or ``(None, the API's answer)`` on failure."""
    result = write_zot.create_items([item_data])
    if not (isinstance(result, dict) and result.get("success")):
        return None, result
    item_key = next(iter(result["success"].values()))
    return item_key, _helpers.ensure_collection_membership(
        write_zot, item_key, coll_keys, ctx=ctx)


def _format_multi_result(kind: str, tokens: list[str], results: list[str]) -> str:
    """Concatenate per-token single-item results for a DOI/URL/ISBN batch.

    Each element of ``results`` is the normal, unmodified single-item
    return value for that adder — this just labels and stacks them, so
    batch output is a plain superset of what a single call already prints.

    Deliberately a second, simpler batch strategy alongside
    ``_format_batch_result`` (used by add_by_bibtex/add_by_csl_json), which
    aggregates structured per-item dicts instead of pre-rendered strings:
    it keeps single-item output byte-for-byte unchanged.
    """
    counts = _summarize_multi_results(results)
    total = len(tokens)
    lines = [f"# Added {counts['created']} of {total} {kind}"
             f"{'s' if total != 1 else ''}"]
    detail = []
    if counts["reused"]:
        detail.append(f"{counts['reused']} already in library")
    if counts["duplicate"]:
        detail.append(f"{counts['duplicate']} repeated in this request")
    if counts["failed"]:
        detail.append(f"{counts['failed']} failed")
    if detail:
        lines.append(", ".join(detail).capitalize() + ".")
    lines.append("")
    for i, (tok, res) in enumerate(zip(tokens, results), 1):
        lines.append(f"## {i}. {tok}")
        lines.append("")
        lines.append(res)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _collections_status(coll_keys: list[str], missing: list[str]) -> str:
    """Render the post-create collection-membership state for tool output."""
    if not coll_keys:
        return "My Library (no collection)"
    if missing:
        return (
            f"Filed in {sorted(set(coll_keys) - set(missing))}; "
            f"FAILED to file in {missing}"
        )
    return f"Filed in {coll_keys}"


_IF_EXISTS_VALUES = ("duplicate", "file", "skip")


def _converge_existing_item(write_zot, item, coll_keys, tags, ctx) -> dict:
    """Additively converge an existing item to the requested state.

    Adds the item to any of *coll_keys* it isn't in yet and attaches any of
    *tags* it doesn't carry yet. Never removes anything. Returns a summary
    dict: ``{"key", "title", "colls_added", "colls_already", "colls_failed",
    "tags_added", "tags_failed"}``.
    """
    item_key = item.get("key")
    data = item.get("data", {})
    title = data.get("title") or "(untitled)"

    current_colls = set(data.get("collections") or [])
    to_add = [k for k in coll_keys if k not in current_colls]
    already = [k for k in coll_keys if k in current_colls]

    tag_list = _helpers._normalize_str_list_input(tags, "tags")
    current_tags = {t.get("tag") for t in data.get("tags") or []}
    tags_to_add = [t for t in tag_list if t not in current_tags]

    tags_failed = False
    if tags_to_add:
        # Update tags first, on our fetched copy (current version); the
        # collection backstop below re-fetches, so it sees the new version.
        item["data"]["tags"] = (data.get("tags") or []) + [
            {"tag": t} for t in tags_to_add
        ]
        try:
            resp = write_zot.update_item(item)
            tags_failed = not _helpers._handle_write_response(resp, ctx)
        except Exception as e:
            tags_failed = True
            if ctx is not None:
                ctx.warning(f"Could not add tags to {item_key}: {e}")

    colls_failed = _helpers.ensure_collection_membership(
        write_zot, item_key, to_add, ctx=ctx
    )
    colls_added = [k for k in to_add if k not in colls_failed]

    return {
        "key": item_key,
        "title": title,
        "colls_added": colls_added,
        "colls_already": already,
        "colls_failed": colls_failed,
        "tags_added": [] if tags_failed else tags_to_add,
        "tags_failed": tags_failed,
    }


def _handle_existing_item(write_zot, existing, coll_keys, tags, if_exists,
                          matched_by, ctx) -> _AddResult:
    """Render the if_exists='file'/'skip' outcome for a single-item add tool.

    The report keeps the ``Item key: `KEY``` line that callers (and
    add_from_file's key extraction) rely on.

    It also reports the citation key when the item has one, since that — not
    the item key — is what goes into a document. It costs nothing here: the
    dedup search already returned the full item, so ``data.citationKey`` is
    in hand. An item without one just omits the line, so nothing depends on
    Better BibTeX being present.

    Deliberately only ``data.citationKey``, never a ``Citation Key:`` line in
    ``extra`` — the two disagree, and ``extra`` is the wrong one. On a
    497-item sample both were present on 77 items and differed on 11 of
    those; every difference checked against BBT's own export resolved to the
    native field. Those ``extra`` lines are this package's own import
    residue: ``citation_import`` preserves the *source document's* key there
    (``Citation Key: CoaseFirmMarket1988`` beside a native
    ``Coase1988Firm``), so reading them would report a key BBT does not
    export. Nothing is lost by ignoring them — no sampled item carried a key
    in ``extra`` alone. Note this differs from ``search_by_citation_key``,
    which consults both *on purpose*, so an item stays findable by the key it
    was imported under.
    """
    item = existing[0]
    item_key = item.get("key")
    data = item.get("data") or {}
    title = data.get("title") or "(untitled)"
    citation_key = data.get("citationKey")

    note = ""
    if len(existing) > 1:
        other = [i.get("key") for i in existing[1:]]
        note = (
            f"\n\nNote: {len(existing)} items match ({other} besides the one "
            "used); consider zotero_find_duplicates / zotero_merge_duplicates."
        )

    header = (
        f"Already in library: **{title}** (`{item_key}`, matched by {matched_by})\n\n"
        f"Item key: `{item_key}`\n"
    )
    if citation_key:
        header += f"Citation key: `{citation_key}`\n"

    if if_exists == "skip":
        return _AddResult(header + "No changes made (if_exists='skip')." + note,
                          item_key, "reused")

    summary = _converge_existing_item(write_zot, item, coll_keys, tags, ctx)

    lines = []
    coll_bits = []
    if summary["colls_added"]:
        coll_bits.append(f"added to {summary['colls_added']}")
    if summary["colls_failed"]:
        coll_bits.append(f"FAILED to add to {summary['colls_failed']}")
    if summary["colls_already"]:
        coll_bits.append(f"already in {summary['colls_already']}")
    if coll_keys:
        lines.append("Collections: " + "; ".join(coll_bits))
    if summary["tags_added"]:
        lines.append(f"Tags: added {summary['tags_added']}")
    elif summary["tags_failed"]:
        lines.append("Tags: FAILED to update")

    if not lines:
        lines.append("Nothing to change — item already in the requested state.")

    return _AddResult(header + "\n".join(lines) + note, item_key, "reused")


def _reuse_existing(read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                    matched_by: str, **lookup) -> _AddResult | None:
    """The if_exists='file'/'skip' outcome when the item is already in the
    library, else None (the caller goes on to create it).

    *lookup* is find_existing_items' keywords: the identifier, and where
    known the title, item type and ``recheck``.
    """
    if if_exists == "duplicate":
        return None
    existing = _helpers.find_existing_items(read_zot, ctx=ctx, **lookup)
    if not existing:
        return None
    return _handle_existing_item(
        write_zot, existing, coll_keys, tags, if_exists,
        matched_by=matched_by, ctx=ctx,
    )


def _normalize_tag_selector(tag):
    """Collapse a tag selector (str, list, or JSON string) to pyzotero's form."""
    if tag is None:
        return None
    if isinstance(tag, list):
        # Pyzotero expects ' || '-separated tags for OR filtering
        tag = " || ".join(str(t).strip() for t in tag if str(t).strip())
    elif isinstance(tag, str):
        tag = tag.strip()
        # Handle JSON string like '["test"]'
        try:
            parsed = json.loads(tag)
            if isinstance(parsed, list):
                tag = " || ".join(str(t).strip() for t in parsed if str(t).strip())
            elif isinstance(parsed, str):
                tag = parsed.strip()
        except (json.JSONDecodeError, ValueError):
            pass  # Use as-is
    return tag or None


def _selection_params(query, tag) -> dict:
    """Search parameters for the batch selector: a query and/or a tag.

    A query alone also matches attachments (by title), which a caller asking
    for items about X does not mean to edit, so the server is asked to leave
    them out. A tag selection keeps them: an attachment carrying the tag is
    exactly what removing that tag has to reach.
    """
    params = {}
    if query:
        params["q"] = query
    if tag:
        params["tag"] = tag
    else:
        params["itemType"] = "-attachment"
    return params


#: Most items one batch call selects by query or tag. It was
#: _normalize_limit's default of 100, fetched as one page with nothing said
#: when more matched; the selection is now paged, as get_collection_items
#: is (#453), and the report says when the limit cut it short.
_BATCH_MAX_LIMIT = 1000


def _normalize_batch_limit(limit) -> int:
    return _helpers._normalize_limit(limit, default=50, max_val=_BATCH_MAX_LIMIT)


def _select_batch_items(zot, query, tag, limit) -> tuple[list, bool]:
    """Items matching the batch selector, up to *limit*, and whether more
    matched (one item past the limit is fetched to tell)."""
    items = _utils._paginate(
        zot.items, max_items=limit + 1, **_selection_params(query, tag)
    )
    return items[:limit], len(items) > limit


def _limit_note(limit: int) -> str:
    return (
        f"More items matched than limit={limit}; only the first {limit} "
        f"were processed. Raise limit (up to {_BATCH_MAX_LIMIT}) or narrow "
        "the selection."
    )


def _search_item_keys(zot, query, tag, limit) -> tuple[list[str], bool]:
    """Item keys matching a query and/or tag selector (the batch selector),
    and whether more matched than *limit*."""
    items, more = _select_batch_items(zot, query, tag, limit)
    return [it.get("key") for it in items if it.get("key")], more


#: Zotero's cap on keys per ``itemKey`` filter and on objects per
#: multi-object write; both the web and the local API enforce it.
_BATCH_CHUNK = 50


def _fetch_items_by_key(zot, keys, ctx, *, fetch_missing: bool = True) -> dict:
    """``{key: item}`` for *keys*, one ``itemKey`` request per 50 keys.

    The batch edits used to call ``zot.item(key)`` once per key: 1000 keys,
    1000 round trips before a single write. An ``itemKey`` filter also returns
    the items' child notes, which are dropped, and omits trashed items, which
    ``item()`` returns; so with *fetch_missing* a key the batch did not return
    is fetched on its own, and one that cannot be fetched is reported and left
    out, as before. A client without ``items()`` gets the per-key path.
    """
    found: dict = {}
    if callable(getattr(zot, "items", None)):
        for start in range(0, len(keys), _BATCH_CHUNK):
            chunk = keys[start:start + _BATCH_CHUNK]
            wanted = set(chunk)
            try:
                rows = _utils._paginate(zot.items, itemKey=",".join(chunk))
            except Exception:
                continue  # the per-key pass below reports each key's error
            for it in rows or []:
                key = it.get("key") if isinstance(it, dict) else None
                if key in wanted and key not in found:
                    found[key] = it
    if fetch_missing:
        for key in keys:
            if key in found:
                continue
            try:
                fetched = zot.item(key)
            except Exception as e:
                ctx.error(f"Failed to fetch item {key}: {e}")
                continue
            if fetched:
                found[key] = fetched
    return found


def _multi_write_failures(write_zot) -> dict:
    """Per-object failures of the multi-object write *write_zot* just sent.

    A multi-object POST answers 200 even when some objects were refused, and
    lists those under ``failed`` by their index in the payload; pyzotero's
    ``update_items`` returns True regardless and leaves the response on
    ``write_zot.request``. Unreadable means nothing to report: the HTTP
    status already passed.
    """
    try:
        failed = write_zot.request.json().get("failed") or {}
        return {int(i): f for i, f in failed.items()}
    except Exception:
        return {}


def _write_batch_edits(zot, write_zot, edits, ctx, failures=None) -> tuple[int, int]:
    """Write edited items back, 50 per request. Returns (updated, failed).

    *failures*, when given, is filled with ``{key: reason}`` for each item
    that was not written.

    *edits* is a list of ``(key, item, mutate)``: *item* is the read-side item
    with the edit already applied, and *mutate* applies the same edit to a
    freshly fetched copy. When reads and writes go to different backends
    (hybrid mode) the versions are unrelated, so the write-side copies are
    fetched, in batches, and edited instead. An object refused for a stale
    version (412) goes through the per-item re-fetch-and-retry; a chunk the
    backend will not take as a batch is written one item at a time, so a bad
    item fails alone and is counted alone.
    """
    hybrid = write_zot is not zot
    if hybrid:
        write_side = _fetch_items_by_key(
            write_zot, [key for key, _it, _m in edits], ctx, fetch_missing=False,
        )
        pending = []
        for key, _it, mutate in edits:
            fresh = write_side.get(key)
            if fresh is not None:
                mutate(fresh)
            pending.append((key, fresh, mutate))
    else:
        pending = list(edits)

    updated = failed = 0
    one_by_one = []  # (key, item or None, mutate); None means re-fetch first
    batchable = []
    can_batch = callable(getattr(write_zot, "update_items", None))
    for key, item, mutate in pending:
        if item is None:
            one_by_one.append((key, None, mutate))
        elif can_batch:
            batchable.append((key, _helpers._strip_unwritable_fields(item), mutate))
        else:
            one_by_one.append((key, item, mutate))

    for start in range(0, len(batchable), _BATCH_CHUNK):
        chunk = batchable[start:start + _BATCH_CHUNK]
        try:
            write_zot.update_items([item for _k, item, _m in chunk])
        except Exception as e:
            ctx.info(
                f"Batch write of {len(chunk)} item(s) failed ({e}); "
                "writing them one at a time."
            )
            one_by_one.extend(chunk)
            continue
        refused = _multi_write_failures(write_zot)
        for idx, (key, _item, mutate) in enumerate(chunk):
            failure = refused.get(idx)
            if failure is None:
                updated += 1
            elif isinstance(failure, dict) and failure.get("code") == 412:
                one_by_one.append((key, None, mutate))
            else:
                message = failure.get("message") if isinstance(failure, dict) else failure
                ctx.error(f"Failed to update item {key}: {message}")
                failed += 1
                if failures is not None:
                    failures[key] = str(message)

    for key, item, mutate in one_by_one:
        try:
            if item is None:
                result = _helpers._update_item_with_version_retry(
                    write_zot, key, mutate, ctx=ctx,
                )
            else:
                result = write_zot.update_item(item)
        except Exception as e:
            ctx.error(f"Failed to update item {key}: {e}")
            failed += 1
            if failures is not None:
                failures[key] = _helpers.format_zotero_error(e, write_zot)
            continue
        if _helpers._handle_write_response(result, ctx):
            updated += 1
        else:
            ctx.error(f"Update may have failed for item {key}: {result}")
            failed += 1
            if failures is not None:
                failures[key] = "the write was refused"
    return updated, failed


@with_zotero_api_lock
def batch_update_tags(
    query: str = "",
    add_tags: list[str] | str | None = None,
    remove_tags: list[str] | str | None = None,
    tag: str | list[str] | None = None,
    limit: int | str = 50,
    item_keys: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    """
    Batch update tags across multiple items matching a search query or tag filter.

    Args:
        query: Search query to find items to update (text search)
        add_tags: List of tags to add to matched items (can be list or JSON string)
        remove_tags: List of tags to remove from matched items (can be list or JSON string)
        tag: Filter by existing tag name (e.g., "test" finds items with that exact tag).
             When provided alongside query, both filters are applied (AND).
        limit: Maximum number of items to process
        item_keys: Explicit item keys to edit; when given, query/tag are ignored
        ctx: MCP context

    Returns:
        Summary of the batch update
    """
    try:
        try:
            explicit_keys = _helpers._normalize_str_list_input(item_keys, "item_keys")
        except ValueError as validation_error:
            return f"Error: {validation_error}"

        if not query and not tag and not explicit_keys:
            return "Error: Must provide item_keys, a search query and/or a tag filter"

        if not add_tags and not remove_tags:
            return "Error: You must specify either tags to add or tags to remove"

        try:
            add_tags = _helpers._normalize_str_list_input(add_tags, "add_tags")
            remove_tags = _helpers._normalize_str_list_input(remove_tags, "remove_tags")
        except ValueError as validation_error:
            return f"Error: {validation_error}"

        if not add_tags and not remove_tags:
            return "Error: After parsing, no valid tags were provided to add or remove"

        ctx.info(f"Batch updating tags for items matching '{query}'")

        # One resolution for both roles. Taking the read client from here
        # rather than building a separate one is what makes the
        # `write_zot is not zot` check below mean "the backends differ" —
        # otherwise it is always true and every item pays for a re-fetch it
        # doesn't need.
        try:
            zot, write_zot = _helpers._get_write_client(ctx)
        except ValueError as e:
            return str(e)

        limit = _normalize_batch_limit(limit)
        more_matched = False

        # Normalize tag parameter: accept string, list, or JSON string
        tag = _normalize_tag_selector(tag)

        if explicit_keys:
            # Explicit selection: fetch each key; a key that can't be fetched
            # is reported and skipped rather than failing the whole batch.
            # A repeated key is edited once: outcomes are counted per key.
            fetched = _fetch_items_by_key(zot, explicit_keys, ctx)
            items = [fetched[key] for key in dict.fromkeys(explicit_keys) if key in fetched]
            if not items:
                return f"No items found for item_keys {explicit_keys}"
        else:
            # Search for items matching the query and/or tag filter
            items, more_matched = _select_batch_items(zot, query, tag, limit)

            if not items:
                filter_desc = []
                if query:
                    filter_desc.append(f"query '{query}'")
                if tag:
                    filter_desc.append(f"tag '{tag}'")
                return f"No items found matching {' and '.join(filter_desc) or 'the given filters'}"

        # Initialize counters
        skipped_count = 0
        changes = {}  # key -> (tags added, tags removed), counted once written
        edits = []

        # Process each item
        for item in items:
            # Get current tags
            current_tags = item["data"].get("tags", [])
            current_tag_values = {t["tag"] for t in current_tags}
            added, removed = [], []

            # Process tags to remove
            if remove_tags:
                new_tags = []
                for tag_obj in current_tags:
                    tag = tag_obj["tag"]
                    if tag in remove_tags:
                        removed.append(tag)
                    else:
                        new_tags.append(tag_obj)
                current_tags = new_tags
                # Refresh the set of current tag values after removal
                current_tag_values = {t["tag"] for t in current_tags}

            # Process tags to add
            if add_tags:
                for tag in add_tags:
                    if tag and tag not in current_tag_values:
                        current_tags.append({"tag": tag})
                        added.append(tag)

            if added or removed:
                # Re-applied to the copy being written, not replayed from
                # this one: in hybrid mode and on a version-conflict retry
                # that copy can hold tags this one never saw.
                def _set_tags(it):
                    it["data"]["tags"] = _helpers._apply_tag_changes(
                        it["data"].get("tags"),
                        [{"tag": t} for t in add_tags or [] if t], remove_tags)

                item["data"]["tags"] = current_tags
                key = item.get("key", "unknown")
                changes[key] = (added, removed)
                edits.append((key, item, _set_tags))
            else:
                skipped_count += 1

        # One multi-object write per 50 items rather than one PATCH each.
        failures: dict[str, str] = {}
        updated_count, _ = _write_batch_edits(zot, write_zot, edits, ctx, failures)
        added_tag_counts = {tag: 0 for tag in (add_tags or [])}
        removed_tag_counts = {tag: 0 for tag in (remove_tags or [])}
        for key, (added, removed) in changes.items():
            if key not in failures:
                for tag in added:
                    added_tag_counts[tag] += 1
                for tag in removed:
                    removed_tag_counts[tag] += 1

        # Format the response
        response = ["# Batch Tag Update Results", ""]
        response.append(f"Query: '{query}'")
        response.append(f"Items processed: {len(items)}")
        response.append(f"Items updated: {updated_count}")
        response.append(f"Items skipped: {skipped_count}")
        if failures:
            response.append(f"Items failed: {len(failures)}")
        if more_matched:
            response.append("\n" + _limit_note(limit))

        if failures:
            response.append("\n## Failed")
            response.extend(f"- {key}: {why}" for key, why in failures.items())

        if add_tags:
            response.append("\n## Tags Added")
            for tag, count in added_tag_counts.items():
                response.append(f"- `{tag}`: {count} items")

        if remove_tags:
            response.append("\n## Tags Removed")
            for tag, count in removed_tag_counts.items():
                response.append(f"- `{tag}`: {count} items")

        return "\n".join(response)

    except Exception as e:
        ctx.error(f"Error in batch tag update: {str(e)}")
        return f"Error in batch tag update: {_helpers.format_zotero_error(e)}"


def _apply_extra_edits(
    extra: str,
    set_keys: dict[str, str],
    remove_keys: list[str],
    replace: bool,
) -> tuple[str, bool]:
    """Apply `Key: value` line edits to an Extra field value.

    Extra is treated as newline-separated lines; lines of the form
    "Key: value" are matched by the text before the first colon,
    case-insensitively. Free-form lines (no colon) are never touched.

    Returns:
        (new_extra, changed)
    """
    def line_key(line: str) -> str | None:
        head, sep, _ = line.partition(":")
        return head.strip().lower() if sep else None

    original = extra or ""

    if replace:
        new_extra = "\n".join(f"{k}: {v}" for k, v in set_keys.items())
        return new_extra, new_extra != original

    lines = original.splitlines()

    if remove_keys:
        remove = {k.strip().lower() for k in remove_keys if k.strip()}
        lines = [ln for ln in lines if line_key(ln) not in remove]

    for key, value in (set_keys or {}).items():
        target = key.strip().lower()
        new_line = f"{key}: {value}"
        out = []
        replaced = False
        for ln in lines:
            if line_key(ln) == target:
                # Replace the first matching line in place; drop duplicates.
                if not replaced:
                    out.append(new_line)
                    replaced = True
            else:
                out.append(ln)
        if not replaced:
            out.append(new_line)
        lines = out

    new_extra = "\n".join(lines)
    return new_extra, new_extra != original


@with_zotero_api_lock
def batch_update_extra(
    item_keys: list[str] | str | None = None,
    set_keys: dict[str, str] | str | None = None,
    remove_keys: list[str] | str | None = None,
    replace: bool | str = False,
    query: str = "",
    tag: str | list[str] | None = None,
    limit: int | str = 50,
    *,
    ctx: Context
) -> str:
    """
    Batch update Extra-field key lines across multiple items.

    Args:
        item_keys: Item keys to edit (list or JSON-encoded list string)
        set_keys: Mapping of key→value lines to upsert (dict or JSON object string)
        remove_keys: Key names whose lines are deleted (list or JSON string)
        replace: When true, rebuild Extra from set_keys only
        query: Text search selecting the items to edit (when item_keys is empty)
        tag: Existing-tag filter selecting the items to edit
        limit: Maximum number of items to select by query/tag
        ctx: MCP context

    Returns:
        Summary of the batch update
    """
    try:
        try:
            item_keys = _helpers._normalize_str_list_input(item_keys, "item_keys")
            remove_keys = _helpers._normalize_str_list_input(remove_keys, "remove_keys")
        except ValueError as validation_error:
            return f"Error: {validation_error}"

        tag = _normalize_tag_selector(tag)
        limit = _normalize_batch_limit(limit)
        more_matched = False
        if not item_keys and (query or tag):
            item_keys, more_matched = _search_item_keys(
                _client.get_zotero_client(), query, tag, limit,
            )
            if not item_keys:
                filter_desc = []
                if query:
                    filter_desc.append(f"query '{query}'")
                if tag:
                    filter_desc.append(f"tag '{tag}'")
                return (
                    "No items found matching "
                    f"{' and '.join(filter_desc) or 'the given filters'}"
                )

        if not item_keys:
            return "Error: Must provide item_keys to update"

        if isinstance(set_keys, str):
            try:
                set_keys = json.loads(set_keys)
            except json.JSONDecodeError:
                return "Error: set_keys must be a mapping of key→value strings"
        if set_keys is None:
            set_keys = {}
        if not isinstance(set_keys, dict):
            return "Error: set_keys must be a mapping of key→value strings"
        set_keys = {
            str(k).strip(): str(v).strip()
            for k, v in set_keys.items()
            if str(k).strip()
        }

        if isinstance(replace, str):
            replace = replace.strip().lower() in ("true", "1", "yes")
        replace = bool(replace)

        if not set_keys and not remove_keys and not replace:
            return "Error: Must specify set_keys, remove_keys, or replace"
        if replace and remove_keys:
            return "Error: replace=True is incompatible with remove_keys"

        ctx.info(f"Batch updating Extra field for {len(item_keys)} item(s)")
        # One resolution for both roles, as in batch_update_tags: a separate
        # read client made `write_zot is not zot` always true, so every item
        # was fetched twice.
        try:
            zot, write_zot = _helpers._get_write_client(ctx)
        except ValueError as e:
            return str(e)

        skipped_count = 0
        edits = []
        fetched = _fetch_items_by_key(zot, item_keys, ctx)

        for item_key in item_keys:
            item = fetched.get(item_key)
            if not item:
                skipped_count += 1
                continue

            if item["data"].get("itemType") in ("attachment", "note", "annotation"):
                skipped_count += 1
                continue

            extra = item["data"].get("extra", "") or ""
            new_extra, changed = _apply_extra_edits(
                extra, set_keys, remove_keys, replace
            )
            if not changed:
                skipped_count += 1
                continue

            # Re-applied to the copy being written (see _set_tags).
            def _set_extra(it):
                it["data"]["extra"] = _apply_extra_edits(
                    it["data"].get("extra", "") or "", set_keys, remove_keys, replace)[0]

            item["data"]["extra"] = new_extra
            edits.append((item_key, item, _set_extra))

        # One multi-object write per 50 items rather than one PATCH each.
        failures: dict[str, str] = {}
        updated_count, _ = _write_batch_edits(zot, write_zot, edits, ctx, failures)

        response = ["# Batch Extra Update Results", ""]
        response.append(f"Items processed: {len(item_keys)}")
        response.append(f"Items updated: {updated_count}")
        response.append(f"Items skipped: {skipped_count}")
        if failures:
            response.append(f"Items failed: {len(failures)}")
        if more_matched:
            response.append("\n" + _limit_note(limit))

        if failures:
            response.append("\n## Failed")
            response.extend(f"- {key}: {why}" for key, why in failures.items())

        if set_keys:
            response.append("\n## Keys Set")
            for key, value in set_keys.items():
                response.append(f"- `{key}: {value}`")
        if remove_keys:
            response.append("\n## Keys Removed")
            for key in remove_keys:
                response.append(f"- `{key}`")
        if replace and updated_count:
            response.append("\nExtra field fully replaced from set_keys.")

        return "\n".join(response)

    except Exception as e:
        ctx.error(f"Error in batch extra update: {str(e)}")
        return f"Error in batch extra update: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_batch_update",
    description=(
        "Edit many items in one call: add or remove tags, and set or remove "
        "`Key: value` lines in Extra (BetterBibTeX keys, tex.* fields). "
        "Select by item_keys, or by query and/or tag (ANDed; a list of tags "
        "ORs); item_keys wins. Needs a selector and an action. "
        "add_tags/remove_tags leave other tags alone. set_keys upserts Extra "
        "lines by case-insensitive key; remove_keys deletes them. limit: "
        "items selected by query/tag (default 50, up to 1000); the report "
        "says if more matched. Example: (tag='to-read', "
        "add_tags=['reviewed'], remove_tags=['to-read'])."
    )
)
@with_zotero_api_lock
def batch_update(
    item_keys: list[str] | str | None = None,
    query: str = "",
    tag: str | list[str] | None = None,
    add_tags: list[str] | str | None = None,
    remove_tags: list[str] | str | None = None,
    set_keys: dict[str, str] | str | None = None,
    remove_keys: list[str] | str | None = None,
    limit: int | str = 50,
    *,
    ctx: Context
) -> str:
    """Batch tag and Extra-field edits over one item selection.

    A thin facade: the selection is shared, then the tag edits and the
    Extra-field edits run through their own (unchanged) implementations
    and their reports are concatenated.
    """
    has_selector = bool(item_keys) or bool(query) or bool(tag)
    tag_action = bool(add_tags) or bool(remove_tags)
    extra_action = bool(set_keys) or bool(remove_keys)

    if not has_selector:
        return (
            "Error: Must provide at least one selector — item_keys, "
            "query, and/or tag."
        )
    if not tag_action and not extra_action:
        return (
            "Error: Must provide at least one action — add_tags, "
            "remove_tags, set_keys, and/or remove_keys."
        )

    # Resolve a query/tag selection once and hand both halves the same keys.
    # Searching again for the Extra half would run after the tag half has
    # already edited tags, so tag='to-read' + remove_tags=['to-read'] found
    # nothing and the Extra edits were silently dropped.
    more_matched = False
    if tag_action and extra_action and not item_keys:
        limit = _normalize_batch_limit(limit)
        try:
            item_keys, more_matched = _search_item_keys(
                _client.get_zotero_client(), query, _normalize_tag_selector(tag),
                limit,
            )
        except Exception as e:
            return f"Error selecting items: {_helpers.format_zotero_error(e)}"
        if not item_keys:
            return "No items found matching the given query/tag filters"

    reports = []
    if tag_action:
        reports.append(batch_update_tags(
            query=query, add_tags=add_tags, remove_tags=remove_tags,
            tag=tag, limit=limit, item_keys=item_keys, ctx=ctx,
        ))
    if extra_action:
        reports.append(batch_update_extra(
            item_keys=item_keys, set_keys=set_keys, remove_keys=remove_keys,
            query=query, tag=tag, limit=limit, ctx=ctx,
        ))
    if more_matched:
        reports.append(_limit_note(limit))
    return "\n\n".join(reports)


@mcp.tool(
    name="zotero_manage_collection",
    description=(
        "Create, update or delete a collection. action='create': name, and "
        "optionally parent_collection for a subcollection. 'update': "
        "collection_key plus a new name, a new parent_collection, or "
        "to_top_level=True; the key, items and subcollections are kept, and a "
        "collection cannot move under itself or its own subcollection. "
        "'delete': collection_key; permanent (Zotero does not trash "
        "collections) and takes its subcollections with it, but the items "
        "stay in the library. parent_collection: a key, name or "
        "'Parent/Child' path. To file items into collections use "
        "zotero_set_item_collections."
    )
)
def manage_collection(
    action: Literal["create", "update", "delete"],
    collection_key: str | None = None,
    name: str | None = None,
    parent_collection: str | None = None,
    to_top_level: bool = False,
    *,
    ctx: Context
) -> str:
    """Dispatch the collection-write surface to create/update/delete.

    Replaces the separate ``zotero_create_collection``,
    ``zotero_update_collection`` and ``zotero_delete_collection`` tools, which
    stay registered in the off-by-default ``legacy`` toolset until 0.17.
    """
    if action == "create":
        if collection_key:
            return (
                "Error: action='create' takes name (and optionally "
                "parent_collection), not collection_key. Use action='update' "
                "to change an existing collection."
            )
        if not name or not name.strip():
            return "Error: action='create' requires name."
        return create_collection(name=name, parent_collection=parent_collection, ctx=ctx)

    if not collection_key:
        return f"Error: action='{action}' requires collection_key (zotero_search_collections finds it)."

    if action == "update":
        return update_collection(
            collection_key=collection_key, name=name,
            parent_collection=parent_collection, to_top_level=to_top_level, ctx=ctx,
        )

    if action == "delete":
        if name is not None or parent_collection or to_top_level:
            return (
                "Error: action='delete' takes only collection_key. Use "
                "action='update' to rename or move a collection."
            )
        return delete_collection(collection_key=collection_key, ctx=ctx)

    return f"Error: unknown action '{action}'. Expected one of: create, update, delete."


@mcp.tool(
    name="zotero_create_collection",
    description=(
        "Deprecated (removed in 0.17): use "
        "zotero_manage_collection(action='create'). Creates a collection; "
        "parent_collection is a key, name or 'Parent/Child' path."
    )
)
@with_zotero_api_lock
def create_collection(
    name: str,
    parent_collection: str | None = None,
    *,
    ctx: Context
) -> str:
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        ctx.info(f"Creating collection '{name}'")

        # A key, name or 'parent/child' path. A name shared by several
        # collections is an error listing them, not the first match.
        parent_key = None
        if parent_collection:
            try:
                keys = _helpers.resolve_collection_specs(read_zot, [parent_collection], ctx=ctx)
                parent_key = keys[0] if keys else None
            except ValueError as e:
                return f"Error resolving parent collection: {_helpers.format_zotero_error(e)}"

        coll_data = {"name": name}
        if parent_key:
            coll_data["parentCollection"] = parent_key
        else:
            coll_data["parentCollection"] = False

        result = write_zot.create_collections([coll_data])

        if isinstance(result, dict) and result.get("success"):
            coll_key = next(iter(result["success"].values()))
            parent_info = f" under parent '{parent_collection}'" if parent_collection else ""
            return (
                f"Successfully created collection \"{name}\"{parent_info}\n\n"
                f"Collection key: `{coll_key}`"
            )
        return f"Failed to create collection: {result}"

    except Exception as e:
        ctx.error(f"Error creating collection: {e}")
        return f"Error creating collection: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_delete_collection",
    description=(
        "Deprecated (removed in 0.17): use "
        "zotero_manage_collection(action='delete'). Permanently deletes a "
        "collection and its subcollections; items stay in the library."
    )
)
@with_zotero_api_lock
def delete_collection(
    collection_key: str,
    *,
    ctx: Context
) -> str:
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        ctx.info(f"Deleting collection {collection_key}")

        try:
            coll = write_zot.collection(collection_key)
        except Exception as e:
            return f"Collection not found: `{collection_key}` ({e})"

        name = coll.get("data", {}).get("name", collection_key)
        resp = write_zot.delete_collection(coll)
        if _helpers._handle_write_response(resp, ctx):
            return f"Deleted collection \"{name}\" (`{collection_key}`)"
        return f"Failed to delete collection `{collection_key}`: {resp}"

    except Exception as e:
        ctx.error(f"Error deleting collection: {e}")
        return f"Error deleting collection: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_update_collection",
    description=(
        "Deprecated (removed in 0.17): use "
        "zotero_manage_collection(action='update'). Renames a collection "
        "(name) or moves it (parent_collection, or to_top_level=True)."
    )
)
@with_zotero_api_lock
def update_collection(
    collection_key: str,
    name: str | None = None,
    parent_collection: str | None = None,
    to_top_level: bool = False,
    *,
    ctx: Context
) -> str:
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if name is not None and not name.strip():
            return "Error: name cannot be empty."
        if parent_collection and to_top_level:
            return "Error: pass parent_collection or to_top_level=True, not both."
        if name is None and not parent_collection and not to_top_level:
            return "Error: nothing to change. Pass name, parent_collection or to_top_level=True."

        try:
            coll = write_zot.collection(collection_key)
        except Exception as e:
            return f"Collection not found: `{collection_key}` ({_helpers.format_zotero_error(e)})"

        data = dict(coll.get("data", {}))
        data.setdefault("key", coll.get("key", collection_key))
        if "version" not in data and "version" in coll:
            data["version"] = coll["version"]
        old_name = data.get("name", collection_key)
        changes = []

        if name is not None and name != old_name:
            data["name"] = name
            changes.append(f"renamed to \"{name}\"")

        if parent_collection:
            # A key, name or 'parent/child' path; an ambiguous name is an
            # error listing the candidates, not the first match.
            try:
                keys = _helpers.resolve_collection_specs(read_zot, [parent_collection], ctx=ctx)
            except ValueError as e:
                return f"Error resolving parent collection: {_helpers.format_zotero_error(e)}"
            parent_key = keys[0] if keys else None
            if not parent_key:
                return f"Error: parent collection not found: {parent_collection}"
            # Zotero accepts a parent that is the collection itself or one of
            # its descendants and the tree then disappears from the desktop
            # client, so refuse the cycle here.
            own_subtree = set(_helpers.expand_collection_scope(read_zot, collection_key, True))
            own_subtree.add(collection_key)
            if parent_key in own_subtree:
                return (
                    f"Error: cannot move `{collection_key}` under `{parent_key}`, "
                    "which is the collection itself or one of its subcollections."
                )
            if data.get("parentCollection") != parent_key:
                data["parentCollection"] = parent_key
                changes.append(f"moved under `{parent_key}`")
        elif to_top_level and data.get("parentCollection"):
            data["parentCollection"] = False
            changes.append("moved to the top level")

        if not changes:
            return f"No change: collection \"{old_name}\" (`{collection_key}`) already matches."

        resp = write_zot.update_collection(data)
        if _helpers._handle_write_response(resp, ctx):
            return f"Updated collection \"{old_name}\" (`{collection_key}`): " + "; ".join(changes)
        return f"Failed to update collection `{collection_key}`: {resp}"

    except Exception as e:
        ctx.error(f"Error updating collection: {e}")
        return f"Error updating collection: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_search_collections",
    description=(
        "Find collections by name in the active library; returns their keys "
        "and parents. Case-insensitive substring on the collection's own "
        "name, and every word must match ('reading list' needs both). "
        "include_trashed=True also matches collections in the Trash."
    )
)
@with_zotero_api_lock
def search_collections(
    query: str,
    include_trashed: bool = False,
    *,
    ctx: Context
) -> str:
    try:
        backend = _library.get_library_backend()
        ctx.info(f"Searching collections for '{query}'")

        collections = backend.list_collections(include_trashed=include_trashed)
        trashed_keys = {
            c["key"] for c in collections
            if c.get("key") and c.get("data", {}).get("deleted")
        }
        if not collections:
            return "No collections found in your Zotero library."

        words = query.lower().split()
        matching = [
            c for c in collections
            if all(w in c.get("data", {}).get("name", "").lower() for w in words)
        ]

        if not matching:
            return f"No collections found matching '{query}'"

        # The whole listing is already here, so a parent's name is a dict
        # lookup rather than one API call per matching collection.
        names_by_key = {
            c["key"]: c.get("data", {}).get("name", "")
            for c in collections if c.get("key")
        }

        lines = [f"# Collections matching '{query}'", ""]
        for i, coll in enumerate(matching, 1):
            name = coll["data"].get("name", "Unnamed")
            key = coll["key"]
            parent_key = coll["data"].get("parentCollection")
            trash_marker = " *[trashed]*" if key in trashed_keys else ""
            lines.append(f"## {i}. {name}{trash_marker}")
            lines.append(f"**Key:** `{key}`")
            if parent_key:
                parent = names_by_key.get(parent_key)
                if parent:
                    lines.append(f"**Parent:** {parent}")
                else:
                    lines.append(f"**Parent key:** {parent_key}")
            lines.append("")

        return "\n".join(lines)

    except Exception as e:
        ctx.error(f"Error searching collections: {e}")
        return f"Error searching collections: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_set_item_collections",
    description=(
        "Add items to, or remove them from, collections, leaving their other "
        "memberships alone. item_keys: an array of item keys. add_to / "
        "remove_from: arrays of collection keys, names or 'Parent/Child' "
        "paths, all checked before anything changes. To replace memberships "
        "wholesale use zotero_update_item; to create, rename or delete a "
        "collection, zotero_manage_collection."
    )
)
@with_zotero_api_lock
def manage_collections(
    item_keys: list[str] | str,
    add_to: list[str] | str | None = None,
    remove_from: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        keys = _helpers._normalize_str_list_input(item_keys, "item_keys")
        add_specs = _helpers._normalize_str_list_input(add_to, "add_to")
        remove_specs = _helpers._normalize_str_list_input(remove_from, "remove_from")

        if not keys:
            return "Error: No item keys provided."
        if not add_specs and not remove_specs:
            return "Error: Must specify add_to and/or remove_from."

        # Resolve specs (keys, names, or '/'-paths) to live collection keys
        # before doing any work. Resolution also validates existence — Zotero
        # will happily accept add/remove against a trashed collection, leaving
        # items parented under an invisible bucket so the caller sees
        # "success" but nothing renders in the desktop client (#233).
        try:
            add_colls = _helpers.resolve_collection_specs(
                read_zot, add_specs, ctx=ctx
            )
            remove_colls = _helpers.resolve_collection_specs(
                read_zot, remove_specs, ctx=ctx
            )
        except ValueError as e:
            return f"Error: {e}"

        # One read and one write per 50 items, not a GET and a PATCH per
        # (item, collection) pair. Fetched from the write client: the version
        # sent has to be the one the write is checked against.
        fetched = _fetch_items_by_key(write_zot, keys, ctx)

        def _edit(it):
            """Apply the adds and removes to *it*; return what each changed."""
            current = list(it.get("data", {}).get("collections") or [])
            removed = [c for c in remove_colls if c in current]
            kept = [c for c in current if c not in remove_colls]
            added = [c for c in add_colls if c not in kept]
            it.setdefault("data", {})["collections"] = kept + added
            return added, removed

        edits = []
        changed: dict[str, tuple[list, list]] = {}
        for item_key in dict.fromkeys(keys):
            item = fetched.get(item_key)
            if item is None:
                continue
            added, removed = _edit(item)
            changed[item_key] = (added, removed)
            if added or removed:
                edits.append((item_key, item, _edit))

        failures: dict[str, str] = {}
        _write_batch_edits(write_zot, write_zot, edits, ctx, failures)

        # Every item gets its lines, so one bad key no longer costs the report
        # of what was written for the others.
        results = []
        for item_key in dict.fromkeys(keys):
            if item_key not in changed:
                results.append(f"Failed: item {item_key} not found")
                continue
            added, removed = changed[item_key]
            why = failures.get(item_key)
            for coll_key in add_colls:
                if coll_key not in added:
                    results.append(f"{item_key} already in {coll_key}")
                elif why:
                    results.append(f"Failed to add {item_key} to {coll_key}: {why}")
                else:
                    results.append(f"Added {item_key} to {coll_key}")
            for coll_key in remove_colls:
                if coll_key not in removed:
                    results.append(f"{item_key} not in {coll_key}")
                elif why:
                    results.append(f"Failed to remove {item_key} from {coll_key}: {why}")
                else:
                    results.append(f"Removed {item_key} from {coll_key}")

        return "\n".join(results)

    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        ctx.error(f"Error managing collections: {e}")
        return f"Error managing collections: {_helpers.format_zotero_error(e)}"


# Source-specific add implementations. These are no longer registered as
# individual MCP tools — ``zotero_add_item`` is the single public facade that
# detects the source shape and dispatches here. They stay importable (and
# individually callable) for the CLI and for direct use.
def _surname_key(name: str) -> str:
    """Fold a surname so two sources' spellings of one person compare equal.

    Accent-folded, because the disagreement is routinely exactly that: the
    CrossRef record for 10.1006/bulm.1999.0141 deposits "SOLE" where the
    article and its landing page both say "Sole".
    """
    return unidecode(name or "").casefold().strip()


def _merge_page_authors(cr_creators: list[dict],
                        page_authors: list[tuple[str, str]]) -> list[dict] | None:
    """Reconcile CrossRef's creators with the ones the landing page lists.

    Returns a replacement creator list, or ``None`` to leave CrossRef's
    alone. Authorship is the one place a publisher's page can outrank the
    registry: CrossRef serves what was deposited, and older deposits are
    routinely truncated -- 10.1006/bulm.1999.0141 deposits one author for a
    paper with four.

    The rule is that the page names people CrossRef is *missing*, tested on
    surnames rather than list length. Length alone is too easily inflated:
    a page emitting both ``citation_author`` and ``dc.creator`` for the same
    people yields two entries each whenever the two families punctuate a
    name differently, and that would silently double an item's authors.

    Where both sources know a person, CrossRef's entry is kept. Its
    ``given``/``family`` split is authoritative; the page's is guessed from
    whitespace by ``_split_name``, and is often initials-only. Recovering a
    missing fourth author should not cost the other three their forenames.

    Two shapes are declined outright:

    * CrossRef holding a single-field creator -- a collaboration, whose
      members the page will list individually. That is a different claim
      about authorship, not a fuller one.
    * CrossRef holding editors or translators. ``EmbeddedMetadata.authors``
      folds ``citation_editor`` and ``dc.contributor`` in with the authors,
      so on a book chapter the page's flat list cannot be reconciled with
      CrossRef's typed one without promoting editors to authors. Teaching
      the reader to keep those apart would lift this restriction and is a
      change for its own commit.
    """
    if not page_authors:
        return None
    if any("name" in c for c in cr_creators):
        return None
    if any(c.get("creatorType") != "author" for c in cr_creators):
        return None

    cr_surnames = {_surname_key(c.get("lastName", "")) for c in cr_creators}
    page_surnames = {_surname_key(last) for _, last in page_authors}
    if not page_surnames > cr_surnames:
        return None

    # Keep CrossRef's entry for each person it already knew, in the page's
    # order -- which is authorship order, and the thing a truncated record
    # has lost. A surname held twice is popped in order rather than reused.
    pool: dict[str, list[dict]] = {}
    for creator in cr_creators:
        pool.setdefault(_surname_key(creator.get("lastName", "")), []).append(creator)

    merged = []
    for first, last in page_authors:
        known = pool.get(_surname_key(last))
        if known:
            merged.append(known.pop(0))
        else:
            # Same repair #523 gives CrossRef's creators; a page that shouts
            # a name should not bring the shouting in with it.
            merged.append({
                "creatorType": "author",
                "firstName": _utils.capitalize_name(first),
                "lastName": _utils.capitalize_name(last),
            })
    return merged


def _crossref_to_item_data(cr: dict, normalized: str, template_fn,
                           supplemental: EmbeddedMetadata | None = None,
                           ) -> tuple[dict, str, str]:
    """Map a CrossRef ``/works`` message to a Zotero item dict.

    Pure aside from ``template_fn(zot_type)`` (see
    ``_memoized_item_template_fn``), so add_by_doi's single- and multi-DOI
    paths can share one implementation (#A2). Returns ``(item_data,
    zot_type, type_note)`` — callers need ``zot_type`` for display and
    ``type_note`` to warn about an unmapped CrossRef type.

    ``supplemental`` carries metadata read from the page the DOI was found
    on. It fills fields CrossRef left empty, and -- only where the page
    names people CrossRef is missing -- supplies the creator list. See
    ``_merge_page_authors``.
    """
    # Determine Zotero item type. An unmapped type still becomes a
    # document, but the caller is told so — the fields a document has no
    # room for are dropped silently otherwise.
    cr_type = cr.get("type", "")
    zot_type = CROSSREF_TYPE_MAP.get(cr_type, "document")
    type_note = _helpers.crossref_type_note(cr_type)

    template = template_fn(zot_type)
    item_data = dict(template)

    # Map fields
    #
    # CrossRef splits a title at its colon, registering the halves as
    # "title" and "subtitle"; taking title[0] alone silently truncates.
    # It also serves JATS/MathML markup inside both halves. Zotero's own
    # "Crossref REST" translator rejoins and sanitises, in that order.
    title_list = cr.get("title", [])
    # ``title_list[0]`` and not just a non-empty list: CrossRef does deposit
    # ``"title": [""]``. Merging a subtitle onto that produced ": A Review",
    # which is truthy, which then blocked the landing-page title from filling
    # the gap below -- turning an empty title into a wrong one.
    if title_list and title_list[0] and "title" in item_data:
        title = title_list[0]
        subtitle = (cr.get("subtitle") or [""])[0]
        if subtitle and subtitle.lower() not in title.lower():
            if not title.endswith(":"):
                title += ":"
            title += " " + subtitle
        item_data["title"] = _utils.strip_unsupported_markup(title)

    # Creators. A single-field name (``name``, no ``family``) is a corporate
    # or otherwise unsplittable creator; Zotero passes those through as
    # deposited, and so do we -- "NASA" is not a shouted "Nasa".
    creators = []
    for role in ("author", "editor"):
        for person in cr.get(role, []):
            if "family" in person:
                creators.append({
                    "creatorType": role,
                    "firstName": _utils.capitalize_name(person.get("given", "")),
                    "lastName": _utils.capitalize_name(person["family"]),
                })
            elif "name" in person:
                creators.append({"creatorType": role, "name": person["name"]})
    if creators:
        item_data["creators"] = creators

    # Date
    date_parts = cr.get("published", cr.get("created", {})).get("date-parts", [[]])
    if date_parts and date_parts[0]:
        # Month and day zero-padded, as the CSL import writes them and as
        # Zotero's own Crossref translator does: "2020-1-5" is not ISO.
        year, *rest = date_parts[0]
        item_data["date"] = "-".join([str(year), *(str(p).zfill(2) for p in rest)])

    # Simple string fields
    field_map = {
        "DOI": normalized,
        "url": cr.get("URL", ""),
        "volume": cr.get("volume", ""),
        "issue": cr.get("issue", ""),
        "pages": cr.get("page", ""),
        "publisher": cr.get("publisher", ""),
        "ISSN": (cr.get("ISSN") or [""])[0],
        # Zotero keeps several ISBNs (print, electronic) in one field.
        "ISBN": " ".join(cr.get("ISBN") or []),
        "place": cr.get("publisher-location", ""),
    }

    # A chapter's container is bookTitle and a conference paper's is
    # proceedingsTitle; neither template has publicationTitle.
    titles = [t for t in (cr.get("container-title") or []) if t]
    container = titles[0] if titles else ""
    # A chapter or proceedings paper in a book series: CrossRef lists the
    # series first and the book last (Springer: ["Lecture Notes in Computer
    # Science", "Medical Image Computing and Computer-Assisted Intervention -
    # MICCAI 2015"] for U-Net, 10.1007/978-3-319-24574-4_28),
    # and the ISSN is the series'. Taking the first title filed the series
    # as the book. Without an ISSN two titles are read as variants of one
    # name, and the first stays.
    if zot_type in ("bookSection", "conferencePaper") and len(titles) > 1 and cr.get("ISSN"):
        container = titles[-1]
        field_map["series"] = titles[0]
    container_field = _citation_import._pick_container_field(zot_type, item_data)
    if container and container_field:
        field_map[container_field] = container

    abstract = _utils.clean_html(cr.get("abstract", ""), collapse_whitespace=True)
    if abstract:
        field_map["abstractNote"] = abstract

    for field, value in field_map.items():
        if field in item_data and value:
            item_data[field] = value

    # Finally, the repairs that apply to every deposited string: mojibake
    # and XML entities. Zotero's translator runs this as a per-field pass
    # over the finished item, and it runs here before the page metadata is
    # merged in, because a publisher's own page is not CrossRef and does
    # not carry CrossRef's deposit damage.
    #
    # ``abstractNote`` is excluded and keeps its ``clean_html`` treatment
    # below. Zotero renders an abstract's inline markup; here it is fed to
    # the embedding model in semantic_search, which reads "<i>" as tokens
    # rather than as emphasis, so plain text is the more useful form.
    for field, value in item_data.items():
        if field != "abstractNote":
            item_data[field] = _utils.repair_crossref_string(value)

    # Fill the gaps CrossRef left, from the page the DOI came from.
    # CrossRef stays authoritative for every field it populated -- it is the
    # registry of record for where a paper was published. Authorship is the
    # single exception; see _merge_page_authors.
    if supplemental is not None:
        page_fields = {
            "abstractNote": _utils.clean_html(supplemental.abstract,
                                              collapse_whitespace=True),
            "title": supplemental.title,
            "publicationTitle": supplemental.publication,
            "bookTitle": supplemental.book_title,
            "volume": supplemental.volume,
            "issue": supplemental.issue,
            "pages": supplemental.pages,
            "date": supplemental.date,
            "ISSN": supplemental.issn,
            "ISBN": supplemental.isbn,
            "language": supplemental.language,
            "publisher": supplemental.publisher,
        }
        for field, value in page_fields.items():
            if value and field in item_data and not item_data[field]:
                item_data[field] = value
        merged = _merge_page_authors(item_data.get("creators") or [],
                                     supplemental.authors)
        if merged is not None and "creators" in item_data:
            item_data["creators"] = merged

    return item_data, zot_type, type_note


def _memoized_item_template_fn(write_zot):
    """Wrap ``write_zot.item_template`` with a per-call cache (#A3).

    CROSSREF_TYPE_MAP maps onto at most ~13 distinct Zotero item types, so
    caching collapses up to one template GET per DOI in an N-DOI batch down
    to at most one per distinct type actually seen. Self-locking so it is
    correct regardless of whether the caller already holds
    ``zotero_api_lock`` (the RLock is reentrant).
    """
    cache: dict[str, dict] = {}

    def template_fn(zot_type: str) -> dict:
        if zot_type not in cache:
            with zotero_api_lock():
                cache[zot_type] = _helpers.item_template_for(write_zot, zot_type)
        return cache[zot_type]

    return template_fn


#: What ``page_check`` may be. ``"always"`` reads the DOI's landing page
#: whatever CrossRef returned; ``"thin_only"`` reads it just for records
#: that cannot stand alone.
_PAGE_CHECK_VALUES = ("always", "thin_only")


def _resolve_page_metadata(cr: dict, normalized: str, ctx: Context,
                           *, policy: str):
    """Read the DOI's landing page to check CrossRef's answer against it.

    A publisher can register an article's DOI as a ``journal-issue``, whose
    record legitimately carries no title, authors, volume, issue or pages,
    while the article's own page advertises all of them. More often the
    record is merely stale: 10.1006/bulm.1999.0141 names one of the paper's
    four authors and has no abstract, and nothing about it says so.
    Registry silence is not evidence of absence.

    ``policy`` is the caller's, because only the caller knows how many
    times it is about to ask. One bounded GET against a much better item is
    the trade a user adding a single paper wants made; the same GET
    repeated per DOI across an import is not. See ``add_by_doi``.

    Outbound HTTP: call it outside the Zotero API lock.
    """
    cr_type = cr.get("type", "")
    thin = _crossref_record_is_thin(cr, cr_type)
    if policy == "thin_only" and not thin:
        return None
    landing = cr.get("URL") or f"https://doi.org/{normalized}"
    why = (f" (CrossRef record is {cr_type or 'untitled'} and carries no "
           "usable title)") if thin else ""
    ctx.info(f"Reading {landing} for {normalized}{why}")
    supplemental, _ = _fetch_embedded_metadata(landing, ctx)
    return supplemental


_CROSSREF_WORKS_URL = "https://api.crossref.org/works"

# CrossRef "polite pool": identifying via mailto gives higher rate limits and
# priority routing, so it is sent unconditionally rather than only when the
# operator configured an address — the same project-generic noreply identity
# discovery.py already sends to OpenAlex. ZOTERO_MCP_CONTACT_EMAIL overrides it.
_CROSSREF_DEFAULT_MAILTO = "zotero-mcp@users.noreply.github.com"

# DOIs per batched /works?filter=doi:... request. 60 was measured working, but
# CrossRef documents no URL-length or filter-count ceiling, so don't sit next to
# an unmeasured cliff; 50 also matches _CREATE_BATCH_SIZE.
_CROSSREF_FILTER_CHUNK = 50

_CROSSREF_MAX_ATTEMPTS = 3

_CROSSREF_HEADERS = {
    "User-Agent": _utils.USER_AGENT,
    "Accept": "application/json",
}


def _crossref_mailto() -> str:
    """The address to identify this client to CrossRef with (never empty)."""
    return (
        os.environ.get("ZOTERO_MCP_CONTACT_EMAIL", "").strip()
        or _CROSSREF_DEFAULT_MAILTO
    )


def _crossref_get(url, params, ctx, timeout):
    """GET a CrossRef endpoint with a bounded retry on 429 / 5xx.

    Returns ``(response, None)`` or ``(None, error_str)``. The retry is a
    backstop, not the rate-limiting strategy: the batch path issues one
    request per 50 DOIs, so a normal import should never throttle at all.
    """
    last_error = None
    for attempt in range(_CROSSREF_MAX_ATTEMPTS):
        try:
            resp = requests.get(url, params=params, headers=_CROSSREF_HEADERS,
                                timeout=timeout)
        except requests.Timeout:
            return None, "Error: CrossRef API request timed out. Please try again."
        except requests.RequestException as e:
            return None, f"Error fetching from CrossRef: {e}"

        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            if attempt < _CROSSREF_MAX_ATTEMPTS - 1:
                wait = 5 * (2 ** attempt)  # 5s, 10s
                ctx.info(
                    f"CrossRef returned {resp.status_code}; retrying in {wait}s "
                    f"({attempt + 1}/{_CROSSREF_MAX_ATTEMPTS})..."
                )
                _time.sleep(wait)
                continue
            break
        return resp, None

    return None, f"Error fetching from CrossRef: {last_error}"


def _dedup_check_one_doi(read_zot, write_zot, doi, coll_keys, tags, if_exists, ctx):
    """Normalize and dedup-check one DOI.

    Returns ``("final", result_str)`` when the token is already fully
    resolved (invalid DOI or dedup match), or ``("needs_fetch",
    normalized_doi)`` when CrossRef metadata is still needed.
    """
    try:
        normalized = _helpers._normalize_doi(doi)
        if not normalized:
            return ("final", f"Error: '{doi}' does not appear to be a valid DOI.")

        with zotero_api_lock():
            reused = _reuse_existing(
                read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                f"DOI {normalized}", doi=normalized,
            )
            if reused is not None:
                return ("final", reused)

        return ("needs_fetch", normalized)

    except Exception as e:
        ctx.error(f"Error adding by DOI: {e}")
        return ("final", f"Error adding by DOI: {_helpers.format_zotero_error(e)}")


def _fetch_one_doi_metadata(normalized: str, ctx) -> tuple[str, dict | str]:
    """Fetch the CrossRef ``/works/{doi}`` message for a single DOI.

    Kept for the one-DOI case: it is the documented exact-resolution
    endpoint, so a lone DOI never depends on the ``doi`` filter's
    undocumented multi-value semantics for no gain (one DOI costs one
    request either way).

    Returns ``("final", error_str)`` or ``("fetched", cr_message_dict)``.
    """
    try:
        resp, error = _crossref_get(
            f"{_CROSSREF_WORKS_URL}/{normalized}",
            {"mailto": _crossref_mailto()}, ctx, timeout=15,
        )
        if error is not None:
            return ("final", error)

        if resp.status_code == 404:
            return ("final", f"DOI not found on CrossRef: {normalized}")
        resp.raise_for_status()

        return ("fetched", resp.json().get("message", {}))

    except requests.RequestException as e:
        return ("final", f"Error fetching from CrossRef: {e}")
    except Exception as e:
        return ("final", f"Error adding by DOI: {_helpers.format_zotero_error(e)}")


def _fetch_doi_metadata_batch(normalized_dois: list[str], ctx) -> dict[str, tuple[str, dict | str]]:
    """Fetch CrossRef metadata for many DOIs in one request per 50 (#A5).

    ``/works`` OR-filters on repeated ``doi:`` values, so an N-DOI import
    costs ceil(N/50) requests instead of N. That is both faster and
    *gentler* than the per-DOI fetch it replaces: concurrent per-DOI GETs
    got HTTP 429 on most of a 25-DOI batch, while one batched request for
    the same DOIs never throttles.

    Returns ``{normalized_doi: ("fetched", cr_message) | ("final", error_str)}``
    covering every requested DOI.
    """
    fetched: dict[str, tuple[str, dict | str]] = {}

    for start in range(0, len(normalized_dois), _CROSSREF_FILTER_CHUNK):
        chunk = normalized_dois[start:start + _CROSSREF_FILTER_CHUNK]
        params = {
            "filter": ",".join(f"doi:{d}" for d in chunk),
            # `rows` MUST be sent: CrossRef's default page size is 20, so a
            # 50-DOI filter would silently return the first 20 and the other
            # 30 would look like they simply aren't in CrossRef.
            "rows": len(chunk),
            "mailto": _crossref_mailto(),
        }

        resp, error = _crossref_get(_CROSSREF_WORKS_URL, params, ctx, timeout=60)
        if error is None and resp.status_code >= 400:
            # _crossref_get only retries 429/5xx; every other 4xx comes back
            # as a plain success, so the status has to be checked here — the
            # single-DOI path does the same before parsing.
            error = (f"Error fetching from CrossRef: HTTP {resp.status_code} "
                     f"for a batch of {len(chunk)} DOIs")
        if error is None:
            try:
                message = resp.json().get("message")
            except ValueError as e:
                message = None
                error = f"Error fetching from CrossRef: malformed response ({e})"
            if error is None and not isinstance(message, dict):
                # A rejected query answers with `message` as a *list* of
                # validation errors. Reaching straight for .get("items")
                # raised AttributeError past the ValueError guard and took
                # the whole call down. Treat it as a failure rather than
                # falling through to an empty item list, which would report
                # every DOI in the chunk as "not found on CrossRef" — a
                # wrong answer rather than a reported one.
                error = ("Error fetching from CrossRef: unexpected response "
                         f"shape (message was {type(message).__name__})")
            items = message.get("items") or [] if error is None else []

        if error is not None:
            # One request covers the whole chunk, so its failure is every
            # member's failure — reported per DOI so the batch still returns
            # one line per requested DOI.
            for doi in chunk:
                fetched[doi] = ("final", error)
            continue

        by_doi = {}
        for entry in items:
            entry_doi = (entry.get("DOI") or "").strip().lower()
            if entry_doi:
                by_doi[entry_doi] = entry

        for doi in chunk:
            # Compare case-insensitively: CrossRef echoes DOIs in canonical
            # case, which need not match what the caller typed. Diffing what
            # came back against what we asked for is also what guards the
            # undocumented multi-value OR semantics — anything absent is
            # reported as not-found rather than silently dropped.
            entry = by_doi.get(doi.lower())
            if entry is None:
                fetched[doi] = ("final", f"DOI not found on CrossRef: {doi}")
            else:
                fetched[doi] = ("fetched", entry)

    return fetched


def _build_one_doi_item_data(cr: dict, normalized: str, template_fn, tags, coll_keys,
                             supplemental=None) -> dict:
    """Map fetched CrossRef metadata to an item_data dict ready for
    batched creation.

    Calling-thread only: ``template_fn`` may fetch (and cache) an item
    template under the Zotero API lock on a cache miss (#A3).

    ``supplemental`` fills the fields CrossRef left empty, and can supply
    the creator list; see ``_crossref_to_item_data``.

    ``cr`` is carried through in the payload as well as consumed here: the
    OA-PDF cascade's "arXiv (via CrossRef)" source reads the has-preprint
    relation straight out of this message, so dropping it after the field
    mapping silently disables that source.
    """
    item_data, zot_type, type_note = _crossref_to_item_data(
        cr, normalized, template_fn, supplemental
    )
    _apply_caller_tags_and_collections(item_data, tags, coll_keys)
    return {"item_data": item_data, "zot_type": zot_type, "doi": normalized,
            "type_note": type_note, "cr": cr,
            "page_pdf_url": supplemental.pdf_url if supplemental else ""}


def _render_doi_create_result(cr_result: dict, zot_type: str, normalized: str,
                              coll_keys: list[str], type_note: str = "") -> _AddResult:
    """Render one _create_and_attach_batch result as add_by_doi's per-item
    text block — the same shape the old single-item worker produced before
    the metadata-resolution/creation split (#A4)."""
    if not cr_result["ok"]:
        if cr_result["key"] is not None:
            # Item was created; only the PDF requirement failed.
            return _AddResult(f"Error: {cr_result['error']}", cr_result["key"])
        return _AddResult(f"Failed to create item: {cr_result['error']}")

    collections_status = _collections_status(coll_keys, cr_result["collections_failed"])
    return _AddResult(
        f"Successfully added: **{cr_result['title']}**\n\n"
        f"Item key: `{cr_result['key']}`\n"
        f"Type: {zot_type}\n"
        f"DOI: {normalized}\n"
        f"Collections: {collections_status}\n"
        f"PDF: {cr_result['pdf_status']}\n"
        f"{type_note}\n"
        "_Note: To include this item in semantic search, run "
        "zotero_update_search_database._",
        cr_result["key"], "created",
    )


def add_by_doi(
    doi: str | list[str],
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    supplemental: EmbeddedMetadata | None = None,
    page_check: Literal["always", "thin_only"] = "always",
    ctx: Context
) -> str:
    """Add an item by DOI, from CrossRef.

    ``supplemental`` carries metadata read from the page the DOI was found
    on. It fills fields CrossRef left empty, and where the page names
    authors CrossRef is missing it supplies the creator list (see
    ``_crossref_to_item_data``).

    ``page_check`` decides whether to go and read that page when the caller
    has not supplied one. ``"always"`` -- the default, and what a single
    interactive add wants -- costs one bounded GET and catches a record
    that looks complete but is not. ``"thin_only"`` restricts it to records
    that cannot stand alone, and is what a caller adding many items should
    pass: a 200-item import must not make 200 publisher requests. Passing
    several DOIs to one call forces ``"thin_only"`` for that reason, but a
    caller looping over single DOIs has to say so itself -- ``add_by_url``'s
    multi-URL recursion and ``add_from_file`` both do.
    """
    # NOT decorated with @with_zotero_api_lock: the lock only needs to
    # cover the Zotero API calls, taken in short scoped blocks below and by
    # _create_and_attach_batch, so a slow CrossRef lookup or OA-PDF
    # download+upload doesn't hold it and starve every other MCP request
    # (#A5b — the fix for the 244-DOI-batch crash: previously the decorator
    # held the lock across the ENTIRE recursive multi-DOI loop, one PDF
    # download+upload at a time).
    #
    # ``doi`` may name several DOIs at once (a list, or a comma/newline-
    # separated string). Client/collections resolution and item-template
    # fetches happen once for the whole call, not once per token (#A2).
    # Each token then goes through three phases:
    #   1. dedup-check
    #   2. CrossRef fetch, batched via /works?filter=doi:... (#A5)
    #   3. item_data build + batched create (#A4)
    # so an N-DOI batch costs ceil(N/50) CrossRef GETs and one
    # create_items() POST per <=50 DOIs rather than N of each, and one bad
    # DOI never fails its neighbours. Everything runs on the calling
    # thread: batching the fetch is both faster and gentler than issuing
    # the same requests concurrently, which drew HTTP 429s. A single DOI
    # takes the same path with a one-token list, unwrapped at the end.
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        # Inside the try: malformed structured input (a JSON object, say)
        # raises from here, and is a user error like any other — it belongs
        # in the returned text, not as a traceback out of the tool.
        tokens = _split_multi_value(doi, "doi", _helpers._normalize_doi)
        is_batch = len(tokens) > 1
        doi_list = tokens if tokens else [doi]

        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        if page_check not in _PAGE_CHECK_VALUES:
            return f"Error: page_check must be one of {_PAGE_CHECK_VALUES}."

        # Resolve collection specs (keys/names/paths) BEFORE any network or
        # write work — a bad spec must not produce an unfiled item.
        with zotero_api_lock():
            try:
                coll_keys = _resolve_collections_arg(
                    read_zot, collections, ctx,
                    create_missing=create_missing_collections, write_zot=write_zot,
                )
            except ValueError as e:
                return f"Error: {e}"

        template_fn = _memoized_item_template_fn(write_zot)  # #A3

        # Collapse repeats before any work: phase 1's library dedup runs
        # before anything is created, so it can't see the item this same
        # call is about to add.
        canonical, duplicate_of = _dedupe_multi_tokens(doi_list, _doi_dedup_key)
        work_list = [doi_list[i] for i in canonical]

        # Phase 1: dedup-check every token on the calling thread.
        dedup = [
            _dedup_check_one_doi(read_zot, write_zot, tok, coll_keys, tags, if_exists, ctx)
            for tok in work_list
        ]
        needs_fetch = [(i, normalized) for i, (kind, normalized) in enumerate(dedup)
                       if kind == "needs_fetch"]

        # Phase 2: fetch CrossRef metadata in as few requests as possible —
        # one batched /works?filter=doi:... per 50 DOIs (#A5). Repeats
        # collapse to a single lookup.
        fetched: dict[str, tuple[str, dict | str]] = {}
        unique = list(dict.fromkeys(normalized for _, normalized in needs_fetch))
        if len(unique) > 1:
            ctx.info(f"Fetching CrossRef metadata for {len(unique)} DOIs")
            fetched = _fetch_doi_metadata_batch(unique, ctx)
        elif unique:
            ctx.info(f"Fetching metadata for DOI: {unique[0]}")
            fetched = {unique[0]: _fetch_one_doi_metadata(unique[0], ctx)}

        # Phase 3: build item_data for every successfully fetched DOI, then
        # create them all in one batched pass (#A4).
        work_results: list[str] = [None] * len(work_list)
        pending: list[tuple[int, dict]] = []
        for i, (kind, payload) in enumerate(dedup):
            if kind == "final":
                work_results[i] = payload
                continue
            normalized = payload
            fetch_kind, fetch_payload = fetched[normalized]
            if fetch_kind == "final":
                work_results[i] = fetch_payload
                continue
            # ``supplemental`` describes one specific page, so it cannot be
            # handed to a batch. Failing that the page is read here, under
            # the caller's policy -- except that several DOIs in one call
            # are a batch by definition and take "thin_only" regardless.
            page_meta = None if is_batch else supplemental
            if page_meta is None:
                page_meta = _resolve_page_metadata(
                    fetch_payload, normalized, ctx,
                    policy="thin_only" if is_batch else page_check,
                )
            built = _build_one_doi_item_data(fetch_payload, normalized, template_fn,
                                             tags, coll_keys, page_meta)
            pending.append((i, built))

        # Phase 3b: serialize check-and-create per DOI (#486).
        #
        # Phase 1's dedup ran before the CrossRef fetch, so a parallel add of
        # the same DOI can have created the item in between — and there is no
        # version to conflict on, so nothing downstream would catch it. The
        # locks are per-DOI and taken in sorted order, which is what makes
        # holding several of them at once deadlock-free.
        #
        # This costs one extra dedup read per DOI. It does not undo #A5/#A4:
        # CrossRef is still one batched request per 50 DOIs and creates are
        # still one POST per 50 — only the dedup read, which was always per
        # DOI, happens twice.
        #
        # The OA PDF attach inside _create_and_attach_batch runs while these
        # are held. That is deliberate and is not the thing the narrowing was
        # protecting: a per-DOI lock held across that DOI's own download
        # blocks only a concurrent add of the same item, never unrelated
        # work, which is the opposite of the global lock's blast radius.
        with contextlib.ExitStack() as identifier_locks:
            for doi_key in sorted({payload["doi"] for _, payload in pending
                                   if payload.get("doi")}):
                identifier_locks.enter_context(
                    _helpers.identifier_lock("doi", doi_key)
                )

            if if_exists != "duplicate" and pending:
                still_pending: list[tuple[int, dict]] = []
                for i, payload in pending:
                    # CrossRef metadata is in hand here, so pass the title: a
                    # DOI is not server-side searchable, and the identifier
                    # query alone misses items already in the library. Phase
                    # 1 sent that query moments ago, so it is not repeated.
                    reused = _reuse_existing(
                        read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                        f"DOI {payload['doi']}", doi=payload["doi"],
                        title=payload["item_data"].get("title"), recheck=True,
                    )
                    if reused is not None:
                        work_results[i] = reused
                    else:
                        still_pending.append((i, payload))
                pending = still_pending

            created = (
                _create_and_attach_batch(
                    write_zot, [payload["item_data"] for _, payload in pending],
                    attach_mode, ctx,
                    crossref_by_doi={payload["doi"]: payload["cr"]
                                     for _, payload in pending},
                    page_pdf_by_doi={payload["doi"]: payload["page_pdf_url"]
                                     for _, payload in pending
                                     if payload["page_pdf_url"]},
                )
                if pending else []
            )
            for (i, payload), cr_result in zip(pending, created):
                work_results[i] = _render_doi_create_result(
                    cr_result, payload["zot_type"], payload["doi"], coll_keys,
                    payload["type_note"],
                )

        # Expand back to one result per requested token.
        results: list[str] = [None] * len(doi_list)
        for slot, i in enumerate(canonical):
            results[i] = work_results[slot]
        for i, canon_i in duplicate_of.items():
            results[i] = _duplicate_of_message("DOI", canon_i + 1)

        if is_batch:
            return _format_multi_result("DOI", doi_list, results)
        return results[0]

    except Exception as e:
        ctx.error(f"Error adding by DOI: {e}")
        return f"Error adding by DOI: {_helpers.format_zotero_error(e)}"


# CrossRef types that describe a *container* rather than a work. A DOI
# registered under one of these routinely carries no title, no authors and no
# volume/issue/page — the article's own landing page is then the only source
# for them.
_THIN_CROSSREF_TYPES = frozenset({"journal-issue", "journal-volume", "journal"})


def _crossref_record_is_thin(cr: dict, cr_type: str) -> bool:
    """True when CrossRef's answer cannot stand on its own.

    Deliberately narrow: an untitled record is useless whatever else it has,
    and a container type is the shape that produces one. Both are rare, so
    the landing-page fetch this gates stays rare too.
    """
    title = cr.get("title")
    if isinstance(title, list):
        title = next((t for t in title if t), "")
    if not (title or "").strip():
        return True
    return cr_type in _THIN_CROSSREF_TYPES


# Publisher pages are arbitrary third-party HTML. Read a bounded prefix of
# one: the citation block lives in <head>, so a couple of hundred KB always
# covers it, and a pathological page must not be able to hold a write open.
_EMBEDDED_METADATA_MAX_BYTES = 512 * 1024
_EMBEDDED_METADATA_TIMEOUT = 15


def _fetch_embedded_metadata(
    url: str, ctx: Context
) -> tuple[EmbeddedMetadata | None, str]:
    """Fetch *url* and read the bibliographic meta tags out of its head.

    Returns ``(metadata, reason)``. ``metadata`` is ``None`` when the page
    could not be read, and ``reason`` then says why in one line, for the
    caller to put in front of the user. Every failure here is non-fatal by
    design — embedded metadata is an enrichment, and a publisher being slow
    or hostile must degrade the item, never fail the call — but a degraded
    item that does not say it was degraded is how a library fills up with
    URL-titled stubs nobody notices.
    """
    try:
        resp = requests.get(
            url,
            headers={
                "User-Agent": _utils.USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=_EMBEDDED_METADATA_TIMEOUT,
            stream=True,
        )
        resp.raise_for_status()

        content_type = resp.headers.get("Content-Type", "").lower()
        if content_type and "html" not in content_type:
            ctx.info(f"Not an HTML page ({content_type}); skipping metadata read")
            return None, f"the URL is not an HTML page ({content_type})"

        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= _EMBEDDED_METADATA_MAX_BYTES:
                break
        resp.close()

        raw = b"".join(chunks)
        encoding = resp.encoding or "utf-8"
        try:
            html = raw.decode(encoding, errors="replace")
        except LookupError:
            html = raw.decode("utf-8", errors="replace")

        meta = extract_embedded_metadata(html)
        # citation_pdf_url is stored as deposited, and OJS/DSpace/EPrints
        # all deposit it relative. Resolved against the post-redirect URL,
        # which is the page it was actually read from.
        if meta.pdf_url:
            meta.pdf_url = urljoin(resp.url, meta.pdf_url)
        return meta, ""

    except requests.exceptions.SSLError as e:
        # Seen in the wild on a university OJS host whose chain validates in
        # browsers and curl but not under OpenSSL. Name it: silently filing a
        # blank item invites the user to blame the importer.
        ctx.info(f"TLS verification failed for {url}: {e}")
        return None, "the site's HTTPS certificate could not be verified"
    except requests.Timeout:
        ctx.info(f"Timed out fetching {url}")
        return None, "the page did not respond in time"
    except Exception as e:
        ctx.info(f"Could not read embedded metadata from {url}: {e}")
        return None, f"the page could not be fetched ({type(e).__name__})"


# Decorated, unlike its caller: every call in here is a Zotero API call,
# with no third-party fetch to keep out of the lock. add_by_url used to
# cover it by being decorated itself (#A5b).
@with_zotero_api_lock
def _add_from_embedded_metadata(
    url: str,
    meta: EmbeddedMetadata,
    coll_keys: list[str],
    tags,
    write_zot,
    ctx: Context,
    *,
    read_zot=None,
    if_exists: str = "file",
) -> str:
    """Create an item from a page's own citation meta tags.

    With ``if_exists`` other than ``"duplicate"``, an existing item is looked
    for first: by the ISBN the page declares, then by the page URL. The URL
    was already checked before the page was fetched, but a parallel add can
    create the item during the fetch; the caller holds the URL's identifier
    lock and this function holds the API lock, so this re-check and the
    create below are atomic (#486, #515). A page that declares a DOI never
    reaches here, it goes through add_by_doi and its DOI check.
    """
    if meta.looks_like_article():
        zot_type = "journalArticle"
    elif meta.looks_like_chapter():
        zot_type = "bookSection"
    else:
        zot_type = "webpage"

    # The page's title is in hand, so pass it: neither an ISBN nor a URL is
    # server-side searchable, and the identifier query alone misses items
    # already in the library. It also decides the match: a chapter's page
    # declares the ISBN of the whole book.
    reuse = functools.partial(
        _reuse_existing, read_zot or write_zot, write_zot, coll_keys, tags,
        if_exists, ctx, title=meta.title,
    )
    for token in re.split(r"[,;\s]+", meta.isbn or ""):
        isbn = _helpers._normalize_isbn(token) if token else None
        if not isbn:
            continue
        reused = reuse(f"ISBN {isbn}", isbn=isbn, item_type=zot_type)
        if reused is not None:
            return reused
    # The caller checked the URL before it read the page.
    reused = reuse(f"URL {url}", url=url, recheck=True)
    if reused is not None:
        return reused

    template = dict(_helpers.item_template_for(write_zot, zot_type))
    _set = _citation_import._set_if_in_template

    _set(template, "title", meta.title or url)
    _set(template, "publicationTitle", meta.publication)
    _set(template, "bookTitle", meta.book_title)
    _set(template, "publisher", meta.publisher)
    _set(template, "volume", meta.volume)
    _set(template, "issue", meta.issue)
    _set(template, "pages", meta.pages)
    _set(template, "date", meta.date)
    _set(template, "DOI", meta.doi)
    _set(template, "ISSN", meta.issn)
    _set(template, "ISBN", meta.isbn)
    _set(template, "language", meta.language)
    _set(template, "url", url)
    if meta.abstract:
        _set(template, "abstractNote",
             _utils.clean_html(meta.abstract, collapse_whitespace=True))
    if meta.institution and "publisher" in template and not template["publisher"]:
        template["publisher"] = meta.institution

    if meta.authors and "creators" in template:
        template["creators"] = [
            {"creatorType": "author", "firstName": first, "lastName": last}
            for first, last in meta.authors
        ]

    _apply_caller_tags_and_collections(template, tags, coll_keys)

    ctx.info(f"Creating {zot_type} from embedded metadata for: {url}")
    item_key, missing = _create_item(write_zot, template, coll_keys, ctx)
    if item_key is None:
        return f"Failed to create item: {missing}"
    return _AddResult(
        f"Successfully added: **{template.get('title', url)}**\n\n"
        f"Item key: `{item_key}`\n"
        f"Type: {zot_type}\n"
        f"Source: metadata embedded in the page\n"
        f"Collections: {_collections_status(coll_keys, missing)}\n\n"
        "_Note: To include this item in semantic search, run "
        "zotero_update_search_database._",
        item_key, "created",
    )


def add_by_url(
    url: str | list[str],
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    page_check: Literal["always", "thin_only"] = "always",
    ctx: Context
) -> str:
    # NOT decorated with @with_zotero_api_lock: the DOI/arXiv branches
    # below delegate to add_by_doi/_add_by_arxiv, which manage their own
    # scoped locking; the generic-webpage branch takes the lock itself,
    # narrowly, around its own Zotero API calls (#A5b).
    #
    # ``url`` may name several URLs at once — see add_by_doi's batch comment
    # above; the same pattern applies here, and a batch may freely mix DOI-
    # redirect, arXiv, and generic-webpage URLs since each token is
    # classified independently below.
    try:
        # See add_by_doi: splitting inside the try keeps malformed structured
        # input a returned error string rather than a traceback.
        tokens = _split_multi_value(url, "url", _looks_like_url)
    except ValueError as e:
        return f"Error adding by URL: {e}"
    if len(tokens) > 1:
        # A URL batch is a batch even though it recurses one at a time:
        # 200 doi.org links must not become 200 publisher requests.
        return _add_each("URL", tokens, _url_dedup_key, lambda token: add_by_url(
            url=token, collections=collections, tags=tags,
            attach_mode=attach_mode, if_exists=if_exists,
            create_missing_collections=create_missing_collections,
            page_check="thin_only", ctx=ctx))
    if tokens:
        url = tokens[0]

    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        url = (url or "").strip()
        if not url:
            return "Error: No URL provided."

        # DOI URL routing
        doi = _helpers._normalize_doi(url)
        if doi:
            return add_by_doi(doi=url, collections=collections, tags=tags,
                              attach_mode=attach_mode, if_exists=if_exists,
                              create_missing_collections=create_missing_collections,
                              page_check=page_check, ctx=ctx)

        # arXiv URL routing
        arxiv_id = _helpers._normalize_arxiv_id(url)
        if arxiv_id:
            return _add_by_arxiv(arxiv_id, collections, tags, write_zot, ctx,
                                 attach_mode=attach_mode, read_zot=read_zot,
                                 if_exists=if_exists,
                                 create_missing_collections=create_missing_collections)

        # Generic webpage. The lock covers only the Zotero API calls: reading
        # the page below, and the add_by_doi delegation it can lead to, are
        # third-party network work — exactly what this narrowing exists to
        # keep out of the lock (#A5b).
        with zotero_api_lock():
            try:
                coll_keys = _resolve_collections_arg(
                    read_zot, collections, ctx,
                    create_missing=create_missing_collections, write_zot=write_zot,
                )
            except ValueError as e:
                return f"Error: {e}"

            reused = _reuse_existing(
                read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                f"URL {url}", url=url,
            )
            if reused is not None:
                return reused

        # Publisher landing pages carry the article's citation in their own
        # <head> (Highwire citation_* / Dublin Core). Zotero's browser
        # connector reads exactly those tags, which is why saving a paper
        # from the browser yields a full record while this path used to
        # produce a webpage whose only populated field was the URL.
        embedded, embed_problem = _fetch_embedded_metadata(url, ctx)

        if embedded is not None and embedded.doi:
            # A declared DOI is the better route: add_by_doi already handles
            # DOI de-duplication, CrossRef enrichment and open-access PDF
            # attachment. Fall back to the page's own tags if CrossRef does
            # not know the DOI.
            ctx.info(f"Page declares DOI {embedded.doi}; adding by DOI")
            doi_result = add_by_doi(
                doi=embedded.doi, collections=collections, tags=tags,
                attach_mode=attach_mode, if_exists=if_exists,
                create_missing_collections=create_missing_collections,
                supplemental=embedded,
                ctx=ctx,
            )
            # Decided on whether an item now exists, not on how the message
            # begins: "Error: item created ... found no open-access PDF"
            # used to fall through here and create the item a second time.
            if getattr(doi_result, "key", None):
                return doi_result
            ctx.info(
                f"DOI route failed ({doi_result.splitlines()[0]}); "
                "falling back to the page's embedded metadata"
            )

        if embedded is not None and embedded.is_usable():
            # Identifier lock outside, API lock inside (the callee is
            # decorated), the same order as the webpage branch below.
            with _helpers.identifier_lock("url", url):
                return _add_from_embedded_metadata(
                    url, embedded, coll_keys, tags, write_zot, ctx,
                    read_zot=read_zot, if_exists=if_exists,
                )

        if embedded is not None and not embedded.is_usable():
            embed_problem = "the page carries no citation metadata"

        # Serialize check-and-create for this identifier (#486). The dedup
        # check above ran before the fetch, so a parallel add can have created
        # the item in between; re-checking inside the lock is what makes the
        # pair atomic. The identifier lock is always taken *outside* the API
        # lock, so the two are acquired in one consistent order everywhere.
        with _helpers.identifier_lock("url", url), zotero_api_lock():
            reused = _reuse_existing(
                read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                f"URL {url}", url=url,
            )
            if reused is not None:
                return reused

            ctx.info(f"Creating webpage item for: {url}")
            template = _helpers.item_template_for(write_zot, "webpage")
            template["url"] = url
            template["title"] = url
            template["accessDate"] = ""

            _apply_caller_tags_and_collections(template, tags, coll_keys)

            item_key, missing = _create_item(write_zot, template, coll_keys, ctx)
            if item_key is None:
                return f"Failed to create item: {missing}"
            # This item has a URL and nothing else. Say why, so the caller
            # can decide whether to fix it rather than discovering a blank
            # record later.
            reason = (
                f"\nOnly the URL could be recorded: {embed_problem}. "
                "Add the item by DOI if you have one, or set the fields with "
                "zotero_update_item."
                if embed_problem else ""
            )
            return _AddResult(
                f"Created webpage item for: {url}\n\nItem key: `{item_key}`\n"
                f"Collections: {_collections_status(coll_keys, missing)}\n"
                f"{reason}\n"
                "_Note: To include this item in semantic search, run "
                "zotero_update_search_database._",
                item_key, "created",
            )

    except Exception as e:
        ctx.error(f"Error adding by URL: {e}")
        return f"Error adding by URL: {_helpers.format_zotero_error(e)}"


def _creator_from_display_name(name: str) -> dict:
    """An author from a name given as one string ("First Middle Last"): the
    last word is the surname, and a one-word name stays a single field."""
    parts = name.rsplit(" ", 1)
    if len(parts) == 2:
        return {"creatorType": "author", "firstName": parts[0], "lastName": parts[1]}
    return {"creatorType": "author", "name": name}


def _parse_arxiv_atom(text: str, arxiv_id: str):
    """``(title, creators, abstract, date)`` from an arXiv API Atom response,
    or the error message to return when it holds no such paper."""
    root = ET.fromstring(text)
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    entries = root.findall("atom:entry", ns)
    if not entries:
        return f"No arXiv paper found for ID: {arxiv_id}"

    entry = entries[0]

    # Check for error response
    id_elem = entry.find("atom:id", ns)
    if id_elem is not None and "api/errors" in (id_elem.text or ""):
        return f"arXiv API error for ID: {arxiv_id}"

    title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
    abstract = (entry.findtext("atom:summary", "", ns) or "").strip()
    published = (entry.findtext("atom:published", "", ns) or "")[:10]

    authors = []
    for author_elem in entry.findall("atom:author", ns):
        name = (author_elem.findtext("atom:name", "", ns) or "").strip()
        if name:
            authors.append(_creator_from_display_name(name))
    return title, authors, abstract, published


def _arxiv_metadata_from_doi(arxiv_id: str, ctx):
    """The same four values from the DataCite record of the arXiv DOI, read
    as CSL JSON through doi.org, or None when that fails too.

    The fallback used to ask CrossRef, which has never held these: arXiv's
    DOIs (10.48550/arXiv.<id>) are DataCite's, so it answered "not found"
    every time arXiv itself was down.
    """
    try:
        resp = requests.get(
            f"https://doi.org/10.48550/arXiv.{arxiv_id}",
            headers={"Accept": "application/vnd.citationstyles.csl+json",
                     "User-Agent": _utils.USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        csl = resp.json()
        title = " ".join(str(csl.get("title") or "").split())
        if not title:
            return None
        return (
            title,
            _citation_import._csl_names_to_creators(csl.get("author"), "author"),
            str(csl.get("abstract") or "").strip(),
            _citation_import._format_csl_date(csl.get("issued")),
        )
    except Exception as e:  # noqa: BLE001 - a fallback must not raise
        ctx.info(f"DataCite fallback failed: {e}")
        return None


def _add_by_arxiv(arxiv_id, collections, tags, write_zot, ctx, attach_mode="auto",
                  read_zot=None, if_exists="file",
                  create_missing_collections=False):
    """Add an arXiv paper by ID. Internal helper for add_by_url.

    arXiv (export.arxiv.org) periodically sheds load — rate-limiting (429),
    returning 5xx, or timing out outright. This helper degrades gracefully:
    it retries transient failures with backoff, and if arXiv stays
    unreachable it falls back to the DataCite record of the arXiv DOI
    (10.48550/arXiv.{id}), which serves the same metadata from independent
    infrastructure. The fallback is best-effort, so a clear, actionable
    message is returned when both routes fail, never a bare timeout.

    NOT decorated with @with_zotero_api_lock: the lock only needs to cover
    the Zotero API calls, taken below in short scoped blocks, so a slow
    arXiv API round trip or PDF download doesn't hold it and starve every
    other MCP request (#A5b — mirrors add_by_doi's narrowing).
    """
    with zotero_api_lock():
        try:
            coll_keys = _resolve_collections_arg(
                read_zot or write_zot, collections, ctx,
                create_missing=create_missing_collections, write_zot=write_zot,
            )
        except ValueError as e:
            return f"Error: {e}"

        reused = _reuse_existing(
            read_zot or write_zot, write_zot, coll_keys, tags, if_exists, ctx,
            f"arXiv ID {arxiv_id}", arxiv_id=arxiv_id,
        )
        if reused is not None:
            return reused

    ctx.info(f"Fetching arXiv metadata for: {arxiv_id}")

    resp = None
    last_error = None
    for attempt in range(3):
        try:
            resp = requests.get(
                f"https://export.arxiv.org/api/query?id_list={arxiv_id}",
                timeout=20,
            )
        except requests.RequestException as e:
            # Timeout / connection error — the classic "arXiv is overloaded"
            # symptom. Retry with backoff rather than failing on the first miss.
            last_error = e
            resp = None
            if attempt < 2:
                wait = 3 * (2 ** attempt)  # 3s, 6s
                ctx.info(
                    f"arXiv API unreachable ({e}); retrying in {wait}s "
                    f"({attempt + 1}/3)..."
                )
                _time.sleep(wait)
            continue
        # Retry rate-limits and server-side errors; 4xx (except 429) won't heal.
        if resp.status_code == 429 or resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            if attempt < 2:
                wait = 5 * (2 ** attempt)  # 5s, 10s
                ctx.info(
                    f"arXiv API returned {resp.status_code}; retrying in {wait}s "
                    f"({attempt + 1}/3)..."
                )
                _time.sleep(wait)
            continue
        break

    # arXiv exhausted its retries: ask DataCite, which registers arXiv's DOIs
    # and serves the same record from infrastructure of its own.
    if resp is None or resp.status_code == 429 or resp.status_code >= 500:
        ctx.info(
            f"arXiv unreachable after retries ({last_error}); "
            "falling back to the arXiv DOI's DataCite record."
        )
        meta = _arxiv_metadata_from_doi(arxiv_id, ctx)
        if meta is None:
            return (
                f"arXiv is currently unreachable (last error: {last_error}) and the "
                f"DataCite fallback (DOI 10.48550/arXiv.{arxiv_id}) did not resolve "
                f"it — this is often a transient arXiv overload. Please retry "
                f"shortly. (arXiv ID: {arxiv_id})"
            )
    else:
        try:
            resp.raise_for_status()
        except requests.RequestException as e:
            return f"arXiv API error for {arxiv_id}: {e}"
        meta = _parse_arxiv_atom(resp.text, arxiv_id)
        if isinstance(meta, str):
            return meta
    title, authors, abstract, published = meta

    # Serialize check-and-create for this arXiv ID (#486) — see add_by_url's
    # note; the metadata fetch above sits between the first check and here.
    with _helpers.identifier_lock("arxiv", arxiv_id), zotero_api_lock():
        # The title is known by now (fetched above), so pass it: the arXiv
        # ID is not server-side searchable, and the identifier query alone
        # misses items that are already in the library.
        reused = _reuse_existing(
            read_zot or write_zot, write_zot, coll_keys, tags, if_exists, ctx,
            f"arXiv ID {arxiv_id}", arxiv_id=arxiv_id, title=title, recheck=True,
        )
        if reused is not None:
            return reused

        template = _helpers.item_template_for(write_zot, "preprint")
        template["title"] = title
        if authors:
            template["creators"] = authors
        if abstract and "abstractNote" in template:
            template["abstractNote"] = abstract
        if published and "date" in template:
            template["date"] = published
        template["url"] = f"https://arxiv.org/abs/{arxiv_id}"
        if "extra" in template:
            template["extra"] = f"arXiv:{arxiv_id}"

        _apply_caller_tags_and_collections(template, tags, coll_keys)

        item_key, missing = _create_item(write_zot, template, coll_keys, ctx)
        if item_key is None:
            return f"Failed to create arXiv item: {missing}"

    # arXiv always has a free PDF — try to attach it. Outside the lock: the
    # download and upload are outbound network work that has nothing to do
    # with Zotero API serialization — write_zot is always the cloud Web API
    # client (never the single-threaded local server the lock exists to
    # protect). A6's version-checked retry guards concurrent *updates* to an
    # item that already exists; it does not — and structurally cannot —
    # stop two concurrent adds from each creating one, because two
    # create_items() POSTs yield two new keys and no version to conflict on.
    # Narrowing the lock leaves that race open deliberately: serializing adds
    # is a separate question from keeping third-party network work out of the
    # lock, tracked in #486 (#A5b — mirrors add_by_doi's narrowing).
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    pdf_status = "no PDF attached"
    if attach_mode == "none":
        # Honour the caller's explicit opt-out: skip the PDF download/upload
        # entirely. Without this, the arXiv path always fetched + uploaded
        # the PDF regardless of attach_mode (only "linked_url" was special-
        # cased), so attach_mode="none" did far more network/cloud work than
        # asked — a slow upload here is a prime candidate for wedging the
        # process under the global API lock.
        pdf_status = "skipped (attach_mode=none)"
    elif attach_mode == "linked_url":
        # Bookmark the PDF URL only — no binary upload. Useful for users who
        # sync attachment files outside of Zotero's official storage (e.g. WebDAV).
        try:
            if _helpers._attach_pdf_linked_url(write_zot, pdf_url, item_key, ctx):
                pdf_status = "PDF linked (URL only, no upload)"
            else:
                pdf_status = "linked URL attachment failed"
        except Exception as e:
            ctx.info(f"arXiv linked URL attachment failed (non-fatal): {e}")
            pdf_status = f"no PDF attached ({e})"
    else:
        attach_ok = False
        try:
            pdf_resp = requests.get(pdf_url, timeout=30, stream=True)
            pdf_resp.raise_for_status()
            with tempfile.TemporaryDirectory() as tmpdir:
                filename = f"arxiv_{arxiv_id.replace('/', '_')}.pdf"
                filepath = os.path.join(tmpdir, filename)
                _helpers._stream_pdf_download(pdf_resp, filepath)
                webdav_suffix = _helpers._webdav_first_attach(
                    write_zot,
                    filename,
                    filepath,
                    item_key,
                    ctx,
                    content_type="application/pdf",
                )
                attach_ok = True
                if webdav_suffix is None:
                    attach_ok, webdav_suffix, _key = _helpers._attach_and_verify(
                        write_zot,
                        filename,
                        filepath,
                        item_key,
                        ctx,
                        content_type="application/pdf",
                    )
            pdf_status = (
                "PDF attached" + webdav_suffix
                if attach_ok
                else f"no PDF attached ({webdav_suffix})"
            )
        except Exception as e:
            ctx.info(f"arXiv PDF attachment failed (non-fatal): {e}")
            pdf_status = f"no PDF attached ({e})"

        if attach_mode == "required" and not attach_ok:
            return _AddResult(
                f"Error: item created (key: `{item_key}`) but attach_mode='required' "
                f"found no open-access PDF: {pdf_status}",
                item_key,
            )

    return _AddResult(
        f"Successfully added arXiv paper: **{title}**\n\n"
        f"Item key: `{item_key}`\n"
        f"arXiv ID: {arxiv_id}\n"
        f"Collections: {_collections_status(coll_keys, missing)}\n"
        f"PDF: {pdf_status}\n\n"
        "_Note: To include this item in semantic search, run "
        "zotero_update_search_database._",
        item_key, "created",
    )


# ---------------------------------------------------------------------------
# ISBN lookup — Open Library (primary) + Google Books (fallback) (#226)
# ---------------------------------------------------------------------------

def _lookup_isbn_openlibrary(isbn, ctx):
    """Look up book metadata by ISBN on Open Library. Returns a dict of
    normalized fields, or None on miss / error. Network errors are logged
    and surfaced as None so the caller can fall through to Google Books.
    """
    try:
        url = (
            f"https://openlibrary.org/api/books"
            f"?bibkeys=ISBN:{isbn}&format=json&jscmd=data"
        )
        resp = requests.get(
            url,
            headers={"User-Agent": _utils.USER_AGENT},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json() or {}
        record = payload.get(f"ISBN:{isbn}") or {}
        if not record:
            return None

        title = record.get("title", "")
        if record.get("subtitle"):
            title = f"{title}: {record['subtitle']}"

        creators = []
        for author in record.get("authors", []) or []:
            name = (author.get("name") or "").strip()
            if not name:
                continue
            creators.append(_creator_from_display_name(name))

        publisher = ""
        publishers = record.get("publishers") or []
        if publishers:
            publisher = (publishers[0].get("name") or "").strip()

        place = ""
        places = record.get("publish_places") or []
        if places:
            place = (places[0].get("name") or "").strip()

        return {
            "source": "Open Library",
            "title": title,
            "creators": creators,
            "date": (record.get("publish_date") or "").strip(),
            "publisher": publisher,
            "place": place,
            "num_pages": str(record.get("number_of_pages", "") or "").strip(),
            "url": (record.get("url") or "").strip(),
        }
    except requests.RequestException as e:
        ctx.info(f"Open Library lookup failed (non-fatal): {e}")
        return None
    except Exception as e:
        ctx.info(f"Open Library parse failed (non-fatal): {e}")
        return None


def _lookup_isbn_google_books(isbn, ctx):
    """Look up book metadata by ISBN on Google Books. Returns a dict of
    normalized fields, or None on miss / error."""
    try:
        url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"
        resp = requests.get(
            url,
            headers={"User-Agent": _utils.USER_AGENT},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json() or {}
        items = payload.get("items") or []
        if not items:
            return None
        info = items[0].get("volumeInfo") or {}

        title = info.get("title", "")
        if info.get("subtitle"):
            title = f"{title}: {info['subtitle']}"

        creators = []
        for name in info.get("authors", []) or []:
            name = (name or "").strip()
            if not name:
                continue
            creators.append(_creator_from_display_name(name))

        return {
            "source": "Google Books",
            "title": title,
            "creators": creators,
            "date": (info.get("publishedDate") or "").strip(),
            "publisher": (info.get("publisher") or "").strip(),
            "place": "",  # Google Books doesn't expose publication place
            "num_pages": str(info.get("pageCount", "") or "").strip(),
            "url": (info.get("infoLink") or info.get("canonicalVolumeLink") or "").strip(),
        }
    except requests.RequestException as e:
        ctx.info(f"Google Books lookup failed (non-fatal): {e}")
        return None
    except Exception as e:
        ctx.info(f"Google Books parse failed (non-fatal): {e}")
        return None


def add_by_isbn(
    isbn: str | list[str],
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    ctx: Context
) -> str:
    # ``isbn`` may name several ISBNs at once — see add_by_doi's batch
    # comment above; the same pattern applies here.
    try:
        # See add_by_doi: splitting inside the try keeps malformed structured
        # input a returned error string rather than a traceback.
        tokens = _split_multi_value(isbn, "isbn", _helpers._normalize_isbn)
    except ValueError as e:
        return f"Error adding by ISBN: {e}"
    if len(tokens) > 1:
        return _add_each("ISBN", tokens, _isbn_dedup_key, lambda token: add_by_isbn(
            isbn=token, collections=collections, tags=tags, if_exists=if_exists,
            create_missing_collections=create_missing_collections, ctx=ctx))
    if tokens:
        isbn = tokens[0]

    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        normalized = _helpers._normalize_isbn(isbn)
        if not normalized:
            return (
                f"Error: '{isbn}' does not appear to be a valid ISBN "
                "(checksum failed or wrong length)."
            )

        # The lock covers the Zotero API calls only, as in add_by_doi; this
        # path used to take it nowhere, so its searches and its create ran
        # beside other tools' calls to the single-threaded local API.
        with zotero_api_lock():
            try:
                coll_keys = _resolve_collections_arg(
                    read_zot, collections, ctx,
                    create_missing=create_missing_collections, write_zot=write_zot,
                )
            except ValueError as e:
                return f"Error: {e}"

            reused = _reuse_existing(
                read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                f"ISBN {normalized}", isbn=normalized, item_type="book",
            )
            if reused is not None:
                return reused

        ctx.info(f"Resolving ISBN {normalized} via Open Library...")
        meta = _lookup_isbn_openlibrary(normalized, ctx)
        if not meta:
            ctx.info("Open Library miss — falling back to Google Books...")
            meta = _lookup_isbn_google_books(normalized, ctx)
        if not meta:
            return (
                f"ISBN not found on Open Library or Google Books: {normalized}"
            )

        # Serialize check-and-create for this ISBN (#486). The dedup check
        # above ran before the Open Library / Google Books lookups, so a
        # parallel add of the same book can have created it in between. The
        # check is repeated here rather than moved because the lookups must
        # stay outside the lock — that is the whole point of the narrowing.
        with _helpers.identifier_lock("isbn", normalized), zotero_api_lock():
            # Build Zotero book item
            template = _helpers.item_template_for(write_zot, "book")
            item_data = dict(template)
            if meta.get("title"):
                item_data["title"] = meta["title"]
            if meta.get("creators"):
                item_data["creators"] = meta["creators"]
            if meta.get("date") and "date" in item_data:
                item_data["date"] = meta["date"]
            if meta.get("publisher") and "publisher" in item_data:
                item_data["publisher"] = meta["publisher"]
            if meta.get("place") and "place" in item_data:
                item_data["place"] = meta["place"]
            if meta.get("num_pages") and "numPages" in item_data:
                item_data["numPages"] = meta["num_pages"]
            if meta.get("url") and "url" in item_data:
                item_data["url"] = meta["url"]
            if "ISBN" in item_data:
                item_data["ISBN"] = normalized
            _apply_caller_tags_and_collections(item_data, tags, coll_keys)

            # Open Library / Google Books metadata is in hand by now, so
            # pass the title: an ISBN is not server-side searchable, and
            # the identifier query alone misses books already shelved.
            reused = _reuse_existing(
                read_zot, write_zot, coll_keys, tags, if_exists, ctx,
                f"ISBN {normalized}", isbn=normalized, item_type="book",
                title=item_data.get("title"), recheck=True,
            )
            if reused is not None:
                return reused
            item_key, missing = _create_item(write_zot, item_data, coll_keys, ctx)
        if item_key is None:
            return f"Failed to create item: {missing}"
        return _AddResult(
            f"Successfully added: **{item_data.get('title', normalized)}**\n\n"
            f"Item key: `{item_key}`\n"
            f"Type: book\n"
            f"ISBN: {normalized}\n"
            f"Collections: {_collections_status(coll_keys, missing)}\n"
            f"Source: {meta['source']}\n\n"
            "_Note: Open Library and Google Books metadata can be noisy "
            "(publisher-as-author, concatenated places, off-by-one dates). "
            "Verify via `zotero_get_item_metadata` after creation. "
            "Run `zotero_update_search_database` to include this item "
            "in semantic search._",
            item_key, "created",
        )

    except Exception as e:
        ctx.error(f"Error adding by ISBN: {e}")
        return f"Error adding by ISBN: {_helpers.format_zotero_error(e)}"


# Maps Zotero API field names to tool parameter names for user-facing messages
_UPDATE_ITEM_API_TO_PARAM = {
    "title": "title",
    "date": "date",
    "accessDate": "access_date",
    "publicationTitle": "publication_title",
    "abstractNote": "abstract",
    "DOI": "doi",
    "url": "url",
    "extra": "extra",
    "volume": "volume",
    "issue": "issue",
    "pages": "pages",
    "publisher": "publisher",
    "place": "place",
    "ISSN": "issn",
    "language": "language",
    "shortTitle": "short_title",
    "edition": "edition",
    "ISBN": "isbn",
    "bookTitle": "book_title",
    "citationKey": "citation_key",
}

# The reverse map: the snake_case names callers may use in ``fields``.
_UPDATE_ITEM_PARAM_TO_API = {
    param: api for api, param in _UPDATE_ITEM_API_TO_PARAM.items()
}


def _known_field_names() -> set[str]:
    """Every Zotero field key the schema knows, across all item types.

    Includes both a type's actual keys (``nameOfAct``) and the base fields
    they map to (``title``), because either is a legitimate thing to pass.
    """
    names: set[str] = set()
    for fields in _schema.get_table().get("itemTypes", {}).values():
        names.update(fields.keys())
        names.update(fields.values())
    # A linked file's path is item data rather than a schema field; update_item
    # accepts it on linked_file attachments only (#798).
    names.add("path")
    return names


def _parse_update_fields(fields):
    """Normalize the ``fields`` argument of :func:`update_item`.

    Accepts a mapping or a JSON-encoded object string (the same shape
    tolerance the list params get from ``_normalize_str_list_input``).
    Field names may be the snake_case aliases (``publication_title``) or
    raw Zotero API keys (``publicationTitle``).

    Returns ``(api_updates, item_type, creators, unknown_names)``.
    ``item_type`` and ``creators`` are pulled out because they are not
    plain typed fields — they drive type migration and the creators list.
    Unknown names are returned rather than dropped so the caller can fail
    the call with the valid set for the item's type.
    """
    if fields is None:
        return {}, None, None, []
    if isinstance(fields, str):
        raw = fields.strip()
        if not raw:
            return {}, None, None, []
        try:
            fields = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(
                "fields must be an object mapping field names to values "
                f"(or a JSON-encoded object string): {e}"
            ) from e
    if not isinstance(fields, dict):
        raise ValueError(
            "fields must be an object mapping field names to values, "
            f"got {type(fields).__name__}"
        )

    known = _known_field_names()
    updates: dict = {}
    unknown: list[str] = []
    item_type = None
    creators = None
    for name, value in fields.items():
        key = str(name).strip()
        if not key:
            continue
        if key in ("item_type", "itemType"):
            item_type = value
            continue
        if key == "creators":
            creators = value
            continue
        api = _UPDATE_ITEM_PARAM_TO_API.get(key, key)
        if api not in known and api not in _UPDATE_ITEM_API_TO_PARAM:
            unknown.append(key)
            continue
        updates[api] = value
    return updates, item_type, creators, unknown


def _unknown_fields_error(unknown: list[str], item_type: str) -> str:
    """Actionable error for unrecognized ``fields`` names."""
    valid_for_type = sorted(_schema.valid_fields(item_type))
    aliases = sorted(_UPDATE_ITEM_PARAM_TO_API)
    suggestions = []
    for name in unknown:
        close = difflib.get_close_matches(
            name, valid_for_type + aliases, n=2, cutoff=0.75
        )
        if close:
            suggestions.append(f"{name} -> did you mean {' or '.join(close)}?")
    msg = f"Error: unknown field name(s) in `fields`: {', '.join(unknown)}."
    if suggestions:
        msg += " " + " ".join(suggestions)
    if valid_for_type:
        msg += (
            f" Valid fields for item type '{item_type}': "
            f"{', '.join(valid_for_type)}."
        )
    msg += (
        f" These snake_case aliases are also accepted: {', '.join(aliases)}, "
        "item_type, creators."
    )
    return msg


@mcp.tool(
    name="zotero_update_item",
    description=(
        "Change metadata on one item; only what you pass changes. fields: "
        "{name: value} with snake_case names (title, date, doi, url, "
        "abstract, publication_title, short_title, book_title, citation_key, "
        "item_type, place, extra, volume, issue, pages, publisher, issn, "
        "isbn, edition, language, access_date) or raw Zotero field names. "
        "Unknown names fail and list the valid ones; names the item's type "
        "lacks are skipped and reported. citation_key sets the BetterBibTeX "
        "key; item_type converts the item, dropping fields the new type "
        "lacks. creators: a full replacement list of {creatorType, firstName, "
        "lastName}. tags REPLACES all tags; add_tags/remove_tags edit "
        "incrementally (preferred; not with tags). collections (keys) or "
        "collection_names REPLACE membership (collections=[] clears it); for "
        "incremental moves use zotero_set_item_collections. For notes use "
        "zotero_manage_note."
    )
)
@with_zotero_api_lock
def update_item(
    item_key: str,
    fields: dict | str | None = None,
    creators: list[dict] | str | None = None,
    tags: list[str] | str | None = None,
    add_tags: list[str] | str | None = None,
    remove_tags: list[str] | str | None = None,
    collections: list[str] | str | None = None,
    collection_names: list[str] | str | None = None,
    *,
    ctx: Context
) -> str:
    """
    Update metadata fields on an existing Zotero item.

    Only what you pass is modified; everything else is left untouched.
    Field names whose API key is not valid for the item's itemType (e.g.
    ``place`` on a ``journalArticle``) are reported as skipped rather
    than written; names that are not Zotero fields at all fail the call.

    Args:
        item_key: 8-character Zotero item key of the item to update.
        fields: mapping (or JSON object string) of field name -> value.
            Names may be snake_case aliases (``publication_title``,
            ``short_title``, ``citation_key``) or raw Zotero API keys
            (``publicationTitle``). ``place`` is the publication city
            (e.g. ``"New York"``) and is valid on book, bookSection,
            thesis, manuscript, report and conferencePaper.
            ``citation_key`` writes Zotero's native ``data.citationKey``
            (the BetterBibTeX citation key); BBT auto-pins from metadata
            on creation and provides no programmatic refresh path in 9.x,
            so a direct write here is the only programmatic remediation
            for malformed pinned keys. ``item_type`` migrates the item
            across types: overlapping fields are preserved and
            type-specific fields that do not map are dropped.
        creators: full replacement creators list (also accepted as
            ``fields['creators']``).
        tags / add_tags / remove_tags: mutually exclusive; ``tags``
        REPLACES the full tag list, ``add_tags`` / ``remove_tags`` are
        incremental. Prefer the incremental forms.
        collections / collection_names: REPLACE collection memberships;
        for incremental moves use zotero_set_item_collections instead.
        ctx: MCP context.

    Returns:
        A markdown-formatted summary of what changed (or a skip
        warning for fields not valid on the item type).
    """
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        # Mutual exclusivity check
        if tags is not None and (add_tags is not None or remove_tags is not None):
            return (
                "Error: Cannot use 'tags' (replace all) together with "
                "'add_tags'/'remove_tags' (incremental). Use one approach or the other."
            )

        try:
            field_updates, item_type, fields_creators, unknown = (
                _parse_update_fields(fields)
            )
        except ValueError as e:
            return f"Error: {e}"
        if creators is None:
            creators = fields_creators
        if "path" in field_updates and not _utils.expose_local_paths():
            return (
                "Error: Updating linked-file paths is disabled when "
                "ZOTERO_MCP_EXPOSE_LOCAL_PATHS is false."
            )

        ctx.info(f"Updating item {item_key}")

        # Fetch current item from write client for correct version
        item = _helpers._strip_unwritable_fields(write_zot.item(item_key))
        data = item.get("data", {})
        changes = []

        # Handle item_type migration first so subsequent field updates are
        # validated against the NEW type's schema. Reshape by merging old
        # data into the new type's template: fields the new type shares by
        # name are preserved; a type-specific field the new type names
        # differently is carried over to its counterpart through the shared
        # Zotero base field (publicationTitle -> proceedingsTitle) unless
        # that target is already filled; fields with no counterpart on the
        # new type are dropped; internal bookkeeping fields (key, version,
        # tags, collections, relations, creators, dateAdded, dateModified)
        # are always preserved regardless of type.
        carried: list[tuple[str, str]] = []
        if item_type is not None:
            old_item_type = data.get("itemType", "")
            if old_item_type != item_type:
                try:
                    new_template = _helpers.item_template_for(write_zot, item_type)
                except Exception as e:
                    return f"Error: invalid item_type '{item_type}': {e}"

                preserved = {"key", "version", "tags", "collections",
                             "relations", "creators", "dateAdded",
                             "dateModified"}
                reshaped = dict(new_template)
                for k, v in data.items():
                    if k in preserved or k in new_template:
                        reshaped[k] = v
                # Carry type-specific fields across through their shared base
                # field (publicationTitle -> proceedingsTitle, websiteTitle ->
                # blogTitle, ...) the way Zotero desktop does on a type change,
                # instead of dropping the value.
                new_fields = set(new_template) | _schema.valid_fields(item_type)
                for k, v in data.items():
                    if k in reshaped or v in ("", None):
                        continue
                    base = _schema.base_field_of(old_item_type, k)
                    target = _schema.resolve_field(item_type, base)
                    if target in new_fields and not reshaped.get(target):
                        reshaped[target] = v
                        carried.append((k, target))
                reshaped["itemType"] = item_type
                data = reshaped
                item["data"] = data
                changes.append(
                    f"- **item_type**: '{old_item_type}' -> '{item_type}'"
                )

        # Resolve each generic param to the item type's actual field key and
        # validate against the type's declared field set (from the vendored/
        # refreshed Zotero schema) rather than the field's presence on the
        # fetched item. This routes base-field renames (statute title ->
        # nameOfAct) and adds a valid-but-absent field instead of skipping it,
        # which also subsumes the old citationKey special-case. For an item
        # type absent from the schema table (e.g. newer than the vendored floor
        # with refresh unavailable) fall back to the legacy presence gate.
        item_type = data.get("itemType", "")

        # A name that is not a Zotero field at all is a caller mistake, not a
        # type mismatch — fail loudly with the valid set rather than dropping
        # the value silently.
        if unknown:
            return _unknown_fields_error(unknown, item_type)

        known_fields = _schema.valid_fields(item_type)
        skipped = []
        # Counted separately from ``changes``: a valid field whose value
        # already matches records no change but was still accepted, so the
        # request was not "every field invalid".
        accepted = 0
        for field, value in field_updates.items():
            actual = _schema.resolve_field(item_type, field)
            param_name = _UPDATE_ITEM_API_TO_PARAM.get(field, field)
            is_valid = actual in known_fields if known_fields else actual in data
            if actual == "path":
                is_valid = data.get("linkMode") == "linked_file"
            if not is_valid:
                skipped.append(param_name)
                continue
            accepted += 1
            if actual in data:
                old = data[actual]
                if old != value:
                    changes.append(f"- **{param_name}**: '{old}' -> '{value}'")
            else:
                changes.append(f"- **{param_name}**: (none) -> '{value}'")
            data[actual] = value

        # Creators
        if creators is not None:
            if isinstance(creators, str):
                creators = json.loads(creators)
            data["creators"] = creators
            changes.append("- **creators**: updated")

        # Tags
        if tags is not None:
            tag_list = _helpers._normalize_str_list_input(tags, "tags")
            data["tags"] = [{"tag": t} for t in tag_list]
            changes.append(f"- **tags**: replaced with {tag_list}")
        elif add_tags is not None or remove_tags is not None:
            to_add = _helpers._normalize_str_list_input(add_tags, "add_tags")
            to_remove = set(_helpers._normalize_str_list_input(remove_tags, "remove_tags"))
            # Existing tag dicts are kept verbatim so automatic (type 1)
            # tags stay automatic.
            data["tags"] = _helpers._apply_tag_changes(
                data.get("tags", []), [{"tag": t} for t in to_add], to_remove
            )
            if add_tags is not None:
                changes.append(f"- **tags**: added {to_add}")
            if remove_tags is not None:
                changes.append(f"- **tags**: removed {list(to_remove)}")

        # Collections — REPLACE membership (matches tags semantics and the
        # docstring contract). For incremental moves use
        # zotero_set_item_collections. Passing collections=[] clears all
        # memberships. ``collections`` and ``collection_names`` may both be
        # supplied; the union of their resolved keys is the new membership.
        if collections is not None or collection_names is not None:
            new_collections: list[str] = []
            if collections is not None:
                new_collections.extend(
                    _helpers._normalize_str_list_input(collections, "collections")
                )
            if collection_names is not None:
                names = _helpers._normalize_str_list_input(
                    collection_names, "collection_names"
                )
                new_collections.extend(
                    _helpers._resolve_collection_names(read_zot, names, ctx=ctx)
                )
            # Preserve order while deduplicating.
            seen: set[str] = set()
            deduped = [
                k for k in new_collections if not (k in seen or seen.add(k))
            ]
            old_collections = list(data.get("collections") or [])
            if old_collections != deduped:
                data["collections"] = deduped
                changes.append(
                    f"- **collections**: replaced {old_collections} -> {deduped}"
                )

        # A skipped field is a dropped write, not a footnote. Reporting it
        # under a "Successfully updated" headline reads as "done" to a caller,
        # which is how an item can sit in the wrong type indefinitely: the
        # fields that would make it right are silently discarded on every
        # attempt. The headline states the partial outcome instead, and names
        # the remedy — item_type migrates the item so the fields become valid.
        skip_warning = ""
        if skipped:
            item_type = data.get("itemType", "unknown")
            skip_warning = (
                f"\n\nSkipped (not valid for item type "
                f"'{item_type}'): {', '.join(skipped)}"
                f"\nIf '{item_type}' is the wrong type for this item, pass "
                f"item_type=... to migrate it; these fields can then be "
                f"written."
            )

        if not changes:
            # Every requested field was rejected — distinct from "the values
            # you asked for were already set", which is a genuine no-op.
            if skipped and not accepted:
                return (
                    f"No fields applied to item `{item_key}`: every requested "
                    f"field is invalid for item type "
                    f"'{data.get('itemType', 'unknown')}'." + skip_warning
                )
            return "No changes to apply." + skip_warning

        resp = write_zot.update_item(item)
        if _helpers._handle_write_response(resp, ctx):
            if skipped:
                headline = (
                    f"Partially updated item `{item_key}` — "
                    f"{len(changes)} applied, {len(skipped)} skipped:"
                )
            else:
                headline = f"Successfully updated item `{item_key}`:"
            carried_note = ""
            if carried:
                moves = ", ".join(f"{a} -> {b}" for a, b in carried)
                carried_note = f"\n\nCarried over to the new type: {moves}"
            return (
                f"{headline}\n\n" + "\n".join(changes) + carried_note
                + skip_warning
            )
        return "Failed to update item: write operation returned failure"

    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        ctx.error(f"Error updating item: {e}")
        return f"Error updating item: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_delete_item",
    description=(
        "Move an item to the Trash (recoverable in Zotero). Any item type, "
        "but for notes use zotero_manage_note(action='delete'), or pass "
        "allow_note=True."
    )
)
@with_zotero_api_lock
def delete_item(
    item_key: str,
    allow_note: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Move a Zotero item to the Trash.

    Args:
        item_key: Zotero item key/ID to trash
        allow_note: If True, permits trashing note items. Default False
            directs callers to zotero_manage_note(action='delete') for
            notes (same mechanism, explicit about what it affects).
        ctx: MCP context

    Returns:
        Confirmation message, or an error if the item cannot be trashed.
    """
    try:
        _, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        ctx.info(f"Trashing item {item_key}")

        try:
            item = write_zot.item(item_key)
        except Exception:
            return f"Error: No item found with key: {item_key}"

        data = item.get("data", {})
        item_type = data.get("itemType", "unknown")

        if item_type == "note" and not allow_note:
            return (
                f"Error: Item {item_key} is a note. Use "
                "zotero_manage_note(action='delete') for notes, or pass "
                "allow_note=True to override."
            )

        # pyzotero's delete_item() permanently destroys items, and update_item()
        # strips the "deleted" field, so trashing is a direct PATCH with
        # {"deleted": 1} — recoverable by the user.
        ok, detail = _helpers.trash_item(write_zot, item)
        if ok:
            return (
                f"Successfully trashed item {item_key} "
                f"(type={item_type}, recoverable from Zotero's Trash)"
            )
        return f"Failed to trash item {item_key}: {detail}"

    except Exception as e:
        ctx.error(f"Error trashing item: {str(e)}")
        return f"Error trashing item: {_helpers.format_zotero_error(e)}"


# ---------------------------------------------------------------------------
# Duplicate detection — shared by find_duplicates and merge_duplicates
# ---------------------------------------------------------------------------

# API scan ceiling, in top-level items (what the grouping below compares). It
# bounds the requests one call can make (at most 51 pages of 100). Past this a
# caller wants collection_key instead.
_DUP_SCAN_MAX_ITEMS = 5000

# find_duplicates renders one compact line per item of already-grouped
# duplicates, so it does not have the token-budget problem that the shared
# _normalize_limit ceiling of 100 exists to solve (#394). Groups beyond this
# stay reachable through `offset`.
_DUP_GROUP_MAX_LIMIT = 500


def _collect_duplicate_groups(zot, method, collection_key=None):
    """Group the active library's items into duplicate candidates.

    Returns ``(groups, error)``. ``groups`` maps ``"doi:<doi>"`` /
    ``"title:<normalized>"`` to the items sharing that key, keeping only keys
    with two or more items, in sorted key order so that paging over it is
    stable across calls. ``error`` is a message to hand straight back to the
    caller (library too large), in which case ``groups`` is empty.

    The keys themselves come from ``identifiers.metadata_match_keys``, which
    is also what ``find_existing_items`` and the semantic-search work-level
    filter use (#496); this function's only policy is which kinds of key
    ``method`` admits. Canonicalising there rather than here is what makes
    ``10.1000/ABC``, ``https://doi.org/10.1000/abc`` and ``doi:10.1000/abc.``
    one group, and what stops a DOI field holding ``n/a`` from forming one.

    Both zotero_find_duplicates and zotero_merge_duplicates(auto=True) go
    through here, so "merge everything that qualifies" and "show me what
    qualifies" can never disagree about what a group is.

    On the API path the scan is bounded by ``_DUP_SCAN_MAX_ITEMS`` top-level
    items, and a whole-library scan asks for the count first (one request)
    rather than paging in 5,100 items to say "too large" (#507).
    """
    items = _library.get_library_backend(zot).duplicate_scan_items(collection_key)
    if items is None:
        # Only SQLite can enumerate without an HTTP request/count ceiling.
        # The API path (including an unavailable-SQLite fallback) stays bounded.
        page_size = 100

        # Ask for the size before paging: counting is one request, and paging
        # in 5,100 items just to say "too large" is about 51. Only the
        # whole-library scan can be refused by a count (num_items() counts
        # /items/top, what top() pages); a collection's count includes
        # children, so it could only over-refuse.
        if not collection_key:
            try:
                total = zot.num_items()
            except Exception:
                total = 0  # the paging guard below still bounds the scan
            if total > _DUP_SCAN_MAX_ITEMS:
                return {}, (
                    f"Library has {total} top-level items — too large for "
                    "duplicate scan. Please scope by collection_key to reduce "
                    "the search."
                )

        # Top-level items only: the grouping below drops attachments, notes
        # and annotations anyway, but they would use up the page budget.
        items = []
        start = 0
        while True:
            if collection_key:
                batch = zot.collection_items_top(collection_key, start=start, limit=page_size)
            else:
                batch = zot.top(start=start, limit=page_size)
            if not batch:
                break
            items.extend(batch)
            if len(batch) < page_size:
                break
            start += page_size
            if len(items) > _DUP_SCAN_MAX_ITEMS:
                break

        if len(items) > _DUP_SCAN_MAX_ITEMS:
            return {}, (
                f"Scan exceeded {_DUP_SCAN_MAX_ITEMS} top-level items — too large "
                "for duplicate scan. Please scope by collection_key to reduce the "
                "search."
            )

    wanted = {"doi", "title"} if method == "both" else {method}

    groups: dict[str, list] = {}
    for item in items:
        data = item.get("data", {})
        if data.get("itemType") in ("attachment", "note", "annotation"):
            continue

        for kind, value in metadata_match_keys(item, kinds=wanted):
            groups.setdefault(f"{kind}:{value}", []).append(item)

    return {k: v for k, v in sorted(groups.items()) if len(v) >= 2}, None


@mcp.tool(
    name="zotero_find_duplicates",
    description=(
        "Find duplicate items in the active library or one collection "
        "(collection_key) and return candidate groups with keys, titles, "
        "DOIs and dateAdded, to pick the item to keep. Read-only: merge with "
        "zotero_merge_duplicates. method: 'both' (default, title or DOI), "
        "'title' (normalized title), or 'doi' (exact; safest before an "
        "unattended merge). Over the web API, libraries with more than 5,000 "
        "top-level items are refused (pass collection_key); local SQLite "
        "scans have no cap and work with Zotero closed. Pages with limit "
        "(default 50, max 500) and offset; the output says which groups it "
        "shows out of how many."
    )
)
@with_zotero_api_lock
def find_duplicates(
    method: Literal["title", "doi", "both"] = "both",
    collection_key: str | None = None,
    limit: int | str | None = 50,
    offset: int | str | None = 0,
    *,
    ctx: Context
) -> str:
    try:
        zot = _client.get_zotero_client()
        limit = _helpers._normalize_limit(limit, default=50, max_val=_DUP_GROUP_MAX_LIMIT)
        offset = _helpers._normalize_offset(offset)
        ctx.info(f"Searching for duplicates (method={method})")

        dups, error = _collect_duplicate_groups(zot, method, collection_key)
        if error:
            return error

        if not dups:
            return "No duplicates found."

        total = len(dups)
        group_keys = list(dups.keys())
        doi_total = sum(1 for k in group_keys if k.startswith("doi:"))
        title_total = total - doi_total
        header = (
            f"# Found {total} duplicate groups "
            f"({doi_total} by DOI, {title_total} by title)"
        )

        page_keys = group_keys[offset:offset + limit]
        if not page_keys:
            last_page_offset = ((total - 1) // limit) * limit
            return (
                f"{header}\n\n"
                f"No groups at offset {offset}; the library has {total}. "
                f"The last page starts at offset {last_page_offset}."
            )

        first_shown = offset + 1
        last_shown = offset + len(page_keys)
        lines = [
            header,
            "",
            f"Showing groups {first_shown}-{last_shown} of {total}.",
            "",
        ]
        for group_key in page_keys:
            lines.append(f"## Group: {group_key}")
            for item in dups[group_key]:
                d = item.get("data", {})
                key = item.get("key", "?")
                t = d.get("title", "Untitled")
                dt = d.get("date", "")
                added = d.get("dateAdded", "")
                doi_val = d.get("DOI", "")
                suffix = " ".join(
                    part for part in (
                        f"DOI:{doi_val}" if doi_val else "",
                        f"added:{added[:10]}" if added else "",
                    ) if part
                )
                lines.append(f"- `{key}` — {t} ({dt}) {suffix}".rstrip())
            lines.append("")

        remaining = total - last_shown
        if remaining:
            lines.append(
                f"**{remaining} more group(s) not shown.** Call again with "
                f"offset={last_shown} to continue."
            )
            lines.append("")

        lines.append(
            "To merge, call `zotero_merge_duplicates` with the key you want to keep "
            "and the keys to merge into it, or `zotero_merge_duplicates(auto=True)` "
            "to merge every high-confidence group in one pass."
        )
        return "\n".join(lines)

    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        ctx.error(f"Error finding duplicates: {e}")
        return f"Error finding duplicates: {_helpers.format_zotero_error(e)}"


# ---------------------------------------------------------------------------
# Merging — one code path for child re-parenting and trashing, shared by the
# single-group merge and the auto/batch mode (#395)
# ---------------------------------------------------------------------------

# Ceiling on how many groups a single auto-merge call will act on. Auto mode
# trashes items, so the blast radius of one call stays bounded even if the
# scan finds more; the summary says when it clipped and paging is by re-running
# after the merged groups are gone.
_AUTO_MERGE_MAX_GROUPS = 200

# How many declined groups to name before summarising the rest. The skip list
# is informational, unlike the plan itself, and a library with hundreds of
# them would otherwise bury the groups the caller has to review.
_AUTO_MERGE_MAX_SKIP_LINES = 20


def _render_skipped(skipped: list[tuple], heading: str) -> list[str]:
    """Render the declined groups, naming at most _AUTO_MERGE_MAX_SKIP_LINES."""
    lines = [heading, ""]
    for group_key, keys, reason in skipped[:_AUTO_MERGE_MAX_SKIP_LINES]:
        lines.append(f"- `{group_key}` ({', '.join(keys)}) — {reason}")
    hidden = len(skipped) - _AUTO_MERGE_MAX_SKIP_LINES
    if hidden > 0:
        lines.append(f"- ... and {hidden} more skipped group(s)")
    lines.append("")
    return lines


def _attachment_sig(data: dict) -> tuple | None:
    """Identity of an attachment for "the keeper already has this one" checks.

    Returns None when the attachment carries nothing that identifies its
    content (no md5, path or url), e.g. linked-file PDFs, which have no
    filename or md5. Such attachments must never be treated as duplicates,
    or a distinct file is left on the duplicate and trashed with it.
    """
    if not (data.get("md5") or data.get("path") or data.get("url")):
        return None
    return (
        data.get("linkMode", ""),
        data.get("contentType", ""),
        data.get("filename", ""),
        data.get("md5", ""),
        data.get("path", ""),
        data.get("url", ""),
    )


def _has_children(write_zot, item_key: str) -> bool:
    """Whether an attachment has children (annotations, an embedded note).

    Annotations are asked for by type: Zotero's local API leaves them out of
    a plain children listing. An unanswerable check counts as "has children":
    the caller then moves the attachment instead of trashing it, which can
    never lose anything.
    """
    try:
        return bool(
            write_zot.children(item_key, limit=1)
            or write_zot.children(item_key, itemType="annotation", limit=1)
        )
    except Exception:
        return True


def _keeper_rank(entry: dict) -> tuple:
    """Sort key for keeper selection — the lowest-sorting member is the keeper.

    The documented heuristic, in order: most child items (attachments and
    notes are the part of an item that is expensive to recreate), then an
    item that carries an abstract over one that doesn't, then the oldest
    dateAdded (the original save, which is likelier to be the one cited
    elsewhere). Item key breaks any remaining tie so the choice is
    deterministic — the plan token depends on it.
    """
    data = entry["item"].get("data", {})
    return (
        -entry["child_count"],
        0 if (data.get("abstractNote") or "").strip() else 1,
        data.get("dateAdded") or "9999-99-99",
        entry["item"].get("key", ""),
    )


def _describe_keeper(entry: dict) -> str:
    """One-line why-this-keeper, for the plan output."""
    data = entry["item"].get("data", {})
    bits = [f"{entry['child_count']} child item(s)"]
    bits.append("has abstract" if (data.get("abstractNote") or "").strip() else "no abstract")
    added = (data.get("dateAdded") or "")[:10]
    if added:
        bits.append(f"added {added}")
    return ", ".join(bits)


# Never copied from a duplicate: citationKey is Better BibTeX's to assign, and
# two items must not share one while the duplicate sits in the Trash.
_GAP_FILL_SKIP = frozenset({"citationKey"})


def _gap_fill(keeper_data: dict, dup_datas: list[dict]) -> dict:
    """``{field: value}`` for the keeper's empty fields a duplicate has filled.

    The keeper's own values always win: only a field it leaves empty is
    taken, from the first duplicate that has it. A field has to be valid for
    the keeper's item type; a duplicate of another type gives its value
    through the shared base field (publicationTitle -> proceedingsTitle), as
    a type change in update_item does. Creators are taken only when the
    keeper has none and the duplicate is of the same type, since creator
    roles differ between types.
    """
    keeper_type = keeper_data.get("itemType", "")
    valid = _schema.valid_fields(keeper_type)
    fill: dict = {}
    for dup in dup_datas:
        dup_type = dup.get("itemType", "")
        for field, value in dup.items():
            if not isinstance(value, str) or not value.strip():
                continue
            target = field
            if dup_type != keeper_type:
                target = _schema.resolve_field(
                    keeper_type, _schema.base_field_of(dup_type, field))
            ok = target in valid if valid else target in keeper_data
            if not ok or target in _GAP_FILL_SKIP or target in fill:
                continue
            if not str(keeper_data.get(target) or "").strip():
                fill[target] = value
        if (dup_type == keeper_type and dup.get("creators")
                and not keeper_data.get("creators") and "creators" not in fill):
            fill["creators"] = copy.deepcopy(dup["creators"])
    return fill


def _merge_plan(write_zot, keeper_key: str, dup_keys: list[str],
                children_by_key: dict | None = None) -> dict:
    """Fetch a keeper and its duplicates and work out what merging would do.

    Children are fetched through _paginate: pyzotero's children() returns only
    the first API page, which used to silently drop every child past the 25th
    into the Trash along with the duplicate (#387). *children_by_key* holds
    listings the caller fetched moments ago from the same client (auto mode,
    choosing the keeper), so they are not fetched a second time.
    """
    def children_of(key):
        if children_by_key is not None and key in children_by_key:
            return children_by_key[key]
        return _helpers._paginate(write_zot.children, key)

    keeper = write_zot.item(keeper_key)
    keeper_children = children_of(keeper_key)
    duplicates = [
        {"item": write_zot.item(dk), "children": children_of(dk)}
        for dk in dup_keys
    ]

    keeper_data = keeper.get("data", {})
    keeper_tags = {t.get("tag", "") for t in keeper_data.get("tags", [])}
    all_tags = set(keeper_tags)
    all_collections = set(keeper_data.get("collections", []))
    total_children_to_move = 0

    # One tag object per name from the duplicates, so a tag copied to the
    # keeper keeps its type. If the duplicates disagree, manual (type 0) wins:
    # "Delete Automatic Tags" never removes a manual tag.
    dup_tag_objects: dict[str, dict] = {}
    for dup in duplicates:
        dup_data = dup["item"].get("data", {})
        for t in dup_data.get("tags", []):
            name = t.get("tag", "")
            all_tags.add(name)
            if t.get("type"):
                dup_tag_objects.setdefault(name, {"tag": name, "type": t["type"]})
            else:
                dup_tag_objects[name] = {"tag": name}
        all_collections.update(dup_data.get("collections", []))
        total_children_to_move += len(dup["children"])

    all_tags.discard("")

    keeper_attachment_sigs = {
        _attachment_sig(kc.get("data", {}))
        for kc in keeper_children
        if kc.get("data", {}).get("itemType") == "attachment"
    }
    keeper_attachment_sigs.discard(None)
    # A copy of a file the keeper already has is left on the duplicate and
    # trashed with it, unless it carries annotations or a note of its own:
    # those live on that copy, not on the keeper's, so it moves instead.
    skip_attachment_keys = {
        child.get("key")
        for dup in duplicates
        for child in dup["children"]
        if child.get("data", {}).get("itemType") == "attachment"
        and _attachment_sig(child.get("data", {})) in keeper_attachment_sigs
        and not _has_children(write_zot, child.get("key"))
    }
    skipped_attachment_count = len(skip_attachment_keys)

    return {
        "keeper_key": keeper_key,
        "keeper": keeper,
        "keeper_children": keeper_children,
        "duplicates": duplicates,
        "dup_keys": list(dup_keys),
        "all_tags": all_tags,
        "new_tags": all_tags - keeper_tags,
        "dup_tag_objects": dup_tag_objects,
        "new_collections": all_collections - set(keeper_data.get("collections", [])),
        "fill_fields": _gap_fill(
            keeper_data, [dup["item"].get("data", {}) for dup in duplicates]),
        "children_to_move": total_children_to_move - skipped_attachment_count,
        "skipped_attachment_count": skipped_attachment_count,
        "keeper_attachment_sigs": keeper_attachment_sigs,
        "skip_attachment_keys": skip_attachment_keys,
    }


def _trash_item(write_zot, item_key: str) -> tuple[bool, str]:
    """Move one item to Zotero's Trash (recoverable), not a permanent delete.

    Thin key-taking wrapper over ``_helpers.trash_item``, which owns the
    version-conditioned PATCH and routes it through pyzotero's write
    dispatcher — the local API rejects a PATCH sent any other way.
    """
    try:
        return _helpers.trash_item(write_zot, write_zot.item(item_key))
    except Exception as e:
        return False, str(e)


def _execute_merge(write_zot, plan: dict, ctx) -> dict:
    """Apply a plan from _merge_plan. Returns a result dict; never raises.

    Order matters: the keeper's tags, collections and empty fields, then
    children, and the duplicates are trashed only if every child moved. A child left behind on an item
    that is about to be trashed is the data-loss shape from #387, so a partial
    re-parent aborts before anything reaches the Trash.
    """
    keeper_key = plan["keeper_key"]
    keeper = plan["keeper"]
    result = {
        "keeper_key": keeper_key,
        "new_tags": plan["new_tags"],
        "new_collections": plan["new_collections"],
        "filled": sorted(plan["fill_fields"]),
        "moved": [],
        "failed": [],
        "skipped_dupes": [],
        "trashed": [],
        "trash_failures": [],
        "error": None,
    }

    # Tags, collections and gap-filled fields go to the keeper in one write.
    # Collections used to follow in a PATCH and a re-fetch each, and one that
    # failed only logged a warning while the summary still counted it.
    if plan["new_tags"] or plan["new_collections"] or plan["fill_fields"]:
        keeper_data = keeper.get("data", {})
        # Keep the keeper's tag dicts verbatim (automatic tags stay type 1).
        keeper_data["tags"] = _helpers._apply_tag_changes(
            keeper_data.get("tags", []),
            [plan["dup_tag_objects"].get(t, {"tag": t}) for t in sorted(plan["new_tags"])],
        )
        keeper_data["collections"] = (
            list(keeper_data.get("collections") or []) + sorted(plan["new_collections"])
        )
        keeper_data.update(plan["fill_fields"])
        _helpers._strip_unwritable_fields(keeper)
        try:
            ok = _helpers._handle_write_response(write_zot.update_item(keeper), ctx)
        except Exception as e:
            ok = False
            ctx.warning(f"Could not update keeper {keeper_key}: {e}")
        if not ok:
            result["error"] = (
                f"Failed to merge tags, collections and fields into keeper "
                f"{keeper_key}. Nothing was moved or trashed."
            )
            return result

    for dup in plan["duplicates"]:
        for child in dup["children"]:
            child_key = child.get("key", "?")
            try:
                fresh_child = write_zot.item(child_key)
                child_data = fresh_child.get("data", {})
                if (
                    child_key in plan["skip_attachment_keys"]
                    and _attachment_sig(child_data) in plan["keeper_attachment_sigs"]
                    and not _has_children(write_zot, child_key)
                ):
                    result["skipped_dupes"].append(child_key)
                    continue
                child_data["parentItem"] = keeper_key
                _helpers._strip_unwritable_fields(fresh_child)
                resp = write_zot.update_item(fresh_child)
                if _helpers._handle_write_response(resp, ctx):
                    result["moved"].append(child_key)
                else:
                    result["failed"].append(child_key)
            except Exception as e:
                result["failed"].append(f"{child_key} ({e})")

    if result["failed"]:
        result["error"] = (
            f"Moved {len(result['moved'])} children, but {len(result['failed'])} "
            f"failed: {result['failed']}. Duplicates were NOT trashed."
        )
        return result

    for dup in plan["duplicates"]:
        dup_key = dup["item"]["key"]
        # The plan's copy carries the version to send; moving its children
        # away does not change it. Only if that is refused is it read again.
        try:
            ok, why = _helpers.trash_item(write_zot, dup["item"])
        except Exception as e:
            ok, why = False, str(e)
        if not ok:
            ok, why = _trash_item(write_zot, dup_key)
        if ok:
            result["trashed"].append(dup_key)
        else:
            result["trash_failures"].append(f"{dup_key} ({why})")
            ctx.warning(f"Failed to trash {dup_key}: {why}")

    return result


def _auto_merge_groups(read_zot, write_zot, method, collection_key, max_groups):
    """Decide what auto mode would merge.

    Returns ``(qualifying, skipped, clipped, error)``. ``qualifying`` is a list
    of per-group dicts carrying the chosen keeper and the keys to trash;
    ``skipped`` is ``(group_key, keys, reason)`` for every group auto mode
    declines to touch.

    A group is declined rather than merged whenever anything about it is not
    obviously safe: members of different item types (a book and a book section
    sharing a title are not the same record), members carrying different DOIs
    (the shape that makes title matching dangerous — two edited volumes each
    with a "List of Contributors"), or a group overlapping one already merged
    in this pass, whose items may already be in the Trash.
    """
    dups, error = _collect_duplicate_groups(read_zot, method, collection_key)
    if error:
        return [], [], False, error

    qualifying: list[dict] = []
    skipped: list[tuple] = []
    consumed: set[str] = set()
    clipped = False

    for group_key, group_items in dups.items():
        keys = [i.get("key", "?") for i in group_items]

        item_types = {i.get("data", {}).get("itemType") for i in group_items}
        if len(item_types) > 1:
            types = ", ".join(sorted(t or "?" for t in item_types))
            skipped.append((group_key, keys, f"mixed item types ({types})"))
            continue

        dois = {
            doi_match_key(raw) or raw.lower()
            for i in group_items
            if (raw := (i.get("data", {}).get("DOI") or "").strip())
        }
        if len(dois) > 1:
            skipped.append((group_key, keys, "members carry different DOIs"))
            continue

        overlap = [k for k in keys if k in consumed]
        if overlap:
            skipped.append((
                group_key, keys,
                f"overlaps a group already merged in this pass ({', '.join(overlap)})",
            ))
            continue

        if len(qualifying) >= max_groups:
            clipped = True
            skipped.append((group_key, keys, f"beyond this call's {max_groups}-group ceiling"))
            continue

        entries = []
        for it in group_items:
            children = _helpers._paginate(write_zot.children, it.get("key"))
            entries.append({"item": it, "children": children, "child_count": len(children)})
        entries.sort(key=_keeper_rank)

        keeper_entry = entries[0]
        qualifying.append({
            "children_by_key": {e["item"].get("key"): e["children"] for e in entries},
            "fill_fields": sorted(_gap_fill(
                keeper_entry["item"].get("data", {}),
                [e["item"].get("data", {}) for e in entries[1:]])),
            "group_key": group_key,
            "keeper_key": keeper_entry["item"].get("key", "?"),
            "keeper_title": keeper_entry["item"].get("data", {}).get("title", "Untitled"),
            "keeper_why": _describe_keeper(keeper_entry),
            "duplicate_keys": [e["item"].get("key", "?") for e in entries[1:]],
            "trash_titles": [
                (e["item"].get("key", "?"), e["item"].get("data", {}).get("title", "Untitled"))
                for e in entries[1:]
            ],
        })
        consumed.update(keys)

    return qualifying, skipped, clipped, None


def _plan_token(qualifying: list[dict]) -> str:
    """Short digest of an auto-merge plan.

    Executing auto mode requires echoing this back, which does two things:
    confirm=True on its own cannot trash anything without the caller having
    been shown the plan first, and a library that changed between the plan and
    the confirmation produces a different token, so the call is refused rather
    than applied to a plan nobody reviewed.
    """
    canonical = json.dumps(
        [[g["group_key"], g["keeper_key"], g["duplicate_keys"]] for g in qualifying],
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _render_auto_plan(qualifying, skipped, clipped, token, method, max_groups) -> str:
    """The plan output — every group, its keeper, and what would be trashed."""
    to_trash = sum(len(g["duplicate_keys"]) for g in qualifying)
    lines = [
        "# Auto-merge plan (nothing has been changed)",
        "",
        f"**Method:** `{method}` — {len(qualifying)} group(s) qualify, "
        f"{len(skipped)} skipped.",
        f"**Would trash {to_trash} item(s)**, keeping {len(qualifying)}.",
        "",
        "Keeper per group is chosen by: most child items, then has-an-abstract, "
        "then oldest dateAdded, then item key.",
        "",
    ]

    if qualifying:
        lines.append("## Groups to merge")
        lines.append("")
        for g in qualifying:
            lines.append(f"### {g['group_key']}")
            lines.append(f"- **KEEP** `{g['keeper_key']}` — {g['keeper_title']}  ({g['keeper_why']})")
            if g["fill_fields"]:
                lines.append(f"  - fills its empty {', '.join(g['fill_fields'])} from the duplicate")
            for key, title in g["trash_titles"]:
                lines.append(f"- trash `{key}` — {title}")
            lines.append("")

    if skipped:
        lines += _render_skipped(skipped, "## Skipped")

    if clipped:
        lines.append(
            f"This call is capped at {max_groups} groups. Re-run auto mode "
            "after this batch to continue with the rest."
        )
        lines.append("")

    if not qualifying:
        lines.append("Nothing qualifies, so there is nothing to confirm.")
        return "\n".join(lines)

    lines.extend([
        "---",
        "",
        "**To execute, call again with `confirm=True` and "
        f"`plan_token='{token}'`.**",
        "",
        "The token is a digest of the plan above. It exists so that a merge "
        "cannot run without this plan having been produced and reviewed, and "
        "so that a library which changed in the meantime is refused rather "
        "than merged against a stale plan.",
    ])
    return "\n".join(lines)


@mcp.tool(
    name="zotero_merge_duplicates",
    description=(
        "Merge duplicates INTO a keeper: moves tags, collections, notes, "
        "annotations and children onto it, fills its empty fields (its own "
        "values win), then trashes the duplicates (recoverable). Dry run by "
        "default; confirm=True executes. One group: keeper_key plus "
        "duplicate_keys (a list, without the keeper); find groups with "
        "zotero_find_duplicates. auto=True finds and merges every "
        "high-confidence group and picks each keeper (most children, then "
        "an abstract, then oldest); pass no keys. It returns a plan and a "
        "plan_token, and executes only with confirm=True plus that token. "
        "method: 'doi' (default, safest); 'title'/'both' also match titles "
        "and can pair different chapters of an edited volume, so use them "
        "only when asked. collection_key scopes the scan; max_groups caps "
        f"one call (default and max {_AUTO_MERGE_MAX_GROUPS}). Groups with "
        "mixed item types, differing DOIs or overlapping an earlier merge "
        "are skipped and reported."
    )
)
@with_zotero_api_lock
def merge_duplicates(
    keeper_key: str | None = None,
    duplicate_keys: list[str] | str | None = None,
    confirm: bool = False,
    auto: bool = False,
    method: Literal["title", "doi", "both"] = "doi",
    collection_key: str | None = None,
    max_groups: int | str | None = None,
    plan_token: str | None = None,
    *,
    ctx: Context
) -> str:
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if auto:
            if keeper_key or duplicate_keys:
                return (
                    "Error: auto=True finds and picks its own groups — do not "
                    "pass keeper_key or duplicate_keys with it. Drop auto=True "
                    "to merge one specific group."
                )
            return _merge_duplicates_auto(
                read_zot, write_zot, method, collection_key,
                max_groups, confirm, plan_token, ctx,
            )

        if not keeper_key:
            return (
                "Error: keeper_key is required. Pass keeper_key + "
                "duplicate_keys to merge one group, or auto=True to merge "
                "every high-confidence group."
            )

        dup_keys = _helpers._normalize_str_list_input(duplicate_keys, "duplicate_keys")

        # Safety: remove keeper from duplicates
        if keeper_key in dup_keys:
            dup_keys.remove(keeper_key)
            ctx.warning(f"Keeper key '{keeper_key}' was in duplicate list — removed.")

        if not dup_keys:
            return "Error: No duplicate keys to merge (after removing keeper if present)."

        plan = _merge_plan(write_zot, keeper_key, dup_keys)

        if not confirm:
            skipped = plan["skipped_attachment_count"]
            lines = [
                "# Merge Preview (dry run)",
                "",
                f"**Keeper:** `{keeper_key}` — {plan['keeper'].get('data', {}).get('title', 'Untitled')}",
                f"**Duplicates to merge:** {', '.join(f'`{k}`' for k in dup_keys)}",
                "",
                f"**Tags to add:** {sorted(plan['new_tags']) if plan['new_tags'] else 'none'}",
                f"**Collections to add:** {sorted(plan['new_collections']) if plan['new_collections'] else 'none'}",
                f"**Empty fields to fill:** {sorted(plan['fill_fields']) if plan['fill_fields'] else 'none'}",
                f"**Child items to re-parent:** {plan['children_to_move']}",
                f"  ({skipped} duplicate attachment(s) will be skipped)" if skipped
                else "  (notes, PDFs, annotations, highlights, etc.)",
                "",
                "Duplicates will be moved to **Trash** (recoverable in Zotero).",
                "",
                "**Call again with `confirm=True` to execute.**",
            ]
            return "\n".join(lines)

        ctx.info(f"Merging {len(dup_keys)} duplicates into {keeper_key}")
        result = _execute_merge(write_zot, plan, ctx)
        if result["error"]:
            return f"Merge partially completed. {result['error']}\n\nFix the failures and retry."

        skip_info = (
            f" ({len(result['skipped_dupes'])} duplicate attachments skipped)"
            if result["skipped_dupes"] else ""
        )
        return (
            f"Merge complete.\n\n"
            f"- Tags merged: {len(result['new_tags'])} new\n"
            f"- Collections added: {len(result['new_collections'])} new\n"
            f"- Empty fields filled: {', '.join(result['filled']) or 'none'}\n"
            f"- Children re-parented: {len(result['moved'])}{skip_info}\n"
            f"- Duplicates trashed: {', '.join(f'`{k}`' for k in result['trashed'])}\n\n"
            "Trashed items can be restored from Zotero's Trash."
        )

    except ValueError as e:
        return f"Input error: {e}"
    except Exception as e:
        ctx.error(f"Error merging duplicates: {e}")
        return f"Error merging duplicates: {_helpers.format_zotero_error(e)}"


def _merge_duplicates_auto(
    read_zot, write_zot, method, collection_key, max_groups, confirm, plan_token, ctx,
):
    """The auto/batch path of zotero_merge_duplicates (#395)."""
    max_groups = _helpers._normalize_limit(
        max_groups,
        default=_AUTO_MERGE_MAX_GROUPS,
        max_val=_AUTO_MERGE_MAX_GROUPS,
    )

    if confirm and not plan_token:
        return (
            "Error: auto mode will not execute on confirm=True alone. Call "
            "zotero_merge_duplicates(auto=True) first to get the plan and its "
            "plan_token, then call again with confirm=True and that token. "
            "This is deliberate: a batch merge trashes items across the whole "
            "library, so the plan has to be produced and reviewed first."
        )

    ctx.info(f"Building auto-merge plan (method={method})")
    qualifying, skipped, clipped, error = _auto_merge_groups(
        read_zot, write_zot, method, collection_key, max_groups
    )
    if error:
        return error

    token = _plan_token(qualifying)

    if not confirm:
        if not qualifying and not skipped:
            return "No duplicates found."
        return _render_auto_plan(qualifying, skipped, clipped, token, method, max_groups)

    if plan_token != token:
        return (
            f"Error: plan_token mismatch — refusing to merge.\n\n"
            f"Token supplied: `{plan_token}`\n"
            f"Token for the library's current state: `{token}`\n\n"
            "The set of duplicate groups, or the keeper chosen for one of "
            "them, is not what it was when the plan you are confirming was "
            "produced. Re-run zotero_merge_duplicates(auto=True), review the "
            "new plan, and confirm that one."
        )

    if not qualifying:
        return "Nothing to merge — no groups qualify."

    ctx.info(f"Auto-merging {len(qualifying)} group(s)")
    merged, failures = [], []
    total_trashed, total_children, total_filled = 0, 0, 0

    for group in qualifying:
        try:
            plan = _merge_plan(write_zot, group["keeper_key"], group["duplicate_keys"],
                               group["children_by_key"])
            result = _execute_merge(write_zot, plan, ctx)
        except Exception as e:
            failures.append((group["group_key"], str(e)))
            continue
        if result["error"]:
            failures.append((group["group_key"], result["error"]))
            continue
        merged.append(group)
        total_trashed += len(result["trashed"])
        total_children += len(result["moved"])
        total_filled += len(result["filled"])
        if result["trash_failures"]:
            failures.append((
                group["group_key"],
                f"merged, but failed to trash {', '.join(result['trash_failures'])}",
            ))

    lines = [
        "# Auto-merge complete",
        "",
        f"- Groups merged: **{len(merged)}** of {len(qualifying)} planned",
        f"- Items trashed: **{total_trashed}**",
        f"- Child items re-parented: {total_children}",
        f"- Empty fields filled on keepers: {total_filled}",
        f"- Groups skipped as ambiguous: {len(skipped)}",
        f"- Groups that failed: {len(failures)}",
        "",
    ]
    if failures:
        lines.append("## Failures")
        lines.append("")
        for group_key, why in failures:
            lines.append(f"- `{group_key}` — {why}")
        lines.append("")
    if skipped:
        lines += _render_skipped(skipped, "## Skipped (not merged)")
    if clipped:
        lines.append(
            f"Capped at {max_groups} groups this call — re-run auto mode to "
            "continue with the rest."
        )
        lines.append("")
    lines.append("Trashed items can be restored from Zotero's Trash.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PDF outline extraction — isolated from the server process (#372)
# ---------------------------------------------------------------------------

# Exit code the child uses to report "PyMuPDF is not installed".
_TOC_EXIT_NO_PYMUPDF = 3

# Seconds to wait for the child before killing it. Reading an outline is
# fast; keep this under the Zotero API lock's wait bound (45s) so a hung PDF
# can't cascade into "Zotero API busy" errors on every other tool.
_TOC_TIMEOUT = 30

# Seconds to wait for a killed child to be reaped. Bounded on purpose: if the
# child (or a Windows Error Reporting process holding its handles) cannot be
# reaped right now, returning to the caller matters more than reaping.
_TOC_KILL_GRACE = 5

# Marks the start of the JSON payload in the child's stdout. Everything the
# child prints before this — and everything anything else in that interpreter
# prints — is noise to be discarded (#455).
_TOC_SENTINEL = "@@ZOTERO_MCP_TOC@@"

# Child script. It imports ONLY PyMuPDF — never zotero_mcp — so the subprocess
# cannot trigger FastMCP server initialization (macOS 'spawn' deadlock, #178).
#
# SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) is set first on
# Windows: without it an access violation in fitz pops up Windows Error
# Reporting, and WerFault.exe inherits the child's stdout/stderr handles and
# keeps them open while it writes a crash dump. The parent then sees a child
# that never closes its pipes rather than a crash it can report (#431). With
# the error mode set, the crash comes back as a plain NTSTATUS exit code.
#
# Two things keep the JSON channel clean, and both are needed (#455).
#
# The import is `pymupdf`, not `fitz`. PyMuPDF >= 1.28 ends its legacy `fitz`
# shim with message_warning('The `fitz` API is deprecated ...'), and `message`
# writes to *stdout*. Since our floor is only pymupdf>=1.24.2, every fresh
# install resolves a version that does this, which is why `get_pdf_outline`
# failed on every PDF regardless of the file: the notice arrived ahead of the
# JSON and json.loads choked on the first character. `fitz` remains the
# fallback for PyMuPDF older than 1.24.3, which has no `pymupdf` name.
#
# The payload is also sentinel-delimited, which is the part that generalises.
# Fixing only the import would leave the channel one stray print away from
# breaking again, and some of those prints are not ours to prevent: a
# sitecustomize hook, a .pth file, or a C-level write from MuPDF itself all
# land on fd 1 before or during our code and none of them can be caught from
# inside this script. Taking everything after the last sentinel is immune to
# all of it.
_TOC_CHILD_SCRIPT = (
    "import json, sys\n"
    "if sys.platform == 'win32':\n"
    "    try:\n"
    "        import ctypes\n"
    "        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)\n"
    "    except Exception:\n"
    "        pass\n"
    "try:\n"
    "    import pymupdf as fitz\n"
    "except ImportError:\n"
    "    try:\n"
    "        import fitz\n"
    "    except ImportError:\n"
    f"        sys.exit({_TOC_EXIT_NO_PYMUPDF})\n"
    "doc = fitz.open(sys.argv[1])\n"
    "toc = doc.get_toc()\n"
    "doc.close()\n"
    f"sys.stdout.write({_TOC_SENTINEL!r} + json.dumps(toc))\n"
)


class TocOutcome(NamedTuple):
    """Result of :func:`_extract_pdf_toc`.

    ``status`` is one of ``ok``, ``no_pymupdf``, ``crashed``, ``timeout`` or
    ``error``; ``detail`` carries a short human-readable reason for the
    non-ok statuses.
    """

    status: str
    toc: list
    detail: str = ""


def _reap_toc_child(proc, grace: float = _TOC_KILL_GRACE) -> None:
    """Kill an overdue child and stop waiting on it within a bounded time.

    Deliberately does NOT re-enter ``communicate()`` after the kill. That is
    what ``subprocess.run``'s timeout path does, and on Windows it can block
    forever: a crashed child's stdout/stderr handles may still be held by
    WerFault.exe, so the pipes never reach EOF and the read never returns
    (#431). Closing our own ends of the pipes and giving the child a short
    window to be reaped is enough; anything still lingering is left to the OS
    rather than allowed to hang the server.
    """
    import subprocess

    try:
        proc.kill()
    except Exception:
        pass
    for pipe in (proc.stdout, proc.stderr):
        if pipe is None:
            continue
        try:
            pipe.close()
        except Exception:
            pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        pass


def _extract_pdf_toc(pdf_path: str, timeout: int = _TOC_TIMEOUT) -> TocOutcome:
    """Read a PDF's table of contents in a throwaway child process.

    ``fitz.Document.get_toc()`` segfaults on some born-digital journal PDFs
    (#372). A segfault cannot be caught in-process: it takes the whole MCP
    server down ("Server disconnected"), so the call has to run somewhere
    that is allowed to die.

    Every exit path — success, crash, timeout, spawn failure — returns within
    a bounded time. The caller is an MCP tool on a single-channel stdio
    transport, so a call that never returns takes the whole server with it
    (#431).
    """
    import subprocess
    import sys

    # Strip API keys from the child's environment: the TOC reader does not
    # need them, and leaking them via crash dumps (which this child is
    # expected to produce) or /proc/<pid>/environ is needless exposure.
    child_env = os.environ.copy()
    for _key in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "ZOTERO_API_KEY",
    ):
        child_env.pop(_key, None)
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    child_env.setdefault("PYTHONUTF8", "1")

    try:
        # stdin is DEVNULL, never inherited: under the stdio transport the
        # server's stdin IS the MCP pipe from the client, and a child that
        # outlives its parent would hold that pipe open, so the client never
        # sees the connection close (#431).
        proc = subprocess.Popen(
            [sys.executable, "-c", _TOC_CHILD_SCRIPT, str(pdf_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
        )
    except Exception as exc:
        return TocOutcome("error", [], str(exc))

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _reap_toc_child(proc)
        return TocOutcome("timeout", [], f"no response after {timeout}s")
    except Exception as exc:
        _reap_toc_child(proc)
        return TocOutcome("error", [], str(exc))

    if proc.returncode == 0:
        # Take only what follows the last sentinel. Anything ahead of it is
        # something else in the child's interpreter writing to stdout — a
        # PyMuPDF deprecation notice, a sitecustomize hook, a MuPDF warning
        # — and is not ours to parse (#455).
        payload = stdout or ""
        if _TOC_SENTINEL in payload:
            payload = payload.rsplit(_TOC_SENTINEL, 1)[1]
        elif payload.strip():
            # The child exited 0 but produced no sentinel. It cannot have
            # reached its final write, so whatever is here is noise, not a
            # truncated outline; say that rather than blaming the JSON.
            return TocOutcome(
                "error", [], "child produced no outline data (stdout was not tagged)"
            )
        try:
            return TocOutcome("ok", json.loads(payload or "[]"))
        except ValueError as exc:
            return TocOutcome("error", [], f"unreadable outline data: {exc}")

    if proc.returncode == _TOC_EXIT_NO_PYMUPDF:
        return TocOutcome("no_pymupdf", [])

    # POSIX reports a fatal signal as a negative return code; Windows reports
    # access violations and friends as NTSTATUS-style codes (0xC0000005, ...).
    if proc.returncode < 0:
        import signal

        try:
            name = signal.Signals(-proc.returncode).name
        except ValueError:
            name = f"signal {-proc.returncode}"
        return TocOutcome("crashed", [], name)
    if proc.returncode >= 0xC0000000:
        return TocOutcome("crashed", [], f"exit code 0x{proc.returncode:08X}")

    stderr = (stderr or "").strip()
    return TocOutcome("error", [], stderr[:300] or f"exit code {proc.returncode}")


@mcp.tool(
    name="zotero_get_pdf_outline",
    description=(
        "Return a PDF's table of contents with page numbers, usually under "
        "200 tokens: find the pages you need, then read them with "
        "zotero_read_pdf_pages instead of the full text. item_key: the parent "
        "item or the PDF attachment. Says so when the PDF has no outline. "
        "PDFs only; needs PyMuPDF (the [pdf] extra)."
    )
)
def get_pdf_outline(
    item_key: str,
    *,
    ctx: Context
) -> str:
    # NOT decorated with @with_zotero_api_lock: the lock exists only to
    # serialize Zotero API access, and holding it across the outline
    # extraction meant one slow or hung PDF blocked every other tool in the
    # server until the client gave up (#431). It is taken below around the
    # API work alone and released before the extraction subprocess runs.
    try:
        ctx.info(f"Getting PDF outline for item {item_key}")

        with tempfile.TemporaryDirectory() as tmpdir:
            with zotero_api_lock():
                backend = _library.get_library_backend()

                attachment_key = None
                filename = "document.pdf"

                # The key may name the PDF attachment itself — attachments have
                # no children, so the parent scan below would find nothing (#372).
                item = backend.get_item(item_key)
                data = item.get("data", {}) if isinstance(item, dict) else {}
                if (
                    data.get("itemType") == "attachment"
                    and data.get("contentType") == "application/pdf"
                ):
                    attachment_key = item.get("key") or data.get("key") or item_key
                    filename = data.get("filename") or f"{attachment_key}.pdf"
                else:
                    for child in backend.get_children([item_key]).get(item_key, []):
                        child_data = child.get("data", {})
                        if child_data.get("contentType") == "application/pdf":
                            attachment_key = child["key"]
                            filename = child_data.get("filename") or "document.pdf"
                            break

                if not attachment_key:
                    return f"No PDF attachment found for item `{item_key}`."

                # The multi-source downloader reads a file already in Zotero's
                # own storage in place (the only option with Zotero closed) and
                # otherwise fetches it, so WebDAV- and cloud-backed attachments
                # still work. The outline is only read, never modified.
                zot = _client.get_zotero_client()
                local_mode = _utils.is_local_mode()
                download = _client.download_attachment_file(
                    attachment_key,
                    tmpdir,
                    os.path.basename(filename),
                    local_client=(
                        zot if local_mode else _client.get_local_zotero_client()
                    ),
                    web_client=None if local_mode else zot,
                    in_place=True,
                )
                pdf_path = download.path
                download_errors = download.errors
                if (
                    not pdf_path
                    or not pdf_path.exists()
                    or pdf_path.stat().st_size == 0
                ):
                    detail = (
                        f" ({'; '.join(download_errors)})" if download_errors else ""
                    )
                    return (
                        f"Could not download PDF for attachment "
                        f"`{attachment_key}`.{detail}"
                    )

            # Lock released: parsing a file we already have on disk needs no
            # Zotero API access, and it is the slow part.
            outcome = _extract_pdf_toc(str(pdf_path))

        if outcome.status == "no_pymupdf":
            return (
                "Error: PyMuPDF (fitz) is required for PDF outline extraction. "
                f"{_utils.install_hint('pdf')}"
            )
        if outcome.status == "crashed":
            key = shlex.quote(attachment_key)
            hint = _helpers._format_hint(
                ctx, "Try zotero_read_pdf_pages or zotero_get_item_fulltext for this item instead.",
                cli=f"Try `zotero-cli read {key} --start-page 1` or `zotero-cli get fulltext {key}` instead.",
            )
            return (
                f"Could not read the outline of attachment `{attachment_key}`: "
                f"the PDF reader crashed on this file ({outcome.detail}). The "
                "crash was contained in a separate process, so the server is "
                f"unaffected. {hint}"
            )
        if outcome.status == "timeout":
            return (
                f"Timed out reading the outline of attachment "
                f"`{attachment_key}` ({outcome.detail})."
            )
        if outcome.status != "ok":
            return (
                f"Error extracting PDF outline for attachment "
                f"`{attachment_key}`: {outcome.detail}"
            )

        if not outcome.toc:
            return "This PDF does not contain a table of contents/outline."

        lines = [f"# PDF Outline for item `{item_key}`", ""]
        for level, title, page in outcome.toc:
            indent = "  " * (level - 1)
            lines.append(f"{indent}- {title} (p. {page})")

        return "\n".join(lines)

    except ZoteroApiBusyError:
        # Same as every lock-decorated tool: surface "busy" to the caller
        # rather than reporting it as a PDF failure.
        raise
    except Exception as e:
        ctx.error(f"Error extracting PDF outline: {e}")
        return f"Error extracting PDF outline: {_helpers.format_zotero_error(e)}"


def _checked_file_path(file_path: str, *, name_resolved: bool = True) -> str:
    """The real path of a local file a tool was handed, or ValueError.

    The symlink test runs before resolving, the existence test after, so
    ``..`` components are followed but a link is never read through.
    """
    if os.path.islink(file_path):
        raise ValueError("Symlinks are not allowed for security reasons.")
    if not os.path.isabs(file_path):
        raise ValueError("file_path must be an absolute path.")
    resolved = os.path.realpath(file_path)
    if not os.path.isfile(resolved):
        raise ValueError(f"File not found: {resolved if name_resolved else file_path}")
    return resolved


def add_from_file(
    file_path: str,
    title: str | None = None,
    item_type: str = "document",
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    ctx: Context
) -> str:
    # NOT decorated with @with_zotero_api_lock, for add_by_doi's reason: the
    # DOI route below asks CrossRef, and holding the lock across that made
    # every other tool wait on a third party. It is taken around the Zotero
    # API calls only.
    try:
        read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        try:
            file_path = _checked_file_path(file_path)
        except ValueError as e:
            return f"Error: {e}"

        with zotero_api_lock():
            try:
                coll_keys = _resolve_collections_arg(
                    read_zot, collections, ctx,
                    create_missing=create_missing_collections, write_zot=write_zot,
                )
            except ValueError as e:
                return f"Error: {e}"

        ext = os.path.splitext(file_path)[1].lower()
        allowed_exts = _FILE_IMPORT_EXTS
        if ext not in allowed_exts:
            return f"Error: Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed_exts))}"

        ctx.info(f"Adding file: {file_path}")

        # The PDF's own DOI, when it names exactly one. A PDF cut from a
        # journal spread also carries its neighbour's, and taking the first
        # one on the page filed the file under the wrong paper; doi_from_pdf
        # answers only when the DOI is unambiguous.
        extracted_doi = None
        doi_note = ""
        if ext == ".pdf":
            try:
                from zotero_mcp.pdf_utils import doi_from_pdf

                extracted_doi, found = doi_from_pdf(file_path)
                if not extracted_doi and found.startswith("ambiguous"):
                    doi_note = f"DOI not used ({found}); metadata was not looked up\n"
            except Exception as e:
                ctx.info(f"DOI extraction failed (non-fatal): {e}")

        # Create the metadata item. With if_exists='file' and a known DOI,
        # add_by_doi reuses the existing item — the attachment below then
        # lands on it instead of on a fresh duplicate.
        result_msg = None
        if extracted_doi:
            ctx.info(f"Found DOI: {extracted_doi}")
            # Directory imports are loops of this, so it takes the batch
            # policy: the PDF in hand is already the thing being filed.
            result_msg = add_by_doi(doi=extracted_doi, collections=coll_keys,
                                    tags=tags, if_exists=if_exists,
                                    attach_mode="none",
                                    page_check="thin_only", ctx=ctx)
            parent_key = getattr(result_msg, "key", None)
            if not parent_key:
                return f"DOI lookup succeeded but couldn't extract item key.\n\n{result_msg}"
        else:
            # Create a basic item
            with zotero_api_lock():
                template = _helpers.item_template_for(write_zot, item_type)
                template["title"] = title or os.path.basename(file_path)
                _apply_caller_tags_and_collections(template, tags, coll_keys)

                parent_key, missing = _create_item(write_zot, template, coll_keys, ctx)
                if parent_key is None:
                    return f"Failed to create item: {missing}"
                if missing:
                    ctx.warning(f"Failed to file {parent_key} in {missing}")

        item_reused = getattr(result_msg, "status", None) == "reused"
        if item_reused and if_exists == "skip":
            return result_msg + "\n\nFile NOT attached (if_exists='skip')."

        # Attach the file. When reusing an existing item, skip the upload if
        # an attachment with the same filename is already there — re-running
        # the command must converge, not accumulate duplicate attachments.
        try:
            display_name = os.path.basename(file_path)
            with zotero_api_lock():
                if item_reused and _helpers._attachment_filename_exists(
                    write_zot, parent_key, display_name
                ):
                    return (
                        f"{result_msg}\n"
                        f"Attachment already present: {display_name} (not re-uploaded)\n\n"
                        "_Note: To include this item in semantic search, run "
                        "zotero_update_search_database._"
                    )

                webdav_suffix = _helpers._webdav_first_attach(
                    write_zot,
                    display_name,
                    file_path,
                    parent_key,
                    ctx,
                    content_type=_helpers._guess_content_type(display_name),
                )
                attach_ok = True
                if webdav_suffix is None:
                    attach_ok, webdav_suffix, _key = _helpers._attach_and_verify(
                        write_zot,
                        display_name,
                        file_path,
                        parent_key,
                        ctx,
                        content_type=_helpers._guess_content_type(display_name),
                    )
            attach_info = (
                f"File attached: {display_name}" + webdav_suffix
                if attach_ok
                else f"Item created but file attachment FAILED: {webdav_suffix}"
            )
        except ZoteroApiBusyError:
            raise
        except Exception as e:
            attach_info = f"Item created but file attachment failed: {e}"

        return (
            f"Item key: `{parent_key}`\n"
            f"{'DOI: ' + extracted_doi + chr(10) if extracted_doi else doi_note}"
            f"{attach_info}\n\n"
            "_Note: To include this item in semantic search, run "
            "zotero_update_search_database._"
        )

    except ZoteroApiBusyError:
        raise
    except Exception as e:
        ctx.error(f"Error adding from file: {e}")
        return f"Error adding from file: {_helpers.format_zotero_error(e)}"


def _upload_attachment(write_zot, item_key, display_name, filepath, ctx):
    """Dedupe-checked upload of ``filepath`` onto ``item_key``.

    Returns the user-facing markdown message. Idempotent: if the item
    already has a child attachment stored under ``display_name`` or with
    identical content (MD5), nothing is uploaded.
    """
    file_md5 = _helpers._file_md5(filepath)
    existing = _helpers._find_child_attachment(
        write_zot,
        item_key,
        filename=display_name,
        file_md5=file_md5,
    )
    if existing is not None:
        data = existing.get("data", {}) or {}
        existing_key = existing.get("key") or data.get("key")
        key_note = f" (key `{existing_key}`)" if existing_key else ""
        # A linked child has no filename, only the path it points at.
        existing_name = data.get("filename") or _helpers._path_basename(data.get("path"))
        if existing_name == display_name:
            msg = (
                f"Attachment already present on `{item_key}`: {display_name}"
                f"{key_note} — not re-uploaded."
            )
            if file_md5 and data.get("md5") and data["md5"] != file_md5:
                msg += (
                    " Note: the local file's content differs from the stored "
                    "copy — delete the existing attachment first to replace it."
                )
            return msg
        return (
            f"Identical file (same MD5) already attached to `{item_key}` as "
            f"'{existing_name}'{key_note} — '{display_name}' not re-uploaded."
        )
    # WebDAV users: write the file to WebDAV directly, as zotero_add_item does.
    # The default path below uploads to Zotero Storage, where an account over
    # its quota gets a 413 for every attach and pyzotero leaves an empty
    # attachment shell on the item. _webdav_first_attach returns None when
    # WebDAV is not configured and for local or group clients, which keep the
    # default path.
    webdav_suffix = _helpers._webdav_first_attach(
        write_zot,
        display_name,
        filepath,
        item_key,
        ctx,
        content_type=_helpers._guess_content_type(display_name),
    )
    if webdav_suffix is not None:
        if webdav_suffix.lstrip().startswith("(WARNING"):
            return (
                f"Error: upload of '{display_name}' to `{item_key}` failed:{webdav_suffix}"
            )
        m = re.search(r"\bas ([A-Z0-9]{8})\.zip\b", webdav_suffix)
        key_note = f" (key `{m.group(1)}`)" if m else ""
        return (
            f"File attached to `{item_key}`: {display_name}{key_note}{webdav_suffix}\n\n"
            "_Note: To include this item in semantic search, run "
            "zotero_update_search_database._"
        )
    ok, suffix, attachment_key = _helpers._attach_and_verify(
        write_zot,
        display_name,
        filepath,
        item_key,
        ctx,
        content_type=_helpers._guess_content_type(display_name) or "application/octet-stream",
    )
    if not ok:
        return (
            f"Error: upload of '{display_name}' to `{item_key}` failed: {suffix}"
        )
    key_note = f" (key `{attachment_key}`)" if attachment_key else ""
    return (
        f"File attached to `{item_key}`: {display_name}{key_note}{suffix}\n\n"
        "_Note: To include this item in semantic search, run "
        "zotero_update_search_database._"
    )


def _attach_linked_file(write_zot, item_key, display_name, file_path, ctx):
    """Create a LINKED-file child attachment (records the path, copies nothing).

    Mirrors Zotero's "Add Link to File": the file stays where it is and
    Zotero stores the absolute path with linkMode='linked_file'. Goes through
    the local API so no bytes are uploaded and no cloud quota is consumed.
    """
    # Dedupe on the real file name: a filename override only sets the title,
    # so comparing the override would never match on a re-run.
    existing = _helpers._find_child_attachment(
        write_zot, item_key, filename=os.path.basename(file_path)
    )
    if existing is not None:
        data = existing.get("data", {}) or {}
        existing_key = existing.get("key") or data.get("key")
        return (
            f"Linked attachment already present on `{item_key}`: {display_name}"
            f" (key `{existing_key}`) — not re-linked."
        )
    try:
        template = _helpers.item_template_for(
            write_zot, "attachment", "linked_file"
        )
        template["path"] = file_path
        template["title"] = display_name
        template["contentType"] = (
            _helpers._guess_content_type(file_path) or "application/octet-stream"
        )
        template["parentItem"] = item_key
        result = write_zot.create_items([template])
    except Exception as e:
        ctx.error(f"Error linking file: {e}")
        return f"Error linking file: {e}"
    if not (isinstance(result, dict) and result.get("success")):
        return f"Error: failed to create linked attachment: {result}"
    key = next(iter(result["success"].values()))
    return (
        f"Linked file attached to `{item_key}`: {display_name} (key `{key}`) — "
        f"file NOT moved; path: {file_path}. "
        "Run zotero_update_search_database to index it for semantic search."
    )


def _attachment_parent_error(write_zot, item_key):
    """Why ``item_key`` cannot take a child attachment, or None when it can."""
    try:
        item = write_zot.item(item_key)
    except Exception as e:
        return f"Error: Item '{item_key}' not found ({e})."
    item_data = item.get("data", {}) or {}
    item_type = item_data.get("itemType")
    if item_type in ("attachment", "note", "annotation"):
        parent = item_data.get("parentItem")
        hint = f" Use its parent item key '{parent}' instead." if parent else ""
        return (
            f"Error: '{item_key}' has itemType '{item_type}', not a "
            f"regular item — attachments must go on the parent item.{hint}"
        )
    return None


# Zotero's own "Attach Web Link" (Zotero.Attachments.linkFromURL) takes any URL
# that starts with a scheme of two or more characters, so that a Windows drive
# letter is not read as one, except the schemes below.
_LINK_SCHEME_RE = re.compile(r"^([a-z][a-z0-9+.-]+):", re.IGNORECASE)
_LINK_REFUSED_SCHEMES = frozenset({"javascript", "data", "chrome", "resource", "mailto"})


def _checked_link_url(url: str) -> str:
    """``url`` as a web link will store it, or ValueError.

    The rule is Zotero's (see above), so ``zotero://``, ``ftp:`` or
    ``onenote:`` links are as valid as ``https://`` ones. Four things differ:

    * the scheme is matched in any case and stored in lower case, the only
      form Zotero's own check accepts (schemes are case-insensitive);
    * ``file:`` is refused: a local file has a link mode of its own;
    * ``http`` and ``https`` need a host, without which nothing can open;
    * whitespace inside the URL is refused, since a URL cannot hold any
      and it usually means two arguments ran together. Whitespace around it
      is dropped.
    """
    url = (url or "").strip()
    match = _LINK_SCHEME_RE.match(url)
    if not match:
        raise ValueError("url must start with a scheme, such as https://.")
    scheme = match.group(1).lower()
    if scheme == "file":
        raise ValueError(
            "a file: URL is not a web link. To link a local file, use "
            "--file PATH --link."
        )
    if scheme in _LINK_REFUSED_SCHEMES:
        raise ValueError(f"'{scheme}:' URLs cannot be attached as a web link.")
    if re.search(r"\s", url):
        raise ValueError("url contains whitespace. Write a space as %20.")
    url = scheme + url[len(scheme):]
    if scheme in ("http", "https"):
        try:
            host = urlparse(url).hostname
        except ValueError:
            host = None
        if not host:
            raise ValueError(f"url has no host: {url}")
    return url


@with_zotero_api_lock
def attach_link(
    item_key: str,
    url: str,
    title: str | None = None,
    *,
    ctx: Context,
) -> str:
    """Attach ``url`` to an EXISTING regular item as a web link.

    Mirrors Zotero's "Attach Web Link": a child attachment with
    linkMode='linked_url' that records the address under ``title`` (the URL
    itself when none is given). Nothing is requested, so the target may be
    anything that opens: a page that is not a PDF, one behind a sign-in, a
    host on a private network, a link into another application. That is why
    there is no SSRF guard here and why hiding local paths does not disable
    it. ``_checked_link_url`` says which URLs are taken.

    Idempotent: an item that already has a web link to exactly this URL keeps
    it, whatever its title, and nothing is added. A link in the trash does not
    count, and neither does a file stored from the same address.

    Called by ``zotero-cli attach --url URL --link``. It is not an MCP tool.
    """
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return f"Error: {e}"

    try:
        try:
            url = _checked_link_url(url)
        except ValueError as e:
            return f"Error: {e}"

        parent_error = _attachment_parent_error(write_zot, item_key)
        if parent_error:
            return parent_error

        title = (title or "").strip()
        existing = _helpers._find_child_attachment(write_zot, item_key, link_url=url)
        if existing is not None:
            data = existing.get("data", {}) or {}
            existing_key = existing.get("key") or data.get("key")
            key_note = f" (key `{existing_key}`)" if existing_key else ""
            existing_title = data.get("title") or ""
            # Say which title stays when the caller asked for another one.
            title_note = (
                f" It keeps its title '{existing_title}'."
                if title and existing_title and existing_title != title
                else ""
            )
            return (
                f"Web link already present on `{item_key}`: {url}{key_note} — "
                f"not added again.{title_note}"
            )

        ctx.info(f"Attaching web link to {item_key}: {url}")
        template = _helpers.item_template_for(write_zot, "attachment", "linked_url")
        template["url"] = url
        template["title"] = title or url
        template["parentItem"] = item_key
        result = write_zot.create_items([template])
        if not (isinstance(result, dict) and result.get("success")):
            return f"Error: failed to create web link: {result}"
        key = next(iter(result["success"].values()))
        named = f"{title} ({url})" if title else url
        return f"Web link attached to `{item_key}`: {named} (key `{key}`) — nothing downloaded."

    except Exception as e:
        ctx.error(f"Error attaching web link: {e}")
        return f"Error attaching web link: {e}"


@mcp.tool(
    name="zotero_attach_file",
    description=(
        "Attach a file to an EXISTING regular item (not an attachment or "
        "note). To create a new item from a file, use "
        "zotero_add_item(source=<path>). Give exactly one of file_path "
        "(absolute; any regular file, no symlinks or .lnk) or url (a "
        "direct PDF link, downloaded by the server). filename: overrides the "
        "stored name. link_mode: 'import' (default) uploads a copy, which "
        "counts against Zotero storage unless WebDAV is set up; 'linked' "
        "links the file where it is (file_path only, nothing copied). Skips "
        "the upload when the item already has the same file. Returns the "
        "attachment key."
    ),
)
@with_zotero_api_lock
def attach_file(
    item_key: str,
    file_path: str | None = None,
    url: str | None = None,
    filename: str | None = None,
    *,
    link_mode: str = "import",
    ctx: Context,
) -> str:
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if bool(file_path) == bool(url):
            return "Error: Provide exactly one of file_path or url."
        if link_mode not in ("import", "linked"):
            return "Error: link_mode must be 'import' or 'linked'."
        if not _utils.expose_local_paths() and (file_path or link_mode == "linked"):
            return (
                "Error: Local file attachments are disabled when "
                "ZOTERO_MCP_EXPOSE_LOCAL_PATHS is false. Use link_mode='import' "
                "with url instead."
            )
        if link_mode == "linked" and url:
            return "Error: link_mode='linked' needs file_path, not url."

        # Validate the parent item before touching any file.
        parent_error = _attachment_parent_error(write_zot, item_key)
        if parent_error:
            return parent_error

        if filename:
            # Strip any path components from a caller-supplied name.
            filename = os.path.basename(filename.strip())

        if file_path:
            try:
                file_path = _checked_file_path(file_path)
            except ValueError as e:
                return f"Error: {e}"
            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".lnk":
                return "Error: Windows shortcuts (.lnk) cannot be attached."
            if filename and not filename.lower().endswith(ext):
                # Mirror the URL branch's .pdf enforcement: an override
                # without the source's extension would strip it from the
                # stored file (and break the MIME-type guess).
                filename += ext
            display_name = filename or os.path.basename(file_path)
            ctx.info(f"Attaching local file to {item_key}: {display_name}")
            if link_mode == "linked":
                return _attach_linked_file(
                    write_zot, item_key, display_name, file_path, ctx
                )
            if filename and filename != os.path.basename(file_path):
                # pyzotero's attachment_both() derives the *stored* filename
                # from the real file's basename, not the title tuple element
                # — stage the file under the override name in a scratch dir
                # so the override actually controls what gets stored (and so
                # the dedupe check in _upload_attachment, which compares
                # against stored filenames, converges on re-run).
                with tempfile.TemporaryDirectory() as tmpdir:
                    staged_path = os.path.join(tmpdir, filename)
                    shutil.copy2(file_path, staged_path)
                    # Must run inside the with-block — temp file disappears on exit.
                    return _upload_attachment(
                        write_zot, item_key, display_name, staged_path, ctx
                    )
            return _upload_attachment(write_zot, item_key, display_name, file_path, ctx)

        return _attach_from_url(write_zot, item_key, url, filename, ctx)

    except Exception as e:
        ctx.error(f"Error attaching file: {e}")
        return f"Error attaching file: {e}"


def _attach_from_url(write_zot, item_key, url, filename, ctx):
    """Download ``url`` (PDF-only) and attach it to ``item_key``.

    The URL is user/LLM-supplied, so it goes through ``_guarded_pdf_get``
    (SSRF guard + per-hop redirect re-validation) like the third-party
    OA-PDF URLs elsewhere in the codebase.
    """
    if not url.lower().startswith(("http://", "https://")):
        return "Error: url must be an http(s) URL."

    ctx.info(f"Downloading PDF for {item_key}: {url}")
    resp = _helpers._guarded_pdf_get(url, ctx)
    if resp is None:
        return (
            "Error: URL rejected (unreachable, resolves to a private "
            "network, or too many redirects)."
        )
    try:
        resp.raise_for_status()
    except Exception as e:
        return f"Error: Download failed: {e}"

    content_type = resp.headers.get("Content-Type", "")
    if "pdf" not in content_type and "octet-stream" not in content_type:
        return (
            f"Error: URL did not return a PDF (Content-Type: "
            f"{content_type}). For non-PDF formats, download the file "
            "locally and use file_path."
        )

    if not filename:
        seg = os.path.basename(unquote(urlparse(url).path))
        filename = seg if seg.lower().endswith(".pdf") else f"{item_key}.pdf"
    elif not filename.lower().endswith(".pdf"):
        filename += ".pdf"

    with tempfile.TemporaryDirectory() as tmpdir:
        filepath = os.path.join(tmpdir, filename)
        try:
            _helpers._stream_pdf_download(resp, filepath)
        except _helpers.PdfDownloadError as e:
            return f"Error: {e}."
        if os.path.getsize(filepath) < 1000:
            return (
                "Error: Downloaded file is under 1 KB — likely an error "
                "page, not a real PDF."
            )
        # Must run inside the with-block — temp file disappears on exit.
        return _upload_attachment(write_zot, item_key, filename, filepath, ctx)


def _build_relation_uri(library_type: str, library_id: str, item_key: str) -> str:
    """Build a Zotero relation URI for the given item.

    Uses the canonical format based on library_type:
    - user library  → ``http://zotero.org/users/<id>/items/<key>``
    - group library → ``http://zotero.org/groups/<id>/items/<key>``

    Note: pyzotero internally pluralises the constructor argument
    (``'user'`` → ``'users'``, ``'group'`` → ``'groups'``), so we
    accept both singular and plural forms.
    """
    kind = "users" if library_type in ("user", "users") else "groups"
    return f"http://zotero.org/{kind}/{library_id}/items/{item_key}"


def _find_matching_uri(rel_list: list, library_id: str, item_key: str) -> str | None:
    """The URI in *rel_list* naming *item_key*, under either prefix (users/ or groups/)."""
    pattern = re.compile(
        rf"http://zotero\.org/(?:users|groups)/{re.escape(str(library_id))}/items/{re.escape(item_key)}$"
    )
    for uri in rel_list:
        if isinstance(uri, str) and pattern.search(uri):
            return uri
    return None


def _relation_list(item: dict, relation_type: str) -> list | None:
    """The item's relations of one type as a list, or None when it has none.
    The API gives a lone relation as a bare string."""
    relations = item.get("data", {}).get("relations", {})
    if not isinstance(relations, dict) or relation_type not in relations:
        return None
    rel_list = relations[relation_type]
    return rel_list if isinstance(rel_list, list) else [rel_list]


def _add_relation(item, relation_type, zot, other_key) -> bool:
    """Add a relation to *other_key* on *item* (in place); False if it is there."""
    rel_list = _relation_list(item, relation_type) or []
    if _find_matching_uri(rel_list, zot.library_id, other_key) is not None:
        return False
    data = item["data"]
    relations = data.get("relations", {})
    if not isinstance(relations, dict):
        relations = {}
    relations[relation_type] = rel_list + [
        _build_relation_uri(zot.library_type, zot.library_id, other_key)]
    data["relations"] = relations
    return True


def _remove_relation(item, relation_type, zot, other_key) -> bool:
    """Remove the relation to *other_key* from *item* (in place); False if absent."""
    rel_list = _relation_list(item, relation_type)
    matched = _find_matching_uri(rel_list or [], zot.library_id, other_key)
    if matched is None:
        return False
    rel_list.remove(matched)
    relations = item["data"]["relations"]
    if rel_list:
        relations[relation_type] = rel_list
    else:
        del relations[relation_type]
    return True


def _write_reverse_relation(write_zot, related_item, edit, ctx) -> None:
    """Apply *edit* (one of the two above, bound) to the other end and write it.

    The copy read at the start of the call is sent as it is: nothing has
    written to that item since. It used to be read a second time, with the
    first item, before every reverse write. Only a version conflict is
    answered with a fresh read.
    """
    def _send(item):
        if edit(item):
            _helpers._strip_unwritable_fields(item)
            write_zot.update_item(item)

    try:
        _send(related_item)
    except _helpers.PreConditionFailedError:
        _send(write_zot.item(related_item["key"]))


@mcp.tool(
    name="zotero_add_item_relation",
    description="Add a related item relationship to a Zotero item. Creates a bidirectional link between two items."
)
@with_zotero_api_lock
def add_item_relation(
    item_key: str,
    related_item_key: str,
    relation_type: str = "dc:relation",
    *,
    ctx: Context
) -> str:
    """
    Add a related item relationship to a Zotero item.

    Args:
        item_key: The key of the primary item
        related_item_key: The key of the item to relate to
        relation_type: The type of relationship (default: "dc:relation").
                       Common values: "dc:relation", "owl:sameAs"
        ctx: MCP context

    Returns:
        Confirmation message
    """
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if item_key == related_item_key:
            return "Error: Cannot relate an item to itself."

        ctx.info(f"Adding relation from {item_key} to {related_item_key}")

        # Fetch the primary item
        try:
            item = write_zot.item(item_key)
        except Exception:
            return f"Error: Item '{item_key}' not found."

        # Verify the related item exists
        try:
            related_item = write_zot.item(related_item_key)
        except Exception:
            return f"Error: Related item '{related_item_key}' not found."

        # Either URI prefix (users/ or groups/) counts as the relation existing.
        if not _add_relation(item, relation_type, write_zot, related_item_key):
            return f"Relation already exists: '{item_key}' is already related to '{related_item_key}'."

        _helpers._strip_unwritable_fields(item)
        resp = write_zot.update_item(item)
        if not _helpers._handle_write_response(resp, ctx):
            return f"Failed to add relation to item '{item_key}'."

        # Also add reverse relation (bidirectional)
        try:
            _write_reverse_relation(
                write_zot, related_item,
                lambda it: _add_relation(it, relation_type, write_zot, item_key), ctx)
        except Exception as e:
            ctx.warning(f"Could not add reverse relation: {e}")

        item_title = item.get("data", {}).get("title", "Untitled")
        related_title = related_item.get("data", {}).get("title", "Untitled")

        return (
            f"Successfully added relation:\n\n"
            f"**From:** `{item_key}` — {item_title}\n"
            f"**To:** `{related_item_key}` — {related_title}\n"
            f"**Relation type:** `{relation_type}`"
        )

    except Exception as e:
        ctx.error(f"Error adding item relation: {e}")
        return f"Error adding item relation: {_helpers.format_zotero_error(e)}"


@mcp.tool(
    name="zotero_remove_item_relation",
    description="Remove a related item relationship from a Zotero item."
)
@with_zotero_api_lock
def remove_item_relation(
    item_key: str,
    related_item_key: str,
    relation_type: str = "dc:relation",
    remove_bidirectional: bool = True,
    *,
    ctx: Context
) -> str:
    """
    Remove a related item relationship from a Zotero item.

    Args:
        item_key: The key of the primary item
        related_item_key: The key of the related item to unlink
        relation_type: The type of relationship (default: "dc:relation")
        remove_bidirectional: Also remove the reverse relation (default: True)
        ctx: MCP context

    Returns:
        Confirmation message
    """
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        ctx.info(f"Removing relation from {item_key} to {related_item_key}")

        # Fetch the primary item
        try:
            item = write_zot.item(item_key)
        except Exception:
            return f"Error: Item '{item_key}' not found."

        relations = item.get("data", {}).get("relations", {})
        if not isinstance(relations, dict):
            return f"Item '{item_key}' has no relations to remove."
        if relation_type not in relations:
            return f"Item '{item_key}' has no relations of type '{relation_type}'."

        # Matches the URI under either prefix (users/ or groups/).
        if not _remove_relation(item, relation_type, write_zot, related_item_key):
            return f"Relation not found: '{item_key}' is not related to '{related_item_key}'."

        _helpers._strip_unwritable_fields(item)
        resp = write_zot.update_item(item)
        if not _helpers._handle_write_response(resp, ctx):
            return f"Failed to remove relation from item '{item_key}'."

        # Remove bidirectional relation if requested
        if remove_bidirectional:
            try:
                _write_reverse_relation(
                    write_zot, write_zot.item(related_item_key),
                    lambda it: _remove_relation(it, relation_type, write_zot, item_key), ctx)
            except Exception as e:
                ctx.warning(f"Could not remove reverse relation: {e}")

        return (
            f"Successfully removed relation:\n\n"
            f"**From:** `{item_key}`\n"
            f"**To:** `{related_item_key}`\n"
            f"**Relation type:** `{relation_type}`"
        )

    except Exception as e:
        ctx.error(f"Error removing item relation: {e}")
        return f"Error removing item relation: {_helpers.format_zotero_error(e)}"


# ---------------------------------------------------------------------------
# Import-by-citation tools (BibTeX / CSL JSON)
# ---------------------------------------------------------------------------

_CITATION_FILE_MAX_BYTES = 10 * 1024 * 1024  # 10 MB — generous for citation files


def _read_citation_file(file_path: str, allowed_exts: set[str]) -> str:
    """Read a citation file as UTF-8 text with the same safety checks as add_from_file.

    Raises ValueError on any check failure. Returns the file contents.
    """
    resolved = _checked_file_path(file_path, name_resolved=False)

    ext = os.path.splitext(resolved)[1].lower()
    if ext not in allowed_exts:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed: {', '.join(sorted(allowed_exts))}"
        )

    size = os.path.getsize(resolved)
    if size > _CITATION_FILE_MAX_BYTES:
        raise ValueError(
            f"File is too large ({size} bytes). "
            f"Maximum {_CITATION_FILE_MAX_BYTES} bytes."
        )

    try:
        with open(resolved, encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError as e:
        raise ValueError(f"File is not valid UTF-8: {e}") from e


def _apply_caller_tags_and_collections(
    item_data: dict,
    caller_tags: list[str] | str | None,
    caller_collections: list[str] | str | None,
) -> None:
    """Merge caller tags with any source-tags already in ``item_data`` and set collections."""
    extra_tags = _helpers._normalize_str_list_input(caller_tags, "tags")
    source_tags = [t.get("tag", "") for t in item_data.get("tags", []) if t.get("tag")]
    merged = _citation_import.merge_tags(source_tags, extra_tags)
    if merged:
        item_data["tags"] = [{"tag": t} for t in merged]

    coll_keys = _helpers._normalize_str_list_input(caller_collections, "collections")
    if coll_keys:
        existing = list(item_data.get("collections") or [])
        # Preserve order while deduplicating
        seen = set(existing)
        for k in coll_keys:
            if k not in seen:
                existing.append(k)
                seen.add(k)
        item_data["collections"] = existing


_CREATE_BATCH_SIZE = 50


def _create_and_attach_batch(
    write_zot,
    item_datas: list[dict],
    attach_mode: str,
    ctx: Context,
    crossref_by_doi: dict[str, dict] | None = None,
    page_pdf_by_doi: dict[str, str] | None = None,
) -> list[dict]:
    """Create many Zotero items in POSTs of up to 50 and, for each with a
    DOI, try to attach an OA PDF (#A4).

    One ``create_items()`` POST and one ``items(itemKey=...)`` collection-
    membership read per 50-item chunk, instead of one POST and one
    ``item()`` GET per item — the 50-key idiom already used for read paths
    at annotations.py/retrieval.py. ``ensure_collection_membership`` (the
    per-item #235 backstop, which does its own re-fetch) is only called for
    entries the bulk read shows are actually missing a requested collection.

    ``crossref_by_doi`` maps normalized DOI to the CrossRef message that
    entry was built from, for the cascade's "arXiv (via CrossRef)" source.
    ``page_pdf_by_doi`` maps it to the ``citation_pdf_url`` the article's
    landing page advertised, for the cascade's publisher source. Both are
    keyed by DOI rather than passed as lists parallel to ``item_datas``
    because the DOI is re-derived below anyway, and a parallel list is one
    more thing that has to stay aligned across chunking. Both are optional:
    the bibtex and CSL-JSON importers share this function and supply
    neither, in which case those sources simply find nothing.

    Returns per-entry result dicts — ``{"ok": bool, "key": str|None, "doi":
    str|None, "pdf_status": str|None, "error": str|None, "title": str,
    "collections_failed": list[str]}`` — in the same order as item_datas.
    """
    results: list[dict] = [None] * len(item_datas)

    for chunk_start in range(0, len(item_datas), _CREATE_BATCH_SIZE):
        chunk = item_datas[chunk_start:chunk_start + _CREATE_BATCH_SIZE]
        titles = [d.get("title") or "(untitled)" for d in chunk]
        created_keys: dict[int, str] = {}
        collections_failed_by_index: dict[int, list[str]] = {}

        with zotero_api_lock():
            try:
                result = write_zot.create_items(chunk)
            except Exception as e:
                for i, title in enumerate(titles):
                    results[chunk_start + i] = {
                        "ok": False, "key": None, "doi": None, "pdf_status": None,
                        "error": str(e), "title": title, "collections_failed": []}
                continue

            if not isinstance(result, dict):
                for i, title in enumerate(titles):
                    results[chunk_start + i] = {
                        "ok": False, "key": None, "doi": None, "pdf_status": None,
                        "error": f"create_items failed: {result}", "title": title,
                        "collections_failed": []}
                continue

            success = result.get("success") or {}
            failed = result.get("failed") or {}
            created_keys = {int(idx): key for idx, key in success.items()}

            for i, title in enumerate(titles):
                if i in created_keys:
                    continue
                err = failed.get(str(i), "create_items did not report this entry as created")
                results[chunk_start + i] = {
                    "ok": False, "key": None, "doi": None, "pdf_status": None,
                    "error": f"create_items failed: {err}", "title": title,
                    "collections_failed": []}

            if created_keys:
                # #235 backstop: atomic filing via item["collections"] is
                # intermittent. One bulk read for the whole chunk instead of
                # one item() GET per created item.
                keys_in_order = [created_keys[i] for i in sorted(created_keys)]
                actual_collections: dict[str, set] = {}
                try:
                    fetched = write_zot.items(itemKey=",".join(keys_in_order))
                    for fetched_item in fetched:
                        k = fetched_item.get("key", "")
                        actual_collections[k] = set(
                            fetched_item.get("data", {}).get("collections") or []
                        )
                except Exception as e:
                    if ctx is not None:
                        ctx.warning(f"Batch collection-membership read failed: {e}")

                for i, item_key in created_keys.items():
                    requested = chunk[i].get("collections") or []
                    actual = actual_collections.get(item_key, set())
                    missing = [k for k in requested if k not in actual]
                    collections_failed_by_index[i] = (
                        _helpers.ensure_collection_membership(
                            write_zot, item_key, requested, ctx=ctx
                        ) if missing else []
                    )

        # Attempt open-access PDF attachment — outside the lock, one DOI
        # download+upload at a time (#A5b: the lock only needs to cover the
        # Zotero API calls above, not third-party network work).
        for i, item_key in created_keys.items():
            item_data = chunk[i]
            title = titles[i]
            doi_raw = item_data.get("DOI") or ""
            doi = _helpers._normalize_doi(doi_raw) if doi_raw else None

            pdf_status = None
            error = None
            if doi:
                try:
                    pdf_status = _helpers._try_attach_oa_pdf(
                        write_zot, item_key, doi, ctx,
                        crossref_metadata=(crossref_by_doi or {}).get(doi),
                        attach_mode=attach_mode,
                        page_pdf_url=(page_pdf_by_doi or {}).get(doi),
                        pages=item_data.get("pages"),
                    )
                except _helpers.OaPdfRequiredError as e:
                    error = (
                        f"item created (key: {item_key}) but attach_mode='required' "
                        f"found no open-access PDF: {e}"
                    )
                except Exception as e:
                    pdf_status = f"OA PDF attach failed: {e}"

            results[chunk_start + i] = {
                "ok": error is None, "key": item_key, "doi": doi,
                "pdf_status": None if error else pdf_status, "error": error,
                "title": title,
                "collections_failed": collections_failed_by_index.get(i, [])}

    return results


def _maybe_reuse_existing(read_zot, write_zot, item_data, coll_keys, tags,
                          if_exists, ctx) -> dict | None:
    """Batch-import dedup: reuse an existing item matching the entry's DOI.

    Returns a result dict for _format_batch_result when if_exists is
    'file'/'skip' and a DOI match exists; otherwise None (proceed to
    create). Entries without a DOI always create — title matching is out
    of scope (#4).

    The result carries the item's ``data.citationKey`` when it has one, as
    _handle_existing_item reports it for the single-item adders (see there
    for why ``extra`` is not consulted).
    """
    if if_exists == "duplicate":
        return None
    doi_raw = item_data.get("DOI") or ""
    doi = _helpers._normalize_doi(doi_raw) if doi_raw else None
    if not doi:
        return None
    # The entry's title comes along as a search key, not as a match rule:
    # a DOI is not server-side searchable, so without it the lookup misses
    # items that are already here and the batch re-creates every one of
    # them. The DOI still decides (see find_existing_items), so "entries
    # without a DOI always create" above is unaffected.
    existing = _helpers.find_existing_items(
        read_zot, doi=doi, title=item_data.get("title"), ctx=ctx
    )
    if not existing:
        return None

    item = existing[0]
    citation_key = (item.get("data") or {}).get("citationKey")
    if if_exists == "skip":
        return {
            "ok": True, "key": item.get("key"), "doi": doi,
            "pdf_status": None, "error": None,
            "title": item.get("data", {}).get("title") or "(untitled)",
            "collections_failed": [],
            "existed": "skipped — already in library",
            "citation_key": citation_key,
        }

    summary = _converge_existing_item(write_zot, item, coll_keys, tags, ctx)
    bits = []
    if summary["colls_added"]:
        bits.append(f"added to {summary['colls_added']}")
    if summary["colls_already"]:
        bits.append(f"already in {summary['colls_already']}")
    if summary["tags_added"]:
        bits.append(f"tags added {summary['tags_added']}")
    detail = "; ".join(bits) if bits else "already in requested state"
    return {
        "ok": True, "key": summary["key"], "doi": doi, "pdf_status": None,
        "error": None, "title": summary["title"],
        "collections_failed": summary["colls_failed"],
        "existed": f"reused existing — {detail}",
        "citation_key": citation_key,
    }


def _import_entries(entries, convert, label_of, read_zot, write_zot, coll_keys,
                    tags, attach_mode, if_exists, ctx) -> list[dict]:
    """Import parsed citation entries; one result dict per entry, in order.

    Shared by add_by_bibtex and add_by_csl_json. Two passes (#A4): each entry
    resolves to a final result (conversion error, reused existing item, or a
    repeat of an earlier entry) or to an item_data ready to create, and the
    pending ones are created in one batched call rather than a POST each.

    A DOI listed twice in one import is created once. The library lookup
    runs before anything is created, so it cannot see the item an earlier
    entry of the same call is about to add, and both used to be created even
    under if_exists='file'. ``if_exists='duplicate'`` still creates both.

    The API lock is taken per entry, around the template fetch and the
    lookup; they used to run outside it.
    """
    template_fn = functools.partial(_helpers.item_template_for, write_zot)
    results: list[dict | None] = []
    pending: list[tuple[int, dict]] = []
    first_with_doi: dict[str, int] = {}
    repeats: dict[int, int] = {}
    for entry in entries:
        index = len(results)
        with zotero_api_lock():
            try:
                item_data = convert(entry, template_fn)
            except Exception as e:
                results.append({
                    "ok": False, "key": None, "doi": None, "pdf_status": None,
                    "error": f"conversion failed: {_helpers.format_zotero_error(e)}",
                    "title": label_of(entry),
                })
                continue

            doi_key = doi_match_key(item_data.get("DOI")) if if_exists != "duplicate" else None
            if doi_key and doi_key in first_with_doi:
                repeats[index] = first_with_doi[doi_key]
                results.append(None)
                continue

            reused = _maybe_reuse_existing(
                read_zot, write_zot, item_data, coll_keys, tags, if_exists, ctx
            )
        if doi_key:
            first_with_doi[doi_key] = index
        if reused is not None:
            results.append(reused)
            continue

        _apply_caller_tags_and_collections(item_data, tags, coll_keys)
        pending.append((index, item_data))
        results.append(None)

    if pending:
        created = _create_and_attach_batch(
            write_zot, [d for _, d in pending], attach_mode, ctx
        )
        for (idx, _), cr_result in zip(pending, created):
            results[idx] = cr_result

    for index, first in repeats.items():
        results[index] = {
            **results[first], "pdf_status": None, "collections_failed": [],
            "citation_key": None, "repeat": True,
            "existed": f"same DOI as entry {first + 1}, added once",
        }
    return results


def _format_batch_result(header: str, results: list[dict]) -> str:
    """Render a per-entry markdown summary for add_by_bibtex / add_by_csl_json."""
    ok_count = sum(1 for r in results if r["ok"])
    repeat_count = sum(1 for r in results if r["ok"] and r.get("repeat"))
    reused_count = sum(1 for r in results if r["ok"] and r.get("existed")) - repeat_count
    lines = [header, ""]
    if len(results) == 1:
        r = results[0]
        if r["ok"]:
            verb = "Already in library" if r.get("existed") else "Successfully added"
            lines.append(f"{verb}: **{r['title']}**")
            lines.append("")
            lines.append(f"Item key: `{r['key']}`")
            if r.get("citation_key"):
                lines.append(f"Citation key: `{r['citation_key']}`")
            if r["doi"]:
                lines.append(f"DOI: {r['doi']}")
            if r.get("existed"):
                lines.append(f"Status: {r['existed']}")
            if r["pdf_status"]:
                lines.append(f"PDF: {r['pdf_status']}")
            if r.get("collections_failed"):
                lines.append(
                    f"WARNING: failed to file in {r['collections_failed']}"
                )
        else:
            lines.append(f"Failed to add **{r['title']}**: {r['error']}")
    else:
        summary_line = f"Added {ok_count - reused_count - repeat_count}/{len(results)} items."
        if reused_count:
            summary_line += f" {reused_count} already existed (reused, not duplicated)."
        if repeat_count:
            summary_line += f" {repeat_count} repeated an earlier entry's DOI (added once)."
        lines.append(summary_line)
        lines.append("")
        for i, r in enumerate(results, 1):
            if r["ok"]:
                line = f"{i}. `{r['key']}` — {r['title']}"
                if r["doi"]:
                    line += f" (DOI: {r['doi']})"
                if r.get("existed"):
                    line += f" [{r['existed']}]"
                if r.get("citation_key"):
                    line += f" [citation key: {r['citation_key']}]"
                if r["pdf_status"]:
                    line += f" [{r['pdf_status']}]"
                if r.get("collections_failed"):
                    line += f" [failed to file in {r['collections_failed']}]"
                lines.append(line)
            else:
                lines.append(f"{i}. ❌ {r['title']}: {r['error']}")
    lines.append("")
    lines.append(
        "_Note: To include new items in semantic search, run "
        "zotero_update_search_database._"
    )
    return "\n".join(lines)


def add_by_bibtex(
    bibtex: str | None = None,
    file_path: str | None = None,
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    ctx: Context
) -> str:
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        bibtex_provided = bool((bibtex or "").strip())
        if bibtex_provided and file_path:
            return "Error: Provide either `bibtex` or `file_path`, not both."
        if not bibtex_provided and not file_path:
            return "Error: Must provide `bibtex` (inline string) or `file_path`."

        if file_path:
            try:
                bibtex = _read_citation_file(
                    file_path, allowed_exts={".bib", ".bibtex"}
                )
            except ValueError as e:
                return f"Error: {e}"
            ctx.info(f"Loaded BibTeX from {file_path} ({len(bibtex)} bytes)")

        try:
            entries = _citation_import.parse_bibtex(bibtex)
        except Exception as e:
            return f"Error parsing BibTeX: {_helpers.format_zotero_error(e)}"

        if not entries:
            return "Error: No valid @entries found in the BibTeX input."

        try:
            coll_keys = _resolve_collections_arg(
                _read_zot, collections, ctx,
                create_missing=create_missing_collections, write_zot=write_zot,
            )
        except ValueError as e:
            return f"Error: {e}"

        ctx.info(f"Parsed {len(entries)} BibTeX entries")
        results = _import_entries(
            entries, _citation_import.bibtex_entry_to_zotero,
            lambda entry: entry.get("citekey") or "(unknown)",
            _read_zot, write_zot, coll_keys, tags, attach_mode, if_exists, ctx,
        )
        return _format_batch_result("# zotero_add_item (BibTeX)", results)

    except Exception as e:
        ctx.error(f"Error adding by BibTeX: {e}")
        return f"Error adding by BibTeX: {_helpers.format_zotero_error(e)}"


_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def add_by_pmid(
    pmid: str | list[str],
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    ctx: Context
) -> str:
    """Add items by PubMed ID, from PubMed's full XML record (E-utilities
    efetch), mapped the way Zotero's PubMed translator maps it. Unlike a DOI
    import through CrossRef, the item keeps its PMID and PMCID, so it can be
    found again by the identifier it was added by, and it carries the
    abstract, MeSH headings, keywords and language that CrossRef lacks.
    """
    pmids = pmid if isinstance(pmid, list) else re.split(r"[\s,]+", str(pmid))
    pmids = [p.strip() for p in pmids if p and p.strip()]
    bad = [p for p in pmids if not p.isdigit()]
    if not pmids or bad:
        return f"Error: a PMID is digits only: {', '.join(bad) or '(none given)'}"
    try:
        resp = requests.get(_EFETCH_URL, timeout=30, params={
            "db": "pubmed", "retmode": "xml", "id": ",".join(pmids),
            "tool": "zotero-mcp"})
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as e:
        return f"Error: PubMed lookup failed: {e}"
    records = [_citation_import.pubmed_xml_to_csl(a) for a in root.findall("PubmedArticle")]
    got = {r["PMID"] for r in records}
    missing = [p for p in pmids if p not in got]
    if missing:
        # Books (PubmedBookArticle) and unknown IDs land here.
        return f"Error: PubMed returned no journal-article record for PMID {', '.join(missing)}"
    return add_by_csl_json(
        csl_json=records, collections=collections, tags=tags,
        attach_mode=attach_mode, if_exists=if_exists,
        create_missing_collections=create_missing_collections, ctx=ctx,
    )


def add_by_csl_json(
    csl_json: str | list | dict | None = None,
    file_path: str | None = None,
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    *,
    ctx: Context
) -> str:
    try:
        _read_zot, write_zot = _helpers._get_write_client(ctx)
    except ValueError as e:
        return str(e)

    try:
        if if_exists not in _IF_EXISTS_VALUES:
            return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."
        csl_provided = csl_json not in (None, "", [], {})
        if csl_provided and file_path:
            return "Error: Provide either `csl_json` or `file_path`, not both."
        if not csl_provided and not file_path:
            return "Error: Must provide `csl_json` (inline) or `file_path`."

        if file_path:
            try:
                csl_json = _read_citation_file(
                    file_path, allowed_exts={".json", ".csljson"}
                )
            except ValueError as e:
                return f"Error: {e}"
            ctx.info(f"Loaded CSL JSON from {file_path} ({len(csl_json)} bytes)")

        try:
            entries = _citation_import.coerce_csl_json_input(csl_json)
        except ValueError as e:
            return f"Error: {e}"

        if not entries:
            return "Error: No valid CSL JSON objects provided."

        try:
            coll_keys = _resolve_collections_arg(
                _read_zot, collections, ctx,
                create_missing=create_missing_collections, write_zot=write_zot,
            )
        except ValueError as e:
            return f"Error: {e}"

        ctx.info(f"Processing {len(entries)} CSL JSON entries")
        results = _import_entries(
            entries, _citation_import.csl_json_to_zotero,
            lambda entry: str(entry.get("id") or entry.get("title") or "(unknown)"),
            _read_zot, write_zot, coll_keys, tags, attach_mode, if_exists, ctx,
        )
        return _format_batch_result("# zotero_add_item (CSL JSON)", results)

    except Exception as e:
        ctx.error(f"Error adding by CSL JSON: {e}")
        return f"Error adding by CSL JSON: {_helpers.format_zotero_error(e)}"


# ---------------------------------------------------------------------------
# zotero_add_item — the single public add facade
# ---------------------------------------------------------------------------

_ADD_SOURCE_TYPES = ("doi", "url", "isbn", "pmid", "bibtex", "csl_json", "file")
_LOCAL_FILE_SOURCE_ERROR = (
    "Error: Local file sources are disabled when "
    "ZOTERO_MCP_EXPOSE_LOCAL_PATHS is false. Use a DOI, URL, ISBN, "
    "PMID, or inline citation text instead."
)

_BIBTEX_EXTS = {".bib", ".bibtex"}
_CSL_JSON_EXTS = {".json", ".csljson"}

# Extension -> source_type. Document imports keep their own extension set;
# accepting arbitrary attachments must not override BibTeX/CSL-JSON routing.
_SOURCE_TYPE_BY_EXT = {
    **{e: "bibtex" for e in _BIBTEX_EXTS},
    **{e: "csl_json" for e in _CSL_JSON_EXTS},
    **{e: "file" for e in _FILE_IMPORT_EXTS},
}

# A BibTeX entry header, possibly preceded by comments/whitespace.
_BIBTEX_ENTRY_RE = re.compile(r"^[ \t]*@[A-Za-z]+[ \t]*[{(]", re.MULTILINE)

# A scheme-less host: example.com, www.example.com/page, sub.host.co.uk/x
_BARE_HOST_RE = re.compile(
    r"^(?P<host>[\w-]+(?:\.[\w-]+)*\.(?P<tld>[A-Za-z]{2,}))(?::\d+)?(?P<rest>[/?#].*)?$"
)

# Without a scheme, "foo.bar" is only a host if the suffix reads like one.
# Anything else (notes.txt, draft.tex) must not be silently turned into a
# web-page item — it falls through to the "pass source_type" error instead.
_COMMON_TLDS = {
    "ac", "ai", "app", "au", "be", "biz", "ca", "ch", "cn", "co", "com",
    "de", "dev", "edu", "es", "eu", "fr", "gov", "ie", "in", "info", "io",
    "it", "jp", "kr", "me", "mil", "net", "nl", "no", "nz", "org", "press",
    "pt", "ru", "se", "sh", "tech", "tv", "uk", "us", "xyz", "za",
}


def _looks_like_url(s: str) -> bool:
    """True when *s* has the shape of a web URL.

    Shared by ``detect_source_type`` and the batch-split gate in
    ``_split_multi_value``. DOI and ISBN have real normalizers to validate
    against; a URL has only this heuristic, so it lives in one place rather
    than being re-spelled at each call site.
    """
    s = (s or "").strip()
    if not s or re.search(r"\s", s):
        # A raw space can't occur in a URL (it must be percent-encoded), and
        # rejecting it is what lets the batch-split gate tell
        # "https://a.com, not a url" — two tokens, one bad — apart from a
        # single URL that merely contains a comma.
        return False
    if s.lower().startswith(("http://", "https://")):
        return True
    host = _BARE_HOST_RE.match(s)
    return bool(host and (
        s.lower().startswith("www.")
        or host.group("rest")
        or host.group("tld").lower() in _COMMON_TLDS
    ))


def _looks_like_path(s: str) -> bool:
    """True when *s* has the shape of a filesystem path (POSIX or Windows).

    The leading-slash test is explicit rather than left to ``os.path.isabs``:
    since Python 3.13 ``ntpath.isabs`` calls "/Users/me/paper.pdf" relative,
    so on Windows a POSIX path would fall through to the "could not tell what
    kind of source this is" error instead of being recognised as a file.
    """
    return (
        s.startswith("/")
        or os.path.isabs(s)
        or bool(re.match(r"^[A-Za-z]:[\\/]", s))
        or s.startswith(("~", "./", "../", ".\\", "..\\"))
    )


def _is_citation_path(source: str, exts: set[str]) -> bool:
    """True when a bibtex/csl_json source is a file path rather than inline text.

    Inline citation text is the common case, so only a single-line string
    that is shaped like a path (or carries the matching extension) is read
    from disk. A relative path still counts — the reader rejects it with a
    clear "must be absolute" error, which beats parsing it as citation text.
    """
    s = (source or "").strip()
    if not s or "\n" in s:
        return False
    return _looks_like_path(s) or os.path.splitext(s)[1].lower() in exts


def detect_source_type(source: str) -> str:
    """Classify an ``zotero_add_item`` source string.

    Returns one of ``_ADD_SOURCE_TYPES``. Raises ValueError with an
    actionable message when the shape is not recognizable.

    Order matters, and every identifier test reuses the normalizers the
    per-source implementations already use, so detection can never disagree
    with the implementation it routes to:

    1. inline BibTeX (``@entry{...}``) and inline CSL JSON (``[``/``{``)
       are structural and unambiguous — except a JSON array of bare strings
       that are *all* DOIs, which is a multi-DOI batch, not CSL JSON (CSL
       JSON entries are objects, never bare strings);
    2. http(s) URLs are resolved to a DOI first (``https://doi.org/10.x``
       is a DOI, not a generic web page) and are otherwise a URL;
    3. bare DOIs (``10.x/y``, ``doi:10.x/y``) beat everything below —
       they contain a ``/`` and would otherwise look path-ish; a
       comma/newline-separated list where *every* token is independently a
       valid DOI is a multi-DOI batch;
    4. arXiv IDs route through the URL implementation, which owns the
       arXiv metadata path;
    5. path shapes are classified by extension (``.bib`` -> bibtex,
       ``.json`` -> csl_json, ``.pdf``/``.epub``/... -> file);
    6. ISBNs are checksum-validated, so an arbitrary 13-digit number is
       rejected rather than silently treated as a book.
    """
    s = (source or "").strip()
    if not s:
        raise ValueError("No source provided.")

    if _BIBTEX_ENTRY_RE.search(s):
        return "bibtex"
    if s[0] in "[{":
        if s[0] == "[":
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                parsed = None
            if (
                isinstance(parsed, list) and len(parsed) >= 2
                and all(isinstance(v, str) for v in parsed)
                and all(_helpers._normalize_doi(v) for v in parsed)
            ):
                return "doi"
        return "csl_json"

    if s.lower().startswith(("http://", "https://")):
        return "doi" if _helpers._normalize_doi(s) else "url"
    if _helpers._normalize_doi(s):
        return "doi"
    if "," in s or "\n" in s:
        # Split exactly the way the adder will, so detection can't classify a
        # string as a batch that add_by_doi then treats as one DOI (or vice
        # versa). _split_multi_value's comma gate already requires every
        # comma-token to be a DOI; the check below extends that to newline
        # tokens, which it separates unconditionally.
        tokens = _split_multi_value(s, "source", _helpers._normalize_doi)
        if len(tokens) >= 2 and all(_helpers._normalize_doi(t) for t in tokens):
            return "doi"
    if _helpers._normalize_arxiv_id(s):
        return "url"

    if "\n" not in s:
        by_ext = _SOURCE_TYPE_BY_EXT.get(os.path.splitext(s)[1].lower())
        if by_ext:
            return by_ext
        if _looks_like_path(s):
            return "file"

    if _helpers._normalize_isbn(s):
        return "isbn"
    if _looks_like_url(s):
        return "url"

    raise ValueError(
        f"Could not tell what kind of source '{s[:80]}' is. Pass source_type "
        "explicitly (doi, url, isbn, pmid, bibtex, csl_json, or file); note that "
        "file paths must be absolute and ISBNs must pass their checksum."
    )


@mcp.tool(
    name="zotero_add_item",
    description=(
        "Add items from a DOI, URL, ISBN, PMID, BibTeX, CSL JSON or a local "
        "file; use it for every 'add this to Zotero' request. source: the "
        "identifier, URL, citation text or ABSOLUTE file path. "
        "DOI/URL/ISBN/PMID also take a comma- or newline-separated batch; "
        "BibTeX and CSL JSON may be inline (many entries) or a .bib/.json "
        "path. source_type: 'auto' (default) detects it. Prefer a DOI: a URL "
        "other than doi.org or arxiv.org becomes a bare webpage item, and "
        "ISBN metadata is noisy (verify it). For a file, its DOI is looked "
        "up, else metadata is guessed, then the file is attached; title "
        "overrides a missed title. collections: keys, names or 'Parent/Child' "
        "paths, checked before anything is created "
        "(create_missing_collections=True makes missing ones). if_exists: "
        "'file' (default) reuses an item with the same DOI/arXiv ID/ISBN/URL, "
        "adding missing collections and tags; 'duplicate' always creates; "
        "'skip' leaves a match alone. attach_mode: 'auto' (default) attaches an "
        "open-access PDF, 'linked_url' links it, 'none' skips, 'required' "
        "fails without one."
    )
)
def add_item(
    source: str,
    source_type: Literal[
        "auto", "doi", "url", "isbn", "pmid", "bibtex", "csl_json", "file"
    ] = "auto",
    collections: list[str] | str | None = None,
    tags: list[str] | str | None = None,
    attach_mode: str = "auto",
    if_exists: Literal["duplicate", "file", "skip"] = "file",
    create_missing_collections: bool = False,
    title: str | None = None,
    *,
    ctx: Context
) -> str:
    """Detect the shape of ``source`` and dispatch to the matching adder."""
    # Tolerate structured CSL JSON arriving as a real object/array rather
    # than a string — clients do this when the user pastes JSON. An empty
    # container is "nothing supplied", not an empty JSON document.
    if source is not None and not isinstance(source, str):
        if isinstance(source, (list, dict)) and not source:
            source = ""
        else:
            try:
                source = json.dumps(source)
            except (TypeError, ValueError):
                return "Error: source must be a string."

    resolved = (source_type or "auto").strip().lower()
    if resolved in ("", "auto"):
        try:
            resolved = detect_source_type(source)
        except ValueError as e:
            return f"Error: {e}"
        ctx.info(f"Detected source_type='{resolved}'")
    elif resolved not in _ADD_SOURCE_TYPES:
        return (
            f"Error: source_type must be 'auto' or one of "
            f"{_ADD_SOURCE_TYPES}."
        )

    source = source.strip() if isinstance(source, str) else source

    common = {
        "collections": collections,
        "tags": tags,
        "if_exists": if_exists,
        "create_missing_collections": create_missing_collections,
        "ctx": ctx,
    }

    if resolved == "doi":
        return add_by_doi(doi=source, attach_mode=attach_mode, **common)
    if resolved == "url":
        return add_by_url(url=source, attach_mode=attach_mode, **common)
    if resolved == "isbn":
        return add_by_isbn(isbn=source, **common)
    if resolved == "pmid":
        return add_by_pmid(pmid=source, attach_mode=attach_mode, **common)
    if resolved == "file":
        if not _utils.expose_local_paths():
            return _LOCAL_FILE_SOURCE_ERROR
        return add_from_file(file_path=source, title=title, **common)
    # BibTeX / CSL JSON arrive either inline or as a path to a citation file.
    if resolved == "bibtex":
        if _is_citation_path(source, _BIBTEX_EXTS):
            if not _utils.expose_local_paths():
                return _LOCAL_FILE_SOURCE_ERROR
            return add_by_bibtex(file_path=source, attach_mode=attach_mode, **common)
        return add_by_bibtex(bibtex=source, attach_mode=attach_mode, **common)
    if _is_citation_path(source, _CSL_JSON_EXTS):
        if not _utils.expose_local_paths():
            return _LOCAL_FILE_SOURCE_ERROR
        return add_by_csl_json(file_path=source, attach_mode=attach_mode, **common)
    return add_by_csl_json(csl_json=source, attach_mode=attach_mode, **common)



# ---------------------------------------------------------------------------
# zotero_copy_items_between_libraries — cross-library copying
# ---------------------------------------------------------------------------


class _CopyLibrary(NamedTuple):
    """One side of a copy."""

    library_id: str
    """The id the active-library override takes: "0" or the userID for the
    personal library (local vs web mode), the groupID, or the feed's libraryID."""
    library_type: str
    """"user", "group" or "feed"."""
    scope: int
    """0 for the personal library, the groupID, or the feed's libraryID."""


def _copy_library(library_id, library_type) -> _CopyLibrary:
    """Resolve and validate one side of a copy; ``None`` means the active library.

    Raises ValueError with a user-facing message.
    """
    from zotero_mcp.tools.retrieval import validate_library_switch

    if library_id is None:
        active = _client.get_active_library()
        if active.get("library_type") == "feed":
            library_id, library_type = active["library_id"], "feed"
        else:
            library_id = _client.get_active_group_id()

    if library_type == "feed":
        try:
            scope = int(str(library_id).strip())
        except ValueError:
            raise ValueError(
                f"Invalid feed library_id: {library_id!r}. Use the libraryID "
                "that zotero_list_feeds reports."
            ) from None
        override_id = str(scope)
    else:
        scope = _helpers._parse_library_id_param(library_id)
        if scope is None:
            raise ValueError("library_id is empty. Use '0'/'user' or a groupID.")
        # The personal library is always your own: local mode addresses it as
        # "0", the web API by the userID the credentials belong to. Web mode
        # also accepts that userID, since zotero_list_libraries shows it (#603).
        user_id = None
        if not _utils.is_local_mode() and os.getenv("ZOTERO_LIBRARY_TYPE", "user") == "user":
            user_id = os.getenv("ZOTERO_LIBRARY_ID")
        is_own = scope == 0 or (user_id is not None and str(scope) == user_id)
        if library_type is None:
            library_type = "user" if is_own else "group"
        if library_type == "user":
            if not is_own:
                raise ValueError(
                    f"'{library_id}' is not your personal library. Use '0' or "
                    "'user' for it, or library_type='group' for a group."
                )
            scope = 0
            override_id = user_id or "0"
        else:
            override_id = str(scope)

    error = validate_library_switch(override_id, library_type)
    if error:
        raise ValueError(error)
    return _CopyLibrary(override_id, library_type, scope)


def _read_copy_source(src: _CopyLibrary, keys: list[str]) -> tuple[dict, dict]:
    """(items by key, children by parent key) from the source library.

    A feed has no group_id, so the library backend cannot scope to one; feeds
    are read straight from zotero.sqlite by libraryID instead.
    """
    if src.library_type == "feed":
        reader = _library._sqlite_reader()
        if reader is None:
            raise ValueError(
                "Reading an RSS feed needs the local Zotero database "
                "(ZOTERO_LOCAL=true)."
            )
        return (
            reader.get_full_items(keys, library_id=src.scope),
            reader.get_children_of(keys, library_id=src.scope),
        )
    with _client.temporary_active_library(src.library_id, src.library_type):
        backend = _library.get_library_backend()
        return backend.get_items(keys), backend.get_children(keys)


def _matches_live_collection(collection: dict | None, key: str) -> bool:
    if not collection:
        return False
    data = collection.get("data", {})
    return (collection.get("key") or data.get("key")) == key and not data.get("deleted")


def _copy_collection_keys(src: _CopyLibrary, key: str) -> list[str]:
    """Read the direct bibliographic entries of a source collection."""
    with _client.temporary_active_library(src.library_id, src.library_type):
        backend = _library.get_library_backend()
        if not _matches_live_collection(backend.get_collection(key), key):
            raise ValueError(f"Source collection '{key}' not found in library {src.library_id}.")
        items = backend.collection_items(key)
        if items is None:
            raise ValueError(f"Source collection '{key}' is no longer accessible.")

    keys = []
    for item in items:
        data = item.get("data", {})
        if (
            not data.get("parentItem")
            and data.get("itemType") not in (None, "attachment", "note", "annotation")
            and not data.get("deleted")
            # An invalid collection query can fall back to library-wide results.
            and key in (data.get("collections") or [])
        ):
            keys.append(item["key"])
    return keys


def _source_file_clients(src: _CopyLibrary) -> tuple:
    """(local_client, web_client) scoped to the source library, for
    ``download_attachment_file``. Built here because the downloads run while
    the target library is active."""
    if src.library_type == "feed":
        return None, None  # feed files exist only on this computer
    with _client.temporary_active_library(src.library_id, src.library_type):
        if not _utils.is_local_mode():
            return None, _client.get_zotero_client()
        web_client = _client.get_web_zotero_client()
        if web_client is not None:
            _helpers.apply_library_override(web_client, _client.get_active_library())
        return _client.get_zotero_client(), web_client


def _first_isbn(raw) -> str | None:
    """First valid ISBN in a Zotero ISBN field, which may hold several."""
    for token in re.split(r"[,;\s]+", raw or ""):
        if isbn := _helpers._normalize_isbn(token):
            return isbn
    return None


# Zotero is throttling us; every further request would be refused too, so a
# copy stops at the first one rather than failing each remaining item.
_RATE_LIMIT_ERRORS = (TooManyRequestsError, TooManyRetriesError)


def _rate_limit_message(exc) -> str:
    return f"Zotero is rate-limiting requests ({exc})"


def _copy_result(key, title=None, *, error=None, status="copied", target_key=None,
                 notes=0, attachments=0, copied=(), failed=(), stopped=False) -> dict:
    """``stopped``: Zotero rate-limited this item, so the batch ends here."""
    return {
        "source_key": key, "title": title, "error": error, "status": status,
        "target_key": target_key, "notes_copied": notes,
        "attachments_copied": attachments, "copied": list(copied), "failed": list(failed),
        "stopped": stopped,
    }


@mcp.tool(
    name="zotero_copy_items_between_libraries",
    description=(
        "Copy items and their child notes, tags and attachments to another "
        "library (source untouched). Give item_keys, or source_collection_key "
        "to copy its direct entries into an existing target_collection_key. "
        "Library ids: '0'/'user' = personal, else a groupID; omitted = active "
        "library. A source may be an RSS feed (source_library_type='feed', id "
        "= its libraryID). if_exists: 'skip' (default), 'file' (add missing "
        "tags, file the match in target_collection_key) or 'duplicate'. "
        "Matched by DOI, ISBN or URL; an item with none is copied as a new "
        "item. Not copied: subcollections, annotations, "
        "related links, trashed items. A rate limit stops the batch, listing "
        "keys not attempted."
    ),
)
@with_zotero_api_lock
def copy_items_between_libraries(
    item_keys: list[str] | str | None = None,
    target_library_id: str | int | None = None,
    target_library_type: Literal["user", "group"] | None = None,
    source_library_id: str | int | None = None,
    source_library_type: Literal["user", "group", "feed"] | None = None,
    copy_notes: bool = True,
    copy_attachments: bool = True,
    copy_tags: bool = True,
    if_exists: Literal["duplicate", "file", "skip"] = "skip",
    *,
    source_collection_key: str | None = None,
    target_collection_key: str | None = None,
    ctx: Context,
) -> str:
    """Copy items from one Zotero library to another."""
    keys = _helpers._normalize_str_list_input(item_keys, "item_keys")
    if source_collection_key is not None and keys:
        return "Error: Specify either item_keys or source_collection_key."
    if source_collection_key is None and not keys:
        return "Error: No item_keys provided."
    if source_collection_key is not None and target_collection_key is None:
        return "Error: target_collection_key is required when copying a source collection."
    source_collection_key = source_collection_key.strip() if source_collection_key is not None else None
    target_collection_key = target_collection_key.strip() if target_collection_key is not None else None
    for field, key in (("source_collection_key", source_collection_key), ("target_collection_key", target_collection_key)):
        if key is not None and not _helpers._COLLECTION_KEY_RE.fullmatch(key):
            return f"Error: Invalid {field}. Use an 8-character Zotero collection key."

    if if_exists not in _IF_EXISTS_VALUES:
        return f"Error: if_exists must be one of {_IF_EXISTS_VALUES}."

    try:
        src = _copy_library(source_library_id, source_library_type)
    except ValueError as e:
        return f"Error resolving source library: {e}"
    try:
        dst = _copy_library(target_library_id, target_library_type)
    except ValueError as e:
        return f"Error resolving target library: {e}"

    if dst.library_type == "feed":
        return "Error: Cannot copy items to an RSS feed library (feeds are read-only)."
    if (src.library_type, src.scope) == (dst.library_type, dst.scope):
        return (
            f"Error: Source and target libraries are the same "
            f"({src.library_id}, type={src.library_type}). "
            "Specify target_library_id (or source_library_id) to copy between different libraries."
        )

    if source_collection_key:
        if src.library_type == "feed":
            return "Error: RSS feed libraries do not have collections. Use item_keys."
        try:
            keys = _copy_collection_keys(src, source_collection_key)
        except Exception as exc:
            return f"Error reading source collection: {_helpers.format_zotero_error(exc)}"
        if not keys:
            return f"No copyable items in source collection '{source_collection_key}'."

    ctx.info(
        f"Copying {len(keys)} item(s) from library {src.library_id} ({src.library_type}) "
        f"to {dst.library_id} ({dst.library_type})"
    )

    try:
        source_items, source_children = _read_copy_source(src, keys)
    except Exception as exc:
        return f"Error reading from source library {src.library_id}: {_helpers.format_zotero_error(exc)}"

    file_clients = _source_file_clients(src) if copy_attachments else (None, None)

    with _client.temporary_active_library(dst.library_id, dst.library_type):
        try:
            _read_zot, target_zot = _helpers._get_write_client(ctx)
        except ValueError as e:
            return str(e)

        if target_collection_key:
            try:
                target_collection = target_zot.collection(target_collection_key)
            except Exception as exc:
                return f"Error reading target collection: {_helpers.format_zotero_error(exc)}"
            if not _matches_live_collection(target_collection, target_collection_key):
                return f"Error: Target collection '{target_collection_key}' not found in library {dst.library_id}."

        # Earlier items are already in the target by the time a later one
        # fails, so a failure becomes that item's result rather than an
        # exception that would lose the report of what was written.
        results = []
        not_attempted: list[str] = []
        for i, key in enumerate(keys):
            source_item = source_items.get(key)
            try:
                result = _copy_one(
                    key, source_item, source_children.get(key, []),
                    target_zot, src, file_clients,
                    copy_notes=copy_notes, copy_attachments=copy_attachments,
                    copy_tags=copy_tags, if_exists=if_exists, target_collection_key=target_collection_key, ctx=ctx,
                )
            except _RATE_LIMIT_ERRORS as exc:
                result = _copy_result(key, _source_title(source_item),
                                      error=_rate_limit_message(exc), stopped=True)
            except Exception as exc:
                result = _copy_result(key, _source_title(source_item),
                                      error=_helpers.format_zotero_error(exc))
            results.append(result)
            if result["stopped"]:
                not_attempted = keys[i + 1:]
                break

    return _format_copy_results(src, dst, results, not_attempted,
                                copy_attachments=copy_attachments, target_collection_key=target_collection_key)


def _source_title(source_item) -> str | None:
    return _utils.item_display_title((source_item or {}).get("data", {})) or None


def _file_copied_item(target_zot, item_key: str, collection_key: str | None, ctx: Context) -> tuple[list[str], bool]:
    """Verify or add membership after an item exists, preserving its copy result."""
    if collection_key is None:
        return [], False
    try:
        missing = _helpers.ensure_collection_membership(
            target_zot, item_key, [collection_key], ctx=ctx, stop_on_rate_limit=True
        )
    except _RATE_LIMIT_ERRORS as exc:
        return [f"Collection `{collection_key}`: {_rate_limit_message(exc)}"], True
    return [f"Could not file the item in target collection `{key}`." for key in missing], False


def _copy_one(key, source_item, children, target_zot, src, file_clients, *,
              copy_notes, copy_attachments, copy_tags, if_exists, ctx, target_collection_key=None) -> dict:
    """Copy one item and its children into the (already active) target library."""
    data = (source_item or {}).get("data", {})
    item_type = data.get("itemType")
    if not item_type:
        return _copy_result(key, error=f"Item '{key}' not found in source library {src.library_id}.")

    title = _utils.item_display_title(data) or f"Item {key}"
    if data.get("deleted"):
        return _copy_result(key, title, error=f"Item '{key}' is in the trash; restore it first to copy it.")
    if item_type in ("attachment", "note", "annotation"):
        return _copy_result(key, title, error=(
            f"Item '{key}' has itemType '{item_type}'. Top-level copying of "
            "attachments, notes, or annotations is not supported; copy the parent item instead."
        ))

    if if_exists != "duplicate":
        existing = None
        for field, value in (
            ("doi", _helpers._normalize_doi(data.get("DOI"))),
            ("isbn", _first_isbn(data.get("ISBN"))),
            ("url", data.get("url")),
        ):
            # The type and title go along because an ISBN or a URL is shared:
            # a second chapter of one book was "already there" and skipped.
            if value and (candidates := _helpers.find_existing_items(
                target_zot, **{field: value}, title=data.get("title"),
                item_type=item_type, ctx=ctx
            )):
                existing = candidates[0]
                break
        if existing:
            existing_key = existing.get("key") or existing.get("data", {}).get("key")
            if if_exists == "skip":
                return _copy_result(key, title, status="skipped", target_key=existing_key)
            failed, stopped = _file_copied_item(target_zot, existing_key, target_collection_key, ctx)
            tags_to_add = [t["tag"] for t in data.get("tags", []) if copy_tags and "tag" in t]
            if tags_to_add and not stopped:
                def _add_tags(it):
                    have = {x.get("tag") for x in it["data"].get("tags", [])}
                    it["data"].setdefault("tags", []).extend(
                        {"tag": t} for t in tags_to_add if t not in have
                    )
                # The match is found either way; a failed tag update is
                # reported on it rather than turning it into an error.
                try:
                    _helpers._update_item_with_version_retry(target_zot, existing_key, _add_tags, ctx=ctx)
                except _RATE_LIMIT_ERRORS as exc:
                    failed.append(f"Tags: {_rate_limit_message(exc)}")
                    stopped = True
                except Exception as exc:
                    failed.append(f"Tags: {_helpers.format_zotero_error(exc)}")
            return _copy_result(key, title, status="reused", target_key=existing_key, failed=failed, stopped=stopped)

    try:
        payload = _helpers._sanitize_item_for_creation(data, target_zot, copy_tags=copy_tags)
        if target_collection_key:
            payload["collections"] = [target_collection_key]
        create_res = target_zot.create_items([payload])
    except _RATE_LIMIT_ERRORS:
        raise
    except Exception as exc:
        return _copy_result(key, title, error=f"Error creating item: {_helpers.format_zotero_error(exc)}")
    if not (isinstance(create_res, dict) and create_res.get("success")):
        detail = create_res.get("failed", {}).get("0") if isinstance(create_res, dict) else create_res
        return _copy_result(key, title, error=f"Failed to create item in target library: {detail}")
    target_key = next(iter(create_res["success"].values()))

    # From here on the parent exists in the target, so nothing below may
    # raise: the result must keep target_key, or a retry would duplicate it.
    wanted = {"note": copy_notes, "attachment": copy_attachments}
    to_copy = [
        c for c in children
        if wanted.get(c.get("data", {}).get("itemType")) and not c["data"].get("deleted")
    ]
    notes = attachments = 0
    copied: list[str] = []
    failed, stopped = _file_copied_item(target_zot, target_key, target_collection_key, ctx)
    if stopped:
        if to_copy:
            failed.append(f"{len(to_copy)} child item(s): not attempted")
        return _copy_result(key, title, target_key=target_key, failed=failed, stopped=True)
    for i, child in enumerate(to_copy):
        child_data = child["data"]
        tags = copy.deepcopy(child_data.get("tags", [])) if copy_tags else []
        if child_data["itemType"] == "note":
            name = f"Note {child.get('key')}"
        else:
            name = child_data.get("title") or child_data.get("filename") or f"Attachment {child.get('key')}"
        try:
            if child_data["itemType"] == "note":
                ok, reason = _create_child(target_zot, {
                    "itemType": "note", "parentItem": target_key,
                    "note": child_data.get("note", ""), "tags": tags,
                })
                if ok:
                    notes += 1
            else:
                name, reason = _copy_attachment(child, target_zot, target_key, tags, file_clients, ctx)
                if reason is None:
                    attachments += 1
                    copied.append(name)
        except _RATE_LIMIT_ERRORS as exc:
            reason = _rate_limit_message(exc)
            stopped = True
        except Exception as exc:
            reason = _helpers.format_zotero_error(exc)
        if reason is not None:
            failed.append(f"{name}: {reason}")
        if stopped:
            if rest := len(to_copy) - i - 1:
                failed.append(f"{rest} more child item(s): not attempted")
            break

    return _copy_result(key, title, target_key=target_key, notes=notes,
                        attachments=attachments, copied=copied, failed=failed,
                        stopped=stopped)


def _create_child(target_zot, payload) -> tuple[bool, str | None]:
    """Create one child item. Exceptions propagate to the caller's loop."""
    res = target_zot.create_items([payload])
    if isinstance(res, dict) and res.get("success"):
        return True, None
    return False, str(res.get("failed", {}).get("0") if isinstance(res, dict) else res)


def _copy_attachment(child, target_zot, target_key, tags, file_clients, ctx) -> tuple[str, str | None]:
    """Copy one child attachment. Returns (display name, failure reason or None)."""
    child_key = child.get("key")
    data = child.get("data", {})
    link_mode = data.get("linkMode")
    title = data.get("title") or data.get("filename") or "Attachment"

    if link_mode == "linked_url":
        template = _helpers.item_template_for(target_zot, "attachment", "linked_url")
        template.update(url=data.get("url", ""), title=title, parentItem=target_key, tags=tags)
        ok, reason = _create_child(target_zot, template)
        return f"Linked URL: {title}", reason
    if link_mode not in ("imported_file", "imported_url"):
        # A linked file lives at a path on one computer; there is nothing to upload.
        return f"{title}", f"{link_mode} attachments are not copied"

    filename = data.get("filename") or f"{child_key}.pdf"
    local_client, web_client = file_clients
    try:
        with tempfile.TemporaryDirectory() as tmp:
            download = _client.download_attachment_file(
                child_key, tmp, filename,
                local_client=local_client, web_client=web_client,
                in_place=True,  # only read, to upload it
            )
            if download.path is None:
                tried = "; ".join(download.errors) or "no source had the file"
                return f"File: {filename}", f"could not fetch the file ({tried})"
            # WebDAV first, as the other attach paths do: an upload to Zotero
            # Storage is refused with a 413 on an account over its quota.
            suffix = _helpers._webdav_first_attach(
                target_zot, filename, str(download.path), target_key, ctx,
                content_type=data.get("contentType") or _helpers._guess_content_type(filename),
            )
            if suffix is None:
                ok, suffix, _new_key = _helpers._attach_and_verify(
                    target_zot, filename, str(download.path), target_key, ctx,
                    content_type=data.get("contentType"),
                )
            elif suffix.lstrip().startswith("(WARNING"):
                ok = False
                suffix = suffix.strip().removeprefix("(WARNING: ").removesuffix(")")
            else:
                ok = True
    except _RATE_LIMIT_ERRORS:
        raise
    except Exception as exc:
        return f"File: {filename}", _helpers.format_zotero_error(exc)
    return f"File: {filename}{suffix if ok else ''}", None if ok else suffix


def _format_copy_results(src, dst, results, not_attempted, *, copy_attachments, target_collection_key=None) -> str:
    lines = [
        "# zotero_copy_items_between_libraries",
        "",
        f"- **Source library:** ID={src.library_id} (type={src.library_type})",
        f"- **Target library:** ID={dst.library_id} (type={dst.library_type})",
    ]
    if target_collection_key:
        lines.append(f"- **Target collection:** `{target_collection_key}`")
    lines.append("")
    if any(r["stopped"] for r in results):
        lines.append("**Stopped early: Zotero is rate-limiting requests.** Each item "
                     "below shows what was written before the stop.")
        if not_attempted:
            keys = ", ".join(f"`{k}`" for k in not_attempted)
            retry = " and the same target_collection_key" if target_collection_key else ""
            lines.append(f"- **Not attempted:** {keys}. Wait a minute, then rerun with these keys{retry}.")
        lines.append("")
    labels = {"copied": "Copied", "skipped": "Skipped", "reused": "Reused"}
    for r in results:
        if r["error"]:
            lines.append(f"### ❌ Item `{r['source_key']}`")
            if r["title"]:
                lines.append(f"- **Title:** {r['title']}")
            lines += [f"- **Error:** {r['error']}", ""]
            continue
        lines += [
            f"### ✅ {r['title']}",
            f"- **Status:** {labels[r['status']]}",
            f"- **Source Key:** `{r['source_key']}`",
            f"- **Target Key:** `{r['target_key']}`",
        ]
        if r["status"] == "copied":
            lines.append(f"- **Notes copied:** {r['notes_copied']}")
            att = f"- **Attachments copied:** {r['attachments_copied']}"
            if r["copied"]:
                att += f" ({', '.join(r['copied'])})"
            lines.append(att)
        lines += [f"- **Not copied:** {f}" for f in r["failed"]]
        lines.append("")

    if copy_attachments:
        lines.append("_PDF/image annotations are not copied; add them in the target library._")
    lines.append("_Note: To include copied items in semantic search, run `zotero_update_search_database`._")
    return "\n".join(lines)
