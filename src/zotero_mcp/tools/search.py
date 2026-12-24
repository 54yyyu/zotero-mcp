"""Search-related tool functions for the Zotero MCP server."""

import contextvars
import json
import logging as _logging
import re
import threading as _threading
import time as _time
from pathlib import Path
from typing import Literal

from zotero_mcp import client as _client
from zotero_mcp import library as _library
from zotero_mcp import _serverless
from zotero_mcp import search_semantics as _semantics
from zotero_mcp import utils as _utils
from zotero_mcp._app import mcp
from zotero_mcp._context import Context, ToolError
from zotero_mcp.client import with_zotero_api_lock
from zotero_mcp.local_db import PERSONAL_LIBRARY_GROUP_ID, get_local_zotero_reader
from zotero_mcp.tools import _helpers

_search_logger = _logging.getLogger("zotero_mcp.search")

CASCADE_TIMEOUT = 60  # seconds — total budget for the entire fallback cascade

# Pre-search background sync debounce: at most one fire-and-forget sync per
# this many seconds, shared across all semantic_search tool invocations.
_PRESEARCH_SYNC_MIN_INTERVAL = 60.0
_last_presearch_sync_ts: float = 0.0
_presearch_sync_lock = _threading.Lock()


def _maybe_fire_presearch_sync(search) -> bool:
    """Schedule a background semantic-search DB update if auto-update is due.

    Runs in a daemon thread so the current tool call returns immediately.
    Intentionally swallows exceptions — a failed background sync must never
    surface as a search-tool error to the user. Returns whether it started one.

    Never in zotero-cli. The process ends with the search, so the sync would be
    cut off, and while it reads the local database it holds ``suppress_stdout``,
    which would discard the results the command prints meanwhile (#999). The
    stale-index note tells the user to update instead.
    """
    global _last_presearch_sync_ts
    if _serverless.ENABLED:
        return False
    try:
        if not search.should_update_database():
            return False
    except Exception:
        return False
    now = _time.monotonic()
    with _presearch_sync_lock:
        if now - _last_presearch_sync_ts < _PRESEARCH_SYNC_MIN_INTERVAL:
            return False
        _last_presearch_sync_ts = now

    def _run():
        try:
            search.update_database(extract_fulltext=_utils.is_local_mode(), automatic=True)
        except Exception as e:
            _search_logger.debug(f"Background pre-search sync failed: {e}")

    # In the caller's context, so the sync covers the library this client
    # session has switched to (#739), not the process-wide one.
    _threading.Thread(
        target=contextvars.copy_context().run, args=(_run,),
        daemon=True, name="zmcp-presearch-sync",
    ).start()
    return True


#: How long a library version read for the stale-index note is reused.
_LIBRARY_VERSION_TTL = 60.0
_library_versions: dict[int, tuple[float, int | None]] = {}


def _library_version_check(search, group_id: int):
    """Start reading the library version through the search's own client;
    returns a function that gives it (or None). The read is one request, run
    while the search embeds its query, and reused for a minute, a failed or
    slow read too, so a Zotero that does not answer costs one wait a minute."""
    cached = _library_versions.get(group_id)
    if cached and _time.monotonic() - cached[0] < _LIBRARY_VERSION_TTL:
        return lambda: cached[1]
    box: dict[str, int] = {}

    def _read():
        try:
            version = search.zotero_client.last_modified_version()
            if isinstance(version, int):
                box["version"] = version
        except Exception as e:
            _search_logger.debug(f"Library version read failed: {e}")

    thread = _threading.Thread(target=_read, daemon=True, name="zmcp-library-version")
    thread.start()

    def result() -> int | None:
        thread.join(1.0)
        version = box.get("version")
        _library_versions[group_id] = (_time.monotonic(), version)
        return version

    return result


def _stale_index_note(search, library_version: int | None, ctx=None) -> str | None:
    """One line when the library changed after the index's last update."""
    load = getattr(search, "_load_last_sync_version", None)
    if library_version is None or load is None:
        return None
    indexed = load()
    if not isinstance(indexed, int) or not indexed or library_version <= indexed:
        return None
    return (
        "Note: the library has changed since the index was last updated "
        f"(version {library_version}, index at {indexed}); "
        + _helpers._format_hint(
            ctx,
            "zotero_update_search_database adds the changes.",
            cli="`zotero-cli db update` adds the changes.",
        )
    )


#: How long the client-side advanced-search walk may run before it returns a
#: partial answer. Kept well under the Zotero API lock's 45s wait bound so a
#: broad search cannot cascade into "Zotero API busy" on every other tool
#: (#456), and far under the 300s MCP idle timeout it used to hit.
_ADVANCED_SCAN_BUDGET_SECONDS = 20

#: Ceilings for semantic_search(full_passage=True), per hit and for all hits
#: together. A passage is at most 1500 characters (chunk_size), so the per-hit
#: cap only bites on item-level records, whose stored text can be far longer;
#: the total keeps a large ``limit`` from returning whole papers.
_FULL_PASSAGE_MAX_CHARS = 1500
_FULL_PASSAGE_TOTAL_CHARS = 15000


def _server_side_filters(
    parsed_conditions: list[dict[str, str]], join_mode: str
) -> dict[str, str]:
    """Conditions the Zotero API can apply itself, as ``zot.items()`` kwargs.

    The client-side walk re-checks every condition regardless, so this is a
    pure narrowing of what has to be fetched — never a change of meaning. Two
    rules keep it that way, and both matter:

    Only ``join_mode="all"`` qualifies. Under ``any`` a server-side filter
    would drop items that another condition would have matched, turning an OR
    into an AND.

    Only ``itemType is <known type>`` and ``tag is <value>`` are pushed. The
    API compares these exactly while :mod:`search_semantics` compares
    case- and diacritic-insensitively, so ``itemType`` is canonicalised
    against the schema first and skipped when it does not resolve — a user
    who typed ``blogpost`` still gets the client-side match rather than an
    empty result. ``tag`` is passed through as typed, which is what Zotero's
    own tag filter does.
    """
    if join_mode != "all":
        return {}

    filters: dict[str, str] = {}
    for condition in parsed_conditions:
        if condition["operation"] != "is":
            continue
        field = condition["field"].lower()
        value = condition["value"]
        if field == "itemtype" and "itemType" not in filters:
            canonical = _canonical_item_type(value)
            if canonical:
                filters["itemType"] = canonical
        elif field in {"tag", "tags"} and "tag" not in filters:
            if value:
                filters["tag"] = value
    return filters


def _canonical_item_type(value: str) -> str | None:
    """Map a user-supplied item type to the schema's exact spelling.

    Returns None for anything the schema doesn't know, which is the signal not
    to filter server-side — the API would answer an unknown type with nothing
    at all, and a typo should not silently become "no results".
    """
    if not value:
        return None
    try:
        from zotero_mcp import schema as _schema

        known = _schema.get_table().get("itemTypes", {})
    except Exception:  # schema unavailable — decline to filter
        return None
    if value in known:
        return value
    lowered = value.lower()
    for name in known:
        if name.lower() == lowered:
            return name
    return None


_FALLBACK_TAG_OR = re.compile(r"\s+OR\s+|\|\|")


def _fallback_filters_active(item_type: str | None, tag: list[str]) -> bool:
    """Whether the caller narrowed the search beyond the default."""
    return bool(tag) or (item_type or "-attachment") != "-attachment"


def _filter_fallback_items(
    items: list[dict], item_type: str | None, tag: list[str]
) -> list[dict] | None:
    """Keep the semantic-fallback items that satisfy the caller's `tag` and
    `item_type` filters, which the semantic index itself cannot apply.

    The text searches hand both filters to the backend; the semantic fallback
    did not, so `tag='a'` returned untagged items. The syntax is the one
    those searches accept: tag entries are ANDed, ` OR ` / `||` disjoins within
    an entry and a leading `-` excludes; `item_type` is a type name, `-type`
    or `a || b`. Returns None when a filter cannot be honoured here (a `*` or
    `%` wildcard in a tag), so the caller skips the fallback rather than show
    items that may not match.
    """
    if any("*" in t or "%" in t for t in tag):
        return None

    def _tags(item: dict) -> set[str]:
        data = item.get("data", item)
        return {
            _semantics.normalize(str(t.get("tag", "")).strip())
            for t in (data.get("tags") or [])
            if isinstance(t, dict)
        }

    def _tag_ok(item: dict) -> bool:
        have = _tags(item)
        for entry in tag:
            hit = False
            for term in (t.strip() for t in _FALLBACK_TAG_OR.split(entry)):
                excluded = term.startswith("-")
                name = _semantics.normalize((term[1:] if excluded else term).strip())
                if not name:
                    continue
                if excluded != (name in have):
                    hit = True
                    break
            if not hit:
                return False
        return True

    def _type_ok(item: dict) -> bool:
        kind = str((item.get("data", item)).get("itemType", ""))
        wanted = (item_type or "-attachment").strip()
        for term in (t.strip() for t in wanted.split("||")):
            if not term:
                continue
            if term.startswith("-"):
                if kind == term[1:].strip():
                    return False
            elif kind == term:
                return True
        return all(t.strip().startswith("-") for t in wanted.split("||") if t.strip())

    return [i for i in items if _tag_ok(i) and _type_ok(i)]


def _is_note(item: dict) -> bool:
    """Whether *item* is a note — the one itemType whose *content* Zotero's
    quicksearch matches in `titleCreatorYear` mode, standing in for the
    title a note doesn't have."""
    return item.get("data", {}).get("itemType") == "note"


def _exclude_note_content_matches(items: list[dict], qmode: str) -> list[dict]:
    """Drop standalone notes from a `titleCreatorYear` result set.

    Notes have no title/creator/year field, so Zotero's own server-side
    quicksearch matches a note's *content* instead when it appears in
    `titleCreatorYear` results — the note's content stands in for its
    missing title. That contradicts the mode's own name/semantics and
    diverges from the #167 SQL backend's `search_items_sql`, whose
    titleCreatorYear query only ever inspects title/creator/date itemData
    rows a note doesn't have, so it never matches note content there.
    Filtering here brings the pyzotero path in line. `everything` mode is
    untouched — content matching is exactly what it's for.
    """
    if qmode != "titleCreatorYear":
        return items
    return [item for item in items if not _is_note(item)]


@with_zotero_api_lock
def _search_with_variants(zot, query: str, qmode: str, limit: int,
                          item_type: str = "-attachment",
                          tag: list[str] | None = None,
                          cascade_start: float | None = None,
                          cascade_timeout: float | None = None) -> list:
    """Search using multiple query variants, deduplicate by key.

    Generates ASCII, dash-to-space, and umlaut-expanded variants of the query
    and searches for each one.  Results are deduplicated by item key.

    All params (including item_type and tag) are explicitly set on every
    add_parameters call to avoid stale accumulated params in pyzotero.

    If cascade_start and cascade_timeout are provided, checks the budget
    before each API call and bails out if exceeded.
    """
    variants = _utils._generate_search_variants(query)
    _search_logger.debug(f"[SEARCH] query='{query}' variants={variants}")

    all_items: list[dict] = []
    seen_keys: set[str] = set()
    kept = 0  # unique items that survive the note filter
    failure: Exception | None = None
    for variant in variants:
        # Check cascade timeout before each API call
        if cascade_start is not None and cascade_timeout is not None:
            if _time.monotonic() - cascade_start > cascade_timeout:
                _search_logger.debug("[SEARCH] Cascade timeout reached, skipping remaining variants")
                break

        params: dict = {
            "q": variant, "qmode": qmode, "limit": limit, "itemType": item_type,
        }
        if tag:
            params["tag"] = tag
        # Page past child notes in titleCreatorYear mode (#542): the server
        # matches a note's content there, and the filter below drops those
        # notes, so one page can spend the whole limit on nothing. /items/top
        # is no substitute: the Web API answers with the matching child's
        # parent, and the local API returns child notes from /top anyway.
        # 'everything' keeps its notes, so one page is the whole answer.
        start = 0
        t0 = _time.monotonic()
        pages = 0
        while True:
            zot.add_parameters(**({**params, "start": start} if start else params))
            try:
                batch = zot.items()
            except Exception as e:
                _search_logger.debug(f"[SEARCH] variant='{variant}' failed: {e}")
                failure = e
                break  # Skip failed variant, try next
            pages += 1
            for item in batch:
                key = item.get("key", "")
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    all_items.append(item)
                    if not _is_note(item):
                        kept += 1
            if len(batch) < limit:
                break  # short page: the server is out of matches
            if qmode != "titleCreatorYear" or kept >= limit:
                break
            if cascade_start is not None and cascade_timeout is not None:
                if _time.monotonic() - cascade_start > cascade_timeout:
                    _search_logger.debug("[SEARCH] Cascade timeout reached, skipping remaining variants")
                    break
            start += limit
        elapsed = _time.monotonic() - t0
        _search_logger.debug(
            f"[SEARCH] variant='{variant}' qmode={qmode}: {pages} page(s), {kept} kept, in {elapsed:.2f}s"
        )

    # A word inside a PDF comes back as the matching attachment, which the
    # default itemType '-attachment' filters out: fetch those hits separately
    # and keep their parents, while the limit has room for them.
    if qmode == "everything" and item_type != "attachment":
        for variant in variants:
            room = limit - len(all_items)  # notes count here: 'everything' keeps them
            if room <= 0:
                break
            if cascade_start is not None and cascade_timeout is not None:
                if _time.monotonic() - cascade_start > cascade_timeout:
                    break
            try:
                parents = _helpers.fulltext_hit_parents(zot, variant, item_type, tag, room, seen_keys)
            except Exception as e:
                _search_logger.debug(f"[SEARCH] full-text hits for variant='{variant}' failed: {e}")
                failure = e
                continue
            for item in parents:
                seen_keys.add(item["key"])
                all_items.append(item)

    results = _exclude_note_content_matches(all_items, qmode)
    if failure is not None and not results:
        # A failed request is not an empty result: reporting "no items" here
        # would send the caller down the fallback cascade, or away, for a
        # library that was never actually searched. Checked after the note
        # filter, which can empty a page that looked like matches.
        raise failure
    return results


class GlobalSearchUnsupported(Exception):
    """A global search hit a query shape the SQLite backend cannot express.

    Raised instead of returning results because the usual recovery — fall
    back to `_search_with_variants` — searches one library, and answering a
    narrower question than the caller asked, without saying so, is the one
    outcome worse than an error (#163).
    """


def _search_items_via_backend(zot, query: str, qmode: str, limit: int,
                              item_type: str = "-attachment",
                              tag: list[str] | None = None,
                              cascade_start: float | None = None,
                              cascade_timeout: float | None = None,
                              group_id: int | None = PERSONAL_LIBRARY_GROUP_ID) -> list:
    """Try the #167 SQLite metadata backend first; fall back to the
    pyzotero-based `_search_with_variants` on any unsupported condition or
    error. Mirrors `_search_with_variants`'s signature and return shape so
    every call site in the fallback cascade can swap it in unchanged.

    `group_id` is the library scope: a groupID, 0 for the personal library,
    or None for every library (#163). The global case has no pyzotero
    fallback available, so an unsupported query raises
    `GlobalSearchUnsupported` rather than quietly narrowing to one library.
    """
    if _utils.get_search_backend() == "sqlite":
        try:
            reader = get_local_zotero_reader()
            if reader is not None:
                try:
                    result = reader.search_items_sql(
                        query, qmode=qmode, item_type=item_type, tag=tag,
                        limit=limit, group_id=group_id,
                    )
                finally:
                    reader.close()
                if result is not None:
                    return result
        except Exception as e:
            if group_id is None:
                raise
            _search_logger.debug(f"[SEARCH] sqlite backend failed, falling back: {e}")
    if group_id is None:
        raise GlobalSearchUnsupported(
            "Global search could not be served by the SQLite backend. This "
            "happens for query shapes it cannot express — a wildcard tag "
            "filter, or a boolean itemType expression like 'book || "
            "journalArticle'. Simplify the query, or search one library at a "
            "time with zotero_switch_library, which can use the API path."
        )
    return _search_with_variants(zot, query, qmode, limit, item_type=item_type, tag=tag,
                                 cascade_start=cascade_start, cascade_timeout=cascade_timeout)


@mcp.tool(
    name="zotero_search_items",
    description=(
        "Keyword search of item metadata: substring match on title, creators "
        "and year (qmode='everything' adds abstracts). Keep queries short, "
        "like 'Brewer 2011' or a surname: every extra word narrows the match. "
        "For topics or concepts use zotero_semantic_search. If nothing "
        "matches it retries simpler queries, then semantic search, and says "
        "so. tag: conditions that are ANDed; within one, ' OR ' alternates "
        "and a leading '-' excludes, e.g. ['methods OR methodology', "
        "'-draft']. Omit query to list items by tag alone (zotero_get_tags "
        "lists the names). item_type: '-attachment' (default) excludes "
        "attachments, or e.g. 'journalArticle'. limit: default 10. "
        "collection_key: search one collection (no retries); "
        "include_subcollections adds its subcollections. "
        "search_all_libraries=True searches every library and labels each "
        "result; needs a query, not with collection_key."
    )
)
@with_zotero_api_lock
def search_items(
    query: str = "",
    qmode: Literal["titleCreatorYear", "everything"] = "titleCreatorYear",
    item_type: str = "-attachment",  # Exclude attachments by default
    limit: int | str | None = 10,
    tag: list[str] | list[dict] | str | None = None,
    collection_key: str | None = None,
    include_subcollections: bool = False,
    search_all_libraries: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Search for items in your Zotero library.

    Args:
        query: Search query string. May be empty when ``tag`` is given, which
            lists the items carrying those tags (the former
            ``zotero_search_by_tag``, now :func:`search_by_tag`).
        qmode: Query mode (titleCreatorYear or everything)
        item_type: Type of items to search for. Use "-attachment" to exclude attachments.
        limit: Maximum number of results to return
        tag: Tag filter. Accepts ["tagA", "tagB"] (preferred), a bare string
            "tagA", a JSON-string list '["tagA", "tagB"]', or the dict-shape
            [{"tag": "tagA"}] sometimes emitted by clients that confuse the
            filter form with Zotero's stored-tag form. All are normalized
            internally to the list[str] form pyzotero expects.
        collection_key: Optional collection key to scope the search to a specific collection.
            When provided, bypasses the fallback cascade and searches the collection directly.
        include_subcollections: Also search collections nested beneath
            collection_key. Ignored when collection_key is not given. Defaults
            to False, matching Zotero's own "Search subcollections" checkbox.
        search_all_libraries: Search every accessible library at once instead
            of the active one (#163). Requires the SQLite backend; each result
            is labelled with the library it came from. Cannot be combined with
            collection_key, which names a collection inside one library.
        ctx: MCP context

    Returns:
        Markdown-formatted search results
    """
    try:
        if not query.strip():
            if not _helpers._normalize_tag_filter(tag):
                return "Error: Search query cannot be empty. Pass query, tag, or both."
            if search_all_libraries:
                return (
                    "Error: search_all_libraries needs a query. To list items by "
                    "tag alone, search one library at a time."
                )
            return search_by_tag(
                tag=tag, item_type=item_type, limit=limit,
                collection_key=collection_key,
                include_subcollections=include_subcollections, ctx=ctx,
            )

        if search_all_libraries:
            if gate_error := _helpers.global_search_error():
                return gate_error
            if collection_key:
                return (
                    "Error: collection_key cannot be combined with "
                    "search_all_libraries. A collection belongs to exactly one "
                    "library, so scoping a global search to one is not a "
                    "meaningful request. Drop collection_key to search every "
                    "library, or drop search_all_libraries and switch to the "
                    "collection's library with zotero_switch_library."
                )

        # One scope for the whole call — the initial query and every fallback
        # strategy below. None means "every library"; resolving it once is
        # what stops a retry silently reverting to the active library.
        scope_group_id = None if search_all_libraries else _client.get_active_group_id()

        # Normalize tag across every wire shape clients produce (#237).
        tag = _helpers._normalize_tag_filter(tag)

        tag_condition_str = ""
        if tag:
            tag_condition_str = f" with tags: '{', '.join(tag)}'"

        semantic_skipped = False
        ctx.info(f"Searching Zotero for '{query}'{tag_condition_str}")
        backend = _library.get_library_backend()
        # Constructing the client makes no request — only calling it does — so
        # the cascade below still has one to fall back to.
        zot = _client.get_zotero_client()

        limit = _helpers._normalize_limit(limit, default=10)

        if collection_key:
            # Collection-scoped search — query the collection directly, no
            # cascade needed. Both the existence check and the scoped query go
            # through the backend: asking the HTTP API whether a collection
            # exists made this branch answer "Collection not found" for a
            # collection sitting in the database, whenever Zotero was closed.
            if backend.get_collection(collection_key) is None:
                return f"Collection not found: '{collection_key}'. Use zotero_get_collections or zotero_search_collections to find valid collection keys."
            items = backend.search_items(
                query, qmode=qmode, item_type=item_type, tag=tag, limit=limit,
                collection_keys=[collection_key],
                include_subcollections=include_subcollections,
            )
            # Ahead of the slice, so a dropped note never costs a result slot
            # that a real match could have filled.
            items = _exclude_note_content_matches(items, qmode)
            items = items[:limit]
            fallback_strategy = None
        else:
            # --- Initial search with variant generation ---
            _cascade_start = _time.monotonic()
            items = _search_items_via_backend(zot, query, qmode, limit,
                                              item_type=item_type, tag=tag,
                                              cascade_start=_cascade_start,
                                              cascade_timeout=CASCADE_TIMEOUT,
                                              group_id=scope_group_id)
            _search_logger.debug(f"[CASCADE] initial: {len(items)} results in {_time.monotonic() - _cascade_start:.2f}s")

            # --- Fallback cascade (only if initial search returned nothing) ---
            fallback_strategy = None
            _timed_out = False

            def _check_cascade_timeout():
                nonlocal _timed_out
                if _time.monotonic() - _cascade_start > CASCADE_TIMEOUT:
                    _timed_out = True
                    _search_logger.debug("[CASCADE] Timeout — stopping cascade")
                    ctx.info("Search took too long — returning best results found so far")
                return _timed_out

            if not items and query.strip():
                ctx.info("No results with original query, trying fallback strategies...")
                words = query.strip().split()

                # Strategy 1: Simplify to author + year (P2 fix)
                if not _check_cascade_timeout() and not items and len(words) > 2:
                    # Extract year-like token (4 digits between 1800-2099)
                    year_token = next((w for w in words if re.match(r'^(1[89]\d{2}|20\d{2})$', w)), None)
                    # Extract author (first non-numeric word)
                    author_token = next((w for w in words if not re.match(r'^\d+$', w)), None)

                    if author_token and year_token:
                        simple_query = f"{author_token} {year_token}"
                    elif author_token:
                        simple_query = author_token
                    else:
                        simple_query = words[0]

                    t0 = _time.monotonic()
                    ctx.info(f"Retry with simplified query: '{simple_query}'")
                    items = _search_items_via_backend(zot, simple_query, qmode, limit,
                                                      item_type=item_type, tag=tag,
                                                      cascade_start=_cascade_start,
                                                      cascade_timeout=CASCADE_TIMEOUT,
                                                      group_id=scope_group_id)
                    _search_logger.debug(f"[CASCADE] strategy 1 (author+year): {len(items)} results in {_time.monotonic() - t0:.2f}s")
                    if items:
                        fallback_strategy = f"simplified to '{simple_query}'"

                # Strategy 2: Author surname only (first non-numeric word)
                if not _check_cascade_timeout() and not items and len(words) >= 2:
                    author_only = next((w for w in words if not re.match(r'^\d+$', w)), words[0])
                    t0 = _time.monotonic()
                    ctx.info(f"Retry with author only: '{author_only}'")
                    items = _search_items_via_backend(zot, author_only, qmode, limit,
                                                      item_type=item_type, tag=tag,
                                                      cascade_start=_cascade_start,
                                                      cascade_timeout=CASCADE_TIMEOUT,
                                                      group_id=scope_group_id)
                    _search_logger.debug(f"[CASCADE] strategy 2 (author only): {len(items)} results in {_time.monotonic() - t0:.2f}s")
                    if items:
                        fallback_strategy = f"author only '{author_only}'"

                # Strategy 3: qmode="everything" (searches full text on Zotero's side)
                # Safe — no tokens consumed, only metadata returned
                if not _check_cascade_timeout() and not items and qmode != "everything":
                    t0 = _time.monotonic()
                    ctx.info(f"Retry with qmode='everything': '{query}'")
                    items = _search_items_via_backend(zot, query, "everything", limit,
                                                      item_type=item_type, tag=tag,
                                                      cascade_start=_cascade_start,
                                                      cascade_timeout=CASCADE_TIMEOUT,
                                                      group_id=scope_group_id)
                    _search_logger.debug(f"[CASCADE] strategy 3 (everything): {len(items)} results in {_time.monotonic() - t0:.2f}s")
                    if items:
                        fallback_strategy = "full-text search"

                # Strategy 4: Semantic search (if database exists)
                if not _check_cascade_timeout() and not items:
                    try:
                        config_path = Path.home() / ".config" / "zotero-mcp" / "config.json"
                        if config_path.exists() and _serverless.ENABLED:
                            # zotero-cli is a new process for every command, so
                            # this step would load the embedding model, about
                            # 11 s, each time a keyword search misses (#796).
                            # The server pays that once and keeps the model.
                            semantic_skipped = True
                        elif config_path.exists():
                            from zotero_mcp.semantic_search import create_semantic_search
                            ctx.info(f"Retry with semantic search: '{query}'")
                            t0 = _time.monotonic()
                            sem_search = create_semantic_search(str(config_path))
                            _search_logger.debug(f"[CASCADE] semantic init: {_time.monotonic() - t0:.2f}s")
                            t0 = _time.monotonic()
                            # The semantic index spans every library, so the
                            # fallback has to be given this call's own scope
                            # (#163) — otherwise a single-library search ends
                            # by surfacing a group-library hit, and a global
                            # one narrows to the active library on its last
                            # step. `scope_group_id` is already either.
                            # The index cannot filter by tag or item type, so
                            # when either is set it is applied to the hits
                            # below; over-fetch so the limit survives it.
                            sem_limit = limit or 10
                            filtered_fallback = _fallback_filters_active(item_type, tag)
                            if filtered_fallback:
                                sem_limit = min(max(sem_limit * 5, 50), 200)
                            sem_results = sem_search.search(
                                query=query, limit=sem_limit, group_id=scope_group_id
                            )
                            _search_logger.debug(f"[CASCADE] semantic query: {_time.monotonic() - t0:.2f}s")
                            if sem_results and sem_results.get("results"):
                                seen_keys: set[str] = set()
                                for sr in sem_results["results"]:
                                    zot_item = sr.get("zotero_item", {})
                                    key = sr.get("item_key", zot_item.get("key", ""))
                                    if key and key not in seen_keys:
                                        seen_keys.add(key)
                                        if "key" not in zot_item:
                                            zot_item["key"] = key
                                        items.append(zot_item)
                                if filtered_fallback:
                                    # None: a filter we cannot evaluate here,
                                    # so show nothing rather than unfiltered hits.
                                    items = _filter_fallback_items(items, item_type, tag) or []
                                items = items[: limit or 10]
                                if items:
                                    fallback_strategy = "semantic search"
                    except Exception as e:
                        _search_logger.debug(f"[CASCADE] semantic failed: {e}")
                        ctx.info(f"Semantic search fallback failed: {e}")

            _search_logger.debug(f"[CASCADE] total: {_time.monotonic() - _cascade_start:.2f}s, fallback={fallback_strategy}")

        # --- No results after all strategies ---
        if not items:
            hint = (
                ". Semantic search was not tried; run it with "
                "`zotero-cli search --mode semantic`."
                if semantic_skipped else ""
            )
            return f"No items found matching query: '{query}'{tag_condition_str}{hint}"

        # --- Format results as markdown ---
        output = [f"# Search Results for '{query}'", f"{tag_condition_str}", ""]
        if search_all_libraries:
            output.insert(1, "*Scope: all accessible libraries.*")

        for i, item in enumerate(items, 1):
            output.extend(
                _utils.format_item_result(item, index=i, show_library=search_all_libraries)
            )

        # Prepend fallback verification note (AFTER output is built)
        if fallback_strategy:
            if fallback_strategy == "semantic search":
                note_text = (
                    f"*Note: Original search for '{query}' returned no results. "
                    f"The following {len(items)} item(s) are semantically related papers found "
                    f"via AI-powered search — they may be ABOUT the same topic but may NOT be "
                    f"the exact paper you're looking for. The target paper may not be in your "
                    f"library. Verify carefully by checking title, authors, and journal.*"
                )
            else:
                note_text = (
                    f"*Note: Original search for '{query}' returned no results. "
                    f"Found {len(items)} item(s) via {fallback_strategy} — verify the correct one "
                    f"by checking title, authors, journal, and year match your original query.*"
                )
            # Below the header block (title, scope, tag filter and its blank
            # line), not wedged between the title and the filter line.
            note_at = 3 + (1 if search_all_libraries else 0)
            output[note_at:note_at] = [note_text, ""]

        return _helpers._prepend_size_warning("\n".join(output))

    except GlobalSearchUnsupported as e:
        ctx.error(str(e))
        return f"Error: {e}"
    except Exception as e:
        ctx.error(f"Error searching Zotero: {str(e)}")
        raise ToolError(f"Error searching Zotero: {str(e)}") from e

@mcp.tool(
    name="zotero_search_by_tag",
    description=(
        "Deprecated (removed in 0.17): use zotero_search_items(tag=...) "
        "without a query. Lists items matching tag conditions, ANDed; ' OR ' "
        "alternates and a leading '-' excludes."
    )
)
@with_zotero_api_lock
def search_by_tag(
    tag: list[str] | list[dict] | str,
    item_type: str = "-attachment",
    limit: int | str | None = 10,
    collection_key: str | None = None,
    include_subcollections: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Search for items in your Zotero library by tag.
    Conditions are ANDed, each term supports disjunction (`OR`) and exclusion (`-`).

    Args:
        tag: List of tag conditions. Items are returned only if they satisfy
            ALL conditions in the list. Each tag condition can be expressed
            in two ways:
                As alternatives: tag1 OR tag2 (matches items with either tag1 OR tag2)
                As exclusions: -tag (matches items that do NOT have this tag)
            For example, a tag field with ["research OR important", "-draft"] would
            return items that:
                Have either "research" OR "important" tags, AND
                Do NOT have the "draft" tag
        item_type: Type of items to search for. Use "-attachment" to exclude attachments.
        limit: Maximum number of results to return
        collection_key: Optional collection key to scope the search to a specific collection
        include_subcollections: Also search collections nested beneath
            collection_key. Ignored when collection_key is not given.
        ctx: MCP context

    Returns:
        Markdown-formatted search results
    """
    try:
        # Normalize tag across every wire shape clients produce (#237).
        tag = _helpers._normalize_tag_filter(tag)
        if not tag:
            return "Error: Tag cannot be empty"

        ctx.info(f"Searching Zotero for tag '{tag}'")
        backend = _library.get_library_backend()

        limit = _helpers._normalize_limit(limit, default=10)

        # Search library-wide or scoped to a collection
        if collection_key:
            if backend.get_collection(collection_key) is None:
                return f"Collection not found: '{collection_key}'. Use zotero_get_collections or zotero_search_collections to find valid collection keys."
            # Scope goes down into the query rather than filtering a
            # separately-limited result set, so `limit` still means "this
            # many matches in this collection" and the tag DSL (`a OR b`,
            # `-c`) stays evaluated in exactly one place per backend.
            results = backend.search_items(
                "", item_type=item_type, tag=tag, limit=limit,
                collection_keys=[collection_key],
                include_subcollections=include_subcollections,
            )
        else:
            results = backend.search_items(
                "", item_type=item_type, tag=tag, limit=limit
            )

        if not results:
            if collection_key:
                # Name the scope that was applied. The bare message read as
                # "this tag matches nothing", which invites a retry without
                # collection_key — a library-wide search whose results look
                # like scoped ones (#418).
                return (
                    f"No items found with tag: '{tag}' in collection {collection_key}. "
                    f"The collection was searched and no item in it carries that tag. "
                    f"Items elsewhere in the library may still carry it; re-running "
                    f"without collection_key searches the whole library, not this collection."
                )
            return f"No items found with tag: '{tag}'"

        # Format results as markdown. State the scope in both directions, so a
        # library-wide result is never mistaken for a collection-scoped one.
        scope = (
            f" in Collection {collection_key}" if collection_key
            else " (entire library — no collection scope applied)"
        )
        output = [f"# Search Results for Tag: '{tag}'{scope}", ""]

        for i, item in enumerate(results, 1):
            output.extend(_utils.format_item_result(item, index=i))

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error searching Zotero: {str(e)}")
        raise ToolError(f"Error searching Zotero: {str(e)}") from e


@mcp.tool(
    name="zotero_search_by_citation_key",
    description=(
        "Find the one item with this BetterBibTeX citation key (exact, "
        "case-sensitive), e.g. 'smith2024'. Checks Zotero's citationKey "
        "field, then 'Citation Key:' lines in Extra. For partial keys or free "
        "text use zotero_search_items."
    )
)
@with_zotero_api_lock
def search_by_citation_key(
    citekey: str,
    *,
    ctx: Context
) -> str:
    """
    Look up a Zotero item by its BetterBibTeX citation key.

    Args:
        citekey: The BetterBibTeX citation key to search for (e.g., 'Smith2024')
        ctx: MCP context

    Returns:
        Formatted item details or error message
    """
    try:
        if not citekey.strip():
            return "Error: Citation key cannot be empty"

        citekey = citekey.strip()
        ctx.info(f"Looking up citation key: {citekey}")

        # The BetterBibTeX ``item.search`` JSON-RPC call was removed in #293 —
        # that BBT method does not exist in current versions (always returned
        # -32601 Method not found) and the handler fell through to the same
        # Extra-field search anyway, so the BBT branch only added noise.
        #
        # The SQLite backend matches Zotero 7's real ``citationKey`` field
        # exactly. The API backend still has to rank a substring search and
        # verify the top 25 candidates, since there is nothing to query
        # server-side — which is why a key outside that window used to be
        # reported as missing.
        item = _library.get_library_backend().find_by_citation_key(citekey)
        if item is not None:
            return _helpers._format_citekey_result(item, citekey)

        return f"No item found with citation key: '{citekey}'"

    except Exception as e:
        ctx.error(f"Error looking up citation key: {str(e)}")
        return f"Error looking up citation key: {str(e)}"


# Names advanced_search accepts beyond the per-item-type field names in the
# schema: the aliases both backends resolve, `year`, and the item-level keys an
# API item carries.
_EXTRA_CONDITION_FIELDS = frozenset(
    {"year", "key", "version", "parentItem", "dateAdded", "dateModified", "itemType"}
)


def _known_condition_fields() -> set[str]:
    """Every field name a condition can meaningfully name, or an empty set when
    the field schema is unavailable (nothing is then rejected)."""
    from zotero_mcp import schema as _schema

    try:
        table = _schema.get_table()["itemTypes"]
    except Exception:
        return set()
    names: set[str] = set()
    for fields in table.values():
        for actual, base in fields.items():
            names.add(actual)
            names.add(base)
    if not names:
        return set()
    return names | _EXTRA_CONDITION_FIELDS | set(_semantics.FIELD_ALIASES)


def _unknown_condition_field_error(
    field: str, index: int, valid_operations: set[str]
) -> str | None:
    """An error naming close matches when `field` is not a field any backend
    can match on, else None. Without it a typo ("titel") is a valid-looking
    condition that matches nothing, and the tool answers "No items found"."""
    known = _known_condition_fields()
    if not known or field in known or field.lower() in _semantics.FIELD_ALIASES:
        return None
    import difflib

    by_lower = {name.lower(): name for name in sorted(known)}
    close: list[str] = []
    for lowered in difflib.get_close_matches(field.lower(), list(by_lower), n=3, cutoff=0.6):
        if by_lower[lowered] not in close:
            close.append(by_lower[lowered])
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    return (
        f"Error: Unknown field '{field}' in condition {index}.{hint} "
        "Field names are Zotero field names and case-sensitive (title, date, "
        "itemType, dateAdded, dateModified, publicationTitle, abstractNote, "
        "extra, publisher, ...); the aliases creator, tag, collection and year "
        "match in any case. "
        f"Supported operations: {', '.join(sorted(valid_operations))}"
    )


@mcp.tool(
    name="zotero_advanced_search",
    description=(
        "Search with structured field conditions, for what "
        "zotero_search_items cannot express: date ranges, item types, matches "
        "on one field. conditions: a list of {field, operation, value}. "
        "Fields include title, creator, date, dateAdded, dateModified, tag, "
        "itemType, publicationTitle, abstractNote, collection. Operations: "
        "is, isNot, contains, doesNotContain, beginsWith, endsWith, "
        "isGreaterThan, isLessThan, isBefore, isAfter. Dates are ISO; 'added "
        "in the last 30 days' is dateAdded isAfter <that date>. join_mode: "
        "'all' (AND, default) or 'any' (OR). sort_by: a field such as "
        "dateAdded or title; sort_direction: 'asc' (default) or 'desc'. "
        "limit: default 50, max 500. include_subcollections=True makes "
        "collection is/isNot match the whole subtree. "
        "search_all_libraries=True searches every library (no collection "
        "conditions). Example: conditions=[{'field': 'itemType', 'operation': "
        "'is', 'value': 'preprint'}, {'field': 'dateAdded', 'operation': "
        "'isAfter', 'value': '2026-03-22'}]."
    )
)
@with_zotero_api_lock
def advanced_search(
    conditions: list[dict[str, str]] | dict[str, str] | str,
    join_mode: Literal["all", "any"] = "all",
    sort_by: str | None = None,
    sort_direction: Literal["asc", "desc"] = "asc",
    limit: int | str = 50,
    include_subcollections: bool = False,
    search_all_libraries: bool = False,
    *,
    ctx: Context
) -> str:
    """
    Perform an advanced search with multiple criteria.

    Args:
        conditions: List of search condition dictionaries, each containing:
                   - field: The field to search (title, creator, date, tag, etc.)
                   - operation: The operation to perform (is, isNot, contains, etc.)
                   - value: The value to search for
        join_mode: Whether all conditions must match ("all") or any condition can match ("any")
        sort_by: Field to sort by (dateAdded, dateModified, title, creator, etc.)
        sort_direction: Direction to sort (asc or desc)
        limit: Maximum number of results to return
        include_subcollections: Make a `collection` condition match items filed
            anywhere in that collection's subtree rather than in it directly.
            Applies to the `is` and `isNot` operations, which are the
            membership questions; other operators keep comparing keys as
            before. Defaults to False, matching Zotero's own "Search
            subcollections" checkbox.
        search_all_libraries: Search every accessible library at once instead
            of the active one (#163). Requires the SQLite backend; each result
            is labelled with its source library. A `collection` condition is
            rejected in this mode — collection keys are per-library — while
            `tag` conditions work, since Zotero stores tags in one
            database-wide table shared by every library.
        ctx: MCP context

    Returns:
        Markdown-formatted search results
    """
    try:
        # `| str` on the annotation is load-bearing, not documentation. Pydantic
        # validates against the published schema before this body runs, so with
        # `list[dict[str, str]]` alone a client that stringifies untyped
        # arguments was rejected at the boundary and this branch was dead code
        # — while the tool's own description promised "also accepts a JSON
        # string". Same failure as #459's `rect`, found by sweeping every tool
        # for list/dict params without string tolerance.
        if isinstance(conditions, str):
            try:
                conditions = json.loads(conditions)
            except json.JSONDecodeError as parse_error:
                return (
                    "Error: conditions must be valid JSON when provided as a string "
                    f"({parse_error})"
                )

        # One condition sent as a bare object, rather than a list of one, is
        # a shape models produce often. Without `dict` on the annotation it was
        # a raw pydantic list_type error at the boundary, and as a JSON string
        # it reached here as "No search conditions provided".
        if isinstance(conditions, dict) and conditions:
            conditions = [conditions]

        if not isinstance(conditions, list) or not conditions:
            return "Error: No search conditions provided"

        if join_mode not in {"all", "any"}:
            return "Error: join_mode must be either 'all' or 'any'"

        limit = _helpers._normalize_limit(limit, default=50, max_val=500)

        ctx.info(f"Performing advanced search with {len(conditions)} conditions")
        zot = _client.get_zotero_client()

        valid_operations = {
            "is",
            "isNot",
            "contains",
            "doesNotContain",
            "beginsWith",
            "endsWith",
            "isGreaterThan",
            "isLessThan",
            "isBefore",
            "isAfter",
        }

        parsed_conditions: list[dict[str, str]] = []
        for i, condition in enumerate(conditions, 1):
            if not isinstance(condition, dict):
                return f"Error: Condition {i} must be an object"
            if "field" not in condition or "operation" not in condition or "value" not in condition:
                return (
                    f"Error: Condition {i} is missing required fields "
                    "(field, operation, value)"
                )

            field = str(condition["field"]).strip()
            operation = str(condition["operation"]).strip()
            value = str(condition["value"]).strip()

            if operation not in valid_operations:
                return (
                    f"Error: Unsupported operation '{operation}' in condition {i}. "
                    f"Supported: {', '.join(sorted(valid_operations))}"
                )
            if not field:
                return f"Error: Condition {i} has an empty field"
            if (unknown := _unknown_condition_field_error(field, i, valid_operations)):
                return unknown

            parsed_conditions.append(
                {"field": field, "operation": operation, "value": value}
            )

        if search_all_libraries:
            if gate_error := _helpers.global_search_error():
                return gate_error
            if any(
                c["field"].lower() in ("collection", "collections")
                for c in parsed_conditions
            ):
                return (
                    "Error: a `collection` condition cannot be combined with "
                    "search_all_libraries. A collection belongs to exactly one "
                    "library (Zotero keys collections per library), so a global "
                    "search scoped to one is not a meaningful request. Drop the "
                    "condition, or drop search_all_libraries and switch to that "
                    "collection's library with zotero_switch_library. Tag "
                    "conditions are unaffected — tags are shared across "
                    "libraries and search globally as expected."
                )
            if include_subcollections:
                return (
                    "Error: include_subcollections cannot be combined with "
                    "search_all_libraries, for the same reason a `collection` "
                    "condition cannot — a collection subtree lives inside one "
                    "library."
                )

        # With subcollections requested, a `collection` condition stops being a
        # per-value comparison and becomes set membership: the item matches if
        # any collection it is filed in lies anywhere in the requested subtree.
        # Expanding the *condition value* once here costs one API round-trip
        # for the whole search, where expanding per item would cost one each.
        collection_scopes: dict[str, set[str]] = {}
        if include_subcollections:
            _coll_values = {
                c["value"] for c in parsed_conditions
                if c["field"].lower() in {"collection", "collections"}
            }
            if _coll_values:
                # One fetch for the whole search, however many collection
                # conditions it carries.
                _all_collections = _utils._paginate(zot.collections)
                for _value in _coll_values:
                    collection_scopes[_value] = set(
                        _helpers.collection_descendants(_all_collections, _value)
                    )

        def _extract_values(
            data: dict[str, object],
            field: str,
            operation: str | None = None,
            meta: dict[str, object] | None = None,
        ) -> list[str]:
            field_lower = field.lower()

            def _typed(name: str) -> str:
                """`name` routed to the key THIS item's type actually uses.

                A case's title is ``caseName``, a statute's ``nameOfAct``, an
                email's ``subject``; a case's date is ``dateDecided``. Reading
                ``data["title"]`` finds nothing for those, so the condition
                silently never matched them (#570) — while the SQLite backend,
                which resolves through ``baseFieldMappingsCombined``, does
                match. The two backends have to agree, so both resolve.

                Falls back to the plain field when the schema is unavailable,
                as ``utils.item_display_title`` does for the same lookup.
                """
                item_type = str(data.get("itemType", "") or "")
                if not item_type:
                    return name
                try:
                    from zotero_mcp import schema as _schema

                    return _schema.resolve_field(item_type, name)
                except Exception:  # schema unavailable — use the plain field
                    return name

            if field_lower in {"author", "authors", "creator", "creators"}:
                creators = data.get("creators", []) or []
                values: list[str] = []
                for creator in creators:
                    if not isinstance(creator, dict):
                        continue
                    if creator.get("firstName") or creator.get("lastName"):
                        full_name = " ".join(
                            [
                                str(creator.get("firstName", "")).strip(),
                                str(creator.get("lastName", "")).strip(),
                            ]
                        ).strip()
                        if full_name:
                            values.append(full_name)
                    if creator.get("name"):
                        values.append(str(creator.get("name", "")).strip())
                return values

            if field_lower in {"tag", "tags"}:
                tags = data.get("tags", []) or []
                values = []
                for tag in tags:
                    if isinstance(tag, dict) and tag.get("tag"):
                        values.append(str(tag.get("tag", "")).strip())
                return values

            if field_lower in {"collection", "collections"}:
                # Membership lives in data["collections"] (a list of keys);
                # data["collection"] does not exist, so the generic branch
                # below used to extract [""] and no collection condition could
                # ever match (#418). Direct membership only, matching Zotero's
                # own "Collection is X" with subcollections not included.
                collections = data.get("collections", []) or []
                keys = [str(k).strip() for k in collections if str(k).strip()]
                # An item in no collection must still satisfy `isNot`, so fall
                # back to a single empty value rather than an empty list (which
                # _matches_condition rejects outright).
                return keys or [""]

            if field_lower == "date":
                display = str(data.get(_typed("date"), "") or "").strip()
                if operation in _semantics.RANGE_OPS:
                    # Never the display text, which is free-form (#551).
                    key = _semantics.date_range_key((meta or {}).get("parsedDate"), display)
                    return [key] if key else []
                # An item with no date satisfies no condition, as in SQL.
                return [display] if display else []

            if field_lower == "year":
                display = str(data.get(_typed("date"), "") or "").strip()
                if not display:
                    return []
                # The year of the ISO half, like SQL's SUBSTR(value, 1, 4);
                # the display text often does not start with it.
                key = _semantics.date_range_key((meta or {}).get("parsedDate"), display)
                return [key[:4]] if key else []

            source_field = _semantics.FIELD_ALIASES.get(field_lower, field)
            raw_value = data.get(_typed(source_field), "")
            if raw_value is None:
                return []
            return [str(raw_value).strip()]

        def _matches_condition(
            data: dict[str, object],
            condition: dict[str, str],
            meta: dict[str, object] | None = None,
        ) -> bool:
            operation = condition["operation"]
            values = _extract_values(data, condition["field"], operation, meta)
            target = condition["value"]

            # Subtree membership, when asked for. Only is/isNot are membership
            # questions; the string operators keep comparing raw keys, which is
            # what they did before and is unaffected by nesting.
            is_collection_field = condition["field"].lower() in {"collection", "collections"}
            scope = collection_scopes.get(target) if is_collection_field else None
            if scope is not None and operation in {"is", "isNot"}:
                in_subtree = bool(set(values) & scope)
                return in_subtree if operation == "is" else not in_subtree

            # Everything else: the comparison lives in search_semantics so the
            # SQLite backend evaluates the identical rules — see that module's
            # docstring for what went wrong when they were stated twice.
            return _semantics.matches(values, target, operation)

        # #167: try the SQLite metadata backend first — it replaces the
        # client-side paging loop below entirely when it can serve the
        # query. None means "unsupported/unavailable"; fall back.
        #
        # A subtree-scoped collection condition is one of the things it
        # cannot serve: `advanced_search_sql` compares collection keys
        # directly, with no notion of include_subcollections, so it would
        # quietly answer a narrower question than the caller asked. Keep
        # that on the client-side path until the SQL translator grows
        # subtree membership of its own.
        scope_group_id = None if search_all_libraries else _client.get_active_group_id()

        results = None
        # Every match, when that is known: the SQL backend counts them, the
        # client-side walk only knows if it read the whole library.
        total: int | None = None
        # The SQL backend ranks all matches itself and returns one page.
        sql_page = None
        if _utils.get_search_backend() == "sqlite" and not collection_scopes:
            try:
                reader = get_local_zotero_reader()
                if reader is not None:
                    try:
                        sql_page = reader.advanced_search_page(
                            parsed_conditions, join_mode=join_mode,
                            group_id=scope_group_id, sort_by=sort_by,
                            sort_direction=sort_direction, limit=limit,
                        )
                    finally:
                        reader.close()
                    if sql_page is not None:
                        results, total = sql_page.items, sql_page.total
            except Exception as e:
                if search_all_libraries:
                    raise
                _search_logger.debug(f"[ADVANCED SEARCH] sqlite backend failed, falling back: {e}")
                results, total, sql_page = None, None, None

        if results is None and search_all_libraries:
            # The client-side scan below pages ONE library. Falling into it
            # here would answer a narrower question than the caller asked
            # while presenting the result as global (#163).
            return (
                "Error: this query could not be served by the SQLite backend, "
                "and global search has no fallback — the client-side path "
                "searches a single library. One of the conditions uses a "
                "field or operator the SQL translator does not cover. Simplify "
                "the conditions, or search one library at a time with "
                "zotero_switch_library."
            )

        scan_warning: str | None = None
        if results is None:
            # Execute advanced search by iterating items and filtering
            # client-side. Three things bound that walk (#456). Without them a
            # single condition over a large library paged the *entire* library
            # 100 items at a time, holding the process-global Zotero API lock
            # the whole way: the call hit the client's 300s idle timeout and
            # every other tool queued behind it reported "Zotero API busy".
            #
            #  1. Conditions the Zotero API can evaluate itself are sent to it
            #     instead of being re-checked here, so the walk starts from a
            #     filtered set rather than from everything.
            #  2. With no sort requested, the walk stops as soon as it has
            #     `limit` matches -- the results are in library order either
            #     way, so nothing later in the library can displace them. A
            #     sort has to see every match before it can order them, so it
            #     does not get the early exit.
            #  3. Whatever is left is bounded by a deadline. Returning a
            #     partial answer that says it is partial beats returning
            #     nothing after five minutes.
            server_filters = _server_side_filters(parsed_conditions, join_mode)
            deadline = _time.monotonic() + _ADVANCED_SCAN_BUDGET_SECONDS
            can_stop_early = not sort_by

            results = []
            batch_size = 100
            start = 0
            while True:
                batch = zot.items(start=start, limit=batch_size, **server_filters)
                if not batch:
                    total = len(results)
                    break

                for item in batch:
                    data = item.get("data", {})
                    if data.get("itemType") in {"attachment", "note", "annotation"}:
                        continue

                    meta = item.get("meta") or {}
                    checks = [_matches_condition(data, c, meta) for c in parsed_conditions]
                    matched = all(checks) if join_mode == "all" else any(checks)
                    if matched:
                        results.append(item)

                if len(batch) < batch_size:
                    total = len(results)  # the walk reached the end
                    break
                if can_stop_early and len(results) >= limit:
                    break
                start += batch_size

                if _time.monotonic() > deadline:
                    scan_warning = (
                        f"Search stopped after {_ADVANCED_SCAN_BUDGET_SECONDS}s having "
                        f"examined {start} items; results below are partial. This "
                        f"backend filters client-side, so a broad condition over a "
                        f"large library has to read the library. Narrow the "
                        f"conditions, or use the SQLite backend (the default in "
                        f"local mode, unless ZOTERO_BACKEND=api) to evaluate the "
                        f"search in SQL instead."
                    )
                    break

        sort_warning: str | None = None
        not_sorted = (
            f"Requested sort by `{(sort_by or '').strip()}` was not applied: no result carries "
            f"that field. Results are in library order. Sortable fields include "
            f"dateAdded, dateModified, title, date, creator."
        )
        if sort_by and sql_page is not None:
            if not sql_page.sorted:
                sort_warning = not_sorted
        elif sort_by:
            sort_field = sort_by.strip()
            reverse = sort_direction == "desc"

            def _sort_key(item: dict[str, object]) -> str:
                data = item.get("data", {}) if isinstance(item, dict) else {}
                if sort_field in {"creator", "author"}:
                    return _utils.format_creators(data.get("creators", []))
                if sort_field in {"date", "year", "publicationDate"}:
                    # data["date"] is Zotero's *display* string ("October 1,
                    # 2016"), so sorting it lexically orders by month name.
                    # meta.parsedDate is the normalized ISO form the API
                    # computes for exactly this purpose.
                    meta = item.get("meta", {}) if isinstance(item, dict) else {}
                    parsed = str(meta.get("parsedDate", "") or "").strip()
                    if parsed:
                        return parsed
                    # No parsedDate (local API, sparse records): fall back to
                    # the first 4-digit year in the display string, which at
                    # least sorts by year instead of by month name.
                    match = re.search(r"\b(\d{4})\b", str(data.get("date", "")))
                    return match.group(1) if match else ""
                return str(data.get(sort_field, "")).lower()

            # A sort field absent from every result (misspelled, or simply not
            # present in this backend's item shape) used to sort every key to
            # "" and silently return library order as though it had been
            # honored. Say so instead (#418).
            if results and not any(_sort_key(item) for item in results):
                sort_warning = not_sorted
            else:
                results.sort(key=_sort_key, reverse=reverse)

        if not results:
            if scan_warning:
                # An empty result after a truncated scan is not the same claim
                # as an empty result after a complete one, and a caller that
                # cannot tell them apart will conclude the library has no such
                # items (#456).
                return (
                    "No items found matching the search criteria *in the portion "
                    f"of the library that was searched*.\n\n> **Note:** {scan_warning}"
                )
            return "No items found matching the search criteria."

        results = results[:limit]

        output = ["# Advanced Search Results", ""]
        # Say when the answer is a page of something larger. It used to read
        # "Found 50 items" for 13,000 matches cut to the limit.
        if total is not None and total > len(results):
            output.append(
                f"Found {total} items matching the search criteria; showing "
                f"{len(results)} (limit {limit}, max 500):"
            )
        elif total is None and len(results) >= limit:
            output.append(
                f"Showing the first {len(results)} items matching the search "
                f"criteria; there may be more (limit {limit}, max 500):"
            )
        else:
            output.append(f"Found {len(results)} items matching the search criteria:")
        output.append("")
        output.append("## Search Criteria")
        if search_all_libraries:
            output.append("Scope: all accessible libraries")
        output.append(f"Join mode: {join_mode.upper()}")
        for i, condition in enumerate(parsed_conditions, 1):
            output.append(
                f"{i}. {condition['field']} {condition['operation']} \"{condition['value']}\""
            )
        if sort_warning:
            output.append("")
            output.append(f"> **Note:** {sort_warning}")
        if scan_warning:
            output.append("")
            output.append(f"> **Note:** {scan_warning}")
        output.append("")
        output.append("## Results")

        for i, item in enumerate(results, 1):
            output.extend(
                _utils.format_item_result(item, index=i, show_library=search_all_libraries)
            )

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error in advanced search: {str(e)}")
        return f"Error in advanced search: {str(e)}"


@mcp.tool(
    name="zotero_semantic_search",
    description=(
        "Find papers by meaning, using embeddings: the best tool for topic "
        "questions ('papers about mindfulness-based therapy'). query: a topic "
        "or natural-language description. limit: default 10. full_passage=True "
        "returns the whole matched passage, not a short excerpt. filters: "
        "e.g. {'item_type': 'journalArticle'}; several entries in one dict are ANDed; "
        "keys item_type, "
        "item_key, citation_key, doi, publication, title, tags (has that "
        "tag), has_fulltext, date (Zotero's date text), date_added (ISO "
        "timestamp), creators (one 'Last, First' string, creators joined by semicolons, "
        "compared whole) and url, all read from current Zotero data, and "
        "section, page; combine with {'$and': [{...}, {...}]}; there is no "
        "year filter. Filters changed in 0.18 (tags is has-that-tag, keys in one dict are ANDed, unknown fields raise an error): see the CHANGELOG section 'Upgrading: search filters change in 0.18'. level: 'articles' (works on a topic) or 'passages' (where something is stated); default follows the "
        "chunking setting. Searches the active library; "
        "library_id picks another (0 or 'user', or a group ID), "
        "search_all_libraries=True searches every indexed library (not with "
        "library_id). Needs a built index: if results look empty or stale, "
        "check zotero_get_search_database_status and run "
        "zotero_update_search_database."
    )
)
@with_zotero_api_lock
def semantic_search(
    query: str,
    limit: int = 10,
    filters: dict[str, str] | str | None = None,
    library_id: int | str | None = None,
    search_all_libraries: bool = False,
    full_passage: bool = False,
    level: Literal["articles", "passages"] | None = None,
    *,
    ctx: Context
) -> str:
    """
    Perform semantic search over your Zotero library.

    Args:
        query: Search query text - can be concepts, topics, or natural language descriptions
        limit: Maximum number of results to return (default: 10)
        filters: Optional metadata filters as dict or JSON string. Example: {"item_type": "note"}
        library_id: Optional library scope — 0/"user" for the personal library
            or a groupID for a group library. Defaults to the active library.
        search_all_libraries: Search every indexed library at once (#163).
            Requires the SQLite backend; results are labelled with their
            source library. Mutually exclusive with library_id.
        full_passage: Return the whole matched passage instead of a short
            excerpt (default: False). On a passage-indexed library this is
            the complete chunk; otherwise the indexed text is capped at
            1500 characters. Hits share 15000 characters, at least 400 each.
        ctx: MCP context

    Returns:
        Markdown-formatted search results with similarity scores
    """
    try:
        if not query.strip():
            return "Error: Search query cannot be empty"

        try:
            explicit_group_id = _helpers._parse_library_id_param(library_id)
        except ValueError as e:
            return f"Error: {e}"

        if search_all_libraries:
            if explicit_group_id is not None:
                return (
                    "Error: library_id and search_all_libraries are mutually "
                    "exclusive — one scopes to a single library, the other "
                    "removes the scope. Pass whichever you meant, not both."
                )
            if gate_error := _helpers.global_search_error():
                return gate_error

        # Scope defaults to the active library, matching zotero_search_items
        # and zotero_advanced_search. None — searching every indexed library
        # — is now reached only by asking for it (#163).
        group_id = None if search_all_libraries else (
            explicit_group_id if explicit_group_id is not None
            else _client.get_active_group_id()
        )

        # Parse and validate filters parameter
        if filters is not None:
            # Handle JSON string input
            if isinstance(filters, str):
                try:
                    filters = json.loads(filters)
                    ctx.info(f"Parsed JSON string filters: {filters}")
                except json.JSONDecodeError as e:
                    return f"Error: Invalid JSON in filters parameter: {str(e)}"

            # Validate it's a dictionary
            if not isinstance(filters, dict):
                return "Error: filters parameter must be a dictionary or JSON string. Example: {\"item_type\": \"note\"}"

            # Automatically translate common field names
            if "itemType" in filters:
                filters["item_type"] = filters.pop("itemType")
                ctx.info(f"Automatically translated 'itemType' to 'item_type': {filters}")

            # Additional field name translations can be added here
            # Example: if "creatorType" in filters:
            #     filters["creator_type"] = filters.pop("creatorType")

        ctx.info(f"Performing semantic search for: '{query}'")

        # Import semantic search module
        try:
            from zotero_mcp.semantic_search import create_semantic_search
        except ImportError:
            return (
                "Semantic search is not available.\n"
                f"{_utils.install_hint('semantic')}\n\n"
                "This installs chromadb, sentence-transformers, and related dependencies."
            )

        # Determine config path
        config_path = Path.home() / ".config" / "zotero-mcp" / "config.json"

        # Create semantic search instance
        search = create_semantic_search(str(config_path))

        # Fire-and-forget: if auto-update is due, kick off a background sync
        # so subsequent searches see fresh library state. Never blocks here.
        syncing = _maybe_fire_presearch_sync(search)
        # Is the index behind the library? Only for the active library, and
        # not while the sync just started catches it up.
        version_check = (
            _library_version_check(search, group_id)
            if not syncing and group_id is not None and group_id == _client.get_active_group_id()
            else None
        )

        # Perform search
        results = search.search(
            query=query, limit=limit, filters=filters, group_id=group_id,
            **({"level": level} if level else {}),
        )
        stale_note = _stale_index_note(search, version_check(), ctx) if version_check else None

        if results.get("error"):
            message = f"Semantic search error: {results['error']}"
            if results.get("embedding_api_unreachable"):
                message += _helpers._format_hint(ctx, " Use zotero_search_items for a keyword search meanwhile.")
            return message

        search_results = results.get("results", [])
        level_note = results.get("level_note")
        load_note = results.get("load_note")
        filter_note = results.get("filter_note")

        if not search_results:
            empty = f"No semantically similar items found for query: '{query}'"
            notes = [
                n for n in (
                    f"*{level_note}*" if level_note else None,
                    f"*{load_note}*" if load_note else None,
                    f"*{filter_note}*" if filter_note else None,
                    stale_note,
                ) if n
            ]
            return "\n\n".join([empty, *notes])

        # Format results as markdown
        output = [f"# Semantic Search Results for '{query}'", ""]
        if search_all_libraries:
            output.append("*Scope: all indexed libraries.*")
            output.append("")
        if level_note:
            output.append(f"*{level_note}*")
            output.append("")
        if load_note:
            output.append(f"*{load_note}*")
            output.append("")
        if filter_note:
            output.append(f"*{filter_note}*")
            output.append("")
        output.append(f"Found {len(search_results)} similar items:")
        output.append("")
        # Say how the order was produced. A hosted re-ranker that fails falls
        # back to retrieval order on purpose, and without this line that
        # fallback is invisible: a wrong model name or an expired key would
        # quietly degrade every search.
        rerank = results.get("rerank")
        if rerank:
            if rerank.get("applied"):
                output.append(
                    f"*Ranked by {rerank.get('model')} over "
                    f"{rerank.get('candidates')} candidates.*"
                )
            else:
                output.append(
                    f"**Note:** re-ranking with {rerank.get('model')} failed "
                    f"({rerank.get('error')}); results are in embedding-similarity order."
                )
            output.append("")

        passage_cap = min(
            _FULL_PASSAGE_MAX_CHARS,
            max(400, _FULL_PASSAGE_TOTAL_CHARS // len(search_results)),
        )
        for i, result in enumerate(search_results, 1):
            similarity_score = result.get("similarity_score", 0)
            rerank_score = result.get("rerank_score")
            zotero_item = result.get("zotero_item", {})

            # Prefer the grounded passage — the window of the document that
            # actually overlaps the query — over a blind head-truncation, so
            # the agent gets a citable quote rather than the abstract's opening.
            passage = result.get("matched_passage") or result.get("matched_text", "")
            if full_passage:
                full = result.get("matched_text") or passage
                snippet = full[:passage_cap] + "..." if len(full) > passage_cap else full
            else:
                snippet = passage[:400] + "..." if len(passage) > 400 else passage

            # Provenance for citing: page (when the index carries page breaks),
            # else which passage of how many, else an approximate char offset.
            loc_bits = []
            # The file the hit came from, when an item has several (#826).
            if attachment := result.get("matched_attachment"):
                if name := attachment.get("title") or attachment.get("filename"):
                    loc_bits.append(f"Attachment: {name}")
            # Section next: it is what tells a reader whether the hit is this
            # paper's own claim or a citation of someone else's, which changes
            # how the result should be read before anything else does.
            if section := result.get("section"):
                loc_bits.append(str(section))
            if (page := result.get("page")) is not None:
                loc_bits.append(f"p. {page}")
            if (ci := result.get("chunk_index")) is not None and (nc := result.get("n_chunks")):
                loc_bits.append(f"passage {ci + 1}/{nc}")
            elif off := result.get("char_start", result.get("passage_offset")):
                loc_bits.append(f"char ~{off}")

            if zotero_item:
                if rerank_score is not None:
                    extra = {
                        "Relevance": f"{rerank_score:.3f}",
                        "Similarity": f"{similarity_score:.3f}",
                    }
                else:
                    extra = {"Relevance": f"{similarity_score:.3f}"}
                if loc_bits:
                    extra["Location"] = ", ".join(loc_bits)
                if snippet:
                    extra["Matched Passage"] = snippet
                # Override key from result since it may differ from item["key"]
                zotero_item.setdefault("key", result.get("item_key", ""))
                output.extend(_utils.format_item_result(
                    zotero_item, index=i, extra_fields=extra,
                    show_library=search_all_libraries,
                ))
            else:
                # Fallback if full Zotero item not available
                output.append(f"## {i}. Item {result.get('item_key', 'Unknown')}")
                output.append(f"**Relevance:** {similarity_score:.3f}")
                if loc_bits:
                    output.append(f"**Location:** {', '.join(loc_bits)}")
                if snippet:
                    output.append(f"**Matched Passage:** {snippet}")
                if error := result.get("error"):
                    output.append(f"**Error:** {error}")
                output.append("")

        if stale_note:
            output.append(stale_note)
        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error in semantic search: {str(e)}")
        return f"Error in semantic search: {str(e)}"


def _deleted_summary(stats: dict) -> str | None:
    """The update report's line on removed records: items gone from Zotero
    and stale note/annotation records (#604) are counted separately."""
    purged = stats.get("purged_non_indexed") or 0
    gone = (stats.get("deleted_items") or 0) - purged
    parts = []
    if gone > 0:
        parts.append(f"{gone} (no longer in Zotero)")
    if purged:
        parts.append(f"{purged} note/annotation {'record' if purged == 1 else 'records'} purged")
    return f"**Deleted:** {'; '.join(parts)}" if parts else None


@mcp.tool(
    name="zotero_update_search_database",
    description=(
        "Build or refresh the semantic search index. Incremental by default: "
        "only new or changed items are embedded, so it is cheap to run after "
        "adding items. force_rebuild=True re-embeds everything (slow; for a "
        "model change or a damaged index). limit: cap on items processed, for "
        "testing."
    )
)
@with_zotero_api_lock
def update_search_database(
    force_rebuild: bool = False,
    limit: int | None = None,
    *,
    ctx: Context
) -> str:
    """
    Update the semantic search database.

    Args:
        force_rebuild: Whether to rebuild the entire database from scratch
        limit: Limit number of items to process (useful for testing)
        ctx: MCP context

    Returns:
        Update status and statistics
    """
    try:
        ctx.info("Starting semantic search database update...")

        # Import semantic search module
        try:
            from zotero_mcp.semantic_search import create_semantic_search
        except ImportError:
            return (
                "Semantic search is not available.\n"
                f"{_utils.install_hint('semantic')}\n\n"
                "This installs chromadb, sentence-transformers, and related dependencies."
            )

        # Determine config path
        config_path = Path.home() / ".config" / "zotero-mcp" / "config.json"

        # Create semantic search instance
        search = create_semantic_search(str(config_path))

        # Use fulltext extraction when in local mode (has access to PDFs)
        stats = search.update_database(
            force_full_rebuild=force_rebuild,
            limit=limit,
            extract_fulltext=_utils.is_local_mode()
        )

        # Format results
        output = ["# Database Update Results", ""]

        if stats.get("error"):
            output.append(f"**Error:** {stats['error']}")
        elif stats.get("skipped_message"):
            output.append(stats["skipped_message"])
        else:
            output.append(f"**Total items:** {stats.get('total_items', 0)}")
            output.append(f"**Processed:** {stats.get('processed_items', 0)}")
            output.append(f"**Added:** {stats.get('added_items', 0)}")
            output.append(f"**Updated:** {stats.get('updated_items', 0)}")
            output.append(f"**Skipped:** {stats.get('skipped_items', 0)}")
            if stats.get("refreshed_unchanged"):
                output.append(f"**Unchanged files (not re-embedded):** {stats['refreshed_unchanged']}")
            if (stats.get("reused_from_hash") or {}).get("attachments"):
                reused = stats["reused_from_hash"]
                output.append(
                    f"**Reused from identical files:** {reused['attachments']} ({reused.get('records', 0)} records)"
                )
            deleted_line = _deleted_summary(stats)
            if deleted_line:
                output.append(deleted_line)
            if stats.get("deletion_skipped_reason"):
                output.append(f"**Deletion check skipped:** {stats['deletion_skipped_reason']}")
            output.append(f"**Errors:** {stats.get('errors', 0)}")
            held_note = (stats.get("passages_rekeyed") or {}).get("note")
            if held_note:
                output.append(f"**Note:** {held_note}")
            output.append(f"**Duration:** {stats.get('duration', 'Unknown')}")

            if stats.get('start_time'):
                output.append(f"**Started:** {stats['start_time']}")
            if stats.get('end_time'):
                output.append(f"**Completed:** {stats['end_time']}")

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error updating search database: {str(e)}")
        return f"Error updating search database: {str(e)}"


@mcp.tool(
    name="zotero_get_search_database_status",
    description=(
        "Report the semantic index's state: item count, last update, "
        "embedding model, and whether the [semantic] extra is installed. Use "
        "it to judge whether zotero_semantic_search will find anything or "
        "zotero_update_search_database should run first."
    )
)
def get_search_database_status(*, ctx: Context) -> str:
    """
    Get semantic search database status.

    Deliberately NOT wrapped in ``@with_zotero_api_lock``: this is a read-only
    ChromaDB query that never touches the Zotero API, and holding the shared
    lock here would make a slow status read block every other tool. The read
    path below also avoids constructing the embedding function, which for the
    default backend downloads an ONNX model on first use and could otherwise
    hang this call for minutes.

    Args:
        ctx: MCP context

    Returns:
        Database status information
    """
    try:
        ctx.info("Getting semantic search database status...")

        # Import the lightweight, model-free status readers. These live in the
        # semantic-search modules so they share the [semantic] extra's import
        # guard, but neither loads an embedding model or a Zotero client.
        try:
            from zotero_mcp.chroma_client import read_collection_status
            from zotero_mcp.semantic_search import load_update_config, should_update
        except ImportError:
            return (
                "Semantic search is not available.\n"
                f"{_utils.install_hint('semantic')}\n\n"
                "This installs chromadb, sentence-transformers, and related dependencies."
            )

        # Determine config path
        config_path = Path.home() / ".config" / "zotero-mcp" / "config.json"

        # Read status without loading any embedding model (fast, no network).
        collection_info = read_collection_status(str(config_path))
        update_config = load_update_config(str(config_path))

        # Format results
        output = ["# Semantic Search Database Status", ""]

        output.append("## Collection Information")
        output.append(f"**Name:** {collection_info.get('name', 'Unknown')}")
        output.append(f"**Document Count:** {collection_info.get('count', 0)}")
        output.append(f"**Article-level Records:** {collection_info.get('article_records', 0)}")
        output.append(f"**Passage-level Records:** {collection_info.get('passage_records', 0)}")
        from zotero_mcp.chroma_client import legacy_status_note, level_status_rows

        for label, value in level_status_rows(collection_info):
            title = " ".join(w if w == "with" else w.capitalize() for w in label.split())
            output.append(f"**{title}:** {value}")
        if collection_info.get("pending_writes"):
            output.append(
                f"**Pending Writes:** {collection_info['pending_writes']} "
                "(logged but not yet applied; applied when the index is next opened)"
            )
        output.append(f"**Embedding Model:** {collection_info.get('embedding_model', 'Unknown')}")
        if _utils.expose_local_paths():
            output.append(f"**Database Path:** {collection_info.get('persist_directory', 'Unknown')}")

        if collection_info.get("initialized") is False and not collection_info.get("error"):
            output.append("**Status:** Not initialized — run zotero_update_search_database first.")
        if collection_info.get("unreadable"):
            # A damaged index reads as 0 documents; say so, with what to run (#747).
            from zotero_mcp.chroma_client import unreadable_index_message

            output.append("**Status:** Unreadable — the index is damaged, not empty.")
            output.append("")
            output.append("```")
            output.append(unreadable_index_message(collection_info, update_config.get("last_update")))
            output.append("```")
        elif collection_info.get('error'):
            output.append(f"**Error:** {collection_info['error']}")

        output.append("")

        if collection_info.get("migration"):
            from zotero_mcp.index_migration import status_note

            output.append("## Index Migration")
            output.append("```")
            output.extend(
                status_note(collection_info["migration"], "zotero-mcp update-db", local_mode=_utils.is_local_mode())
            )
            output.append("```")
            output.append("")

        if legacy_lines := legacy_status_note(collection_info, update_config):
            output.append("## Legacy Records")
            output.append("```")
            output.extend(legacy_lines)
            output.append("```")
            output.append("")

        output.append("## Update Configuration")
        output.append(f"**Auto Update:** {update_config.get('auto_update', False)}")
        output.append(f"**Frequency:** {update_config.get('update_frequency', 'manual')}")
        output.append(f"**Last Update:** {update_config.get('last_update', 'Never')}")
        output.append(f"**Should Update Now:** {should_update(update_config)}")

        frequency = update_config.get('update_frequency', 'manual')
        if frequency.startswith('every_') and update_config.get('update_days'):
            output.append(f"**Update Interval:** Every {update_config['update_days']} days")

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error getting database status: {str(e)}")
        return f"Error getting database status: {str(e)}"
