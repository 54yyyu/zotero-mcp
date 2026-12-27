"""Backend-neutral read port over a Zotero library.

Every read tool used to reach pyzotero directly, which had two consequences.
Closing Zotero desktop broke reading a library sitting readable on disk; and
the access patterns those tools inherited were shaped by HTTP — paged at 100
rows, one round trip per item — so they stayed expensive even when the data
was local. Measured against a real 36k-item / 2.3 GB library, listing 17 302
tags through ``_paginate`` cost 14.9 s against 221 ms for a single SELECT, and
fetching 100 items' children one key at a time cost 5.7 s against 31 ms.

This module defines the read operations those tools actually need, shaped for
bulk access rather than for paging, with two implementations:

``SqliteBackend``
    Answers from ``zotero.sqlite`` in a fixed number of queries per call, with
    no HTTP at all. Raises :class:`UnsupportedByBackend` for reads it cannot
    serve faithfully, rather than quietly answering a narrower question.

``ApiBackend``
    The pyzotero calls the tools used to make, preserved as they were.

The port is **read-only**. Writes keep going through
:func:`zotero_mcp.client.get_zotero_client`, which is unchanged and still
serves every write call site, ``zot._retrieve_data`` and the
``library_id``/``library_type`` attributes.

Both backends return **pyzotero-shaped dicts** (``{"key", "version", "data"}``)
rather than a bespoke record type. That is deliberate: ``format_item_metadata``,
``generate_bibtex``, ``item_display_title`` and the formatting body of every
ported tool already consume that shape. What changes here is how rows are
*fetched*, not what they look like afterwards.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from zotero_mcp import strict_sqlite as _strict_sqlite
from zotero_mcp import utils as _utils
from pyzotero.zotero_errors import ResourceNotFoundError

logger = logging.getLogger(__name__)


class UnsupportedByBackend(Exception):
    """This backend cannot serve this read faithfully.

    Raised rather than returning a partial or narrowed answer — the same
    principle the global-search path already follows. Callers that have a
    working Zotero API available may catch it and retry that one call
    through :func:`zotero_mcp.client.get_zotero_client`; callers that do
    not should surface the message, which says what is missing and why.
    """


@runtime_checkable
class LibraryBackend(Protocol):
    """The read surface every tool in this codebase actually needs.

    Plural by default. ``get_children`` takes a list of parents and
    ``get_items`` a list of keys because the single-key versions are what
    made the API-shaped code slow, and a backend that can answer a batch in
    one query should never be asked N times.
    """

    name: str

    # -- items ------------------------------------------------------------
    def get_item(self, key: str) -> dict | None: ...
    def get_items(self, keys: list[str]) -> dict[str, dict]: ...
    def get_children(self, keys: list[str], *, item_type: str | None = None) -> dict[str, list[dict]]: ...
    """Children per parent key.

    A parent with no children maps to an empty list; a parent whose lookup
    *failed* is absent from the mapping entirely. Callers rely on that
    distinction to report a bad key differently from an empty one.
    """

    def find_by_citation_key(self, citekey: str) -> dict | None: ...
    def recent_items(self, *, limit: int = 10, collection_key: str | None = None) -> list[dict]: ...
    def duplicate_scan_items(self, collection_key: str | None = None) -> list[dict] | None:
        """Unbounded local scan, or None to request the caller's bounded API path."""
        ...
    def matching_dois(self, doi_keys: set[str]) -> set[str] | None:
        """Find normalized DOI keys in the active library, or request API search with None."""
        ...
    def list_items(
        self,
        item_type: str | None = None,
        *,
        limit: int = 100,
        tag: list[str] | None = None,
    ) -> list[dict]: ...

    # -- collections ------------------------------------------------------
    def list_collections(self, *, include_trashed: bool = False) -> list[dict]: ...
    def get_collection(self, key: str) -> dict | None: ...
    def collection_items(
        self, key: str, *, include_subcollections: bool = False
    ) -> list[dict] | None: ...
    def collection_page(
        self, key: str, *, limit: int, offset: int = 0, include_subcollections: bool = False
    ) -> tuple[list[dict], list[dict], int] | None:
        """One page of a collection's top-level entries (see
        :func:`is_top_level_item`), the child attachments and notes of those
        entries, and the number of entries in all. None for an unknown key."""
        ...

    # -- tags -------------------------------------------------------------
    def list_tags(self, *, limit: int | None = None) -> list[str]: ...

    # -- search -----------------------------------------------------------
    def search_items(
        self,
        query: str,
        *,
        qmode: str = "titleCreatorYear",
        item_type: str = "-attachment",
        tag: list[str] | None = None,
        limit: int = 10,
        collection_keys: list[str] | None = None,
        include_subcollections: bool = False,
    ) -> list[dict]: ...

    # -- files ------------------------------------------------------------
    def attachment_paths(self, key: str) -> list[dict]: ...


def is_standalone_attachment(data: dict) -> bool:
    """True for a file dragged into Zotero with no parent metadata item.

    Such an attachment is itself a top-level item, not a child (#224).
    """
    return data.get("itemType") == "attachment" and not data.get("parentItem")


def is_top_level_item(item: dict) -> bool:
    """Whether an item is listed as a top-level entry of a collection.

    Keeps real parent items and standalone attachments; excludes children
    that hang off a parent. Standalone notes are excluded too — they carry
    no useful title and are out of scope for the collection listing.
    """
    data = item.get("data", {})
    if data.get("itemType", "") not in ("attachment", "note", "annotation"):
        return True
    return is_standalone_attachment(data)


# ---------------------------------------------------------------------------
# SQLite backend
# ---------------------------------------------------------------------------

# One LocalZoteroReader per thread. sqlite3 connections are bound to the
# thread that opened them (`check_same_thread` defaults to True) and MCP tool
# calls arrive on a pool, so a single process-wide reader would raise as soon
# as a second thread touched it. Per-thread also means the database path is
# probed once per thread rather than once per tool call.
_thread_state = threading.local()


def _sqlite_reader():
    """The calling thread's LocalZoteroReader, or None if there is no DB."""
    reader = getattr(_thread_state, "reader", None)
    if reader is None:
        from zotero_mcp.local_db import get_local_zotero_reader

        reader = get_local_zotero_reader()
        _thread_state.reader = reader
    elif hasattr(reader, "refresh_if_stale"):
        # Kept for the life of the thread, so it has to notice when Zotero
        # has written since it connected.
        reader.refresh_if_stale()
    return reader


def reset_sqlite_reader() -> None:
    """Drop this thread's cached reader (tests, and after a DB path change)."""
    reader = getattr(_thread_state, "reader", None)
    if reader is not None:
        try:
            reader.close()
        except Exception:
            pass
    _thread_state.reader = None


class SqliteBackend:
    """Reads served directly from ``zotero.sqlite``. Never makes an HTTP call."""

    name = "sqlite"

    def __init__(self, reader, group_id: int):
        self._reader = reader
        self._group_id = group_id

    def duplicate_scan_items(self, collection_key: str | None = None) -> list[dict]:
        return self._reader.get_duplicate_scan_items(
            collection_key=collection_key, group_id=self._group_id,
        )

    def matching_dois(self, doi_keys: set[str]) -> set[str]:
        matches = self._reader.matching_dois(doi_keys, group_id=self._group_id)
        if matches is None:
            raise UnsupportedByBackend("The active library is unavailable in SQLite")
        return matches

    # -- items ------------------------------------------------------------

    def get_item(self, key: str) -> dict | None:
        return self._reader.get_full_items([key], group_id=self._group_id).get(key)

    def get_items(self, keys: list[str]) -> dict[str, dict]:
        return self._reader.get_full_items(list(keys), group_id=self._group_id)

    def get_children(self, keys: list[str], *, item_type: str | None = None) -> dict[str, list[dict]]:
        return self._reader.get_children_of(
            list(keys), item_type=item_type, group_id=self._group_id
        )

    def find_by_citation_key(self, citekey: str) -> dict | None:
        return self._reader.find_by_citation_key(citekey, group_id=self._group_id)

    def recent_items(self, *, limit: int = 10, collection_key: str | None = None) -> list[dict]:
        result = self._reader.get_recent_items(
            limit=limit, collection_key=collection_key, group_id=self._group_id
        )
        if result is None:
            raise UnsupportedByBackend("that sort order is not available from SQLite")
        return result

    def list_items(
        self,
        item_type: str | None = None,
        *,
        limit: int = 100,
        tag: list[str] | None = None,
    ) -> list[dict]:
        result = self._reader.list_items_of_type(
            item_type, limit=limit, group_id=self._group_id, tag=tag
        )
        if result is None:
            raise UnsupportedByBackend(
                "that itemType or tag filter is not expressible in SQL"
            )
        return result

    # -- collections ------------------------------------------------------

    def list_collections(self, *, include_trashed: bool = False) -> list[dict]:
        return self._reader.list_collections(
            group_id=self._group_id, include_trashed=include_trashed
        )

    def get_collection(self, key: str) -> dict | None:
        return self._reader.get_collection(key, group_id=self._group_id)

    def collection_items(
        self, key: str, *, include_subcollections: bool = False
    ) -> list[dict] | None:
        items = self._reader.get_collection_items(
            key, include_subcollections=include_subcollections, group_id=self._group_id
        )
        if not items:
            return items
        # The API's /collections/<key>/items also returns the child attachments
        # and notes of the items filed there, and callers depend on that:
        # zotero_get_collection_items builds its "PDF / notes" summary from
        # those children. collectionItems only records top-level items, so add
        # the children here, still in a fixed number of queries. Annotations
        # are not part of the API's answer and are left out.
        seen = {item["key"] for item in items}
        parents = [item["key"] for item in items if not item.get("data", {}).get("parentItem")]
        children_by_parent = self._reader.get_children_of(parents, group_id=self._group_id)
        for parent in parents:
            for child in children_by_parent.get(parent, []):
                if child["key"] in seen or child.get("data", {}).get("itemType") == "annotation":
                    continue
                seen.add(child["key"])
                items.append(child)
        return items

    def collection_page(
        self, key: str, *, limit: int, offset: int = 0, include_subcollections: bool = False
    ) -> tuple[list[dict], list[dict], int] | None:
        page = self._reader.get_collection_page(
            key, limit=limit, offset=offset,
            include_subcollections=include_subcollections, group_id=self._group_id,
        )
        if page is None:
            return None
        entries, total = page
        by_parent = self._reader.get_children_of(
            [entry["key"] for entry in entries], group_id=self._group_id
        )
        children = [
            child
            for kids in by_parent.values()
            for child in kids
            if child.get("data", {}).get("itemType") != "annotation"
        ]
        return entries, children, total

    # -- tags -------------------------------------------------------------

    def list_tags(self, *, limit: int | None = None) -> list[str]:
        return self._reader.list_tags(group_id=self._group_id, limit=limit)

    # -- search -----------------------------------------------------------

    def search_items(
        self,
        query: str,
        *,
        qmode: str = "titleCreatorYear",
        item_type: str = "-attachment",
        tag: list[str] | None = None,
        limit: int = 10,
        collection_keys: list[str] | None = None,
        include_subcollections: bool = False,
    ) -> list[dict]:
        result = self._reader.search_items_sql(
            query, qmode=qmode, item_type=item_type, tag=tag,
            limit=limit, group_id=self._group_id, collection_keys=collection_keys,
            include_subcollections=include_subcollections,
        )
        if result is None:
            raise UnsupportedByBackend(
                "the SQLite backend cannot express this query — a wildcard tag "
                "filter, or a boolean itemType expression like 'book || journalArticle'"
            )
        return result

    # -- files ------------------------------------------------------------

    def attachment_paths(self, key: str) -> list[dict]:
        return self._reader.get_attachment_paths(key)


# ---------------------------------------------------------------------------
# API backend
# ---------------------------------------------------------------------------


class ApiBackend:
    """The pyzotero reads the tools used to make, unchanged.

    Paging stays here — over HTTP it is not optional — which is why
    ``_paginate`` lives on this side of the port and never sees the SQLite
    backend. Handing an unpaged backend to ``_paginate`` would loop forever:
    it stops when a batch comes back shorter than the page size, and a
    backend that returns everything on the first call never does.
    """

    name = "api"

    def __init__(self, zot):
        self._zot = zot

    def duplicate_scan_items(self, collection_key: str | None = None) -> None:
        # HTTP scans must retain the caller's request/count ceiling.
        return None

    def matching_dois(self, doi_keys: set[str]) -> None:
        # The API uses the caller's bounded keyword search.
        return None

    # -- items ------------------------------------------------------------

    def get_item(self, key: str) -> dict | None:
        try:
            return self._zot.item(key)
        except Exception:
            return None

    #: Zotero's cap on keys per ``itemKey`` parameter.
    _ITEMKEY_BATCH = 50

    def get_items(self, keys: list[str]) -> dict[str, dict]:
        found: dict[str, dict] = {}
        keys = list(keys)
        for start in range(0, len(keys), self._ITEMKEY_BATCH):
            batch = keys[start:start + self._ITEMKEY_BATCH]
            wanted = set(batch)
            try:
                # Paged, not one call: the local API lists the requested items'
                # children first, so a single capped page can end before the
                # parents arrive (#499).
                for item in _utils._paginate(self._zot.items, itemKey=",".join(batch)) or []:
                    # Zotero's API answers an itemKey filter with the matching
                    # items *and their child notes* — verified against the
                    # local server at the HTTP level, so it is not a pyzotero
                    # artifact. Returning those would break this method's
                    # contract, which is "the keys you asked for".
                    if item.get("key") in wanted:
                        found[item["key"]] = item
            except Exception:
                continue
        # `items(itemKey=...)` omits trashed items, which `item()` returns.
        # Resolving the stragglers individually keeps this equivalent to the
        # per-key loops it replaced, while still costing one call in the
        # common case where nothing is missing.
        for key in keys:
            if key not in found:
                try:
                    if (item := self._zot.item(key)) is not None:
                        found[key] = item
                except Exception:
                    continue
        return found

    def get_children(self, keys: list[str], *, item_type: str | None = None) -> dict[str, list[dict]]:
        params: dict[str, Any] = {"itemType": item_type} if item_type else {}
        result: dict[str, list[dict]] = {}
        for key in keys:
            try:
                result[key] = _utils._paginate(self._zot.children, key, **params)
            except Exception:
                # Left absent, not empty: the caller reports a key that could
                # not be fetched differently from one with no children.
                continue
        return result

    #: Seconds the citation-key scan may spend reading the library.
    _CITEKEY_SCAN_BUDGET = 20.0

    def find_by_citation_key(self, citekey: str) -> dict | None:
        # No indexed field to query server-side. The web API's quick search
        # indexes neither ``citationKey`` nor ``extra``, so the ranked search
        # only finds a key that also happens to appear in another field. When
        # it misses, scan the top-level items — child attachments and notes
        # never carry a citekey — and verify each one locally.
        from zotero_mcp.tools import _helpers

        def matches(item: dict) -> bool:
            data = item.get("data", {})
            return data.get("citationKey") == citekey or _helpers._extra_has_citekey(
                data.get("extra", ""), citekey
            )

        self._zot.add_parameters(
            q=citekey, qmode="everything", itemType="-attachment", limit=25
        )
        for item in self._zot.items() or []:
            if matches(item):
                return item
        # Bounded like the advanced-search walk (#456): a key that is not in
        # the library used to read all of it, 100 items a request, holding the
        # API lock the whole way.
        deadline = time.monotonic() + self._CITEKEY_SCAN_BUDGET
        start, page_size = 0, 100
        while True:
            batch = self._zot.top(start=start, limit=page_size) or []
            for item in batch:
                if matches(item):
                    return item
            if len(batch) < page_size:
                return None
            start += page_size
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"citation key '{citekey}' was not among the first {start} items "
                    f"read in {self._CITEKEY_SCAN_BUDGET:.0f}s, and the Zotero API cannot "
                    "look a citation key up directly. In local mode the SQLite "
                    "backend finds it at once."
                )

    def recent_items(self, *, limit: int = 10, collection_key: str | None = None) -> list[dict]:
        # Top-level items only, as the SQLite backend answers. The plain
        # /items listing also returns every child attachment and note, so the
        # ten most recent were mostly the PDFs of the last few papers.
        if collection_key:
            return _utils._paginate(
                self._zot.collection_items_top, collection_key,
                sort="dateAdded", direction="desc", max_items=limit,
            )[:limit]
        return _utils._paginate(
            self._zot.top, sort="dateAdded", direction="desc", max_items=limit
        )[:limit]

    def list_items(
        self,
        item_type: str | None = None,
        *,
        limit: int = 100,
        tag: list[str] | None = None,
    ) -> list[dict]:
        params: dict[str, Any] = {}
        if item_type:
            params["itemType"] = item_type
        if tag:
            params["tag"] = tag
        return _utils._paginate(self._zot.items, max_items=limit, **params)

    # -- collections ------------------------------------------------------

    def list_collections(self, *, include_trashed: bool = False) -> list[dict]:
        collections = _utils._paginate(self._zot.collections)
        if include_trashed:
            from zotero_mcp.tools import _helpers

            existing = {c.get("key") for c in collections}
            for coll in _helpers.fetch_trashed_collections(self._zot):
                if coll.get("key") and coll["key"] not in existing:
                    coll.setdefault("data", {})["deleted"] = 1
                    collections.append(coll)
        return collections

    def get_collection(self, key: str) -> dict | None:
        # Only "no such collection" means None. A connection failure or a
        # throttle has to surface, or callers report a collection that exists
        # as missing (#533).
        try:
            return self._zot.collection(key)
        except ResourceNotFoundError:
            return None

    def collection_items(
        self, key: str, *, include_subcollections: bool = False
    ) -> list[dict] | None:
        if self.get_collection(key) is None:
            return None
        keys = [key]
        if include_subcollections:
            from zotero_mcp.tools import _helpers

            keys = _helpers.expand_collection_scope(self._zot, key, True) or [key]
        items: list[dict] = []
        seen: set[str] = set()
        for scope_key in keys:
            for item in _utils._paginate(self._zot.collection_items, scope_key):
                if item.get("key") and item["key"] not in seen:
                    seen.add(item["key"])
                    items.append(item)
        return items

    def collection_page(
        self, key: str, *, limit: int, offset: int = 0, include_subcollections: bool = False
    ) -> tuple[list[dict], list[dict], int] | None:
        # The API has no listing of "top-level entries with their children",
        # so the whole collection is read and the window cut here.
        items = self.collection_items(key, include_subcollections=include_subcollections)
        if items is None:
            return None
        entries = [item for item in items if is_top_level_item(item)]
        page = entries[offset:offset + limit]
        shown = {entry.get("key") for entry in page}
        children = [
            item for item in items if item.get("data", {}).get("parentItem") in shown
        ]
        return page, children, len(entries)

    # -- tags -------------------------------------------------------------

    def list_tags(self, *, limit: int | None = None) -> list[str]:
        tags = _utils._paginate(self._zot.tags, max_items=limit)
        return sorted(tags)

    # -- search -----------------------------------------------------------

    def search_items(
        self,
        query: str,
        *,
        qmode: str = "titleCreatorYear",
        item_type: str = "-attachment",
        tag: list[str] | None = None,
        limit: int = 10,
        collection_keys: list[str] | None = None,
        include_subcollections: bool = False,
    ) -> list[dict]:
        if collection_keys:
            # No server-side equivalent of "this tag, within these
            # collections" — page each collection with the filters applied
            # and merge, exactly as the tool used to do inline.
            results: list[dict] = []
            seen: set[str] = set()
            extra: dict[str, Any] = {"q": query, "qmode": qmode}
            if qmode == "titleCreatorYear":
                # The server matches a child note's content in this mode and
                # the tool drops those notes afterwards, so they must not
                # count toward the cap (#542).
                extra["keep"] = lambda item: item.get("data", {}).get("itemType") != "note"
            if tag:
                extra["tag"] = tag
            if item_type:
                extra["itemType"] = item_type
            from zotero_mcp.tools import _helpers

            scope_keys = list(collection_keys)
            if include_subcollections:
                scope_keys = [
                    expanded
                    for key in collection_keys
                    for expanded in _helpers.expand_collection_scope(self._zot, key, True)
                ]
            for scope_key in scope_keys:
                for item in _utils._paginate(
                    self._zot.collection_items, scope_key, max_items=limit, **extra
                ):
                    if item.get("key") and item["key"] not in seen:
                        seen.add(item["key"])
                        results.append(item)
            return results[:limit]
        params: dict[str, Any] = {"q": query, "qmode": qmode, "limit": limit}
        if item_type:
            params["itemType"] = item_type
        if tag:
            params["tag"] = tag
        self._zot.add_parameters(**params)
        items = self._zot.items() or []
        if qmode == "everything" and item_type != "attachment" and len(items) < limit:
            # Full-text matches arrive as attachments; see fulltext_hit_parents.
            from zotero_mcp.tools import _helpers

            seen = {item.get("key") for item in items}
            items += _helpers.fulltext_hit_parents(self._zot, query, item_type, tag, limit - len(items), seen)
        return items

    # -- files ------------------------------------------------------------

    def attachment_paths(self, key: str) -> list[dict]:
        raise UnsupportedByBackend(
            "local attachment paths need the SQLite backend (set ZOTERO_LOCAL=true)"
        )


class FallbackBackend:
    """SQLite first; the API answers only what SQLite cannot express.

    ``UnsupportedByBackend`` is how SqliteBackend says "this query has no SQL
    translation" (a wildcard tag filter, a boolean itemType expression, a sort
    order it cannot produce). Those calls are re-asked of the API, per call,
    so choosing SQLite never narrows what a tool can answer. Any other error
    propagates unchanged: falling back on a genuine failure would hide it.
    The API client is only built when a fallback actually happens.
    """

    def __init__(self, primary, api_factory):
        self._primary = primary
        self._api_factory = api_factory
        self._api = None

    @property
    def name(self) -> str:
        return self._primary.name

    def _api_backend(self):
        if self._api is None:
            self._api = self._api_factory()
        return self._api

    def __getattr__(self, attr):
        target = getattr(self._primary, attr)
        if not callable(target):
            return target

        def call(*args, **kwargs):
            try:
                return target(*args, **kwargs)
            except UnsupportedByBackend as exc:
                if _strict_sqlite.is_active():
                    raise _strict_sqlite.declined(attr, exc) from exc
                logger.debug("SQLite cannot answer %s (%s); asking the API", attr, exc)
                return getattr(self._api_backend(), attr)(*args, **kwargs)

        return call


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def configured_backend() -> str:
    """``"sqlite"`` or ``"api"``, from configuration alone.

    ``ZOTERO_BACKEND`` is the setting; ``ZOTERO_SEARCH_BACKEND`` is honoured
    as an alias because it selected the SQLite path back when only search
    used it, and existing deployments still set it. Neither one asserts the
    database is actually readable — :func:`get_library_backend` checks that.
    """
    return _utils.get_search_backend()


def get_library_backend(zot=None) -> LibraryBackend:
    """The backend to read through, honouring the active library scope.

    Falls back to the API backend whenever SQLite is configured but
    unusable (no local mode, no readable ``zotero.sqlite``) — the same
    query-site fallback the search path has always done.

    ``zot`` is an already-built pyzotero client to reuse for the API
    backend; omitted, one is created on demand.
    """
    from zotero_mcp import client as _client

    if configured_backend() == "sqlite":
        reader = _sqlite_reader()
        if reader is not None:
            return FallbackBackend(
                SqliteBackend(reader, _client.get_active_group_id()),
                lambda: ApiBackend(zot if zot is not None else _client.get_zotero_client()),
            )

    if _strict_sqlite.is_active():
        raise _strict_sqlite.no_database()

    return ApiBackend(zot if zot is not None else _client.get_zotero_client())


def attachment_path_for(key: str, *, own_only: bool = False) -> Path | None:
    """Best local path for an attachment key, or None.

    Reads ``zotero.sqlite`` directly regardless of the configured backend:
    the file lives on this machine either way, and resolving it locally is
    both faster than downloading and the only option with Zotero closed.
    A parent item's key gives its first attachment on disk, unless
    ``own_only``, for a caller that has not checked ``key`` is an attachment.
    """
    reader = _sqlite_reader()
    if reader is None:
        return None
    # Both callers pass the attachment's own key. get_attachment_paths() only
    # lists a *parent's* attachments, so on its own this always returned None
    # for them and every outline read copied or downloaded a file that was
    # already on disk.
    path = reader.resolve_attachment_file(key)
    if path is not None or own_only:
        return Path(path) if path is not None else None
    for entry in reader.get_attachment_paths(key):
        resolved = entry.get("resolved_path")
        if resolved and entry.get("exists"):
            return Path(resolved)
    return None
