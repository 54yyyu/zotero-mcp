"""
Local Zotero database reader for semantic search.

Provides direct SQLite access to Zotero's local database for faster semantic search
when running in local mode.
"""

import atexit
import contextlib
import json
import logging
import os
import platform
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import unicodedata
import weakref
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from . import fulltext_cache
from . import schema as _schema
from . import search_semantics as _semantics
from .config import load_config
from .extract import (
    UNREADABLE_CATEGORY,
    ExtractedDoc,
    categorize_attachment,
    extract_file,
    extraction_fingerprint,
    normalize_attachment_priority,
    pick_by_priority,
    row_category,
    select_by_priority,
)
from .semantic_filters import equality_clauses
from .utils import _generate_search_variants, is_local_mode

logger = logging.getLogger(__name__)

# Pages extracted per PDF when nothing else is configured. Overridable via
# the ``pdf_max_pages`` extraction config or ``ZOTERO_PDF_MAXPAGES``.
#
# Set for headroom, not for recall. What actually bounds indexed text is
# downstream: ~8k embedding tokens for a whole-document row, or
# ``chunking.max_chunks_per_item`` windows when chunking is on — both land
# near 7-8 pages of a typical paper (~3.9k chars/page). Raising this alone
# therefore does not widen what the index sees; it only stops extraction
# being the binding limit for anyone who raises those downstream settings.
#
# It is close to free either way: pdf-inspector computes font statistics
# across the whole document before emitting any page, so parse time is
# per-document, not per-page — measured at ~380 ms/doc whether the cap is
# 10 or 50.
DEFAULT_PDF_MAX_PAGES = 50

# Library identity used throughout zotero-mcp (ChromaDB metadata, the
# `zotero_switch_library` tool, etc.): 0 for the personal ("user") library,
# else the Zotero server-assigned groupID. This matches Zotero's own
# sentinel for the account-less personal library.
PERSONAL_LIBRARY_GROUP_ID = 0


@dataclass(frozen=True)
class ExtractionTarget:
    """One attachment file resolved for extraction (see
    ``_resolve_extraction_targets``). ``file_stamp`` is ``"<mtime_ns>:<size>"``."""

    key: str
    path: Path
    content_type: str | None
    category: str
    file_stamp: str
    size: int
    #: ``path`` is the attachment's own ``.zotero-ft-cache``, because its file is
    #: not on disk (or in a format only that cache covers). Its text is that cache.
    ft_cache: bool = False


class KeyGroupMap(NamedTuple):
    """Result of :meth:`LocalZoteroReader.get_key_group_map`.

    ``groups`` maps every non-deleted item key in the database to its
    library's group_id. ``excluded_keys`` holds keys from libraries with no
    group_id equivalent (feeds, "My Publications") — these are excluded from
    the semantic index and global search rather than mis-tagged as personal.
    """

    groups: dict[str, int]
    excluded_keys: set[str]


class SearchPage(NamedTuple):
    """One page of an advanced search, with what the page alone cannot say."""

    items: list[dict]
    #: Every match, not only those on the page.
    total: int
    #: False when a sort was asked for and no match carries the field.
    sorted: bool


@dataclass
class FulltextExtraction:
    """Extracted attachment text, plus how much of the document it covers.

    ``page_count`` is the document's real length and ``truncated`` says the
    page cap dropped pages from the tail — both straight from
    :class:`~zotero_mcp.extract.ExtractedDoc`. They carry their defaults on
    the cache paths, which are not page-capped and keep no page bookkeeping
    (#448).

    ``attachment_key`` and ``filename`` name the file the text came from, and
    ``other_attachments`` the item's other readable files as ``(key,
    filename)`` pairs, so a reader can tell the article from a supplement and
    ask for another by key (#895). Empty when the source is unknown.
    """

    text: str
    source: str
    page_count: int | None = None
    truncated: bool = False
    attachment_key: str = ""
    filename: str = ""
    other_attachments: tuple[tuple[str, str], ...] = ()


def _read_string_pref(prefs_path: Path, pref: str) -> str | None:
    """Read a string preference from a Zotero prefs.js file.

    Returns None if the file cannot be read or the preference is absent.
    """
    try:
        text = prefs_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(
        r'user_pref\("' + re.escape(pref) + r'",\s*"([^"]*)"\)',
        text,
    )
    if not m:
        return None
    raw = m.group(1)
    # prefs.js values are JavaScript string literals; unescape backslash
    # sequences so Windows paths like C:\\Users\\... resolve correctly.
    try:
        return json.loads(f'"{raw}"')
    except ValueError:
        return raw


def _read_bool_pref(prefs_path: Path, pref: str) -> bool | None:
    """Read a boolean preference from a Zotero prefs.js file.

    Returns None if the file cannot be read or the preference is absent,
    which for Zotero means the preference is still at its default.
    """
    try:
        text = prefs_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(
        r'user_pref\("' + re.escape(pref) + r'",\s*(true|false)\)',
        text,
    )
    if not m:
        return None
    return m.group(1) == "true"


def _zotero_profiles_dirs() -> list[Path]:
    """Return OS-specific directories that may contain Zotero profiles."""
    system = platform.system()
    home = Path.home()
    if system == "Darwin":
        return [home / "Library" / "Application Support" / "Zotero" / "Profiles"]
    if system == "Windows":
        appdata = os.getenv("APPDATA")
        return [Path(appdata) / "Zotero" / "Zotero" / "Profiles"] if appdata else []
    # Linux and others: profile folders live directly under ~/.zotero/zotero
    return [home / ".zotero" / "zotero"]


def _profile_prefs_files() -> list[Path]:
    """Return prefs.js files from all Zotero profiles found on this system."""
    prefs_files: list[Path] = []
    for profiles_dir in _zotero_profiles_dirs():
        if profiles_dir.is_dir():
            prefs_files.extend(sorted(profiles_dir.glob("*/prefs.js")))
    return prefs_files


def _data_dirs_from_profiles() -> list[Path]:
    """Collect custom data directories declared in Zotero profiles.

    A user-configured data directory is stored as the
    ``extensions.zotero.dataDir`` preference in the profile directory's
    prefs.js — not inside the data directory itself.
    """
    data_dirs: list[Path] = []
    for prefs_path in _profile_prefs_files():
        data_dir = _read_string_pref(prefs_path, "extensions.zotero.dataDir")
        if data_dir:
            data_dirs.append(Path(data_dir))
    return data_dirs


@dataclass
class ZoteroItem:
    """Represents a Zotero item with text content for semantic search."""
    item_id: int
    key: str
    item_type_id: int
    item_type: str | None = None
    doi: str | None = None
    title: str | None = None
    abstract: str | None = None
    creators: str | None = None
    fulltext: str | None = None
    fulltext_source: str | None = None  # 'pdf' or 'html'
    notes: str | None = None
    extra: str | None = None
    date_added: str | None = None
    date_modified: str | None = None
    publication_title: str | None = None
    tags: list[dict] | None = None  # API-shaped: [{"tag": name}, ...]

    def get_searchable_text(self) -> str:
        """
        Combine all text fields into a single searchable string.

        Returns:
            Combined text content for semantic search indexing.
        """
        parts = []

        if self.title:
            parts.append(f"Title: {self.title}")

        if self.creators:
            parts.append(f"Authors: {self.creators}")

        if self.abstract:
            parts.append(f"Abstract: {self.abstract}")

        if self.extra:
            parts.append(f"Extra: {self.extra}")

        if self.notes:
            parts.append(f"Notes: {self.notes}")

        if self.fulltext:
            # Truncate very long fulltext for simple text search
            max_chars = 50000
            truncated_fulltext = self.fulltext[:max_chars] + "..." if len(self.fulltext) > max_chars else self.fulltext
            parts.append(f"Content: {truncated_fulltext}")

        return "\n\n".join(parts)


def _source_for_path(path: Path) -> str:
    """The ``fulltextSource`` tag recorded for text extracted from ``path``."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".html", ".htm"}:
        return "html"
    return "file"


def _pool_context():
    """Multiprocessing context for the extraction pool.

    Never plain ``fork`` where something safer exists: by the time a pool
    starts, the parent has threads of its own (ChromaDB, the embedding
    clients), and a child forked while another thread holds a lock can wait
    for it forever. A hung worker then blocks the pool's shutdown, and with it
    the whole run. ``forkserver`` forks from a clean single-threaded helper.
    The worker needs nothing from the parent (a path and an int in, text out;
    the initializer only sets log levels), so it behaves the same under it.
    Returns None, the platform default, where there is no forkserver (Windows;
    macOS already spawns) and in a frozen/packaged app, whose executable
    cannot be re-entered as a forkserver helper.
    """
    import multiprocessing
    import sys

    if getattr(sys, "frozen", False) or "forkserver" not in multiprocessing.get_all_start_methods():
        return None
    return multiprocessing.get_context("forkserver")


@contextmanager
def _extraction_pool(workers: int):
    """A process pool that cannot outlive an interrupted or failed run.

    A normal exit waits for the workers. On any exception (a timeout, Ctrl-C, a
    consumer that stops reading) queued work is cancelled and the workers are
    killed rather than joined, so a stuck worker cannot hang the shutdown.
    """
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_extraction_worker, mp_context=_pool_context())
    try:
        yield pool
    except BaseException:
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in procs:
            with contextlib.suppress(Exception):
                proc.kill()
        raise
    else:
        pool.shutdown(wait=True)


def _init_extraction_worker() -> None:
    """Silence extraction warnings inside a pool worker.

    ``semantic_search`` raises the ``zotero_mcp.extract`` logger to CRITICAL
    for the duration of an indexing run, because a warning printed mid-scan
    corrupts the progress line. That setting lives in the parent interpreter
    and means nothing to a worker process, so without this initializer
    parallel extraction would print warnings that sequential extraction hides
    — and roughly 0.4% of real-world PDFs fail to parse, so it is not rare.
    """
    logging.getLogger("zotero_mcp.extract").setLevel(logging.CRITICAL)
    logging.getLogger("pdfminer").setLevel(logging.ERROR)


# Quality thresholds for falling back to Zotero's ``.zotero-ft-cache`` when
# our own PDF parse comes back incomplete or garbled (#932).
_FT_CACHE_LENGTH_RATIO = 0.8
_FT_CACHE_GARBLED_WORD_SHARE = 0.5
_FT_CACHE_CLEAN_WORD_SHARE = 0.7


def _strip_edge_punct(token: str) -> str:
    """Strip leading and trailing Unicode punctuation/symbol characters."""
    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start])[0] in ("P", "S"):
        start += 1
    while end > start and unicodedata.category(token[end - 1])[0] in ("P", "S"):
        end -= 1
    return token[start:end]


def _word_share(text: str) -> float:
    """Fraction of whitespace tokens that look like real words (2+ letters)."""
    tokens = text.split()
    if not tokens:
        return 0.0
    words = 0
    for tok in tokens:
        stripped = _strip_edge_punct(tok)
        if len(stripped) < 2:
            continue
        letters = sum(ch.isalpha() for ch in stripped)
        if letters >= 2 and (letters / len(stripped)) >= 0.7:
            words += 1
    return words / len(tokens)


def _should_prefer_zotero_cache(
    parsed: str, cached: str, *, truncated: bool = False
) -> bool:
    """Return True when Zotero's ``.zotero-ft-cache`` is clearly better than our parse.

    Covers two failure modes observed on real publisher PDFs (#932):
    - **Incomplete parse**: our parser lost most of the text (e.g. text inside
      form XObjects), so the normalized parse is under 80% of Zotero's text.
      Skipped when ``truncated`` is True because a page-capped read is
      expected to be shorter than Zotero's full-document cache (#448).
    - **Garbled parse**: embedded font encoding / missing ``ToUnicode`` maps
      produce symbol junk (word share < 50%) while Zotero's cache is readable
      (word share >= 70%).
    """
    cached_norm = " ".join(cached.split())
    if not cached_norm:
        return False
    parsed_norm = " ".join(parsed.split())
    if not parsed_norm:
        return True

    parsed_ws: float | None = None
    cached_ws: float | None = None

    if not truncated and len(parsed_norm) < _FT_CACHE_LENGTH_RATIO * len(cached_norm):
        parsed_ws = _word_share(parsed_norm)
        cached_ws = _word_share(cached_norm)
        # Never downgrade from clean parsed text to a garbled cache.
        if not (
            cached_ws < _FT_CACHE_GARBLED_WORD_SHARE
            and parsed_ws >= _FT_CACHE_CLEAN_WORD_SHARE
        ):
            return True

    if parsed_ws is None:
        parsed_ws = _word_share(parsed_norm)
    if parsed_ws < _FT_CACHE_GARBLED_WORD_SHARE:
        if cached_ws is None:
            cached_ws = _word_share(cached_norm)
        if cached_ws >= _FT_CACHE_CLEAN_WORD_SHARE:
            return True

    return False


def _extract_worker_detailed(path_str: str, max_pages: int) -> tuple[str, bool]:
    """Parse one attachment in a pool worker, returning ``(text, truncated)``.

    Returns ``("", False)`` rather than raising: a corrupt PDF is ordinary in
    a real library, and one bad file must not take down a pool worker.
    """
    try:
        doc = extract_file(Path(path_str), max_pages=max_pages)
        return (doc.text, doc.truncated) if doc else ("", False)
    except Exception:
        return ("", False)


def _extract_worker(path_str: str, max_pages: int) -> str:
    """Parse one attachment. Runs in a pool worker, so it must be top-level.

    Returns "" rather than raising: a corrupt PDF is ordinary in a real
    library, and one bad file must not take down a pool worker.
    """
    return _extract_worker_detailed(path_str, max_pages)[0]


# ---------------------------------------------------------------------------
# #167 SQLite metadata search backend
#
# Direct-SQL equivalents of the pyzotero-based filtering in
# tools/search.py's search_items / advanced_search, active only when
# ZOTERO_SEARCH_BACKEND=sqlite (see utils.get_search_backend()). Each entry
# point returns None when it hits a condition/operator/itemType expression it
# doesn't support, so the caller can fall back to the existing pyzotero path
# — that path remains the correctness safety net.
# ---------------------------------------------------------------------------

# Operators supported by zotero_advanced_search's conditions today (must stay
# in sync with tools/search.py's own `valid_operations` set).
_VALID_CONDITION_OPERATIONS = frozenset({
    "is", "isNot", "contains", "doesNotContain", "beginsWith", "endsWith",
    "isGreaterThan", "isLessThan", "isBefore", "isAfter",
})

# field.lower() -> canonical field name, mirroring tools/search.py's
# advanced_search field_aliases (author/authors/creators/tags handled
# separately since they're multi-valued).
_CONDITION_FIELD_ALIASES = {
    "itemtype": "itemType",
    "dateadded": "dateAdded",
    "datemodified": "dateModified",
    "doi": "DOI",
}

# Field resolution, the way the Zotero client does it (#570): never a literal
# fieldID. A field is looked up by name, and a *base* field (title, date,
# publicationTitle) resolves per item type through baseFieldMappingsCombined —
# a case's title is `caseName`, a webpage's publicationTitle `websiteTitle` —
# falling back to the base field's own ID: `override || baseFieldID`, as
# Zotero.ItemFields.getFieldIDFromTypeAndBase plus Item.getField have it.
# The ...Combined table is the one that also sees plugin-defined types.
#
# abstractNote, DOI, extra and url have no mappings and take the plain forms.
# Every name passed here is a core Zotero field, hence `fields` rather than
# `fieldsCombined`. A caller-supplied name (advanced search on any field) never
# reaches the interpolating form: it is checked against the `fields` table and
# bound as a parameter (``bound=True``, see `_resolved_field_subquery`).
_BOUND_FIELD_ID = "(SELECT fieldID FROM fields WHERE fieldName = ?)"


def _field_id(field_name: str, bound: bool = False) -> str:
    """The fieldID as an uncorrelated scalar subquery, which SQLite evaluates
    once per statement. Joining `fields` instead scans it for every outer row
    (it has no index on fieldName): 3x slower on the keyword search.

    ``bound=True`` emits a ``?`` placeholder in place of the name, for a name
    that did not come from this module's own constants."""
    if bound:
        return _BOUND_FIELD_ID
    return f"(SELECT fieldID FROM fields WHERE fieldName = '{field_name}')"


def _base_field_resolved_join(
    alias: str, base_field_name: str, item_alias: str = "i"
) -> str:
    """LEFT JOIN chain projecting `{alias}_val.value` for a base field,
    resolved against the type of ``item_alias`` — the outer ``items`` alias,
    which the note and annotation searches point at a parent (``pi``/``gpi``).
    """
    field_id = _field_id(base_field_name)
    return f"""
    LEFT JOIN baseFieldMappingsCombined {alias}_map
        ON {alias}_map.itemTypeID = {item_alias}.itemTypeID
        AND {alias}_map.baseFieldID = {field_id}
    LEFT JOIN itemData {alias}_data ON {item_alias}.itemID = {alias}_data.itemID
        AND {alias}_data.fieldID = COALESCE({alias}_map.fieldID, {field_id})
    LEFT JOIN itemDataValues {alias}_val ON {alias}_data.valueID = {alias}_val.valueID
    """


def _plain_field_join(alias: str, field_name: str, item_alias: str = "i") -> str:
    """The same projection for a field with no base-field mapping."""
    return f"""
    LEFT JOIN itemData {alias}_data ON {item_alias}.itemID = {alias}_data.itemID
        AND {alias}_data.fieldID = {_field_id(field_name)}
    LEFT JOIN itemDataValues {alias}_val ON {alias}_data.valueID = {alias}_val.valueID
    """


def _base_field_resolved_subquery(
    base_field_name: str,
    item_alias: str = "i",
    value_expr: str = "v.value",
    extra_where: str = "",
    bound: bool = False,
) -> str:
    """`_base_field_resolved_join` as a correlated scalar subquery, the shape
    a WHERE condition needs. ``value_expr`` lets the date variants (display
    half, ISO prefix, year) share it. ``bound`` leaves the field name as two
    ``?`` placeholders (the caller binds the name twice, ahead of its other
    parameters).
    """
    field_id = _field_id(base_field_name, bound)
    return (
        f"(SELECT {value_expr} FROM itemData d "
        f"JOIN itemDataValues v ON d.valueID = v.valueID "
        f"LEFT JOIN baseFieldMappingsCombined m "
        f"ON m.itemTypeID = {item_alias}.itemTypeID AND m.baseFieldID = {field_id} "
        f"WHERE d.itemID = {item_alias}.itemID "
        f"AND d.fieldID = COALESCE(m.fieldID, {field_id}){extra_where})"
    )


def _plain_field_subquery(field_name: str, item_alias: str = "i") -> str:
    """Scalar-subquery counterpart to `_plain_field_join`."""
    return (
        f"(SELECT v.value FROM itemData d "
        f"JOIN itemDataValues v ON d.valueID = v.valueID "
        f"WHERE d.itemID = {item_alias}.itemID AND d.fieldID = {_field_id(field_name)})"
    )


# Single-valued fields resolvable to one scalar SQL expression correlated on
# the outer query's `i` (items) / `it` (itemTypes) aliases.
def _resolved_field_subquery() -> str:
    """Scalar subquery for any validated Zotero field, the field name bound
    twice. A base field resolves per item type (publisher of a thesis is
    `university`); any other field has no mapping and falls back to its own
    ID, so one form serves both."""
    return _base_field_resolved_subquery("", bound=True)


_SIMPLE_FIELD_SQL = {
    # `title` and `publicationTitle` are base fields — a case's title lives in
    # caseName, a webpage's publicationTitle in websiteTitle (#570). Matching
    # them unresolved is what let advanced_search_sql contradict itself: a
    # base-resolved SELECT over a non-resolved WHERE, so `title contains X`
    # missed items whose *returned* title plainly matched.
    "title": _base_field_resolved_subquery("title"),
    "abstractNote": _plain_field_subquery("abstractNote"),
    # "date" is handled separately below (_DATE_DISPLAY_SQL / _DATE_RANGE_SQL)
    # — it needs an operator-aware expression, unlike every other field here.
    "DOI": _plain_field_subquery("DOI"),
    "url": _plain_field_subquery("url"),
    "publicationTitle": _base_field_resolved_subquery("publicationTitle"),
    "dateAdded": "i.dateAdded",
    "dateModified": "i.dateModified",
    "itemType": "it.typeName",
}

# Zotero stores the "date" field as a multipart string in itemDataValues.value:
# "<ISO YYYY-MM-DD, 00 for missing parts> <original user-typed text>" (e.g.
# "2016-10-01 October 1, 2016", "2021-07-00 07/2021", "0000-00-00 <unparseable
# text>"), confirmed against Zotero's own source (Zotero.Date.strToMultipart /
# item.js's setField). The pyzotero/web-API "date" field returns ONLY the
# display half (Zotero.Date.multipartToStr strips the ISO prefix before
# returning it) — so a condition needs a DIFFERENT substring depending on the
# operator, to match what each one is really comparing:
#   - is/isNot/contains/doesNotContain/beginsWith/endsWith: the display text
#     only (_DATE_DISPLAY_SQL) — matching what the API's "date" field is.
#   - isGreaterThan/isLessThan/isBefore/isAfter: the first 10 chars, i.e. the
#     ISO portion (_DATE_RANGE_SQL) — Zotero's own search.js does exactly this
#     (`SUBSTR(value, 1, 10)`) for date range queries, since lexicographic
#     comparison of "YYYY-MM-DD" strings is chronologically correct but
#     comparing arbitrary display text ("October 1, 2016" vs "2020") is not.
# "year" similarly mirrors Zotero's own item.js (`getField('date', true,
# true).substr(0, 4)`) and searchConditions.js (`SUBSTR(value, 1, 4)`): the
# first 4 characters of the RAW multipart value, which is always the ISO
# year regardless of display format. Note this deliberately diverges from
# tools/search.py's `_extract_values`, which takes `date[:4]` off the
# *display* string and is wrong whenever that doesn't start with a year
# (i.e. most non-ISO-typed dates) — a pre-existing bug, not something to
# replicate; see the plan's Phase D bug list.
_RANGE_OPERATIONS = frozenset({"isGreaterThan", "isLessThan", "isBefore", "isAfter"})

# `date` is a base field too: a case's is dateDecided, a statute's
# dateEnacted, a patent's issueDate (#570). All three variants resolve it, so
# a date/year condition can reach those items at all — and so that the same
# item is not displayed with a date it cannot be filtered by.
_DATE_DISPLAY_SQL = _base_field_resolved_subquery(
    "date", value_expr="SUBSTR(v.value, INSTR(v.value, ' ') + 1)"
)
_DATE_RANGE_SQL = _base_field_resolved_subquery(
    "date", value_expr="SUBSTR(v.value, 1, 10)"
)
_YEAR_FIELD_SQL = _base_field_resolved_subquery(
    "date",
    value_expr="SUBSTR(v.value, 1, 4)",
    extra_where=" AND LENGTH(v.value) >= 4",
)

# The display half of the multipart date, for the hydration projections
# below. Conditions get this via _DATE_DISPLAY_SQL; the projections that build
# the returned item need it too, or every rendered date carries Zotero's
# internal ISO prefix ("2025-05-29 2025-05-29", "2017-00-00 2017"). INSTR
# returns 0 when there is no space, and SUBSTR(v, 1) is then the whole value,
# so a non-multipart value passes through unchanged.
_DATE_DISPLAY_EXPR = "SUBSTR({col}, INSTR({col}, ' ') + 1)"
_CREATOR_NAME_EXPR = "TRIM(COALESCE(c.firstName, '') || ' ' || COALESCE(c.lastName, ''))"

# The shared item-metadata projection used by both search_items_sql and
# advanced_search_sql — everything row_to_api_item() needs to build a
# pyzotero-shaped item dict, correlated on `i` (items) via a leading
# `WHERE i.libraryID IN (...)`. Built by `_item_hydration_select`, which
# sizes that IN list; a global search (#163) passes every accessible
# library rather than one.
_ITEM_HYDRATION_SELECT_TEMPLATE = (
    """
    SELECT i.itemID, i.key, i.libraryID, it.typeName as itemType, i.dateAdded, i.dateModified,
           title_val.value as title, abstract_val.value as abstractNote,
           SUBSTR(date_val.value, INSTR(date_val.value, ' ') + 1) as date, doi_val.value as DOI, pub_val.value as publicationTitle
    FROM items i
    JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
    """
    + _base_field_resolved_join("title", "title")
    + _plain_field_join("abstract", "abstractNote")
    + _base_field_resolved_join("date", "date")
    + _plain_field_join("doi", "DOI")
    + _base_field_resolved_join("pub", "publicationTitle")
    + """
    WHERE i.libraryID IN ({library_placeholders})
    AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
"""
)


def _item_hydration_select(library_count: int) -> str:
    """`_ITEM_HYDRATION_SELECT_TEMPLATE` sized for `library_count` libraries.

    The caller binds one parameter per library, ahead of every other
    parameter in the statement.
    """
    return _ITEM_HYDRATION_SELECT_TEMPLATE.format(
        library_placeholders=",".join("?" * library_count)
    )


def _like_or_eq(expr: str, operation: str, value: str) -> tuple[str, list]:
    """Build a single-value SQL comparison for one condition operator.

    ``isNot``/``doesNotContain`` are translated to their positive counterpart
    here (``is``/``contains``) — callers needing the true negated semantics
    (a value must be present AND not match) wrap the result themselves; see
    ``_scalar_condition`` and the creator/tag EXISTS builders below, which
    both replicate search_semantics.matches()'s rule that a missing/empty
    value never satisfies *any* operator, negated or not.

    Equality and pattern comparisons run against ``zsearch_norm(expr)`` rather
    than the raw column, so SQL folds the stored value exactly as
    ``search_semantics.compare`` folds it in Python. Without that the two
    backends disagree on every accented spelling. Range comparisons stay
    unwrapped — see ``search_semantics.sql_expression``.
    """
    positive = _semantics.POSITIVE_OF.get(operation, operation)
    target = _semantics.sql_expression(expr, positive)

    if positive == "is":
        return f"{target} = ?", [_semantics.normalize(value)]
    if positive in _semantics.PATTERN_OPS:
        pattern = _semantics.like_pattern(
            positive, _semantics.escape_like(_semantics.normalize(value))
        )
        return f"{target} LIKE ? ESCAPE '{_semantics.LIKE_ESCAPE}'", [pattern]
    if positive in ("isGreaterThan", "isAfter"):
        return f"{target} > ?", [value]
    if positive in ("isLessThan", "isBefore"):
        return f"{target} < ?", [value]
    raise AssertionError(f"unreachable: unvalidated operation {operation!r}")


def _scalar_condition(expr: str, operation: str, value: str) -> tuple[str, list]:
    """Condition SQL for a single-valued field (title, date, itemType, ...).

    A negated operator matches an item that simply *has no value* for the
    field: an item with no ``publicationTitle`` does not contain "Nature", so
    ``publicationTitle doesNotContain "Nature"`` returns it. That mirrors
    tools/search.py's ``_extract_values``, which yields ``[""]`` rather than
    ``[]`` for an absent scalar — the same choice it documents explicitly for
    ``collection``.

    The "empty satisfies nothing" rule applies only to the genuinely
    multi-valued fields, where ``_extract_values`` really does return an empty
    list; see ``_creator_condition`` and ``_tag_condition``, which keep their
    ``EXISTS`` guards for exactly that reason. Applying it here as well made
    the two backends disagree on every optional field.
    """
    if operation in ("isNot", "doesNotContain"):
        positive_sql, params = _like_or_eq(expr, operation, value)
        return f"(NOT ({positive_sql}))", params
    return _like_or_eq(expr, operation, value)


def _creator_condition(operation: str, value: str) -> tuple[str, list]:
    """Condition SQL for the multi-valued ``creator`` field.

    ``is``/``contains``/etc. match if ANY creator satisfies the comparison;
    ``isNot``/``doesNotContain`` match only if the item HAS creators and NONE
    of them satisfy the positive form — mirroring `_matches_condition`'s
    ``all(comparisons)`` rule for negated operators.
    """
    cmp_sql, params = _like_or_eq(_CREATOR_NAME_EXPR, operation, value)
    positive_exists = (
        "EXISTS (SELECT 1 FROM itemCreators ic JOIN creators c ON ic.creatorID = c.creatorID "
        f"WHERE ic.itemID = i.itemID AND {cmp_sql})"
    )
    if operation in ("isNot", "doesNotContain"):
        any_exists = "EXISTS (SELECT 1 FROM itemCreators ic2 WHERE ic2.itemID = i.itemID)"
        return f"({any_exists} AND NOT {positive_exists})", params
    return positive_exists, params


def _tag_condition(operation: str, value: str) -> tuple[str, list]:
    """Condition SQL for the multi-valued ``tag`` field (see _creator_condition)."""
    cmp_sql, params = _like_or_eq("t.name", operation, value)
    positive_exists = (
        "EXISTS (SELECT 1 FROM itemTags itg JOIN tags t ON itg.tagID = t.tagID "
        f"WHERE itg.itemID = i.itemID AND {cmp_sql})"
    )
    if operation in ("isNot", "doesNotContain"):
        any_exists = "EXISTS (SELECT 1 FROM itemTags itg2 WHERE itg2.itemID = i.itemID)"
        return f"({any_exists} AND NOT {positive_exists})", params
    return positive_exists, params


# Pattern metacharacters in Zotero's search UI and in SQL LIKE. The
# translation below compares whole tag names, so an entry containing one may
# mean something narrower here than on the API path. Rather than guess which
# reading the caller wanted, decline the query and let them fall back.
_TAG_WILDCARDS = ("%", "*")

# ` OR ` as documented for `zotero_search_items(tag=...)`, and `||` as Zotero's own
# API spells it. Uppercase only: "or" is an ordinary word inside a tag name.
_TAG_OR_SEPARATOR = re.compile(r"\s+OR\s+|\|\|")


def _tag_dsl_condition(entries: list[str]) -> tuple[str, list] | None:
    """Compile the `tag=` boolean DSL into one SQL fragment.

    The syntax is the one `zotero_search_items(tag=...)` documents and pyzotero
    forwards to Zotero's `tag` parameter: entries are ANDed, ` OR ` (or
    Zotero's own `||` spelling) disjoins within an entry, and a leading `-`
    on a term excludes it.

        ["a", "b"]            -> cond(a) AND cond(b)
        ["a OR b"]            -> (cond(a) OR cond(b))
        ["-draft"]            -> NOT cond(draft)
        ["a OR b", "-draft"]  -> (cond(a) OR cond(b)) AND NOT cond(draft)

    Exclusion is a plain `NOT EXISTS`, so an item carrying *no* tags
    satisfies `-draft` — which is what Zotero's API returns. Deliberately
    NOT ``_tag_condition("isNot", ...)``: that implements advanced search's
    "a missing value satisfies nothing" rule for multi-valued fields, a
    different question from this filter's.

    Serving this in SQL is what lets a tag filter take part in a global
    search (#163). Tags are a database-wide table keyed only by name —
    ``tags(tagID, name UNIQUE)``, with no ``libraryID`` — so one tag row is
    shared by items in every library and the condition needs no scoping of
    its own; ``i.libraryID IN (...)`` on the outer query does all of it.

    Returns None for an entry containing a pattern metacharacter, which this
    whole-name comparison cannot honour.
    """
    clauses: list[str] = []
    params: list = []
    for entry in entries:
        terms = [t.strip() for t in _TAG_OR_SEPARATOR.split(entry)]

        term_sql: list[str] = []
        for term in terms:
            negated = term.startswith("-")
            value = term[1:].strip() if negated else term
            if not value:
                continue
            if any(w in value for w in _TAG_WILDCARDS):
                return None
            positive_sql, positive_params = _tag_condition("is", value)
            term_sql.append(f"NOT ({positive_sql})" if negated else positive_sql)
            params.extend(positive_params)
        if not term_sql:
            continue
        clauses.append(f"({' OR '.join(term_sql)})")

    if not clauses:
        return None
    return " AND ".join(clauses), params


def _base_field_ids_sql(base_field: str) -> str:
    """The base field's own fieldID plus every type-specific field mapped to it."""
    field_id = _field_id(base_field)
    return (
        f"SELECT {field_id} UNION ALL SELECT fieldID "
        f"FROM baseFieldMappingsCombined WHERE baseFieldID = {field_id}"
    )


def _typed_rows_sql(base_field: str, source: str, condition: str) -> str:
    """itemIDs of the `source` rows (aliased ``r``, with itemID and fieldID)
    that satisfy `condition` and sit in the field the item's own type keeps
    `base_field` in. With `_base_field_ids_sql` narrowing the source, this is
    `_base_field_resolved_join` read from the value side: the same items,
    found without visiting every item in the library.
    """
    field_id = _field_id(base_field)
    return (
        f"SELECT r.itemID FROM {source} r "
        "JOIN items di ON di.itemID = r.itemID "
        "LEFT JOIN baseFieldMappingsCombined m "
        f"ON m.itemTypeID = di.itemTypeID AND m.baseFieldID = {field_id} "
        f"WHERE {condition} AND r.fieldID = COALESCE(m.fieldID, {field_id})"
    )


_NORM = _semantics.SQLITE_NORM_FUNCTION
_LIKE = "LIKE ? ESCAPE '\\'"
_DATA_VALUES = "itemData d JOIN itemDataValues v ON v.valueID = d.valueID"

def _search_ctes(qmode: str, shared: bool) -> str:
    """The folded titles, creators and (in 'everything' mode) tags that
    `_term_match_sql` reads.

    With several terms they are computed once and shared (`shared`), so a
    three-word query does not fold each title and creator three times. SQLite
    would otherwise inline them into each term; the hint exists from 3.35.
    A single term reads them inline, which saves building the temporary table.
    """
    hint = "MATERIALIZED " if shared and sqlite3.sqlite_version_info >= (3, 35) else ""
    ctes = [
        f"norm_title(itemID, fieldID, n) AS {hint}("
        f"SELECT d.itemID, d.fieldID, {_NORM}(v.value) "
        f"FROM {_DATA_VALUES} WHERE d.fieldID IN ({_base_field_ids_sql('title')}))",
        f"norm_creator(creatorID, n) AS {hint}("
        f"SELECT c.creatorID, {_NORM}({_CREATOR_NAME_EXPR}) FROM creators c)",
    ]
    if qmode == "everything":
        ctes.append(
            f"norm_tag(tagID, n) AS {hint}(SELECT t.tagID, {_NORM}(t.name) FROM tags t)"
        )
    return ", ".join(ctes)


def _term_match_sql(term: str, qmode: str) -> tuple[str, list]:
    """SELECT of the itemIDs one keyword-search term matches, with its params.

    Title, a creator's name, and the year when the term is one; in
    'everything' mode also abstract, tags and notes (a note matches itself
    and its parent). Reads the `_search_ctes`.
    """
    pattern = f"%{_semantics.escape_like(term)}%"
    parts = [
        _typed_rows_sql("title", "norm_title", f"r.n {_LIKE}"),
        "SELECT ic.itemID FROM itemCreators ic WHERE ic.creatorID IN ("
        f"SELECT creatorID FROM norm_creator WHERE n {_LIKE})",
    ]
    params: list = [pattern, pattern]
    # Only a year is looked for in the date, and only in its year: the stored
    # value is "2020-05-00 May 2020", where "may", "10" or "-00" would
    # otherwise match thousands of items.
    if re.fullmatch(r"\d{4}", term):
        dates = (
            f"(SELECT d.itemID, d.fieldID FROM {_DATA_VALUES} "
            f"WHERE d.fieldID IN ({_base_field_ids_sql('date')}) "
            "AND SUBSTR(v.value, 1, 4) = ?)"
        )
        parts.append(_typed_rows_sql("date", dates, "1"))
        params.append(term)
    if qmode == "everything":
        parts.append(
            f"SELECT d.itemID FROM {_DATA_VALUES} "
            f"WHERE d.fieldID = {_field_id('abstractNote')} AND {_NORM}(v.value) {_LIKE}"
        )
        parts.append(
            "SELECT itg.itemID FROM itemTags itg WHERE itg.tagID IN ("
            f"SELECT tagID FROM norm_tag WHERE n {_LIKE})"
        )
        # One pass over the notes yields both ids; a standalone note's NULL
        # parent matches no item.
        parts.append(
            "SELECT CASE side.n WHEN 0 THEN n.itemID ELSE n.parentItemID END "
            "FROM itemNotes n CROSS JOIN (SELECT 0 AS n UNION ALL SELECT 1) side "
            f"WHERE {_NORM}(n.note) {_LIKE}"
        )
        params.extend([pattern] * 3)
    return " UNION ".join(parts), params


#: Item ids bound per statement when a list of them is unbounded.
_ID_CHUNK = 900


def _date_sort_key(stored: str | None) -> str:
    """Sort key for a stored date: its ISO half ("2016-10-01", with 00 for a
    part Zotero could not parse), else the first four-digit year in it."""
    if not stored:
        return ""
    if re.match(r"\d{4}-\d{2}-\d{2} ", stored):
        return "" if stored.startswith("0000") else stored[:10]
    match = re.search(r"\b(\d{4})\b", stored)
    return match.group(1) if match else ""


def row_to_api_item(
    row: sqlite3.Row,
    creators: list[dict],
    tags: list[dict],
    library: tuple[int, str] | None = None,
) -> dict:
    """Build a pyzotero-shaped item dict from a search-backend result row.

    Covers exactly the fields the two search tools consume downstream
    (``format_item_result``, the advanced-search sort keys, and — on the
    fallback path — ``_extract_values``) rather than a full item
    representation: no ``version``, ``collections``, ``relations``, etc.

    ``library`` is the row's ``(group_id, display_name)`` from
    ``get_library_labels``. When given, it is attached under the top-level
    ``library`` key in the same shape real pyzotero items carry, so a
    global search's results (#163) can name where each hit came from and
    the SQL and API paths stay interchangeable.
    """
    data = {
        "key": row["key"],
        "itemType": row["itemType"],
        "title": row["title"] or "",
        "date": row["date"] or "",
        "dateAdded": _api_timestamp(row["dateAdded"]),
        "dateModified": _api_timestamp(row["dateModified"]),
        "abstractNote": row["abstractNote"] or "",
        "DOI": row["DOI"] or "",
        "publicationTitle": row["publicationTitle"] or "",
        "creators": creators,
        "tags": tags,
    }
    item = {"key": row["key"], "data": data}
    if library is not None:
        group_id, name = library
        item["library"] = {
            "id": group_id,
            "type": "user" if group_id == PERSONAL_LIBRARY_GROUP_ID else "group",
            "name": name,
        }
    return item


#: Set to "0" to always read zotero.sqlite in place with ``immutable=1``, never
#: from a WAL-inclusive copy. An escape hatch for very large databases, where
#: each copy costs as much as the file is big.
DB_SNAPSHOT_ENV_VAR = "ZOTERO_MCP_DB_SNAPSHOT"

#: Minimum seconds between two copies of the same database. A changed WAL
#: inside this window keeps serving the current copy, so a burst of writes
#: from Zotero costs one copy, not one per write. Matters for multi-GB
#: databases read through the SQLite backend; "0" refreshes on every change.
DB_SNAPSHOT_MIN_INTERVAL_ENV_VAR = "ZOTERO_MCP_DB_SNAPSHOT_MIN_INTERVAL"
_DEFAULT_SNAPSHOT_MIN_INTERVAL = 5.0


def _snapshot_min_interval() -> float:
    raw = os.environ.get(DB_SNAPSHOT_MIN_INTERVAL_ENV_VAR, "").strip()
    try:
        return max(0.0, float(raw)) if raw else _DEFAULT_SNAPSHOT_MIN_INTERVAL
    except ValueError:
        return _DEFAULT_SNAPSHOT_MIN_INTERVAL


# Bumped each time this process is about to write to Zotero. A snapshot copied
# under an older value is stale: the next read takes one fresh copy regardless of
# the throttle, then the throttle applies again. Kept apart from _snapshot_lock
# so a write never waits for a copy in progress.
_write_gen = 0
_write_gen_lock = threading.Lock()


def note_local_write() -> None:
    """Mark the current database copy stale; see _wal_snapshot_path."""
    global _write_gen
    with _write_gen_lock:
        _write_gen += 1


# One snapshot per database for the whole process, because readers are opened
# per tool call: a copy per reader would copy the database on every call.
_snapshot_lock = threading.Lock()
_snapshots: dict[str, tuple[tuple, str, float, int]] = {}

#: Snapshot directories are named ``zotero_mcp_db_<pid>_<random>`` so a later
#: process can tell whose they are. Copies from before the pid was recorded
#: are only removed once they are this old.
_SNAPSHOT_PREFIX = "zotero_mcp_db_"
_LEGACY_SNAPSHOT_MAX_AGE = 7 * 24 * 3600
_swept_stale_snapshots = False

# Windows cannot delete a file that has an open SQLite connection, and
# ``rmtree(ignore_errors=True)`` fails silently on it. Readers are tracked so
# the exit cleanup can close them first, and a replaced copy that could not be
# deleted yet is remembered and retried on the next copy and at exit.
_open_readers: "weakref.WeakSet[LocalZoteroReader]" = weakref.WeakSet()
_superseded_snapshots: set[str] = set()


def _remove_snapshot_dir(path: str) -> bool:
    """Delete one copy's directory; True when it is gone."""
    shutil.rmtree(path, ignore_errors=True)
    return not os.path.exists(path)


def _retry_superseded_snapshots() -> None:
    for path in list(_superseded_snapshots):
        if _remove_snapshot_dir(path):
            _superseded_snapshots.discard(path)


_IS_WINDOWS = os.name == "nt"


def _windows_pid_alive(pid: int) -> bool:
    """Whether ``pid`` is a running process, asked of the Windows kernel.

    OpenProcess fails with ERROR_ACCESS_DENIED for a process that exists but
    belongs to someone else, and with ERROR_INVALID_PARAMETER for a pid no
    process holds. A handle to a process that has exited but is not yet reaped
    reports an exit code other than STILL_ACTIVE. Anything unexpected counts as
    alive, so a copy is kept rather than deleted.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    process_query_limited_information = 0x1000
    error_invalid_parameter = 87
    still_active = 259

    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return ctypes.get_last_error() != error_invalid_parameter
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int) -> bool:
    if _IS_WINDOWS:
        # os.kill(pid, 0) is not a liveness probe on Windows: signal 0 equals
        # CTRL_C_EVENT there, so it can send Ctrl+C to processes on the
        # console, and a failure is a generic OSError. Ask the kernel instead;
        # where that is not possible, say "alive" and let the sweep fall back
        # to the age rule.
        try:
            return _windows_pid_alive(pid)
        except (AttributeError, OSError):
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # Exists but belongs to someone else (EPERM), or the platform
        # cannot tell: keep the directory.
        return True
    return True


def _sweep_stale_snapshots() -> None:
    """Remove snapshot directories left behind by processes that are gone.

    ``_remove_snapshots`` runs at exit, but not when the process is stopped
    by a signal: SIGTERM from launchd, systemd or Docker, or SIGKILL. Each
    such stop used to leave a full copy of the user's library in the temp
    directory, one per restart. Runs once per process, before its first copy.
    """
    global _swept_stale_snapshots
    if _swept_stale_snapshots:
        return
    _swept_stale_snapshots = True
    tmp = tempfile.gettempdir()
    try:
        names = os.listdir(tmp)
    except OSError:
        return
    now = time.time()
    for name in names:
        if not name.startswith(_SNAPSHOT_PREFIX):
            continue
        path = os.path.join(tmp, name)
        owner = name[len(_SNAPSHOT_PREFIX):].split("_", 1)[0]
        try:
            if owner.isdigit() and "_" in name[len(_SNAPSHOT_PREFIX):]:
                pid = int(owner)
                if pid == os.getpid():
                    continue
                # Where liveness cannot be probed (Windows) only old copies go.
                if _pid_alive(pid) and not (
                    _IS_WINDOWS and now - os.path.getmtime(path) >= _LEGACY_SNAPSHOT_MAX_AGE
                ):
                    continue
            elif now - os.path.getmtime(path) < _LEGACY_SNAPSHOT_MAX_AGE:
                continue
            if not os.path.isdir(path) or os.path.islink(path):
                continue
        except OSError:
            continue
        shutil.rmtree(path, ignore_errors=True)


@atexit.register
def _remove_snapshots() -> None:
    """Delete this process's database copies; they hold the whole library.

    Open readers are closed first: on Windows a copy with an open connection
    cannot be deleted, so every short-lived process (each ``zotero-cli`` run)
    used to leave its copy behind. A connection made on another thread cannot
    be closed from here and keeps its copy; the next process's sweep removes it.
    """
    for reader in list(_open_readers):
        try:
            reader.close()
        except Exception:  # a connection owned by another thread, or already gone
            pass
    for _sig, snap, _made_at, _gen in list(_snapshots.values()):
        _remove_snapshot_dir(os.path.dirname(snap))
    _snapshots.clear()
    _retry_superseded_snapshots()


def _file_signature(path: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _wal_snapshot_path(db_path: str) -> str | None:
    """Path to a private copy of ``db_path`` that includes its WAL, or None.

    Zotero keeps its database in WAL mode under an exclusive lock. A normal
    read-only connection is refused while Zotero runs ("database is locked"),
    and ``immutable=1`` gets past the lock by not reading the ``-wal`` file at
    all, so every change since the last checkpoint is invisible: items added
    today, their attachments, edits (#536). Copying the database together
    with its WAL and opening the copy normally lets SQLite apply those frames.

    Returns None when there is nothing in the WAL to apply (the in-place read
    is already current), when snapshots are disabled, or when a copy could not
    be made consistently; callers then read in place as before.

    The copy is reused until either file's size or mtime changes (and, within
    ``ZOTERO_MCP_DB_SNAPSHOT_MIN_INTERVAL`` of the last copy, even then). A write
    made by this process (``note_local_write``) marks the copy stale, so the
    next read copies once whatever the interval says. A file that
    changes while it is being copied is retried, since a checkpoint running
    mid-copy could pair a new main file with an old WAL. SQLite checks WAL
    frame checksums on open, so a WAL copied while Zotero appended to it
    yields the last complete transaction, never a torn one.
    """
    if os.environ.get(DB_SNAPSHOT_ENV_VAR, "").strip() == "0":
        return None
    source = os.path.realpath(db_path)
    wal = source + "-wal"
    wal_sig = _file_signature(wal)
    if wal_sig is None or wal_sig[0] == 0:
        return None

    with _snapshot_lock:
        for _attempt in range(3):
            gen = _write_gen
            before = (_file_signature(source), _file_signature(wal))
            cached = _snapshots.get(source)
            if cached and os.path.exists(cached[1]):
                if cached[0] == before:
                    return cached[1]
                if cached[3] == gen and time.monotonic() - cached[2] < _snapshot_min_interval():
                    # Changed, but copied too recently to copy again; the
                    # next read after the interval picks the change up. A copy
                    # made before our own latest write skips this, once.
                    return cached[1]
            _sweep_stale_snapshots()
            _retry_superseded_snapshots()
            snap_dir = tempfile.mkdtemp(prefix=f"{_SNAPSHOT_PREFIX}{os.getpid()}_")
            snap = os.path.join(snap_dir, "zotero.sqlite")
            try:
                shutil.copyfile(source, snap)
                shutil.copyfile(wal, snap + "-wal")
            except OSError as e:
                shutil.rmtree(snap_dir, ignore_errors=True)
                logger.warning(
                    "Could not copy %s with its WAL (%s); reading it in place, "
                    "which misses changes since Zotero's last checkpoint.", source, e,
                )
                return None
            if (_file_signature(source), _file_signature(wal)) != before:
                shutil.rmtree(snap_dir, ignore_errors=True)
                continue
            if cached:
                # An open connection elsewhere keeps its files alive on POSIX;
                # on Windows it blocks the delete, so the directory is retried
                # once that reader has moved on (next copy, or exit).
                old_dir = os.path.dirname(cached[1])
                if not _remove_snapshot_dir(old_dir):
                    _superseded_snapshots.add(old_dir)
            _snapshots[source] = (before, snap, time.monotonic(), gen)
            return snap
    logger.warning(
        "%s kept changing while it was being copied; reading it in place.", source
    )
    return None


# ---------------------------------------------------------------------------
# Full-fidelity readers backing the SQLite library backend (see library.py)
# ---------------------------------------------------------------------------
#
# `row_to_api_item` above hydrates the eleven fields the two search tools
# consume. The readers below hydrate whatever Zotero actually holds, because
# the tools ported onto `LibraryBackend` promise more than search does:
# `zotero_get_item_metadata` advertises "the complete raw Zotero item record",
# `generate_bibtex` reads type-specific fields, and `format_item_metadata`
# renders a trash status out of `data["deleted"]`.
#
# Every reader here answers in a fixed, small number of queries no matter how
# many keys it is handed — the plural signatures are the whole point. Asking
# for N items' children one key at a time costs ~3300x what a single JOIN
# costs on a real-sized library, and paging a 17k-tag library at 100 rows per
# OFFSET query costs ~67x a single SELECT. Both of those shapes exist only
# because the Zotero API is remote; over a local file they are pure waste.

#: Zotero's numeric attachment link modes, spelled as the API spells them.
_LINK_MODES = {
    0: "imported_file",
    1: "imported_url",
    2: "linked_file",
    3: "linked_url",
    4: "embedded_image",
}

#: Zotero's numeric annotation types, spelled as the API spells them; the one
#: map for every reader here.
# Zotero.Annotations.ANNOTATION_TYPE_* (chrome/content/zotero/xpcom/
# annotations.js:31-36), spelled as data/items.js:526-548 names them. Type 6
# ("text") arrived after this map was written, so it resolved to "" — which
# reaches the user as `[KEY] : ...` in tools/retrieval.py and as an empty
# "type" in cli_json.py, and would defeat any display title keyed on the type.
_ANNOTATION_TYPES = {
    1: "highlight", 2: "note", 3: "image", 4: "ink", 5: "underline", 6: "text",
}


def _api_timestamp(value: str | None) -> str:
    """Zotero stores 'YYYY-MM-DD HH:MM:SS'; the API returns ISO 8601 UTC."""
    if not value:
        return ""
    if " " in value and not value.endswith("Z"):
        return value.replace(" ", "T") + "Z"
    return value


def _api_date_field(value: str | None) -> str:
    """Strip Zotero's sort prefix off a stored ``date`` value.

    Dates are stored multipart — ``"2011-03-00 March 2011"`` — with the
    user's own spelling after the first space, which is the only part the
    API returns. Mirrors the SUBSTR in `_ITEM_HYDRATION_SELECT_TEMPLATE`.
    """
    if not value:
        return ""
    return value.split(" ", 1)[1] if " " in value else value


def _api_filename(zotero_path: str | None) -> str:
    """The bare filename the API reports for an attachment.

    Stored paths are prefixed (``storage:foo.pdf``, ``attachments:a/b.pdf``)
    or absolute; the API's ``filename`` is just the basename either way.
    """
    if not zotero_path:
        return ""
    tail = zotero_path.split(":", 1)[1] if ":" in zotero_path[:12] else zotero_path
    return tail.rsplit("/", 1)[-1]


def _row_to_full_api_item(
    row,
    fields: dict[str, str],
    creators: list[dict],
    tags: list[dict],
    collections: list[str],
    relations: dict[str, object],
    library: tuple[int, str] | None,
    retracted: bool = False,
) -> dict:
    """Build a complete pyzotero-shaped item record from one hydrated row.

    The counterpart to `row_to_api_item` for callers that need the whole
    record rather than the search projection: every ``itemData`` field under
    its own name, the side-table fields for notes/attachments/annotations,
    plus ``version``, ``collections``, ``relations``, ``parentItem`` and the
    ``deleted`` flag the API sets on trashed items.
    """
    item_type = row["itemType"]
    data: dict = {
        "key": row["key"],
        "version": row["version"],
        "itemType": item_type,
        "dateAdded": _api_timestamp(row["dateAdded"]),
        "dateModified": _api_timestamp(row["dateModified"]),
        "tags": tags,
        "collections": collections,
        "relations": relations,
    }

    for name, value in fields.items():
        # Every field on the `date` base field is stored multipart, not only
        # the one named "date": a case's dateDecided, a patent's issueDate.
        if name == "accessDate":
            value = _api_timestamp(value)
        elif name == "date" or _schema.base_field_of(item_type, name) == "date":
            value = _api_date_field(value)
        data[name] = value

    if item_type not in ("attachment", "note", "annotation"):
        data["creators"] = creators

    if row["parentKey"]:
        data["parentItem"] = row["parentKey"]

    if item_type == "note":
        data["note"] = row["noteBody"] or ""
        # Zotero derives a note's title from its first line and stores it;
        # `item_display_title` recomputes the same thing from the body, so
        # only surface it when Zotero actually has one.
        if row["noteTitle"]:
            data["title"] = row["noteTitle"]
    elif item_type == "attachment":
        data["linkMode"] = _LINK_MODES.get(row["linkMode"], "")
        data["contentType"] = row["contentType"] or ""
        data["filename"] = _api_filename(row["path"])
    elif item_type == "annotation":
        data["annotationType"] = _ANNOTATION_TYPES.get(row["annType"], "")
        data["annotationText"] = row["annText"] or ""
        data["annotationComment"] = row["annComment"] or ""
        data["annotationColor"] = row["annColor"] or ""
        data["annotationPageLabel"] = row["annPageLabel"] or ""
        data["annotationSortIndex"] = row["annSortIndex"] or ""
        data["annotationPosition"] = row["annPosition"] or ""

    if row["deleted"]:
        data["deleted"] = 1

    if retracted:
        data["retracted"] = True

    item = {"key": row["key"], "version": row["version"], "data": data}
    if library is not None:
        group_id, name = library
        item["library"] = {
            "id": group_id,
            "type": "user" if group_id == PERSONAL_LIBRARY_GROUP_ID else "group",
            "name": name,
        }
    return item


def _row_to_api_collection(row) -> dict:
    """Build a pyzotero-shaped collection record from a hydrated row."""
    return {
        "key": row["key"],
        "version": row["version"],
        "data": {
            "key": row["key"],
            "version": row["version"],
            "name": row["collectionName"] or "",
            "parentCollection": row["parentKey"] or False,
            "relations": {},
            **({"deleted": 1} if row["deleted"] else {}),
        },
    }


class LocalZoteroReader:
    """
    Direct SQLite reader for Zotero's local database.

    Provides fast access to item metadata and fulltext for semantic search
    without going through the Zotero API.
    """

    # Class-level fallbacks so subclasses that bypass __init__ (test stubs do
    # this) still work — with the transient fulltext cache OFF, so they can
    # never write into the user's real cache directory.
    extraction_workers: int = 1
    fulltext_cache_enabled: bool = False
    reuse_pdf_parse: bool = False
    config_path: str | None = None
    _library_labels: dict[int, tuple[int, str]] | None = None
    _field_names: frozenset[str] | None = None

    def __init__(
        self,
        db_path: str | None = None,
        pdf_max_pages: int | None = None,
        attachment_priority=None,
        extraction_workers: int = 1,
        fulltext_cache_enabled: bool = False,
        config_path: str | None = None,
        reuse_pdf_parse: bool = False,
    ):
        """
        Initialize the local database reader.

        Args:
            db_path: Optional path to zotero.sqlite. If None, auto-detect.
            pdf_max_pages: Maximum pages to extract from PDFs.
            attachment_priority: Order in which attachment kinds are tried
                for an item with several readable files. None means the
                default (PDF > HTML > rest).
            extraction_workers: How many PDFs :meth:`extract_fulltext_for_items`
                may parse at once. 1 (the default) keeps the historical fully
                sequential behaviour. Higher values fan out over a process
                pool — processes rather than threads because pdf-inspector
                holds the GIL while parsing, so threads scale at ~1.1x while
                processes reach ~6x.
            fulltext_cache_enabled: Whether to read/write the transient
                plain-text cache (see the :mod:`.fulltext_cache` module).
                Off by default: callers that extract under a *different* page
                cap than indexing uses (``zotero_get_item_fulltext`` does)
                would otherwise poison the cache with truncated text.
            config_path: Semantic-search config path, used only to locate the
                fulltext cache directory next to it.
            reuse_pdf_parse: Serve repeat reads of an unchanged PDF from the
                in-process parse memo (``extract_pdf(reuse=True)``). For
                interactive tools; indexing leaves it off.
        """
        self.db_path = db_path or self._find_zotero_db()
        self._connection: sqlite3.Connection | None = None
        # (library ids) -> whether a full scan beats the (libraryID, key)
        # index for them; valid for the lifetime of one connection.
        self._scan_choice: dict[tuple[int, ...], bool] = {}
        self._library_labels: dict[int, tuple[int, str]] | None = None
        self._field_names: frozenset[str] | None = None
        self.pdf_max_pages: int | None = pdf_max_pages
        self.attachment_priority: tuple[str, ...] = normalize_attachment_priority(
            attachment_priority
        )
        self.extraction_workers: int = max(1, int(extraction_workers or 1))
        self.fulltext_cache_enabled: bool = fulltext_cache_enabled
        self.config_path: str | None = config_path
        self.reuse_pdf_parse: bool = reuse_pdf_parse
        # So the exit cleanup can close this reader's connection before it
        # deletes the database copy the connection has open.
        _open_readers.add(self)

    def _find_zotero_db(self) -> str:
        """
        Auto-detect the Zotero database location.

        Resolution order:
        1. The ``ZOTERO_DB_PATH`` environment variable.
        2. A custom data directory configured in Zotero's preferences
           (``extensions.zotero.dataDir`` in the profile's prefs.js).
        3. The default data directory (``~/Zotero``).

        Returns:
            Path to zotero.sqlite file.

        Raises:
            FileNotFoundError: If database cannot be located.
        """
        env_path = os.getenv("ZOTERO_DB_PATH")
        if env_path:
            db_path = Path(env_path).expanduser()
            if db_path.is_file():
                return str(db_path)
            raise FileNotFoundError(
                f"ZOTERO_DB_PATH is set to {db_path}, but no file exists there."
            )

        # A data directory configured in Zotero's own preferences is
        # authoritative; a leftover ~/Zotero from an old install is not.
        candidates = [
            data_dir / "zotero.sqlite" for data_dir in _data_dirs_from_profiles()
        ]
        candidates.append(Path.home() / "Zotero" / "zotero.sqlite")
        if platform.system() == "Windows":
            # Fallback to XP/2000 location
            candidates.append(
                Path(os.path.expanduser("~/Documents and Settings"))
                / os.getenv("USERNAME", "")
                / "Zotero"
                / "zotero.sqlite"
            )

        seen: set[str] = set()
        checked: list[Path] = []
        for db_path in candidates:
            if str(db_path) in seen:
                continue
            seen.add(str(db_path))
            checked.append(db_path)
            if db_path.is_file():
                return str(db_path)

        raise FileNotFoundError(
            "Could not locate the Zotero database (checked: "
            + ", ".join(str(c) for c in checked)
            + "). If Zotero stores its data in a custom location, set the "
            "ZOTERO_DB_PATH environment variable to your zotero.sqlite file "
            "or configure the path by running `zotero-mcp setup`."
        )

    def _read_target(self) -> tuple:
        """What a new connection would read: a WAL snapshot, or the file in place.

        The in-place form carries the file's signature because an
        ``immutable=1`` connection may keep serving pages it cached before
        Zotero checkpointed into the file.
        """
        snapshot = _wal_snapshot_path(self.db_path)
        if snapshot:
            return ("snapshot", snapshot)
        return ("inplace", _file_signature(os.path.realpath(self.db_path)))

    def refresh_if_stale(self) -> bool:
        """Drop the open connection if the database has changed under it.

        A reader kept across tool calls (the SQLite library backend keeps one
        per thread) otherwise answers from whatever it opened first, for the
        life of the process: items added later never appear. Returns True
        when the connection was dropped; the next query reopens it.
        """
        if self._connection is None:
            return False
        if self._read_target() == getattr(self, "_connection_target", None):
            return False
        self.close()
        self._library_labels = None
        self._field_names = None
        return True

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection, creating if needed."""
        if self._connection is None:
            # Zotero runs the database in WAL mode and holds an exclusive lock
            # while it is open, which refuses even read-only connections.
            # immutable=1 skips the lock but also skips the -wal file, so when
            # the WAL holds changes, read a copy that includes it (#536).
            target = self._read_target()
            self._connection_target = target
            if target[0] == "snapshot":
                self._connection = sqlite3.connect(target[1], check_same_thread=True)
            else:
                uri = f"file:{self.db_path}?immutable=1"
                self._connection = sqlite3.connect(uri, uri=True)
            self._connection.row_factory = sqlite3.Row
            # Lets the search backend compare the same folded form of a string
            # that search_semantics.compare() produces in Python.
            _semantics.register_sqlite_functions(self._connection)
        return self._connection

    def _get_storage_dir(self) -> Path:
        """Return the Zotero storage directory path based on database location."""
        # Infer storage directory from database path (same parent directory)
        db_parent = Path(self.db_path).parent
        return db_parent / "storage"

    def _get_base_attachment_path(self) -> Path | None:
        """Read the linked attachment base directory from Zotero's prefs.js.

        Returns the configured ``extensions.zotero.baseAttachmentPath`` or
        ``None`` if the preference is not set or cannot be read. The
        preference lives in the profile directory's prefs.js; a prefs.js
        next to the database is also checked for unusual setups. If multiple
        profiles exist, prefer the profile whose configured data directory
        contains this reader's database.
        """
        db_parent = Path(self.db_path).expanduser().parent
        profile_prefs = _profile_prefs_files()
        matching_profile_prefs = []
        for prefs_path in profile_prefs:
            data_dir = _read_string_pref(prefs_path, "extensions.zotero.dataDir")
            if data_dir and Path(data_dir).expanduser().resolve() == db_parent.resolve():
                matching_profile_prefs.append(prefs_path)

        prefs_files = [db_parent / "prefs.js"]
        prefs_files.extend(matching_profile_prefs or profile_prefs)
        for prefs_path in prefs_files:
            if not prefs_path.exists():
                continue
            value = _read_string_pref(
                prefs_path, "extensions.zotero.baseAttachmentPath"
            )
            if value:
                return Path(value)
        return None

    def _iter_parent_attachments(self, parent_item_id: int):
        """Yield tuples (attachment_key, path, content_type) for a parent item.

        Explicitly trashed attachment rows (the attachment itself is in
        deletedItems; parent-trash inheritance is not checked) are excluded,
        and PDFs are yielded before other content types — otherwise a leftover
        HTML snapshot's .zotero-ft-cache would win over the PDF's in
        _extract_fulltext_for_item.
        """
        conn = self._get_connection()
        query = (
            """
            SELECT ia.itemID as attachmentItemID,
                   ia.parentItemID as parentItemID,
                   ia.path as path,
                   ia.contentType as contentType,
                   att.key as attachmentKey
            FROM itemAttachments ia
            JOIN items att ON att.itemID = ia.itemID
            LEFT JOIN deletedItems d ON d.itemID = ia.itemID
            WHERE ia.parentItemID = ? AND d.itemID IS NULL
            ORDER BY (ia.contentType = 'application/pdf') DESC, ia.itemID
            """
        )
        for row in conn.execute(query, (parent_item_id,)):
            yield row["attachmentKey"], row["path"], row["contentType"]

    def _resolve_attachment_path(self, attachment_key: str, zotero_path: str) -> Path | None:
        """Resolve a Zotero attachment path to a filesystem path.

        Handles four formats:
        - 'storage:filename.pdf' — Zotero-managed storage (most common)
        - 'file:///path/to/file.pdf' — linked file as URL
        - '/absolute/path/to/file.pdf' — linked file as absolute path
        - 'attachments:relative/path.pdf' — Zotero linked attachment base dir
        """
        if not zotero_path:
            return None

        storage_dir = self._get_storage_dir()

        # Zotero-managed storage: 'storage:filename.pdf'
        if zotero_path.startswith("storage:"):
            rel = zotero_path.split(":", 1)[1]
            parts = [p for p in rel.split("/") if p]
            return storage_dir / attachment_key / Path(*parts)

        # Linked file as URL: 'file:///path/to/file.pdf'
        if zotero_path.startswith("file://"):
            from urllib.parse import unquote, urlparse
            parsed = urlparse(zotero_path)
            decoded_path = unquote(parsed.path or "")
            # file:///C:/... on Windows
            if os.name == "nt" and decoded_path.startswith("/") and len(decoded_path) > 2 and decoded_path[2] == ":":
                decoded_path = decoded_path[1:]
            if not decoded_path:
                return None
            return Path(decoded_path)

        # Linked file as absolute path: '/Users/me/papers/file.pdf'
        #
        # The leading-slash test is separate from isabs() on purpose: since
        # Python 3.13 ntpath.isabs() calls "/Users/me/paper.pdf" relative, so a
        # library synced from macOS or Linux and opened on Windows would
        # resolve every linked file to None instead of to a path.
        if zotero_path.startswith("/") or os.path.isabs(zotero_path):
            return Path(zotero_path)

        # Zotero 'attachments:' relative path — resolve against the linked
        # attachment base directory configured in Zotero preferences.
        if zotero_path.startswith("attachments:"):
            rel = zotero_path.split(":", 1)[1]
            parts = [p for p in rel.split("/") if p]
            base = self._get_base_attachment_path()
            if base and base.exists():
                return base / Path(*parts)
            # Fallback: cannot resolve without base path
            return None

        return None

    def _resolve_pdf_max_pages(self) -> int:
        """Page cap for PDF extraction.

        Indexing a whole library shouldn't pull every page of every
        thousand-page book into the embedding store, so an explicit cap
        always applies. A non-positive configured value falls through to the
        env override and then the default rather than meaning "unlimited".
        """
        if isinstance(self.pdf_max_pages, int) and self.pdf_max_pages > 0:
            return self.pdf_max_pages
        try:
            return int(os.getenv("ZOTERO_PDF_MAXPAGES") or DEFAULT_PDF_MAX_PAGES)
        except ValueError:
            return DEFAULT_PDF_MAX_PAGES

    def _extract_doc_from_file(self, file_path: Path) -> ExtractedDoc | None:
        """Parse an attachment file, or None if nothing readable came back.

        Returns the whole document rather than its text: how long the source
        is and whether the page cap cut it short are the parser's to report,
        and a caller that has to re-derive them gets a second source of truth
        (#448).
        """
        return extract_file(
            file_path,
            max_pages=self._resolve_pdf_max_pages(),
            reuse=self.reuse_pdf_parse,
        )

    def _get_fulltext_meta_for_item(self, item_id: int):
        meta = []
        for key, path, ctype in self._iter_parent_attachments(item_id):
            meta.append([key, path, ctype])

        return meta

    def _read_zotero_ft_cache(self, attachment_key: str) -> str | None:
        """Return the text in Zotero's ``.zotero-ft-cache`` for an attachment.

        Zotero writes a plain-text full-text cache next to each indexed PDF /
        EPUB at ``storage/<attachment_key>/.zotero-ft-cache``. It is a
        fallback rather than the primary path: the text is flat pdftotext
        output with no heading structure. (Zotero's pdf-worker does write a
        form feed between pages, so a PDF's cache carries page breaks; other
        formats' caches have none.)

        What it still buys us is reach. It is keyed by attachment key rather
        than filename, so it survives Zotero file-naming drift / non-ASCII
        rewrites (#291), and it covers formats we don't parse ourselves
        (EPUB) as well as files that fail to parse.

        Returns ``None`` if the cache file is absent, empty, or unreadable.
        """
        try:
            cache_path = self._get_storage_dir() / attachment_key / ".zotero-ft-cache"
        except Exception:
            return None
        if not cache_path.exists():
            return None
        try:
            text = cache_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None
        return text or None

    def _scan_storage_for_attachment(
        self, attachment_key: str, ctype: str | None
    ) -> Path | None:
        """Fallback path resolver: find a likely attachment file on disk.

        ``itemAttachments.path`` in the Zotero sqlite is the filename Zotero
        recorded at import time, but the on-disk filename can drift (renames,
        non-ASCII normalization, external sync tools). When the recorded
        path no longer resolves, scan the attachment's own storage folder
        and pick the largest file whose extension is consistent with the
        recorded content type (#291).
        """
        try:
            attachment_dir = self._get_storage_dir() / attachment_key
        except Exception:
            return None
        if not attachment_dir.is_dir():
            return None

        if ctype == "application/pdf":
            wanted_suffixes = {".pdf"}
        elif (ctype or "").startswith("text/html"):
            wanted_suffixes = {".html", ".htm"}
        elif (ctype or "").startswith("application/epub"):
            wanted_suffixes = {".epub"}
        else:
            return None

        candidates: list[Path] = [
            child for child in attachment_dir.iterdir()
            if child.is_file() and child.suffix.lower() in wanted_suffixes
        ]
        if not candidates:
            return None
        # Largest file wins — for PDFs this is almost always the body content
        # rather than a stub or thumbnail.
        return max(candidates, key=lambda p: p.stat().st_size)

    def _resolve_attachment_file(
        self, key: str, path: str | None, ctype: str | None
    ) -> tuple[Path, str] | None:
        """``(resolved_path, category)`` for one attachment row, or None when
        the file is missing or not in a readable category."""
        resolved = self._resolve_attachment_path(key, path or "")
        if not resolved or not resolved.exists():
            # Filename drift fallback: scan the storage folder.
            resolved = self._scan_storage_for_attachment(key, ctype)
            if not resolved or not resolved.exists():
                return None
        category = categorize_attachment(resolved, ctype)
        if category is None:
            return None
        return resolved, category

    def _build_target(
        self, key: str, path: str | None, ctype: str | None, *, unreadable_ok: bool = False
    ) -> ExtractionTarget | None:
        found = self._resolve_attachment_file(key, path, ctype)
        if found is None:
            return self._build_cache_target(key, path, ctype, unreadable_ok=unreadable_ok)
        resolved, category = found
        try:
            st = resolved.stat()
        except OSError:
            return None
        return ExtractionTarget(
            key=key,
            path=resolved,
            content_type=ctype,
            category=category,
            file_stamp=f"{st.st_mtime_ns}:{st.st_size}",
            size=st.st_size,
        )

    def _build_cache_target(
        self, key: str, path: str | None, ctype: str | None, *, unreadable_ok: bool
    ) -> ExtractionTarget | None:
        """Target for an attachment whose file we cannot read, from its own ``.zotero-ft-cache``.

        The file is missing (unmounted drive, kept on demand) or in no
        format we parse (an EPUB), but Zotero extracted its text. Never
        another attachment's cache. The stamp is the cache file's, in its own
        kind (``ftcache:``): the cache and the file are one attachment seen two
        ways, so moving between them is not a change of the file. ``unreadable_ok`` lets an
        attachment of an unreadable kind in (a regular item's child can be
        chosen for its cache; a standalone file is indexed only if readable).
        """
        category = row_category(path, ctype)
        if category == UNREADABLE_CATEGORY and not unreadable_ok:
            return None
        try:
            cache = self._get_storage_dir() / key / ".zotero-ft-cache"
            st = cache.stat()
        except Exception:
            return None
        if not cache.is_file() or st.st_size == 0:
            return None
        return ExtractionTarget(
            key=key,
            path=cache,
            content_type=ctype,
            category=category,
            file_stamp=f"ftcache:{st.st_mtime_ns}:{st.st_size}",
            size=st.st_size,
            ft_cache=True,
        )

    def _resolve_extraction_targets(
        self, item_id: int, rows: list[list[str | None]] | None = None
    ) -> list[ExtractionTarget]:
        """Every attachment of an item to index, by configured priority.

        All readable, non-trashed files in the first priority category that
        has any, in the database's order (PDFs first, then by item id). An attachment whose file cannot be
        read but has its own ``.zotero-ft-cache`` counts too, with that cache
        as its text. Same cheap, parent-process-only resolution as
        :meth:`_resolve_extraction_target`. ``rows`` are the item's
        attachment rows when the caller has read them already
        (:meth:`get_fulltext_meta_for_item`).
        """
        candidates = []
        if rows is None:
            rows = list(self._iter_parent_attachments(item_id))
        for key, path, ctype in rows:
            target = self._build_target(key, path, ctype, unreadable_ok=True)
            if target is not None:
                candidates.append((target.category, target.size, target))
        # In the order Zotero's database lists them, as before #826: of two
        # files of one size the first is the one ``max`` picks.
        order = {c[2].key: n for n, c in enumerate(candidates)}
        return select_by_priority(
            candidates, self.attachment_priority, sort_key=lambda t: order[t.key]
        )

    def _resolve_standalone_target(
        self, key: str, path: str | None, ctype: str | None
    ) -> ExtractionTarget | None:
        """Target for a standalone attachment, or None when its file is
        missing or in no readable category."""
        return self._build_target(key, path, ctype)

    def _iter_standalone_attachments(self, library_ids: list[int] | None = None):
        """Yield ``(attachment_key, path, content_type, date_modified,
        library_id)`` for attachments with no parent item.

        Trashed attachments are excluded (the attachment's own deletedItems
        row, as in :meth:`_iter_parent_attachments`). ``library_ids`` limits
        the scan to those local libraries; None means all.
        """
        conn = self._get_connection()
        query = (
            """
            SELECT att.key as attachmentKey, ia.path as path,
                   ia.contentType as contentType,
                   att.dateModified as dateModified,
                   att.libraryID as libraryID
            FROM itemAttachments ia
            JOIN items att ON att.itemID = ia.itemID
            LEFT JOIN deletedItems d ON d.itemID = ia.itemID
            WHERE ia.parentItemID IS NULL AND d.itemID IS NULL
            """
        )
        params: list[Any] = []
        if library_ids is not None:
            placeholders = ",".join("?" * len(library_ids))
            query += f" AND att.libraryID IN ({placeholders})"
            params.extend(library_ids)
        query += " ORDER BY att.libraryID, att.key"
        for row in conn.execute(query, params):
            yield (
                row["attachmentKey"],
                row["path"],
                row["contentType"],
                row["dateModified"],
                row["libraryID"],
            )

    def _resolve_extraction_target(self, item_id: int) -> tuple[Path, str] | None:
        """Pick the attachment to extract for an item, by configured priority.

        Returns ``(path, attachment_key)``, or None when the item has nothing
        readable. Deliberately cheap — sqlite plus one ``stat()`` per
        attachment, no parsing. That is what lets
        :meth:`extract_fulltext_for_items` resolve every target in the parent
        process (which owns the sqlite connection) and hand workers nothing
        but a path.
        """
        candidates = []
        keys: dict[Path, str] = {}
        for key, path, ctype in self._iter_parent_attachments(item_id):
            found = self._resolve_attachment_file(key, path, ctype)
            if found is None:
                continue
            resolved, category = found
            try:
                size = resolved.stat().st_size
            except OSError:
                size = 0
            candidates.append((category, size, resolved))
            keys.setdefault(resolved, key)

        # By name too, so the article beats a larger supplement (#895).
        target = pick_by_priority(
            candidates, self.attachment_priority,
            identity=lambda path: (path.name, keys.get(path, "")),
        )
        if target is None:
            return None
        return target, keys.get(target, "")

    def extraction_fingerprint(self, path: str | Path) -> str:
        """What decides the text this reader extracts from ``path`` (see :func:`extraction_fingerprint`)."""
        return extraction_fingerprint(path, pdf_max_pages=self._resolve_pdf_max_pages())

    def _cache_profile(self, target: Path) -> str:
        """What changes the text produced for one file: its extraction fingerprint.

        The parser and its libraries, this module's revision and the page cap,
        so text an older extractor cached is never served. ``attachment_priority``
        is not part of it: the cache is keyed by *attachment*, so changing the
        priority resolves to a different attachment and misses on its own.
        """
        return self.extraction_fingerprint(target)

    def _cache_lookup(self, target: Path, attachment_key: str) -> tuple[str, str] | None:
        """Transient-cache hit for an unchanged attachment, or None."""
        if not self.fulltext_cache_enabled or not attachment_key:
            return None
        try:
            st = target.stat()
        except OSError:
            return None
        return fulltext_cache.get_cached_text(
            attachment_key,
            st.st_mtime_ns,
            st.st_size,
            profile=self._cache_profile(target),
            config_path=self.config_path,
        )

    def _cache_store(
        self,
        target: Path,
        attachment_key: str,
        item_key: str | None,
        text: str,
        source: str,
    ) -> None:
        """Persist freshly extracted text so a failed embed doesn't lose it."""
        if not self.fulltext_cache_enabled or not attachment_key:
            return
        try:
            st = target.stat()
        except OSError:
            return
        try:
            fulltext_cache.put_cached_text(
                attachment_key,
                st.st_mtime_ns,
                st.st_size,
                source=source,
                item_key=item_key,
                text=text,
                path=str(target),
                profile=self._cache_profile(target),
                config_path=self.config_path,
            )
        except Exception as e:  # never let caching break extraction
            logger.debug(f"Could not cache fulltext for {attachment_key}: {e}")

    def _zotero_ft_cache_fallback(
        self,
        item_id: int,
        chosen: tuple[Path, str] | None = None,
        item_key: str | None = None,
    ) -> tuple[str, str] | None:
        """Read Zotero's own ``.zotero-ft-cache`` for whatever we could not parse.

        When ``chosen`` is given, the result is written to the transient cache
        against that attachment. This matters more than it looks: an
        image-only PDF parses to an empty string, so without it every run
        re-parses the file just to rediscover there is nothing in it — and
        the files that behave this way are scanned books, the slowest things
        in a library to parse. Keying on the chosen attachment keeps the
        entry invalidating normally when the file changes.
        """
        if chosen:
            # Only the chosen attachment's own cache: another attachment's
            # text stored under this key would index the wrong document.
            cached = self._read_zotero_ft_cache(chosen[1])
            if not cached:
                return None
            self._cache_store(chosen[0], chosen[1], item_key, cached, "zotero-cache")
            return cached, "zotero-cache"
        # Nothing resolvable on disk: any attachment's cache will do.
        for key, _path, _ctype in self._iter_parent_attachments(item_id):
            cached = self._read_zotero_ft_cache(key)
            if cached:
                return cached, "zotero-cache"
        return None

    def _maybe_prefer_zotero_ft_cache(
        self,
        attachment_key: str,
        parsed_text: str,
        source: str,
        *,
        truncated: bool = False,
    ) -> str | None:
        """Return Zotero's ``.zotero-ft-cache`` for ``attachment_key`` when a
        PDF parse came back clearly incomplete or garbled (#932)."""
        if source != "pdf" or not attachment_key:
            return None
        cached = self._read_zotero_ft_cache(attachment_key)
        if not cached:
            return None
        if _should_prefer_zotero_cache(parsed_text, cached, truncated=truncated):
            return cached
        return None

    def extract_fulltext_detailed(
        self, item_id: int, item_key: str | None = None, *, list_others: bool = False
    ) -> FulltextExtraction | None:
        """Extract fulltext from the item's best attachment, with page limits.

        Preference order:
        1. Our own extraction of the best attachment on disk, chosen by
           ``attachment_priority`` — source ``"pdf"``, ``"html"`` or
           ``"file"``.
        2. ``.zotero-ft-cache`` — source ``"zotero-cache"``.

        Our parser goes first because it is the only path that yields heading
        structure and the page separators chunk provenance needs; the cache is
        flat pdftotext output (see :meth:`_read_zotero_ft_cache`). The cache
        still covers everything the parser cannot reach: attachments whose
        file won't resolve, formats we don't read (EPUB), files that fail to
        parse, and PDFs whose parse comes back incomplete or garbled compared
        to Zotero's own cache (#932).

        If the sqlite-recorded filename doesn't resolve on disk, scan the
        attachment's storage folder for a content-type-matching file before
        giving up (#291, #265).

        ``page_count`` and ``truncated`` are whatever the parser reported, so
        they are set on that path alone: both caches store flat text with no
        page bookkeeping, and neither is page-capped to begin with (#448).

        The result names the chosen file when there is one. ``list_others``
        also lists the item's other readable attachments, one more sqlite
        read, so only the reading tool asks for it, not the indexing loops.
        """
        chosen = self._resolve_extraction_target(item_id)
        extraction = self._extract_chosen(item_id, chosen, item_key)
        if extraction and chosen:
            extraction.attachment_key = chosen[1]
            extraction.filename = chosen[0].name
            if list_others:
                extraction.other_attachments = tuple(
                    (key, _api_filename(path).rsplit("\\", 1)[-1])
                    for key, path, ctype in self._iter_parent_attachments(item_id)
                    if key != chosen[1] and path
                    and categorize_attachment(_api_filename(path), ctype)
                )
        return extraction

    def _extract_chosen(
        self, item_id: int, chosen: tuple[Path, str] | None, item_key: str | None
    ) -> FulltextExtraction | None:
        # 1. Best attachment by the configured priority.
        if chosen:
            target, attachment_key = chosen
            hit = self._cache_lookup(target, attachment_key)
            if hit:
                return FulltextExtraction(*hit)
            doc = self._extract_doc_from_file(target)
            if doc:
                source = _source_for_path(target)
                better_cache = self._maybe_prefer_zotero_ft_cache(
                    attachment_key, doc.text, source, truncated=doc.truncated
                )
                if better_cache is not None:
                    self._cache_store(
                        target, attachment_key, item_key, better_cache, "zotero-cache"
                    )
                    return FulltextExtraction(better_cache, "zotero-cache")
                self._cache_store(target, attachment_key, item_key, doc.text, source)
                return FulltextExtraction(
                    doc.text, source, doc.page_count, doc.truncated
                )

        # 2. Zotero's own cache, for whatever step 1 could not read.
        cached = self._zotero_ft_cache_fallback(item_id, chosen, item_key)
        return FulltextExtraction(*cached) if cached else None

    def _extract_fulltext_for_item(
        self, item_id: int, item_key: str | None = None
    ) -> tuple[str, str] | None:
        """``extract_fulltext_detailed`` as the ``(text, source)`` pair that the
        indexing paths consume."""
        extraction = self.extract_fulltext_detailed(item_id, item_key)
        return (extraction.text, extraction.source) if extraction else None

    def close(self):
        """Close database connection."""
        if self._connection:
            self._connection.close()
            self._connection = None
        self._scan_choice = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def get_libraries(self) -> list[dict[str, Any]]:
        """Get all libraries (user, group, feed) from the database."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT l.libraryID, l.type, l.editable,
                   g.groupID, g.name as groupName, g.description as groupDescription,
                   f.name as feedName, f.url as feedUrl,
                   f.lastCheck as feedLastCheck, f.lastUpdate as feedLastUpdate,
                   (SELECT COUNT(*) FROM items i
                    JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
                    WHERE i.libraryID = l.libraryID
                    AND it.typeName NOT IN ('attachment', 'note', 'annotation')) as itemCount
            FROM libraries l
            LEFT JOIN groups g ON l.libraryID = g.libraryID
            LEFT JOIN feeds f ON l.libraryID = f.libraryID
            ORDER BY l.type, l.libraryID
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def get_groups(self) -> list[dict[str, Any]]:
        """Get all group libraries with item counts."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT g.groupID, g.libraryID, g.name, g.description,
                   (SELECT COUNT(*) FROM items i
                    JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
                    WHERE i.libraryID = g.libraryID
                    AND it.typeName NOT IN ('attachment', 'note', 'annotation')) as itemCount
            FROM groups g
            ORDER BY g.name
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def get_feeds(self) -> list[dict[str, Any]]:
        """Get all RSS feed subscriptions with item counts."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT f.libraryID, f.name, f.url,
                   f.lastCheck, f.lastUpdate, f.lastCheckError,
                   f.refreshInterval,
                   (SELECT COUNT(*) FROM feedItems fi
                    JOIN items i ON fi.itemID = i.itemID
                    WHERE i.libraryID = f.libraryID) as itemCount
            FROM feeds f
            ORDER BY f.name
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def get_feed_items(
        self, library_id: int, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Get items from a specific RSS feed by its libraryID."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT i.itemID, i.key, it.typeName as itemType,
                   i.dateAdded,
                   fi.readTime, fi.translatedTime,
                   title_val.value as title,
                   abstract_val.value as abstract,
                   SUBSTR(date_val.value, INSTR(date_val.value, ' ') + 1) as date,
                   doi_val.value as DOI,
                   url_val.value as url,
                   GROUP_CONCAT(
                       CASE
                           WHEN c.firstName IS NOT NULL AND c.lastName IS NOT NULL
                           THEN c.lastName || ', ' || c.firstName
                           WHEN c.lastName IS NOT NULL THEN c.lastName
                           ELSE NULL
                       END, '; '
                   ) as creators
            FROM feedItems fi
            JOIN items i ON fi.itemID = i.itemID
            JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            """
            + _base_field_resolved_join("title", "title")
            + _plain_field_join("abstract", "abstractNote")
            + _base_field_resolved_join("date", "date")
            + _plain_field_join("doi", "DOI")
            + _plain_field_join("url", "url")
            + """
            LEFT JOIN itemCreators ic ON i.itemID = ic.itemID
            LEFT JOIN creators c ON ic.creatorID = c.creatorID
            WHERE i.libraryID = ?
            GROUP BY i.itemID
            ORDER BY i.dateAdded DESC
            LIMIT ?
            """,
            (library_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_item_count(self) -> int:
        """
        Get total count of non-attachment items.

        Returns:
            Number of items in the library.
        """
        conn = self._get_connection()
        cursor = conn.execute(
            """
            SELECT COUNT(*)
            FROM items i
            JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            WHERE it.typeName NOT IN ('attachment', 'note', 'annotation')
            AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
            """
        )
        return cursor.fetchone()[0]

    def get_all_item_keys(self) -> set[str]:
        """
        Get the keys of every item in the database, regardless of type.

        Used to verify that the sqlite snapshot is not lagging behind the
        Zotero API. Reads normally include the WAL (see
        ``_wal_snapshot_path``), but fall back to an in-place ``immutable=1``
        read that cannot see un-checkpointed rows when a copy is not possible.
        """
        conn = self._get_connection()
        rows = conn.execute("SELECT key FROM items").fetchall()
        return {row[0] for row in rows}

    def get_key_group_map(self) -> KeyGroupMap:
        """Map every item key — including trashed items — to its library's group_id.

        Runs a single query joining ``items`` -> ``libraries`` -> ``groups``,
        translating each item's ``libraryID`` to the codebase-wide group_id
        (``0`` for the personal library, else the Zotero ``groupID``) in SQL.
        Items in libraries with no group_id equivalent (feed subscriptions,
        "My Publications") are returned in ``excluded_keys`` instead, so
        callers can drop them from the semantic index rather than silently
        mis-attribute them to the personal library.

        Trashed items are deliberately included: the group_id backfill needs
        their true library so each library's own scoped deletion pass cleans
        its trash from the index. Live-item consumers are unaffected — every
        item scan already excludes ``deletedItems`` at its own source, so
        trashed keys in this map are never looked up by them.
        """
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT i.key AS item_key, l.type AS lib_type, g.groupID AS group_id
            FROM items i
            JOIN libraries l ON i.libraryID = l.libraryID
            LEFT JOIN groups g ON l.libraryID = g.libraryID
            """
        ).fetchall()

        groups: dict[str, int] = {}
        excluded_keys: set[str] = set()
        for row in rows:
            key = row["item_key"]
            lib_type = row["lib_type"]
            group_id = row["group_id"]
            if lib_type == "user":
                groups[key] = PERSONAL_LIBRARY_GROUP_ID
            elif lib_type == "group" and group_id is not None:
                groups[key] = int(group_id)
            else:
                # Feeds, "My Publications", or any other non-group/user
                # library type have no group_id equivalent — exclude rather
                # than mis-attribute to the personal library.
                excluded_keys.add(key)

        return KeyGroupMap(groups, excluded_keys)

    def get_items_with_text(self, limit: int | None = None, include_fulltext: bool = False, key_filter: str | None = None, collection_keys: list[str] | None = None, key_filters: list[str] | None = None, library_ids: list[int] | None = None) -> list[ZoteroItem]:
        """
        Get all items with their text content for semantic search.

        Args:
            limit: Optional limit on number of items to return.
            collection_keys: Optional list of collection keys; when set, only
                items in those collections (or any of their subcollections)
                are returned.
            key_filters: Optional item keys; only those items are returned.
            library_ids: Optional ``libraryID``s the items must belong to;
                with ``key_filters`` the lookup uses the (libraryID, key)
                unique index instead of scanning ``items``.

        Returns:
            List of ZoteroItem objects with text content.
        """
        conn = self._get_connection()

        # Query to get items with their text content (simplified for now)
        query = (
            """
        SELECT
            i.itemID,
            i.key,
            i.itemTypeID,
            it.typeName as item_type,
            i.dateAdded,
            i.dateModified,
            title_val.value as title,
            abstract_val.value as abstract,
            extra_val.value as extra,
            doi_val.value as doi,
            publication_val.value as publication_title,
            -- Notes and creators are each gathered in their own subquery.
            -- Joined side by side they multiplied: an item with 3 notes and
            -- 2 creators listed every creator 3 times and every note twice,
            -- and that text is what the semantic index embeds. A note in the
            -- trash is left out (#931).
            (SELECT GROUP_CONCAT(note, ' ') FROM (
                SELECT n.note FROM itemNotes n
                WHERE n.parentItemID = i.itemID
                    AND n.itemID NOT IN (SELECT itemID FROM deletedItems)
                ORDER BY n.itemID
            )) as notes,
            (SELECT GROUP_CONCAT(name, '; ') FROM (
                SELECT CASE
                    WHEN c.firstName IS NOT NULL AND c.lastName IS NOT NULL
                    THEN c.lastName || ', ' || c.firstName
                    ELSE c.lastName
                END AS name
                FROM itemCreators ic JOIN creators c ON ic.creatorID = c.creatorID
                WHERE ic.itemID = i.itemID ORDER BY ic.orderIndex
            )) as creators
        FROM items i
        JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
        """
            # Title resolves per item type (#570): a case/statute/email
            # indexed through a hardcoded fieldID 1 got an empty title AND an
            # empty abstract, making it invisible to semantic search.
            + _base_field_resolved_join("title", "title")
            + _plain_field_join("abstract", "abstractNote")
            + _plain_field_join("extra", "extra")
            + _plain_field_join("doi", "DOI")
            + _base_field_resolved_join("publication", "publicationTitle")
            + """
        WHERE it.typeName NOT IN ('attachment', 'note', 'annotation')
        AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
        """
        )

        params = []
        if collection_keys:
            # Restrict the corpus to the configured collections, including
            # all of their subcollections (resolved recursively).
            #
            # `seen` spans every configured key, not just one walk, so it does
            # two things. It terminates a parentCollection cycle, which the
            # walk would otherwise follow forever, appending as it went;
            # Zotero's own client cannot create one, but a corrupted,
            # partially synced or hand-edited database can. And it collapses
            # the overlap when the configured keys include both a collection
            # and one of its ancestors, which would otherwise bind the same
            # collectionID as several SQL parameters. Results are unchanged
            # either way — the generated query already selects DISTINCT
            # itemID — so this only bounds the walk and the parameter list.
            all_collection_ids = []
            seen_collection_ids: set[int] = set()
            for ckey in collection_keys:
                all_collection_ids.extend(
                    self._resolve_collection_ids(
                        conn, ckey, seen=seen_collection_ids
                    )
                )
            if all_collection_ids:
                placeholders = ','.join('?' * len(all_collection_ids))
                query += f" AND i.itemID IN (SELECT DISTINCT itemID FROM collectionItems WHERE collectionID IN ({placeholders}))"
                params.extend(all_collection_ids)

        if key_filter:
            query += " AND i.key = ?"
            params.append(key_filter)

        if library_ids:
            query += f" AND i.libraryID IN ({','.join('?' * len(library_ids))})"
            params.extend(library_ids)
        if key_filters:
            query += f" AND i.key IN ({','.join('?' * len(key_filters))})"
            params.extend(key_filters)

        query += " ORDER BY i.dateModified DESC"

        if limit:
            query += " LIMIT ?"
            params.append(limit)

        cursor = conn.execute(query, params)
        items = []

        for row in cursor:
            item = ZoteroItem(
                item_id=row['itemID'],
                key=row['key'],
                item_type_id=row['itemTypeID'],
                item_type=row['item_type'],
                doi=row['doi'],
                title=row['title'],
                abstract=row['abstract'],
                creators=row['creators'],
                fulltext=(res := (self._extract_fulltext_for_item(row['itemID']) if include_fulltext else None)) and res[0],
                fulltext_source=res[1] if include_fulltext and res else None,
                notes=row['notes'],
                extra=row['extra'],
                date_added=row['dateAdded'],
                date_modified=row['dateModified'],
                publication_title=row['publication_title'],
            )
            items.append(item)

        # Tags in one query per chunk of items, not one per item (#931).
        for start in range(0, len(items), _ID_CHUNK):
            batch = items[start:start + _ID_CHUNK]
            tags_by_item = self._fetch_tags(conn, [item.item_id for item in batch])
            for item in batch:
                item.tags = tags_by_item.get(item.item_id, [])

        return items

    # Public helper to quickly check full text metadata for item.
    # Returns one [key, path, content_type] row per attachment of the item.
    def get_fulltext_meta_for_item(self, item_id: int) -> list[list[str | None]]:
        return self._get_fulltext_meta_for_item(item_id)

    # Public helper to extract fulltext on demand for a specific item
    def extract_fulltext_for_item(
        self, item_id: int, item_key: str | None = None
    ) -> tuple[str, str] | None:
        return self._extract_fulltext_for_item(item_id, item_key)

    def extract_fulltext_for_items(
        self, items: list[tuple[int, str | None]]
    ) -> Iterator[tuple[int, tuple[str, str] | None]]:
        """Extract fulltext for many items, fanning out over ``extraction_workers``.

        Yields ``(item_id, (text, source) | None)`` as results arrive, so a
        caller can report progress and evict cache entries incrementally
        rather than waiting for the whole batch. Order is *not* the input
        order once workers > 1.

        The division of labour is what makes this safe: everything touching
        sqlite, the filesystem index or the fulltext cache stays in this
        process, and workers receive only ``(path, max_pages)``. The sqlite
        connection is never shared, and nothing needs to be picklable except
        two strings and an int.

        With ``extraction_workers > 1`` this starts a process pool, so on
        platforms that spawn rather than fork (macOS, Windows) it must be
        called from inside a function or under an ``if __name__ ==
        "__main__"`` guard — never at module import time. Every shipped
        caller reaches it through a CLI command, so this only constrains
        embedding it in a script.
        """
        if self.extraction_workers <= 1:
            for item_id, item_key in items:
                yield item_id, self._extract_fulltext_for_item(item_id, item_key)
            return

        max_pages = self._resolve_pdf_max_pages()
        pending: dict[Any, tuple[int, str | None, Path, str]] = {}
        # Resolve targets and serve cache hits up front — both are cheap, and
        # doing them here keeps the pool busy with parsing alone.
        deferred: list[tuple[int, str | None, tuple[Path, str] | None]] = []
        # Outstanding work at the moment the pool died, to redo in-process.
        stranded: list[tuple[int, str | None]] = []
        with _extraction_pool(self.extraction_workers) as pool:
            for item_id, item_key in items:
                chosen = self._resolve_extraction_target(item_id)
                if not chosen:
                    deferred.append((item_id, item_key, None))
                    continue
                target, attachment_key = chosen
                hit = self._cache_lookup(target, attachment_key)
                if hit:
                    yield item_id, hit
                    continue
                future = pool.submit(_extract_worker_detailed, str(target), max_pages)
                pending[future] = (item_id, item_key, target, attachment_key)

            settled: set[Any] = set()
            for future in as_completed(pending):
                item_id, item_key, target, attachment_key = pending[future]
                try:
                    text, truncated = future.result()
                except BrokenProcessPool as e:
                    # A worker *process* died — an OOM on a pathological PDF,
                    # not the ordinary corrupt-file case ``_extract_worker``
                    # already absorbs. Every future still outstanding raises
                    # this same error, so letting the blanket handler below
                    # turn each one into empty text would mark the whole
                    # remainder of the batch has_fulltext="failed" — a sticky
                    # marker the skip logic then refuses to retry until the
                    # item changes or the collection is rebuilt. One transient
                    # death would poison a large run. Stop reaping futures and
                    # redo the outstanding work in this process instead.
                    logger.warning(
                        f"Extraction worker pool died ({e}); re-extracting the "
                        f"remaining {len(pending) - len(settled)} item(s) in-process"
                    )
                    stranded = [
                        (i, k)
                        for f, (i, k, _target, _att) in pending.items()
                        if f not in settled
                    ]
                    break
                except Exception as e:  # this item failed; fall back below
                    logger.debug(f"Extraction worker failed for item {item_id}: {e}")
                    text, truncated = "", False
                settled.add(future)
                if text:
                    source = _source_for_path(target)
                    better_cache = self._maybe_prefer_zotero_ft_cache(
                        attachment_key, text, source, truncated=truncated
                    )
                    if better_cache is not None:
                        text, source = better_cache, "zotero-cache"
                    self._cache_store(target, attachment_key, item_key, text, source)
                    yield item_id, (text, source)
                else:
                    deferred.append((item_id, item_key, (target, attachment_key)))

        # Work the dead pool never finished, redone here. This is the exact
        # path ``extraction_workers <= 1`` takes, so target resolution, the
        # transient cache and the .zotero-ft-cache fallback all behave
        # identically — the blast radius of a dead worker is whichever single
        # file killed it, matching what the sequential path would have lost.
        for item_id, item_key in stranded:
            yield item_id, self._extract_fulltext_for_item(item_id, item_key)

        # Whatever the parser could not read falls back to Zotero's own
        # .zotero-ft-cache, exactly as the sequential path does. Cheap file
        # reads, so there is nothing to gain from parallelising them.
        for item_id, item_key, chosen in deferred:
            yield item_id, self._zotero_ft_cache_fallback(item_id, chosen, item_key)

    def _extract_target(self, target: ExtractionTarget) -> tuple[str, str] | None:
        """``(text, source)`` of one attachment file, or None.

        The transient cache, then the parser, then that attachment's own
        ``.zotero-ft-cache``, never a sibling's. Cache entries are stored under
        the attachment's key, which is also its record key (#826).
        """
        hit = self._cache_lookup(target.path, target.key)
        if hit:
            return hit
        doc = None if target.ft_cache else self._extract_doc_from_file(target.path)
        if doc:
            text = doc.text
            source = _source_for_path(target.path)
            better_cache = self._maybe_prefer_zotero_ft_cache(
                target.key, text, source, truncated=doc.truncated
            )
            if better_cache is not None:
                text, source = better_cache, "zotero-cache"
            self._cache_store(target.path, target.key, target.key, text, source)
            return text, source
        return self._zotero_ft_cache_fallback(
            item_id=0,  # unused: ``chosen`` names the file
            chosen=(target.path, target.key),
            item_key=target.key,
        )

    def extract_targets(
        self, targets: list[ExtractionTarget]
    ) -> Iterator[tuple[str, tuple[str, str] | None]]:
        """Extract many attachment files, fanning out over ``extraction_workers``.

        Yields ``(attachment_key, (text, source) | None)`` as results arrive;
        the order is not the input order once workers > 1. Same division of
        labour as :meth:`extract_fulltext_for_items`: sqlite, the filesystem
        index and the caches stay in this process, workers get a path.
        """
        if self.extraction_workers <= 1:
            for target in targets:
                yield target.key, self._extract_target(target)
            return

        max_pages = self._resolve_pdf_max_pages()
        pending: dict[Any, ExtractionTarget] = {}
        deferred: list[ExtractionTarget] = []
        stranded: list[ExtractionTarget] = []
        with _extraction_pool(self.extraction_workers) as pool:
            for target in targets:
                hit = self._cache_lookup(target.path, target.key)
                if hit:
                    yield target.key, hit
                    continue
                if target.ft_cache:
                    deferred.append(target)  # nothing to parse: its text is the cache
                    continue
                pending[pool.submit(_extract_worker_detailed, str(target.path), max_pages)] = target

            settled: set[Any] = set()
            for future in as_completed(pending):
                target = pending[future]
                try:
                    text, truncated = future.result()
                except BrokenProcessPool as e:
                    # As in extract_fulltext_for_items: redo what is left here.
                    logger.warning(
                        f"Extraction worker pool died ({e}); re-extracting the "
                        f"remaining {len(pending) - len(settled)} file(s) in-process"
                    )
                    stranded = [t for f, t in pending.items() if f not in settled]
                    break
                except Exception as e:
                    logger.debug(f"Extraction worker failed for {target.key}: {e}")
                    text, truncated = "", False
                settled.add(future)
                if text:
                    source = _source_for_path(target.path)
                    better_cache = self._maybe_prefer_zotero_ft_cache(
                        target.key, text, source, truncated=truncated
                    )
                    if better_cache is not None:
                        text, source = better_cache, "zotero-cache"
                    self._cache_store(target.path, target.key, target.key, text, source)
                    yield target.key, (text, source)
                else:
                    deferred.append(target)

        for target in stranded:
            yield target.key, self._extract_target(target)
        for target in deferred:
            yield target.key, self._zotero_ft_cache_fallback(
                item_id=0,  # unused: ``chosen`` names the file
                chosen=(target.path, target.key),
                item_key=target.key,
            )

    def get_truncated_fulltext_keys(self, keys: list[str]) -> set[str]:
        """Which of these attachments Zotero indexed only in part (its ``fulltextItems`` row).

        The ``.zotero-ft-cache`` of such a file stops where Zotero's indexing
        limits did, so a record made from it has less text than the file.
        """
        found: set[str] = set()
        conn = self._get_connection()
        for start in range(0, len(keys), 500):
            part = keys[start:start + 500]
            marks = ",".join("?" * len(part))
            try:
                rows = conn.execute(
                    "SELECT i.key FROM fulltextItems f JOIN items i ON i.itemID = f.itemID "
                    f"WHERE i.key IN ({marks}) AND ("
                    "(f.totalPages IS NOT NULL AND f.indexedPages < f.totalPages) "
                    "OR (f.totalChars IS NOT NULL AND f.indexedChars < f.totalChars))",
                    part,
                )
                found.update(row[0] for row in rows)
            except sqlite3.Error:
                return found  # no such table in this Zotero: nothing known
        return found

    def get_non_indexed_item_keys(self, group_id: int | None = None) -> set[str]:
        """Keys of every note and annotation, which are never indexed (#604).

        One query, so the deletion pass can tell a stale record of one of them
        from a record of an item that is merely gone. Scoped like the other
        local reads: ``group_id`` 0 is the personal library, a groupID one
        group, None every user/group library. A library not in this database
        has no keys.
        """
        lib_ids = self._resolve_scope_library_ids(group_id)
        if lib_ids is None:
            return set()
        conn = self._get_connection()
        rows = conn.execute(
            "SELECT i.key FROM items i JOIN itemTypes it ON i.itemTypeID = it.itemTypeID "
            "WHERE it.typeName IN ('note', 'annotation') "
            f"AND i.libraryID IN ({','.join('?' * len(lib_ids))})",
            lib_ids,
        )
        return {row[0] for row in rows}

    def get_date_modified_by_key(self) -> dict[str, str]:
        """``dateModified`` of every item, by key: an attachment record's own version stamp."""
        conn = self._get_connection()
        return {row[0]: row[1] for row in conn.execute("SELECT key, dateModified FROM items")}

    def get_collection_item_keys(self, collection_keys: list[str]) -> set[str]:
        """Keys of the items in these collections or any of their subcollections."""
        conn = self._get_connection()
        seen: set[int] = set()
        ids: list[int] = []
        for ckey in collection_keys:
            ids.extend(self._resolve_collection_ids(conn, ckey, seen=seen))
        if not ids:
            return set()
        placeholders = ",".join("?" * len(ids))
        rows = conn.execute(
            f"SELECT DISTINCT i.key FROM collectionItems ci JOIN items i ON i.itemID = ci.itemID "
            f"WHERE ci.collectionID IN ({placeholders})",
            ids,
        )
        return {row[0] for row in rows}

    def get_attachment_paths(self, parent_key: str) -> list[dict]:
        """Return resolved filesystem paths for a parent item's attachments.

        Each entry has: ``key`` (attachment key), ``content_type``, ``zotero_path``
        (the raw stored path like ``storage:foo.pdf``), ``resolved_path`` (a
        ``Path`` or ``None`` if it could not be resolved), and ``exists`` (bool).
        """
        item = self.get_item_by_key(parent_key)
        if not item:
            return []
        out: list[dict] = []
        for att_key, zotero_path, ctype in self._iter_parent_attachments(item.item_id):
            resolved = self._resolve_attachment_path(att_key, zotero_path or "")
            out.append({
                "key": att_key,
                "content_type": ctype,
                "zotero_path": zotero_path,
                "resolved_path": resolved,
                "exists": bool(resolved and resolved.exists()),
            })
        return out

    def get_attachment_files(self) -> dict[str, tuple[str | None, str | None]]:
        """``{attachment key: (stored path, content type)}`` for every attachment not in the trash.

        One query over every local library, for callers that resolve many
        files by key (see :meth:`resolve_attachment_file`).
        """
        rows = self._get_connection().execute(
            """
            SELECT att.key, ia.path, ia.contentType
            FROM itemAttachments ia
            JOIN items att ON att.itemID = ia.itemID
            LEFT JOIN deletedItems d ON d.itemID = ia.itemID
            WHERE d.itemID IS NULL
            """
        ).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def resolve_attachment_file(
        self, attachment_key: str, row: tuple[str | None, str | None] | None = None
    ) -> Path | None:
        """The file on disk for an attachment addressed by its own key, or None.

        Resolves the stored path, and scans the attachment's storage folder
        when the recorded filename no longer matches the file (#291). None
        when the key is not a live attachment or its file is not on disk.
        ``row`` is the attachment's ``(stored path, content type)`` when the
        caller already has it (:meth:`get_attachment_files`); without it the
        database is asked.
        """
        if row is None:
            attachment = self.get_attachment_by_key(attachment_key)
            if attachment is None:
                return None
            row = (attachment["zotero_path"], attachment["content_type"])
        zotero_path, content_type = row
        resolved = self._resolve_attachment_path(attachment_key, zotero_path or "")
        if not (resolved and resolved.exists()):
            resolved = self._scan_storage_for_attachment(attachment_key, content_type)
        return resolved if resolved and resolved.exists() else None

    def get_attachment_by_key(self, attachment_key: str) -> dict | None:
        """Return the attachment row addressed by its OWN key.

        ``get_item_by_key`` cannot see attachments: the query behind it
        excludes the 'attachment', 'note' and 'annotation' item types. So a
        key that names a PDF attachment directly (rather than its parent)
        needs its own lookup — without it, callers scan the attachment's
        (always empty) child list and conclude there is no PDF (#372).

        Each entry has: ``key``, ``content_type``, ``zotero_path`` (the raw
        stored path like ``storage:foo.pdf``), ``title`` and ``parent_key``.
        Returns ``None`` if the key does not name a live attachment.
        """
        conn = self._get_connection()
        row = conn.execute(
            """
            SELECT att.key as attachmentKey,
                   ia.path as path,
                   ia.contentType as contentType,
                   title_val.value as title,
                   parent.key as parentKey
            FROM itemAttachments ia
            JOIN items att ON att.itemID = ia.itemID
            LEFT JOIN items parent ON parent.itemID = ia.parentItemID
            """
            # An attachment's own title: `attachment` has no base-field
            # mapping, so this resolves by name rather than through the
            # mapping lookup — but still never by a literal fieldID.
            + _plain_field_join("title", "title", item_alias="att")
            + """
            WHERE att.key = ?
            AND att.itemID NOT IN (SELECT itemID FROM deletedItems)
            """,
            (attachment_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "key": row["attachmentKey"],
            "content_type": row["contentType"],
            "zotero_path": row["path"],
            "title": row["title"],
            "parent_key": row["parentKey"],
        }

    def get_item_by_key(self, key: str) -> ZoteroItem | None:
        """
        Get a specific item by its Zotero key.

        Args:
            key: The Zotero item key.

        Returns:
            ZoteroItem if found, None otherwise.
        """
        items = self.get_items_with_text(key_filter=key)
        return items[0] if items else None

    def get_text_items_by_keys(self, keys: list[str], group_id: int | None = None) -> dict[str, ZoteroItem]:
        """``{key: item}`` for the regular items among ``keys``, in one keyed query.

        ``group_id`` (0 = personal) names the library the keys belong to;
        None looks in every user and group library. The query names the
        library, so SQLite finds each key through the (libraryID, key) unique
        index rather than scanning every item. Keys that are not there are
        left out.
        """
        if not keys:
            return {}
        library_ids = self._resolve_scope_library_ids(group_id)
        if library_ids is None:
            return {}
        found: dict[str, ZoteroItem] = {}
        for start in range(0, len(keys), 500):
            for item in self.get_items_with_text(key_filters=keys[start:start + 500], library_ids=library_ids):
                found[item.key] = item
        return found

    def search_notes_local(
        self, query: str, limit: int = 20, group_id: int | None = None
    ) -> list[dict] | None:
        """Search notes in the local Zotero database by text content.

        Scoped like the other local searches: ``group_id`` 0 is the personal
        library, a groupID one group, None every user/group library. Returns
        None when the requested library isn't in this database.
        """
        lib_ids = self._resolve_scope_library_ids(group_id)
        if lib_ids is None:
            return None
        lib_placeholders = ",".join("?" * len(lib_ids))
        conn = self._get_connection()
        cursor = conn.cursor()
        pattern = f"%{query}%"
        cursor.execute("""
            SELECT i.key, n.note, n.title,
                   pi.key as parentKey,
                   ptitle_val.value as parentTitle
            FROM itemNotes n
            JOIN items i ON n.itemID = i.itemID
            LEFT JOIN items pi ON n.parentItemID = pi.itemID
            """
            # The parent is any regular item type, so its title resolves per
            # type (#570) — a note filed under a case rendered "Unknown".
            + _base_field_resolved_join("ptitle", "title", item_alias="pi")
            + """
            WHERE n.note LIKE ?
            AND i.libraryID IN (""" + lib_placeholders + """)
            AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
        """, (pattern, *lib_ids))

        # The limit applies after the clean-text filter below: an SQL LIMIT
        # let markup-only hits (e.g. "zotero" inside Zotero 7 citation URIs)
        # use up the budget and hide real matches.
        results = []
        for row in cursor:
            if len(results) >= limit:
                break
            note_html = row[1] or ""
            # Post-filter: skip if query only matches HTML tags, not content
            from zotero_mcp.utils import clean_html
            clean_text = clean_html(note_html)
            if query.lower() not in clean_text.lower():
                continue
            results.append({
                "type": "note",
                "key": row[0],
                "text": note_html,
                "parent_key": row[3],
                "parent_title": row[4] or ("Unknown" if row[3] else None),
                "tags": [],  # Tags require a separate query; omitted for speed
            })
        return results

    def search_annotations_local(
        self, query: str, limit: int = 20, group_id: int | None = None
    ) -> list[dict] | None:
        """Search annotations in the local Zotero database by text or comment.

        ``group_id`` scopes the search exactly as in ``search_notes_local``.
        """
        lib_ids = self._resolve_scope_library_ids(group_id)
        if lib_ids is None:
            return None
        lib_placeholders = ",".join("?" * len(lib_ids))
        conn = self._get_connection()
        cursor = conn.cursor()
        pattern = f"%{query}%"
        # Two-hop join: annotation -> attachment -> grandparent item (for title)
        cursor.execute("""
            SELECT i.key, ia.text, ia.comment, ia.type, ia.color, ia.pageLabel,
                   att.key as attachmentKey,
                   gpi.key as parentKey,
                   gptitle_val.value as parentTitle
            FROM itemAnnotations ia
            JOIN items i ON ia.itemID = i.itemID
            LEFT JOIN items att ON ia.parentItemID = att.itemID
            LEFT JOIN itemAttachments iatt ON ia.parentItemID = iatt.itemID
            LEFT JOIN items gpi ON iatt.parentItemID = gpi.itemID
            """
            # Same as search_notes_local, one hop further out (#570).
            + _base_field_resolved_join("gptitle", "title", item_alias="gpi")
            + """
            WHERE (ia.text LIKE ? OR ia.comment LIKE ?)
            AND i.libraryID IN (""" + lib_placeholders + """)
            AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
            LIMIT ?
        """, (pattern, pattern, *lib_ids, limit))

        results = []
        for row in cursor.fetchall():
            results.append({
                "type": "annotation",
                "key": row[0],
                "text": row[1] or "",
                "comment": row[2] or "",
                "annotation_type": _ANNOTATION_TYPES.get(row[3], "unknown"),
                "color": row[4] or "",
                "page_label": row[5] or None,
                "attachment_key": row[6],
                "parent_key": row[7],
                "parent_title": row[8] or ("Unknown" if row[7] else None),
            })
        return results

    # -----------------------------------------------------------------
    # #167 SQLite metadata search backend
    # -----------------------------------------------------------------

    def _resolve_collection_ids(
        self,
        conn: sqlite3.Connection,
        collection_key: str,
        seen: set[int] | None = None,
    ) -> list[int]:
        """Expand one collection key to its own collectionID plus every
        descendant subcollection's, recursively. Returns [] for an unknown key.

        The walk records where it has been, which bounds it on a
        ``parentCollectionID`` cycle (#451). Zotero's own client cannot nest a
        collection inside itself, so reaching one takes a corrupted, partially
        synced or hand-edited ``zotero.sqlite`` — but the alternative is a loop
        that appends forever until the process runs out of memory, and the
        guard costs a set.

        Pass *seen* to share that record across several calls. Callers
        expanding a list of configured keys do, so a collection reachable from
        two of them is bound once rather than once per key; results are
        unchanged either way, since every query built on these ids selects
        DISTINCT.
        """
        root = conn.execute(
            "SELECT collectionID FROM collections WHERE key = ?", (collection_key,)
        ).fetchone()
        if not root:
            return []
        if seen is None:
            seen = set()
        all_ids: list[int] = []
        to_process = [root[0]]
        while to_process:
            cid = to_process.pop()
            if cid in seen:
                continue
            seen.add(cid)
            all_ids.append(cid)
            for sub in conn.execute(
                "SELECT collectionID FROM collections WHERE parentCollectionID = ?", (cid,)
            ).fetchall():
                to_process.append(sub[0])
        return all_ids

    def _resolve_collection_id(self, conn: sqlite3.Connection, collection_key: str) -> int | None:
        """Direct (non-recursive) lookup: collection key -> its own
        collectionID, or None for an unknown key. Companion to
        `_resolve_collection_ids`, which additionally walks descendants."""
        row = conn.execute(
            "SELECT collectionID FROM collections WHERE key = ?", (collection_key,)
        ).fetchone()
        return row[0] if row else None

    def _resolve_scope_library_id(self, group_id: int) -> int | None:
        """Translate a codebase-wide group_id (0 = personal) to this
        database's local ``libraryID``, or None if no such library is
        present (e.g. a group that hasn't synced to this machine)."""
        conn = self._get_connection()
        if group_id == PERSONAL_LIBRARY_GROUP_ID:
            row = conn.execute("SELECT libraryID FROM libraries WHERE type = 'user'").fetchone()
        else:
            row = conn.execute("SELECT libraryID FROM groups WHERE groupID = ?", (group_id,)).fetchone()
        return row[0] if row is not None else None

    def _resolve_scope_library_ids(self, group_id: int | None) -> list[int] | None:
        """The local ``libraryID``s one search should cover, or None if the
        requested scope resolves to nothing.

        ``group_id=None`` is the global-search scope (#163): every user and
        group library in this database. Feeds and "My Publications" are left
        out — they have no group_id equivalent, exactly as
        ``get_key_group_map`` excludes them from the semantic index, so a
        global result can always name the library it came from.

        Any other value is the single-library case, delegated to
        ``_resolve_scope_library_id``.
        """
        if group_id is not None:
            lib_id = self._resolve_scope_library_id(group_id)
            return [lib_id] if lib_id is not None else None
        conn = self._get_connection()
        rows = conn.execute(
            "SELECT libraryID FROM libraries WHERE type IN ('user', 'group') "
            "ORDER BY libraryID"
        ).fetchall()
        return [row[0] for row in rows] or None

    def get_library_labels(self) -> dict[int, tuple[int, str]]:
        """Map each local ``libraryID`` to ``(group_id, display_name)``.

        ``group_id`` is the codebase-wide identity (0 = personal, else the
        Zotero groupID) that ChromaDB metadata and ``zotero_switch_library``
        already use. The personal library has no stored name, so it gets
        "My Library" — the same label ``zotero_list_libraries`` prints.
        Feeds and other libraries with no group_id equivalent are omitted,
        matching ``_resolve_scope_library_ids``.

        Cached per reader: a global search hydrates rows from several
        libraries and would otherwise re-read this for every batch.
        """
        if self._library_labels is None:
            conn = self._get_connection()
            rows = conn.execute(
                """
                SELECT l.libraryID, l.type, g.groupID, g.name AS groupName
                FROM libraries l
                LEFT JOIN groups g ON l.libraryID = g.libraryID
                """
            ).fetchall()
            labels: dict[int, tuple[int, str]] = {}
            for row in rows:
                if row["type"] == "user":
                    labels[row["libraryID"]] = (PERSONAL_LIBRARY_GROUP_ID, "My Library")
                elif row["type"] == "group" and row["groupID"] is not None:
                    labels[row["libraryID"]] = (
                        int(row["groupID"]),
                        row["groupName"] or f"Group {row['groupID']}",
                    )
            self._library_labels = labels
        return self._library_labels

    def _collection_condition(
        self, conn: sqlite3.Connection, operation: str, value: str, *, recursive: bool = False
    ) -> tuple[str, list] | None:
        """Condition SQL for the ``collection`` field.

        ``value`` is a collection key (8-char), matching the convention
        ``get_items_with_text``'s own ``collection_keys`` param already uses.
        Only membership checks make sense here, so only ``is``/``isNot`` are
        supported — anything else (and an unknown key) returns None so the
        caller falls back to the existing path.

        Defaults to DIRECT membership only (an item must be filed in this
        exact collection) — matching both the pyzotero/API advanced_search
        path (``_extract_values`` in tools/search.py, which only ever sees an
        item's own "collections" list) and Zotero's own "Collection is X" UI
        checkbox with subcollections unchecked. This keeps the two
        advanced_search backends in agreement regardless of
        ZOTERO_SEARCH_BACKEND.

        Recursive (subcollection-inclusive) resolution is fully implemented —
        pass ``recursive=True`` to get it, reusing the same tree walk
        ``get_items_with_text``'s ``collection_keys`` scoping already relies
        on (``_resolve_collection_ids``). It is not wired to any public
        parameter yet; it's kept here, tested, and reachable so it can be
        exposed later (e.g. an ``includeSubcollections`` option) without
        re-deriving this SQL.
        """
        if operation not in ("is", "isNot"):
            return None
        if recursive:
            ids = self._resolve_collection_ids(conn, value)
        else:
            cid = self._resolve_collection_id(conn, value)
            ids = [cid] if cid is not None else []
        if not ids:
            return None
        placeholders = ",".join("?" * len(ids))
        membership = (
            f"i.itemID IN (SELECT DISTINCT itemID FROM collectionItems "
            f"WHERE collectionID IN ({placeholders}))"
        )
        if operation == "isNot":
            return f"NOT {membership}", list(ids)
        return membership, list(ids)

    def _condition_sql(self, field: str, operation: str, value: str) -> tuple[str, list] | None:
        """Translate one advanced-search condition to a SQL fragment + params.

        Mirrors tools/search.py's ``_extract_values``/``_matches_condition``
        field-by-field; returns None for any field/operator this v1 backend
        doesn't cover, so ``advanced_search_sql`` can bail out to the
        existing pyzotero-based path.
        """
        if operation not in _VALID_CONDITION_OPERATIONS:
            return None
        field_lower = field.lower()
        if field_lower in ("author", "authors", "creator", "creators"):
            return _creator_condition(operation, value)
        if field_lower in ("tag", "tags"):
            return _tag_condition(operation, value)
        if field_lower == "year":
            return _scalar_condition(_YEAR_FIELD_SQL, operation, value)
        if field_lower == "date":
            date_expr = _DATE_RANGE_SQL if operation in _RANGE_OPERATIONS else _DATE_DISPLAY_SQL
            return _scalar_condition(date_expr, operation, value)
        if field_lower == "collection":
            return self._collection_condition(self._get_connection(), operation, value)
        resolved = _CONDITION_FIELD_ALIASES.get(field_lower, field)
        if resolved in _SIMPLE_FIELD_SQL:
            return _scalar_condition(_SIMPLE_FIELD_SQL[resolved], operation, value)
        # Any other real Zotero field (extra, publisher, volume, ISBN, url, ...).
        # The name must be a row of the `fields` table, matched exactly as the
        # client-side path matches it; it is bound, never interpolated. A name
        # the database does not know stays unsupported, so the caller keeps
        # its existing fallback for it.
        #
        # Ordering operators stay on the fallback: `compare` orders numerically
        # when both sides parse as numbers (volume > 9 holds for "12"), while
        # SQL would order the stored text ("12" < "9"). Date, year, dateAdded
        # and dateModified have SQL forms of their own, above.
        if (
            resolved in self._known_field_names()
            and operation not in _semantics.RANGE_OPS
        ):
            sql, params = _scalar_condition(_resolved_field_subquery(), operation, value)
            return sql, [resolved, resolved, *params]
        return None

    def _known_field_names(self) -> frozenset[str]:
        """Names in the database's `fields` table (cached per reader)."""
        if self._field_names is None:
            rows = self._get_connection().execute("SELECT fieldName FROM fields").fetchall()
            self._field_names = frozenset(r[0] for r in rows)
        return self._field_names

    def _fetch_creators(self, conn: sqlite3.Connection, item_ids: list[int]) -> dict[int, list[dict]]:
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = conn.execute(
            f"""
            SELECT ic.itemID, c.firstName, c.lastName, ct.creatorType
            FROM itemCreators ic
            JOIN creators c ON ic.creatorID = c.creatorID
            LEFT JOIN creatorTypes ct ON ic.creatorTypeID = ct.creatorTypeID
            WHERE ic.itemID IN ({placeholders})
            ORDER BY ic.itemID, ic.orderIndex
            """,
            item_ids,
        ).fetchall()
        result: dict[int, list[dict]] = {}
        for row in rows:
            creator: dict[str, str] = {"creatorType": row["creatorType"] or "author"}
            if row["firstName"]:
                creator["firstName"] = row["firstName"]
                creator["lastName"] = row["lastName"] or ""
            else:
                creator["name"] = row["lastName"] or ""
            result.setdefault(row["itemID"], []).append(creator)
        return result

    def _fetch_tags(self, conn: sqlite3.Connection, item_ids: list[int]) -> dict[int, list[dict]]:
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = conn.execute(
            f"""
            SELECT itg.itemID, t.name, itg.type
            FROM itemTags itg
            JOIN tags t ON itg.tagID = t.tagID
            WHERE itg.itemID IN ({placeholders})
            """,
            item_ids,
        ).fetchall()
        result: dict[int, list[dict]] = {}
        for row in rows:
            # As Zotero's API does: "type": 1 marks an automatic tag, and the
            # key is left out for a manual one.
            tag = {"tag": row["name"]}
            if row["type"]:
                tag["type"] = row["type"]
            result.setdefault(row["itemID"], []).append(tag)
        return result

    def _hydrate_rows(self, conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict]:
        item_ids = [row["itemID"] for row in rows]
        creators_by_item = self._fetch_creators(conn, item_ids)
        tags_by_item = self._fetch_tags(conn, item_ids)
        labels = self.get_library_labels()
        return [
            row_to_api_item(
                row,
                creators_by_item.get(row["itemID"], []),
                tags_by_item.get(row["itemID"], []),
                library=labels.get(row["libraryID"]),
            )
            for row in rows
        ]

    def _hydrate_ids(
        self, conn: sqlite3.Connection, lib_ids: list[int], item_ids: list[int]
    ) -> list[dict]:
        """Search-projection items for `item_ids`, in that order.

        The searches pick their page as bare itemIDs first; only the page
        pays for the field joins, creators and tags.
        """
        items: list[dict] = []
        # In slices: an id list is one bound variable per item, and some
        # SQLite builds allow only 999.
        for start in range(0, len(item_ids), _ID_CHUNK):
            chunk = list(item_ids[start:start + _ID_CHUNK])
            rows = conn.execute(
                _item_hydration_select(len(lib_ids))
                + f" AND i.itemID IN ({','.join('?' * len(chunk))})",
                list(lib_ids) + chunk,
            ).fetchall()
            by_id = {row["itemID"]: row for row in rows}
            items.extend(self._hydrate_rows(conn, [by_id[i] for i in chunk if i in by_id]))
        return items

    def get_items_by_keys(self, keys: list[str]) -> dict[str, dict]:
        """Hydrate item keys from *any* library into pyzotero-shaped dicts.

        One query for the whole batch, keyed by ``items.key`` rather than
        scoped to a library — which is the point: semantic search hits can
        come from any indexed library, and the pyzotero client is bound to
        exactly one, so a group hit cannot be fetched through it (#163).
        Each result carries its ``library`` attribution, as with any other
        row this reader hydrates.

        Trashed items are excluded, matching every other search path here.
        Keys with no live item are simply absent from the returned mapping.
        """
        if not keys:
            return {}
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(None)
        if not lib_ids:
            return {}
        placeholders = ",".join("?" * len(keys))
        query_sql = (
            _item_hydration_select(len(lib_ids))
            + f" AND i.key IN ({placeholders})"
        )
        rows = conn.execute(query_sql, list(lib_ids) + list(keys)).fetchall()
        return {item["key"]: item for item in self._hydrate_rows(conn, rows)}

    def search_items_sql(
        self,
        query: str,
        qmode: str = "titleCreatorYear",
        item_type: str = "-attachment",
        tag: list[str] | None = None,
        limit: int = 10,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        collection_keys: list[str] | None = None,
        include_subcollections: bool = False,
    ) -> list[dict] | None:
        """#167 SQLite metadata search backend for zotero_search_items.

        Substring-matches every variant `_generate_search_variants(query)`
        produces against title/creator/year (plus abstract/tags/notes in
        'everything' mode), OR'd together in one query, scoped to the
        library identified by `group_id` — or to every accessible library
        when `group_id` is None (#163). Returns None — signalling "fall
        back to the pyzotero path" — when `item_type` is anything other
        than a bare type name or a single "-type" exclusion, when a `tag`
        filter uses a wildcard this translation cannot express, or when
        `group_id` has no matching library in this database.
        """
        if qmode not in ("titleCreatorYear", "everything"):
            return None

        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if lib_ids is None:
            return None

        collection_sql = ""
        collection_params: list = []
        if collection_keys:
            # Scoping in SQL rather than by intersecting a separately-limited
            # result set: the limit then still means "this many matches in
            # this collection", which a post-filter cannot promise.
            collection_ids: list[int] = []
            seen_ids: set[int] = set()
            for collection_key in collection_keys:
                if include_subcollections:
                    collection_ids.extend(
                        self._resolve_collection_ids(conn, collection_key, seen_ids)
                    )
                else:
                    # `_resolve_collection_ids` always walks descendants, so
                    # the singular lookup is the one that means "this
                    # collection only".
                    own_id = self._resolve_collection_id(conn, collection_key)
                    if own_id is not None and own_id not in seen_ids:
                        seen_ids.add(own_id)
                        collection_ids.append(own_id)
            if not collection_ids:
                return []
            id_placeholders = ",".join("?" * len(collection_ids))
            collection_sql = (
                f" AND i.itemID IN (SELECT itemID FROM collectionItems"
                f" WHERE collectionID IN ({id_placeholders}))"
            )
            collection_params = collection_ids

        tag_sql = ""
        tag_params: list = []
        if tag:
            built_tag = _tag_dsl_condition(tag)
            if built_tag is None:
                return None
            tag_clause, tag_params = built_tag
            tag_sql = f"AND {tag_clause}"

        type_filter_sql = ""
        type_params: list = []
        if item_type:
            if item_type.startswith("-") and item_type.count("-") == 1 and "||" not in item_type:
                type_filter_sql = "AND it.typeName != ?"
                type_params = [item_type[1:]]
            elif re.fullmatch(r"[A-Za-z]+", item_type):
                type_filter_sql = "AND it.typeName = ?"
                type_params = [item_type]
            else:
                return None  # boolean itemType expressions ("a || b") unsupported

        variants = _generate_search_variants(query)
        if not variants:
            # A blank query is a *filter-only* search — "every item carrying
            # this tag" — which is exactly what a tag-only zotero_search_items asks for
            # and which this backend can answer perfectly well. It is only
            # unanswerable with nothing else to filter on, since that would
            # quietly mean "return the whole library".
            if not (tag or item_type):
                return None
        # Both sides are folded through zsearch_norm, as in advanced search:
        # Zotero's own quick search (the pyzotero path) matches "indice",
        # "índice" and "Índice" alike, while SQLite's LIKE folds ASCII case
        # only. The variants still add what normalize() does not do, such as
        # dash/space swaps and umlaut expansion (Müller -> Mueller).
        folded = list(dict.fromkeys(_semantics.normalize(v) for v in variants))
        # A query unidecode drops entirely (an emoji) folds to "", and
        # LIKE '%%' would match every item.
        folded = [v for v in folded if v.strip()]
        if variants and not folded:
            return []
        # As in Zotero's quick search, every word must match somewhere
        # (title, a creator, the year; in 'everything' mode also abstract,
        # tags and notes) but not all in one field: "Brewer 2011" is a
        # surname and a year. A double-quoted phrase stays one term. The
        # variants are alternatives to each other.
        #
        # Each distinct term becomes one CTE holding the itemIDs it matches,
        # found from the value side: the title rows, the distinct creators,
        # the tags. Testing the terms per item instead (a LIKE inside the
        # hydration join) cost about ten index seeks and a creator subquery
        # for every item in the library before the first comparison.
        term_ctes: dict[str, str] = {}
        cte_sql: list[str] = []
        cte_params: list = []
        variant_clauses: list[str] = []
        for variant in folded:
            word_clauses: list[str] = []
            for phrase, word in re.findall(r'"([^"]+)"|(\S+)', variant):
                term = phrase.strip() or word.strip(",;:.()[]\"'")
                if not term:
                    continue
                if term not in term_ctes:
                    term_ctes[term] = f"term{len(term_ctes)}"
                    term_sql, term_params = _term_match_sql(term, qmode)
                    cte_sql.append(f"{term_ctes[term]}(itemID) AS ({term_sql})")
                    cte_params.extend(term_params)
                word_clauses.append(f"i.itemID IN (SELECT itemID FROM {term_ctes[term]})")
            if word_clauses:
                variant_clauses.append(f"({' AND '.join(word_clauses)})")
        if variants and not variant_clauses:
            return []

        with_sql = ""
        if cte_sql:
            shared = _search_ctes(qmode, shared=len(cte_sql) > 1)
            with_sql = f"WITH {shared}, {', '.join(cte_sql)} "
        match_sql = f" AND ({' OR '.join(variant_clauses)})" if variant_clauses else ""
        lib_placeholders = ",".join("?" * len(lib_ids))
        page = [
            row[0]
            for row in conn.execute(
                f"""{with_sql}SELECT i.itemID FROM items i
                    JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
                    WHERE i.libraryID IN ({lib_placeholders})
                    AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
                    {type_filter_sql} {tag_sql}{collection_sql}{match_sql}
                    ORDER BY i.dateModified DESC, i.itemID DESC LIMIT ?""",
                cte_params + list(lib_ids) + type_params + tag_params
                + collection_params + [limit],
            ).fetchall()
        ]
        return self._hydrate_ids(conn, lib_ids, page)

    def advanced_search_sql(
        self,
        conditions: list[dict[str, str]],
        join_mode: str = "all",
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> list[dict] | None:
        """Every item matching `conditions`, or None when the SQL backend
        cannot serve them; see :meth:`advanced_search_page`."""
        page = self.advanced_search_page(conditions, join_mode, group_id)
        return None if page is None else page.items

    def advanced_search_page(
        self,
        conditions: list[dict[str, str]],
        join_mode: str = "all",
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        *,
        sort_by: str | None = None,
        sort_direction: str = "asc",
        limit: int | None = None,
    ) -> SearchPage | None:
        """#167 SQLite metadata search backend for zotero_advanced_search.

        Always excludes attachments/notes/annotations and trashed items,
        matching the existing pyzotero-based paging loop it replaces.
        Returns None when any single condition uses a field/operator this
        v1 backend doesn't cover, or when `group_id` has no matching
        library in this database — the caller falls back to the existing
        client-side path.

        The matches are ranked as bare itemIDs with their sort key, and only
        the `limit` that will be shown are hydrated; the total is the count of
        all of them. Without `sort_by` the order is newest-modified first, as
        the Zotero API lists items. Sort keys follow the tool's client-side
        sort so both backends order alike, except that a date sorts by its
        full ISO form, which the API path only has when the server sends
        ``meta.parsedDate``.

        `group_id=None` searches every accessible library (#163). A
        `collection` condition is refused in that scope: a collection key
        belongs to exactly one library (`collections.libraryID` is NOT
        NULL, UNIQUE per library), so honouring it would silently answer a
        one-library question while claiming to have searched them all.
        Tags, by contrast, are a database-wide table with no libraryID, so
        a tag condition spans libraries correctly and is allowed.
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if lib_ids is None:
            return None
        if group_id is None and any(
            c["field"].lower() in ("collection", "collections") for c in conditions
        ):
            return None

        clauses: list[str] = []
        params: list = []
        for condition in conditions:
            built = self._condition_sql(condition["field"], condition["operation"], condition["value"])
            if built is None:
                return None
            clause_sql, clause_params = built
            clauses.append(clause_sql)
            params.extend(clause_params)

        if not clauses:
            return None

        joiner = " AND " if join_mode == "all" else " OR "
        where_sql = joiner.join(f"({c})" for c in clauses)

        sort_field = (sort_by or "").strip()
        by_creator = sort_field in ("creator", "author")
        by_date = sort_field in ("date", "year", "publicationDate")
        key_sql, key_params = "NULL", []
        if by_date:
            key_sql = _base_field_resolved_subquery("date")
        elif sort_field in _SIMPLE_FIELD_SQL:
            key_sql = _SIMPLE_FIELD_SQL[sort_field]
        elif sort_field == "key":
            key_sql = "i.key"
        elif sort_field in self._known_field_names():
            key_sql, key_params = _resolved_field_subquery(), [sort_field, sort_field]

        lib_placeholders = ",".join("?" * len(lib_ids))
        rows = conn.execute(
            f"""SELECT i.itemID, {key_sql} FROM items i
                JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
                WHERE i.libraryID IN ({lib_placeholders})
                AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
                AND it.typeName NOT IN ('attachment', 'note', 'annotation')
                AND ({where_sql})
                ORDER BY i.dateModified DESC, i.itemID DESC""",
            key_params + list(lib_ids) + params,
        ).fetchall()
        ids = [row[0] for row in rows]

        ordered = True
        if sort_field:
            if by_creator:
                from .utils import format_creators

                creators: dict[int, list[dict]] = {}
                for start in range(0, len(ids), _ID_CHUNK):
                    creators.update(self._fetch_creators(conn, ids[start:start + _ID_CHUNK]))
                keys = {i: format_creators(creators.get(i, [])) for i in ids}
            elif by_date:
                keys = {row[0]: _date_sort_key(row[1]) for row in rows}
            else:
                keys = {row[0]: str(row[1] or "").lower() for row in rows}
            # A field no match carries cannot order anything: leave the
            # default order and let the caller say so (#418).
            ordered = not ids or any(keys.values())
            if ordered:
                ids.sort(key=keys.__getitem__, reverse=sort_direction == "desc")

        page = ids if limit is None else ids[:limit]
        return SearchPage(self._hydrate_ids(conn, lib_ids, page), len(ids), ordered)


    # -- full-fidelity readers for the SQLite library backend --------------
    #
    # See the module-level note above `_row_to_full_api_item`. Each of these
    # takes a *collection* of keys and answers in a fixed number of queries;
    # none of them pages, because there is nothing to page over.

    def _fetch_fields(self, conn: sqlite3.Connection, item_ids: list[int]) -> dict[int, dict[str, str]]:
        """Every ``itemData`` field of every given item, in one query."""
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = conn.execute(
            f"""
            SELECT id.itemID, f.fieldName, idv.value
            FROM itemData id
            JOIN itemDataValues idv ON idv.valueID = id.valueID
            JOIN fields f ON f.fieldID = id.fieldID
            WHERE id.itemID IN ({placeholders})
            """,
            item_ids,
        ).fetchall()
        result: dict[int, dict[str, str]] = {}
        for row in rows:
            result.setdefault(row["itemID"], {})[row["fieldName"]] = row["value"]
        return result

    def _fetch_item_collections(self, conn: sqlite3.Connection, item_ids: list[int]) -> dict[int, list[str]]:
        """Collection keys each given item belongs to, in one query."""
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = conn.execute(
            f"""
            SELECT ci.itemID, c.key
            FROM collectionItems ci
            JOIN collections c ON c.collectionID = ci.collectionID
            WHERE ci.itemID IN ({placeholders})
            """,
            item_ids,
        ).fetchall()
        result: dict[int, list[str]] = {}
        for row in rows:
            result.setdefault(row["itemID"], []).append(row["key"])
        return result

    def _fetch_relations(self, conn: sqlite3.Connection, item_ids: list[int]) -> dict[int, dict[str, object]]:
        """Relation predicates and objects per item, in one query.

        Shaped exactly as the API shapes them: a lone object is a bare
        string, several are a list. `zotero_get_item_related` normalises
        both, but matching the API keeps the two backends comparable.
        """
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = conn.execute(
            f"""
            SELECT ir.itemID, rp.predicate, ir.object
            FROM itemRelations ir
            JOIN relationPredicates rp ON rp.predicateID = ir.predicateID
            WHERE ir.itemID IN ({placeholders})
            """,
            item_ids,
        ).fetchall()
        gathered: dict[int, dict[str, list[str]]] = {}
        for row in rows:
            gathered.setdefault(row["itemID"], {}).setdefault(row["predicate"], []).append(row["object"])
        return {
            item_id: {pred: (objs[0] if len(objs) == 1 else objs) for pred, objs in preds.items()}
            for item_id, preds in gathered.items()
        }

    def _fetch_retractions(self, conn: sqlite3.Connection, item_ids: list[int]) -> set[int]:
        """Item IDs Zotero's local cache flags as retracted.

        As Zotero.Retractions.isRetracted: flag 1 hides a retraction, flag 2
        only silences citation warnings and is still retracted. Read from
        Zotero's last check; no row is not proof the paper stands.
        """
        placeholders = ",".join("?" * len(item_ids))
        try:
            rows = conn.execute(
                f"SELECT itemID FROM retractedItems WHERE flag IS NOT 1 AND itemID IN ({placeholders})",
                item_ids,
            ).fetchall()
        except sqlite3.OperationalError:  # no retractedItems table
            return set()
        return {row[0] for row in rows}

    _FULL_ITEM_COLUMNS = """
            SELECT i.itemID, i.key, i.libraryID, i.version, i.dateAdded, i.dateModified,
                   it.typeName AS itemType,
                   (del.itemID IS NOT NULL) AS deleted,
                   parent.key AS parentKey,
                   ia.linkMode AS linkMode, ia.contentType AS contentType, ia.path AS path,
                   n.note AS noteBody, n.title AS noteTitle,
                   ann.type AS annType, ann.text AS annText, ann.comment AS annComment,
                   ann.color AS annColor, ann.pageLabel AS annPageLabel,
                   ann.sortIndex AS annSortIndex, ann.position AS annPosition
            FROM items i
            JOIN itemTypes it ON it.itemTypeID = i.itemTypeID
            LEFT JOIN deletedItems del ON del.itemID = i.itemID
            LEFT JOIN itemAttachments ia ON ia.itemID = i.itemID
            LEFT JOIN itemNotes n ON n.itemID = i.itemID
            LEFT JOIN itemAnnotations ann ON ann.itemID = i.itemID
            LEFT JOIN items parent
                ON parent.itemID = COALESCE(ia.parentItemID, n.parentItemID, ann.parentItemID)
    """

    def _build_full_items(self, conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict]:
        """Hydrate `_FULL_ITEM_COLUMNS` rows into complete API-shaped items.

        A fixed number of queries regardless of row count: fields, creators,
        tags, collection membership, relations and cached retraction flags.
        """
        if not rows:
            return []
        item_ids = [row["itemID"] for row in rows]
        fields = self._fetch_fields(conn, item_ids)
        creators = self._fetch_creators(conn, item_ids)
        tags = self._fetch_tags(conn, item_ids)
        collections = self._fetch_item_collections(conn, item_ids)
        relations = self._fetch_relations(conn, item_ids)
        retractions = self._fetch_retractions(conn, item_ids)
        labels = self.get_library_labels()
        return [
            _row_to_full_api_item(
                row,
                fields.get(row["itemID"], {}),
                creators.get(row["itemID"], []),
                tags.get(row["itemID"], []),
                collections.get(row["itemID"], []),
                relations.get(row["itemID"], {}),
                labels.get(row["libraryID"]),
                row["itemID"] in retractions,
            )
            for row in rows
        ]

    def get_full_items(
        self,
        keys: list[str],
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        include_trashed: bool = True,
        library_id: int | None = None,
    ) -> dict[str, dict]:
        """Complete records for `keys`, keyed by item key.

        Trashed items are included by default and carry ``data["deleted"]``:
        an item lookup by key must still find them — `zotero_get_item_metadata`
        documents exactly that, and renders a trash status — unlike the list
        readers below, which exclude them.

        Keys with no matching item in scope are simply absent from the result.
        """
        if not keys:
            return {}
        conn = self._get_connection()
        if library_id is not None:
            lib_ids = [library_id]
        else:
            lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return {}
        lib_ph = ",".join("?" * len(lib_ids))
        key_ph = ",".join("?" * len(keys))
        trash_sql = "" if include_trashed else " AND del.itemID IS NULL"
        rows = conn.execute(
            self._FULL_ITEM_COLUMNS
            + f" WHERE i.libraryID IN ({lib_ph}) AND i.key IN ({key_ph}){trash_sql}",
            list(lib_ids) + list(keys),
        ).fetchall()
        return {item["key"]: item for item in self._build_full_items(conn, rows)}

    #: The owner fields semantic-search filters read (semantic_filters.live_fields).
    _FILTER_OWNER_FIELDS = ("title", "DOI", "publicationTitle", "extra", "citationKey", "date", "url")

    @staticmethod
    def _owner_condition_item_type(values: list[str]) -> tuple[str, list[str]]:
        return f"it.typeName IN ({','.join('?' * len(values))})", values

    @staticmethod
    def _owner_condition_item_key(values: list[str]) -> tuple[str, list[str]]:
        return f"i.key IN ({','.join('?' * len(values))})", values

    @staticmethod
    def _owner_condition_tags(values: list[str]) -> tuple[str, list[str]] | None:
        # A filter's ``tags`` is the owner's set of tags and ``$eq`` / ``$in``
        # mean membership, so having one of the values is exactly the condition.
        return (
            "EXISTS (SELECT 1 FROM itemTags itg JOIN tags t ON t.tagID = itg.tagID"
            f" WHERE itg.itemID = i.itemID AND t.name IN ({','.join('?' * len(values))}))",
            values,
        )

    #: Filter fields get_filter_owners narrows in SQL, each with the builder of
    #: its condition over ``i`` (items) and ``it`` (itemTypes): ``(sql, params)``
    #: that holds for every item the filter could match, or None to skip it.
    #: Adding a field here is all it takes to push it down.
    _OWNER_PUSHDOWN = {
        "item_type": _owner_condition_item_type,
        "item_key": _owner_condition_item_key,
        "tags": _owner_condition_tags,
    }

    def get_filter_owners(
        self,
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        where: dict[str, Any] | None = None,
        with_creators: bool = False,
    ) -> list[dict]:
        """Every item a semantic hit can resolve to, for filtering by live data (#826).

        An owner is a regular item or a standalone attachment that is not in
        the trash; notes and annotations are never indexed. Each is
        pyzotero-shaped with just the filterable fields, plus
        ``attachment_keys``: its non-trashed child attachments, whose records
        a filter on the owner must also let through. ``creators`` are read
        only on request (``with_creators``), as they cost a query of their own.

        ``where`` (a Chroma-style filter) narrows the candidates in SQLite:
        the ``$eq`` / ``$in`` conditions on the fields of ``_OWNER_PUSHDOWN``
        that it ANDs at its top level. The result is a superset of what
        ``where`` matches; the caller still evaluates ``where`` on each owner.

        Scoped by library rather than by an id list, so a large library does
        not run into SQLite's bound-parameter limit.
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))
        narrow_sql, narrow_params = "", []
        for field, clauses in equality_clauses(where, tuple(self._OWNER_PUSHDOWN)).items():
            for values in clauses:
                built = self._OWNER_PUSHDOWN[field].__func__(values)
                if built is not None:
                    narrow_sql += f" AND {built[0]}"
                    narrow_params += built[1]
        owner_select = f"""
            SELECT i.itemID, i.key, it.typeName, i.dateAdded
            FROM items i
            JOIN itemTypes it ON it.itemTypeID = i.itemTypeID
            LEFT JOIN deletedItems del ON del.itemID = i.itemID
            LEFT JOIN itemAttachments ia ON ia.itemID = i.itemID
            WHERE i.libraryID IN ({lib_ph}) AND del.itemID IS NULL
              AND it.typeName NOT IN ('note', 'annotation')
              AND ia.parentItemID IS NULL{narrow_sql}
            """
        owner_params = list(lib_ids) + narrow_params
        rows = conn.execute(owner_select, owner_params).fetchall()
        owners: dict[int, dict] = {
            row["itemID"]: {
                "key": row["key"],
                "data": {
                    "key": row["key"],
                    "itemType": row["typeName"],
                    "dateAdded": _api_timestamp(row["dateAdded"]),
                    "tags": [],
                },
                "attachment_keys": [],
            }
            for row in rows
        }
        # The detail queries read the narrowed owners only.
        if narrow_sql:
            owner_scope = f"i.itemID IN (SELECT itemID FROM ({owner_select}))"
            scope_params = owner_params
            attachment_scope = f"ia.parentItemID IN (SELECT itemID FROM ({owner_select}))"
        else:
            owner_scope = f"i.libraryID IN ({lib_ph})"
            scope_params = list(lib_ids)
            attachment_scope = f"i.libraryID IN ({lib_ph})"
        field_ph = ",".join("?" * len(self._FILTER_OWNER_FIELDS))
        for row in conn.execute(
            f"""
            SELECT id.itemID, f.fieldName, idv.value
            FROM itemData id
            JOIN items i ON i.itemID = id.itemID
            JOIN fields f ON f.fieldID = id.fieldID
            JOIN itemDataValues idv ON idv.valueID = id.valueID
            WHERE {owner_scope} AND f.fieldName IN ({field_ph})
            """,
            scope_params + list(self._FILTER_OWNER_FIELDS),
        ):
            if (owner := owners.get(row["itemID"])) is not None:
                value = _api_date_field(row["value"]) if row["fieldName"] == "date" else row["value"]
                owner["data"][row["fieldName"]] = value
        if with_creators:
            ids = list(owners)
            for start in range(0, len(ids), _ID_CHUNK):
                for item_id, creators in self._fetch_creators(conn, ids[start:start + _ID_CHUNK]).items():
                    owners[item_id]["data"]["creators"] = creators
        for row in conn.execute(
            f"""
            SELECT itg.itemID, t.name
            FROM itemTags itg
            JOIN items i ON i.itemID = itg.itemID
            JOIN tags t ON t.tagID = itg.tagID
            WHERE {owner_scope}
            """,
            scope_params,
        ):
            if (owner := owners.get(row["itemID"])) is not None:
                owner["data"]["tags"].append({"tag": row["name"]})
        for row in conn.execute(
            f"""
            SELECT ia.parentItemID, i.key
            FROM itemAttachments ia
            JOIN items i ON i.itemID = ia.itemID
            LEFT JOIN deletedItems del ON del.itemID = i.itemID
            WHERE {attachment_scope} AND ia.parentItemID IS NOT NULL AND del.itemID IS NULL
            ORDER BY i.itemID
            """,
            scope_params,
        ):
            if (owner := owners.get(row["parentItemID"])) is not None:
                owner["attachment_keys"].append(row["key"])
        return list(owners.values())

    def get_attachment_parents(self, *, group_id: int | None = PERSONAL_LIBRARY_GROUP_ID) -> dict[str, str | None]:
        """``{attachment key: parent key or None}`` for every attachment not in the trash (#826).

        None is a standalone file. One query over ``group_id``'s library
        (every library for None), for the ``parent_hint`` backfill.
        """
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return {}
        lib_ph = ",".join("?" * len(lib_ids))
        rows = self._get_connection().execute(
            f"""
            SELECT i.key, p.key
            FROM itemAttachments ia
            JOIN items i ON i.itemID = ia.itemID
            LEFT JOIN items p ON p.itemID = ia.parentItemID
            LEFT JOIN deletedItems del ON del.itemID = i.itemID
            WHERE i.libraryID IN ({lib_ph}) AND del.itemID IS NULL
            """,
            lib_ids,
        ).fetchall()
        return {row[0]: row[1] for row in rows}

    def get_children_of(
        self,
        parent_keys: list[str],
        *,
        item_type: str | None = None,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        library_id: int | None = None,
    ) -> dict[str, list[dict]]:
        """Children of every given parent, keyed by parent key, in one pass.

        The plural signature is the reason this exists: `zot.children()` is
        one call per parent because each one used to be an HTTP round trip,
        which over SQLite costs ~3300x a single lookup for a 100-key batch.
        Parents with no children map to an empty list, so a caller can tell
        "no children" from "not asked for".

        Child ids come from a UNION over the three side tables rather than
        from a ``COALESCE(...)`` join on ``items``: the union hits an index
        on each table's ``parentItemID``, while the COALESCE cannot use one
        and scans (2.9 ms vs 99.7 ms for 100 parents, measured).
        """
        if not parent_keys:
            return {}
        conn = self._get_connection()
        if library_id is not None:
            lib_ids = [library_id]
        else:
            lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return {}
        lib_ph = ",".join("?" * len(lib_ids))
        key_ph = ",".join("?" * len(parent_keys))

        parent_ids = {
            row["itemID"]: row["key"]
            for row in conn.execute(
                f"SELECT itemID, key FROM items"
                f" WHERE libraryID IN ({lib_ph}) AND key IN ({key_ph})",
                list(lib_ids) + list(parent_keys),
            ).fetchall()
        }
        result: dict[str, list[dict]] = {key: [] for key in parent_keys}
        if not parent_ids:
            return result

        pid_ph = ",".join("?" * len(parent_ids))
        pids = list(parent_ids)
        links = conn.execute(
            f"""
            SELECT itemID, parentItemID FROM itemAttachments WHERE parentItemID IN ({pid_ph})
            UNION ALL
            SELECT itemID, parentItemID FROM itemNotes WHERE parentItemID IN ({pid_ph})
            UNION ALL
            SELECT itemID, parentItemID FROM itemAnnotations WHERE parentItemID IN ({pid_ph})
            """,
            pids * 3,
        ).fetchall()
        if not links:
            return result

        parent_of = {row["itemID"]: row["parentItemID"] for row in links}
        child_ph = ",".join("?" * len(parent_of))
        type_sql, type_params = "", []
        if item_type:
            type_sql = " AND it.typeName = ?"
            type_params = [item_type]
        rows = conn.execute(
            self._FULL_ITEM_COLUMNS
            + f""" WHERE i.itemID IN ({child_ph})
                   AND del.itemID IS NULL{type_sql}
                   ORDER BY i.itemID""",
            list(parent_of) + type_params,
        ).fetchall()
        for row, item in zip(rows, self._build_full_items(conn, rows)):
            parent_key = parent_ids.get(parent_of.get(row["itemID"]))
            if parent_key is not None:
                result[parent_key].append(item)
        return result

    def get_duplicate_scan_items(
        self,
        *,
        collection_key: str | None = None,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> list[dict]:
        """All regular items needed for duplicate grouping and keeper ranking.

        The projection includes the abstract and creation date used by auto
        merge. Read the raw title field, matching metadata_match_keys' existing
        API policy. No per-item hydration or item-ID parameter list is needed,
        so this also works above SQLite's bound-variable limit.
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        placeholders = ",".join("?" * len(lib_ids))
        collection_sql, collection_params = "", []
        if collection_key:
            collection = conn.execute(
                f"SELECT collectionID FROM collections WHERE key = ? "
                f"AND libraryID IN ({placeholders})",
                [collection_key] + list(lib_ids),
            ).fetchone()
            if collection is None:
                raise ValueError(f"Collection '{collection_key}' not found in the active library.")
            collection_sql = " AND i.itemID IN (SELECT itemID FROM collectionItems WHERE collectionID = ?)"
            collection_params = [collection[0]]
        rows = conn.execute(
            """SELECT i.key, it.typeName AS itemType, i.dateAdded, i.dateModified,
                      title_val.value AS title, doi_val.value AS DOI,
                      abstract_val.value AS abstractNote, date_val.value AS date
               FROM items i JOIN itemTypes it ON it.itemTypeID = i.itemTypeID
            """
            + _plain_field_join("title", "title")
            + _plain_field_join("doi", "DOI")
            + _plain_field_join("abstract", "abstractNote")
            + _plain_field_join("date", "date")
            + f""" WHERE i.libraryID IN ({placeholders})
                   AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
                   AND it.typeName NOT IN ('attachment', 'note', 'annotation')
            """
            + collection_sql
            + " ORDER BY i.dateModified DESC, i.itemID",
            list(lib_ids) + collection_params,
        ).fetchall()
        return [
            {
                "key": row["key"],
                "data": {
                    "key": row["key"], "itemType": row["itemType"],
                    "title": row["title"] or "", "DOI": row["DOI"] or "",
                    "abstractNote": row["abstractNote"] or "",
                    "date": _api_date_field(row["date"] or ""),
                    "dateAdded": _api_timestamp(row["dateAdded"]),
                    "dateModified": _api_timestamp(row["dateModified"]),
                },
            }
            for row in rows
        ]

    def list_items_of_type(
        self,
        item_type: str | None = None,
        *,
        limit: int = 100,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        tag: list[str] | None = None,
    ) -> list[dict] | None:
        """Items of one type across the library, fully hydrated.

        Serves the library-wide listings (`itemType="annotation"`,
        `"note"`, `"-attachment"`) that several tools walk. Full hydration
        matters here rather than the search projection: annotation records
        carry their text and comment in a side table, and a caller
        digesting them needs those fields.

        Returns None when the tag filter uses a shape this backend cannot
        express, so the caller can fall back.
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))

        type_sql, type_params = "", []
        if item_type:
            if item_type.startswith("-") and item_type.count("-") == 1 and "||" not in item_type:
                type_sql = " AND it.typeName != ?"
                type_params = [item_type[1:]]
            elif re.fullmatch(r"[A-Za-z]+", item_type):
                type_sql = " AND it.typeName = ?"
                type_params = [item_type]
            else:
                return None

        tag_sql, tag_params = "", []
        if tag:
            built = _tag_dsl_condition(tag)
            if built is None:
                return None
            tag_clause, tag_params = built
            tag_sql = f" AND {tag_clause}"

        rows = conn.execute(
            self._FULL_ITEM_COLUMNS
            + f""" WHERE i.libraryID IN ({lib_ph})
                   AND del.itemID IS NULL{type_sql}{tag_sql}
                   ORDER BY i.dateModified DESC LIMIT ?""",
            list(lib_ids) + type_params + tag_params + [limit],
        ).fetchall()
        return self._build_full_items(conn, rows)

    def find_by_citation_key(
        self,
        citekey: str,
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> dict | None:
        """The item owning `citekey`, matched exactly.

        Zotero 7 stores the key in a real ``citationKey`` field; older items
        keep it as a ``Citation Key:`` line inside ``extra``, which is checked
        second. Both lookups start from the value: the key through the unique
        index on ``itemDataValues.value``, the legacy line through the
        ``extra`` rows alone. Starting from ``items`` walked every item's
        fields in the library, twice on a miss.
        """
        from zotero_mcp.tools._helpers import _extra_has_citekey

        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return None

        def first_live(item_ids: list[int]) -> dict | None:
            for start in range(0, len(item_ids), _ID_CHUNK):
                chunk = item_ids[start:start + _ID_CHUNK]
                row = conn.execute(
                    self._FULL_ITEM_COLUMNS
                    + f""" WHERE i.itemID IN ({','.join('?' * len(chunk))})
                           AND i.libraryID IN ({','.join('?' * len(lib_ids))})
                           AND del.itemID IS NULL
                           ORDER BY i.itemID LIMIT 1""",
                    chunk + list(lib_ids),
                ).fetchone()
                if row is not None:
                    return self._build_full_items(conn, [row])[0]
            return None

        exact = conn.execute(
            f"""SELECT d.itemID FROM itemData d
                WHERE d.valueID IN (SELECT valueID FROM itemDataValues WHERE value = ?)
                AND d.fieldID = {_field_id('citationKey')}""",
            (citekey,),
        ).fetchall()
        if (item := first_live([row[0] for row in exact])) is not None:
            return item

        # Legacy placement: LIKE narrows the `extra` values to candidates and
        # the exact line is matched here, before anything is hydrated.
        legacy = conn.execute(
            f"""SELECT d.itemID, v.value FROM itemData d
                JOIN itemDataValues v ON v.valueID = d.valueID
                WHERE d.fieldID = {_field_id('extra')}
                AND v.value LIKE ? ESCAPE '\\'
                ORDER BY d.itemID""",
            (f"%{_semantics.escape_like(citekey)}%",),
        ).fetchall()
        return first_live([row[0] for row in legacy if _extra_has_citekey(row[1], citekey)])

    #: Share of `items` above which a full scan beats the (libraryID, key)
    #: index for a library-filtered ranking query. Measured crossover on a
    #: 90k-row database is around 10-15%; 20% keeps small scopes on the index.
    _SCAN_SHARE_THRESHOLD = 0.2

    def _scope_prefers_scan(self, conn: sqlite3.Connection, lib_ids) -> bool:
        """Whether reading `items` in full is cheaper than the libraryID index."""
        cache_key = tuple(sorted(lib_ids))
        cached = self._scan_choice.get(cache_key)
        if cached is not None:
            return cached
        lib_ph = ",".join("?" * len(cache_key))
        in_scope = conn.execute(
            f"SELECT COUNT(*) FROM items WHERE libraryID IN ({lib_ph})", cache_key
        ).fetchone()[0]
        total = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        choice = bool(total) and in_scope / total >= self._SCAN_SHARE_THRESHOLD
        self._scan_choice[cache_key] = choice
        return choice

    def get_recent_items(
        self,
        *,
        limit: int = 10,
        collection_key: str | None = None,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        sort: str = "dateAdded",
        direction: str = "desc",
    ) -> list[dict] | None:
        """Most recently added/modified top-level items: regular items plus
        standalone notes and attachments, as the API's ``/items/top`` lists
        them. Children are left out.

        Returns None for a sort field this backend cannot order by, so the
        caller can fall back rather than silently reorder the answer.
        """
        sort_column = {
            "dateAdded": "i.dateAdded",
            "dateModified": "i.dateModified",
            "title": "title_val.value",
        }.get(sort)
        if sort_column is None or direction.lower() not in ("asc", "desc"):
            return None
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))
        collection_sql, collection_params = "", []
        if collection_key:
            collection_id = self._resolve_collection_id(conn, collection_key)
            if collection_id is None:
                return []
            collection_sql = (
                " AND i.itemID IN (SELECT itemID FROM collectionItems WHERE collectionID = ?)"
            )
            collection_params = [collection_id]
        # Choose the page first, then hydrate only it. Sorting the full
        # hydration join (attachment/note/annotation/parent LEFT JOINs for
        # every item in the library) and then taking LIMIT made this slower
        # than the API on a 44k-item library (558 ms vs 269 ms); ranking bare
        # itemIDs is one pass over `items`.
        #
        # How that pass reads `items` matters as much. SQLite picks the
        # (libraryID, key) index for the libraryID filter, then fetches every
        # row by rowid to read itemTypeID and dateAdded. For a scope that is
        # most of the table that is slower than reading the table in order:
        # profiled by @mronkko on a 52k-of-90k personal library at 94 ms as
        # written vs 31 ms with NOT INDEXED and an itemTypeID subquery. For a
        # small scope the index still wins (3 ms vs 4 ms for a 3k group
        # library in a 90k database), so the scan is chosen per scope.
        # Same base-field resolution as _base_field_resolved_join (#570) — a
        # case's or statute's title must sort by its real title (caseName /
        # nameOfAct), not by a column it never populates. See that
        # function's docstring for the Zotero source this follows.
        title_join = _base_field_resolved_join("title", "title") if sort == "title" else ""
        items_source = (
            "items i NOT INDEXED"
            if not collection_key and self._scope_prefers_scan(conn, lib_ids)
            else "items i"
        )
        page = [
            row[0]
            for row in conn.execute(
                f"""SELECT i.itemID FROM {items_source}{title_join}
                    WHERE i.libraryID IN ({lib_ph})
                      AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
                      AND (i.itemTypeID NOT IN (
                              SELECT itemTypeID FROM itemTypes
                              WHERE typeName IN ('attachment', 'note', 'annotation'))
                           OR i.itemID IN (
                              SELECT itemID FROM itemAttachments WHERE parentItemID IS NULL
                              UNION ALL
                              SELECT itemID FROM itemNotes WHERE parentItemID IS NULL))
                      {collection_sql}
                    ORDER BY {sort_column} {direction.upper()}, i.itemID {direction.upper()}
                    LIMIT ?""",
                list(lib_ids) + collection_params + [limit],
            ).fetchall()
        ]
        if not page:
            return []
        id_ph = ",".join("?" * len(page))
        rows = conn.execute(
            self._FULL_ITEM_COLUMNS + f" WHERE i.itemID IN ({id_ph})", page
        ).fetchall()
        by_id = {row["itemID"]: row for row in rows}
        ordered = [by_id[item_id] for item_id in page if item_id in by_id]
        return self._build_full_items(conn, ordered)

    # -- collections and tags ---------------------------------------------

    def list_collections(
        self,
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        include_trashed: bool = False,
    ) -> list[dict]:
        """Every collection in scope, API-shaped, in one query.

        Unpaged by design: `_paginate` would turn this into an OFFSET walk,
        which on a large library is where the 67x tag penalty came from.
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))
        trash_sql = "" if include_trashed else " AND dc.collectionID IS NULL"
        rows = conn.execute(
            f"""
            SELECT c.collectionID, c.key, c.collectionName, c.version, c.libraryID,
                   parent.key AS parentKey,
                   (dc.collectionID IS NOT NULL) AS deleted
            FROM collections c
            LEFT JOIN collections parent ON parent.collectionID = c.parentCollectionID
            LEFT JOIN deletedCollections dc ON dc.collectionID = c.collectionID
            WHERE c.libraryID IN ({lib_ph}){trash_sql}
            ORDER BY c.collectionName
            """,
            list(lib_ids),
        ).fetchall()
        return [_row_to_api_collection(row) for row in rows]

    def get_collection(
        self,
        collection_key: str,
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> dict | None:
        """One collection by key, or None when it is not in scope."""
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return None
        lib_ph = ",".join("?" * len(lib_ids))
        row = conn.execute(
            f"""
            SELECT c.collectionID, c.key, c.collectionName, c.version, c.libraryID,
                   parent.key AS parentKey,
                   (dc.collectionID IS NOT NULL) AS deleted
            FROM collections c
            LEFT JOIN collections parent ON parent.collectionID = c.parentCollectionID
            LEFT JOIN deletedCollections dc ON dc.collectionID = c.collectionID
            WHERE c.libraryID IN ({lib_ph}) AND c.key = ?
            """,
            list(lib_ids) + [collection_key],
        ).fetchone()
        return _row_to_api_collection(row) if row is not None else None

    def get_collection_items(
        self,
        collection_key: str,
        *,
        include_subcollections: bool = False,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> list[dict] | None:
        """Items filed in a collection, optionally including its subtree.

        Returns None when the key names no collection in scope, so callers
        can distinguish that from an empty collection.
        """
        conn = self._get_connection()
        collection_ids = self._collection_scope_ids(conn, collection_key, include_subcollections)
        if not collection_ids:
            return None
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))
        coll_ph = ",".join("?" * len(collection_ids))
        rows = conn.execute(
            self._FULL_ITEM_COLUMNS
            + f""" WHERE i.libraryID IN ({lib_ph})
                   AND del.itemID IS NULL
                   AND i.itemID IN (
                        SELECT itemID FROM collectionItems WHERE collectionID IN ({coll_ph}))
                   ORDER BY i.itemID""",
            list(lib_ids) + list(collection_ids),
        ).fetchall()
        return self._build_full_items(conn, rows)

    def _collection_scope_ids(
        self, conn: sqlite3.Connection, collection_key: str, include_subcollections: bool
    ) -> list[int]:
        # `_resolve_collection_ids` always walks descendants; the singular
        # lookup is the one that means "this collection only".
        if include_subcollections:
            return self._resolve_collection_ids(conn, collection_key)
        own_id = self._resolve_collection_id(conn, collection_key)
        return [own_id] if own_id is not None else []

    def get_collection_page(
        self,
        collection_key: str,
        *,
        limit: int,
        offset: int = 0,
        include_subcollections: bool = False,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
    ) -> tuple[list[dict], int] | None:
        """One page of a collection's listing, and how many entries it has.

        The entries are what `zotero_get_collection_items` lists: regular
        items and standalone attachments, in itemID order; a standalone note
        is not an entry. Only the page is hydrated, where
        `get_collection_items` hydrates the whole collection. None when the
        key names no collection.
        """
        conn = self._get_connection()
        collection_ids = self._collection_scope_ids(conn, collection_key, include_subcollections)
        if not collection_ids:
            return None
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return [], 0
        ids = [
            row[0]
            for row in conn.execute(
                f"""SELECT i.itemID FROM items i
                    WHERE i.libraryID IN ({",".join("?" * len(lib_ids))})
                    AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
                    AND i.itemID IN (SELECT itemID FROM collectionItems
                        WHERE collectionID IN ({",".join("?" * len(collection_ids))}))
                    AND i.itemTypeID NOT IN (SELECT itemTypeID FROM itemTypes
                        WHERE typeName IN ('note', 'annotation'))
                    ORDER BY i.itemID""",
                list(lib_ids) + list(collection_ids),
            ).fetchall()
        ]
        page = ids[offset:offset + limit]
        if not page:
            return [], len(ids)
        rows = conn.execute(
            self._FULL_ITEM_COLUMNS
            + f" WHERE i.itemID IN ({','.join('?' * len(page))}) ORDER BY i.itemID",
            page,
        ).fetchall()
        return self._build_full_items(conn, rows), len(ids)

    def list_tags(
        self,
        *,
        group_id: int | None = PERSONAL_LIBRARY_GROUP_ID,
        limit: int | None = None,
    ) -> list[str]:
        """Every tag name in scope, sorted, in one query.

        Measured at 221 ms for 17 302 tags against a 2.3 GB database; the
        same listing walked at 100 rows per OFFSET query took 14.9 s.

        Tags on trashed items are included, because the API's ``/tags``
        endpoint counts them and this replaced that call; leaving them out made
        ``zotero_get_tags`` answer differently depending on the backend (#552).
        """
        conn = self._get_connection()
        lib_ids = self._resolve_scope_library_ids(group_id)
        if not lib_ids:
            return []
        lib_ph = ",".join("?" * len(lib_ids))
        limit_sql, limit_params = "", []
        if limit is not None:
            limit_sql, limit_params = " LIMIT ?", [limit]
        rows = conn.execute(
            f"""
            SELECT DISTINCT t.name
            FROM tags t
            JOIN itemTags itg ON itg.tagID = t.tagID
            JOIN items i ON i.itemID = itg.itemID
            WHERE i.libraryID IN ({lib_ph})
            ORDER BY t.name{limit_sql}
            """,
            list(lib_ids) + limit_params,
        ).fetchall()
        return [row["name"] for row in rows]


def get_local_zotero_reader() -> LocalZoteroReader | None:
    """
    Get a LocalZoteroReader instance if in local mode.

    Returns:
        LocalZoteroReader instance if in local mode and database exists,
        None otherwise.
    """
    if not is_local_mode():
        return None

    try:
        return LocalZoteroReader(db_path=load_config().resolve_zotero_db_path())
    except FileNotFoundError:
        return None


def is_local_db_available() -> bool:
    """
    Check if local Zotero database is available.

    Returns:
        True if local database can be accessed, False otherwise.
    """
    reader = get_local_zotero_reader()
    if reader:
        reader.close()
        return True
    return False
