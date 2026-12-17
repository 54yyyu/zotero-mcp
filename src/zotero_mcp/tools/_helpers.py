"""Shared private helpers used across tool modules."""

import contextlib
import copy
import hashlib
import html as _html
import json
import logging
import mimetypes
import os
import re
import socket
import tempfile
import threading
import time
from ipaddress import ip_address
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

# pyzotero.errors, not the pyzotero.zotero_errors back-compat shim: the shim
# re-exports only the pre-1.14 names and its own maintainer note says not to
# add new ones there, so the local-API classes are absent from it.
from pyzotero.errors import (
    CallDoesNotExistError,
    LocalAPIDeniedError,
    LocalAPIKeyRequiredError,
    PreConditionFailedError,
    ServerIDMismatchError,
    ServerIDRequiredError,
    TooManyRequestsError,
    TooManyRetriesError,
    UnsupportedParamsError,
)

from zotero_mcp import client as _client
from zotero_mcp import strict_sqlite as _strict_sqlite
from zotero_mcp import utils as _utils
from zotero_mcp.extract import pdf_page_count
from zotero_mcp.identifiers import (
    TITLE_TAG_RE,
    arxiv_identity,
    doi_match_key,
    isbn_match_keys,
    normalize_arxiv_id,
    normalize_doi,
    normalize_isbn,
    normalize_title_for_matching,
)
from zotero_mcp.local_db import get_local_zotero_reader, note_local_write
from zotero_mcp.utils import _paginate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------

def _load_zotero_mcp_config() -> dict:
    """Return the parsed ``~/.config/zotero-mcp/config.json``, or ``{}``.

    Delegates to ``client`` so the file has a single owner — it now also holds
    the local API key, which ``client`` reads without going through this
    module (``_helpers`` imports ``client``, so it can't go the other way).
    """
    return _client.load_zotero_mcp_config()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Crossref's own type vocabulary -> Zotero item types.
#
# An unmapped type does not merely get a wrong label: the caller writes
# fields into an item template, and ``document`` has no publicationTitle,
# volume, issue or pages, so everything type-specific is dropped on the
# floor. Seventeen of Crossref's thirty types used to be missing here — a
# journal article registered by its publisher as ``journal-issue`` arrived
# as a ``document`` with the journal name, volume, issue and page range gone
# and nothing said. So the table covers the whole vocabulary, and anything
# genuinely outside it is reported rather than quietly defaulted (see
# ``crossref_type_note``).
CROSSREF_TYPE_MAP = {
    "journal-article": "journalArticle",
    # Container types. Zotero has no record for "a whole issue" or "a whole
    # volume", and publishers do mis-register ordinary articles as these —
    # journalArticle keeps the journal, volume, issue and pages that the
    # metadata actually carries, where document would discard all four.
    "journal-issue": "journalArticle",
    "journal-volume": "journalArticle",
    "journal": "journalArticle",
    "book": "book",
    "monograph": "book",
    "edited-book": "book",
    "reference-book": "book",
    "book-set": "book",
    "book-series": "book",
    "book-chapter": "bookSection",
    "book-part": "bookSection",
    "book-section": "bookSection",
    "book-track": "bookSection",
    "proceedings-article": "conferencePaper",
    # A proceedings volume is a book; the paper inside it is the
    # conferencePaper above.
    "proceedings": "book",
    "proceedings-series": "book",
    "report": "report",
    "report-series": "report",
    "report-component": "report",
    "dissertation": "thesis",
    "posted-content": "preprint",
    "reference-entry": "encyclopediaArticle",
    # Zotero grew native dataset and standard types; both used to land on
    # document and lose their type-specific fields.
    "dataset": "dataset",
    "database": "dataset",
    "standard": "standard",
    # No Zotero equivalent, and document is the honest answer rather than a
    # lossy guess: a component is a figure or supplement, not a work; a
    # grant is funding; peer-review is a review of something else; "other"
    # is Crossref saying it does not know either.
    "component": "document",
    "grant": "document",
    "peer-review": "document",
    "other": "document",
}


def crossref_type_note(cr_type: str) -> str:
    """A one-line warning when *cr_type* is outside the mapped vocabulary.

    Returns "" for a mapped type. Crossref adds types over time, and the
    failure mode of a lookup miss here is silent data loss — the item is
    created as a ``document`` and every type-specific field is dropped — so
    a miss is surfaced to the caller instead of being absorbed.
    """
    if not cr_type or cr_type in CROSSREF_TYPE_MAP:
        return ""
    return (
        f"\nNote: CrossRef type '{cr_type}' is not one this version maps to a "
        "Zotero type, so the item was created as 'document' and any journal, "
        "volume, issue or page values were dropped. Set the right type with "
        "zotero_update_item(item_type=...)."
    )


# ---------------------------------------------------------------------------
# Write-operation helpers
# ---------------------------------------------------------------------------

def apply_library_override(zot, override: dict | None) -> None:
    """Apply an active-library override to *zot* in place.

    pyzotero uses ``library_type`` as a URL path segment and expects the
    plural form (``users`` / ``groups``), but the runtime override stores
    the singular form (``user`` / ``group``) as used by Zotero's switch-
    library tool. Without the normalization below, writes against a group
    library hit ``/group/{id}/items`` and 404.
    """
    if not override:
        return
    library_id = override.get("library_id", zot.library_id)
    library_type = zot.library_type
    raw_type = override.get("library_type")
    if raw_type:
        library_type = raw_type if raw_type.endswith("s") else raw_type + "s"
    # "0" is the local API's name for the personal library; the web API only
    # knows it by userID. A user-scoped web client already holds that id, so
    # keep it rather than write to /users/0 (hybrid mode after switching to
    # the personal library).
    if library_type == "users" and str(library_id) == "0" and zot.library_type == "users":
        library_id = zot.library_id
    zot.library_id = library_id
    zot.library_type = library_type


def write_unavailable_message(op_description: str = "write operations") -> str:
    """Explain that nothing can be written, and how to fix it.

    Ordered by what is actually wrong: if the running Zotero exposes the write
    API, authorizing is one command away and comes first; if it doesn't, web
    credentials are the only route and saying so up front saves the user from
    chasing a feature their Zotero build doesn't have.
    """
    authorize = (
        "  1. Local writes (Zotero 10 or newer): run `zotero-mcp authorize-local`, "
        "or call the zotero_authorize_local_writes tool, then choose "
        "\"Always Allow\" in the Zotero dialog."
    )
    web = (
        "  2. Web API writes (any Zotero version): set ZOTERO_API_KEY and "
        "ZOTERO_LIBRARY_ID to enable hybrid mode — local reads, cloud writes."
    )
    header = (
        f"Cannot perform write operations in local-only mode: no writable "
        f"Zotero backend is configured for {op_description}."
    )
    if _client.probe_local_server_id():
        return f"{header}\n\nTwo options:\n{authorize}\n{web}"
    if _client.local_server_unreachable():
        # Zotero is closed: saying its build lacks the write API (below)
        # sends the user after an upgrade they may not need (#744).
        return (
            f"{header}\n\nZotero is not running (nothing listening on "
            f"127.0.0.1:23119). Start Zotero, then one of:\n{authorize}\n{web}"
        )
    return (
        f"{header}\n\nThis Zotero build does not expose the local write API "
        f"(that needs Zotero 10 or newer), so:\n"
        f"{web.replace('  2.', '  -')}\n"
        f"{authorize.replace('  1.', '  -')}"
    )


# A write needs the current version from the store it writes to, and SQLite can
# lag it. Local versions also have no relation to web versions (see below).
_WRITE_READS = "reads made for a write"


def resolve_write_client(ctx=None, *, op_description: str = "write operations"):
    """Return (read_client, write_client, mode) for a mutating operation.

    Resolution order: web mode uses the web client for both; local mode
    prefers the local API once a key has been granted; otherwise it falls back
    to web credentials (hybrid mode); otherwise it raises.

    In local mode the same client is returned for reads and writes on purpose.
    Local object versions are scoped to the Zotero database that issued them
    and have no relation to web API versions, so reading from one backend and
    writing to the other is precisely the mismatch that forces hybrid mode to
    re-fetch every item before touching it.
    """
    # Every write resolves its client here first. Lift the WAL-snapshot copy
    # throttle so the next local read sees this write instead of a copy taken
    # just before it landed (local_db._wal_snapshot_path).
    note_local_write()
    if not _utils.is_local_mode():
        zot = _strict_sqlite.exempt(_client.get_zotero_client(), _WRITE_READS)
        return zot, zot, "web"

    local_write_zot = _client.get_local_write_client()
    if local_write_zot is not None:
        # No apply_library_override here, unlike the web client below: the
        # factory already read the override, and it maps a user library to
        # users/0 — the only id the local API serves. Re-applying the override
        # would write that mapping back to whatever id the switch-library tool
        # reported (the SQLite libraryID, typically 1) and every write would
        # go to a library that does not exist locally.
        _strict_sqlite.exempt(local_write_zot, _WRITE_READS)
        return local_write_zot, local_write_zot, "local"

    web_zot = _client.get_web_zotero_client()
    if web_zot is not None:
        apply_library_override(web_zot, _client.get_active_library())
        _strict_sqlite.exempt(web_zot, _WRITE_READS)
        return _strict_sqlite.exempt(_client.get_zotero_client(), _WRITE_READS), web_zot, "hybrid"

    raise ValueError(write_unavailable_message(op_description))


def _get_write_client(ctx):
    """Return (read_client, write_client) for a mutating operation.

    Thin wrapper kept for the write tools, which don't care which backend they
    were handed. See resolve_write_client for the resolution order.
    """
    read_zot, write_zot, _mode = resolve_write_client(ctx)
    return read_zot, write_zot


# ---------------------------------------------------------------------------
# Local/web write compatibility shims
#
# The local Zotero API does not implement /items/new, so item_template() (and
# attachment_simple() / attachment_both(), which build on it) raise
# CallDoesNotExistError against a local client. The helpers below take the web
# path when it works and fall back to an equivalent local construction, so
# call sites don't branch on which backend they got.
# ---------------------------------------------------------------------------

def _is_template_unavailable(exc: Exception) -> bool:
    """True when *exc* is the local API's missing-/items/new failure."""
    return isinstance(exc, CallDoesNotExistError) or "items/new" in str(exc)


# Verbatim api.zotero.org/items/new responses. item_type_fields("attachment")
# does not describe linkMode / contentType / charset, and note has no field
# endpoint at all, so these two types are reproduced literally rather than
# synthesized. Keeping them identical to the web response means the local and
# web paths send the same payload.
_ATTACHMENT_TEMPLATES: dict[str, dict] = {
    "imported_file": {
        "itemType": "attachment", "linkMode": "imported_file", "title": "",
        "accessDate": "", "note": "", "tags": [], "collections": [],
        "relations": {}, "contentType": "", "charset": "", "filename": "",
        "md5": None, "mtime": None,
    },
    "imported_url": {
        "itemType": "attachment", "linkMode": "imported_url", "title": "",
        "accessDate": "", "url": "", "note": "", "tags": [], "collections": [],
        "relations": {}, "contentType": "", "charset": "", "filename": "",
        "md5": None, "mtime": None,
    },
    "linked_file": {
        "itemType": "attachment", "linkMode": "linked_file", "title": "",
        "accessDate": "", "note": "", "tags": [], "relations": {},
        "contentType": "", "charset": "", "path": "",
    },
    "linked_url": {
        "itemType": "attachment", "linkMode": "linked_url", "title": "",
        "accessDate": "", "url": "", "note": "", "tags": [], "collections": [],
        "relations": {}, "contentType": "", "charset": "",
    },
}

_NOTE_TEMPLATE = {
    "itemType": "note", "note": "", "tags": [], "collections": [], "relations": {},
}

# Synthesized templates are cached because item_type_fields() is a network
# call taking an argument, so pyzotero's own template cache never covers it,
# and the batch importers ask for one template per entry.
_local_template_cache: dict[tuple, dict] = {}


def _local_item_template(zot, item_type: str, link_mode: str | None = None) -> dict:
    """Build an item template from endpoints the local API does implement."""
    if item_type == "attachment":
        template = _ATTACHMENT_TEMPLATES.get(link_mode or "imported_file")
        if template is None:
            raise ValueError(f"Unknown attachment link mode: {link_mode}")
        return copy.deepcopy(template)
    if item_type == "note":
        return copy.deepcopy(_NOTE_TEMPLATE)

    cache_key = (getattr(zot, "server_id", None) or zot.endpoint, item_type, link_mode)
    if cache_key not in _local_template_cache:
        fields = zot.item_type_fields(item_type)
        template = {"itemType": item_type}
        for entry in fields:
            name = entry.get("field") if isinstance(entry, dict) else entry
            if name:
                template[name] = ""
        # The web template lists creators/tags/collections/relations for every
        # regular type; item_type_fields() covers none of them.
        template["creators"] = []
        template["tags"] = []
        template["collections"] = []
        template["relations"] = {}
        _local_template_cache[cache_key] = template
    return copy.deepcopy(_local_template_cache[cache_key])


def item_template_for(zot, item_type: str, link_mode: str | None = None) -> dict:
    """Return a new-item template, whichever backend *zot* talks to."""
    try:
        template = (
            zot.item_template(item_type, linkmode=link_mode)
            if link_mode
            else zot.item_template(item_type)
        )
        return dict(template)
    except Exception as exc:
        if not _is_template_unavailable(exc):
            raise
        return _local_item_template(zot, item_type, link_mode)


# Uploads take their contentType from mimetypes, in attach_files and inside
# pyzotero, and its answer for these depends on the Python version and the
# platform's MIME database (application/octet-stream, application/yaml, ...).
# application/yaml is the registered type (RFC 9512), but Zotero full-text
# indexes PDF, EPUB and its own text types, and that isn't one of them.
_TEXT_ATTACHMENT_TYPES = {".md": "text/markdown", ".yaml": "text/yaml", ".yml": "text/yaml"}


def attach_files(zot, pairs, parentid=None) -> dict:
    """Attach files as child items. *pairs* is [(display_title, file_path)].

    Mirrors ``attachment_both``'s signature and return value. Against a local
    client that method is unavailable, so the attachment items are built here
    and handed to ``upload_attachments``, which the local API does support.
    Both routes end in the same ``Zupload.upload()``, so the returned
    ``{"success": [...], "unchanged": [...], "failure": [...]}`` shape is the
    same either way.
    """
    # On every call, not once at import: the first time EbookLib has to guess
    # an EPUB item's type it runs a bare mimetypes.init(), which drops these.
    for ext, ctype in _TEXT_ATTACHMENT_TYPES.items():
        mimetypes.add_type(ctype, ext)
    try:
        return zot.attachment_both(pairs, parentid=parentid)
    except Exception as exc:
        if not _is_template_unavailable(exc):
            raise
        # Retrying is safe: attachment_both fetches the template before it
        # creates anything, so this failure means nothing reached Zotero.
        payload = []
        for title, path in pairs:
            attachment = copy.deepcopy(_ATTACHMENT_TEMPLATES["imported_file"])
            attachment["title"] = title
            # Zupload resolves filename against basedir to read the bytes, and
            # strips it to a basename for the outgoing item, so a full path is
            # what it wants here — the same thing attachment_both passes.
            attachment["filename"] = os.path.abspath(path)
            attachment["contentType"] = (
                mimetypes.guess_type(path)[0] or "application/octet-stream"
            )
            payload.append(attachment)
        return zot.upload_attachments(payload, parentid=parentid)


def trash_item(zot, item) -> tuple[bool, str]:
    """Move an item to the trash. Returns (succeeded, error detail).

    pyzotero's delete_item() deletes permanently and update_item() strips the
    ``deleted`` field, so the trash flag has to be PATCHed directly. Routing
    through ``Zotero._write`` rather than ``zot.client.patch`` is what attaches
    the Zotero-Server-ID and Zotero-API-Key headers a local write requires; the
    fallback keeps older clients (and the test doubles that only provide
    ``client.patch``) working. ``_write`` does no status checking of its own,
    so failures are mapped here.
    """
    from pyzotero.zotero import build_url

    key = item.get("key") or item.get("data", {}).get("key")
    url = build_url(zot.endpoint, f"/{zot.library_type}/{zot.library_id}/items/{key}")
    headers = {
        "If-Unmodified-Since-Version": str(item["version"]),
        # Required, not decorative: httpx does not infer a content type for a
        # raw body, and the local API answers a PATCH that lacks one with
        # "400 Empty request body". The web API tolerates its absence, which
        # is why this went unnoticed for as long as writes were cloud-only.
        "Content-Type": "application/json",
    }
    body = json.dumps({"deleted": 1})

    writer = getattr(zot, "_write", None)
    if callable(writer):
        resp = writer("PATCH", url=url, headers=headers, content=body)
    else:
        resp = zot.client.patch(url=url, headers=headers, content=body)

    if resp.status_code in (200, 204):
        return True, ""
    return False, describe_write_failure(resp, zot)


# ---------------------------------------------------------------------------
# Error messages
#
# The local API overloads 401/412/428, and pyzotero picks the specific
# exception class by matching the response *body*, not the status. A local 401
# whose body doesn't carry the expected phrase therefore arrives as a plain
# UserNotAuthorisedError. Both helpers below key on the exception class OR the
# status code together with the client being local, so an unmatched body still
# produces the right advice.
# ---------------------------------------------------------------------------

_REAUTHORIZE = (
    "Run `zotero-mcp authorize-local` (or call zotero_authorize_local_writes) "
    "and choose \"Always Allow\"."
)


def _local_key_rejected_message() -> str:
    """Explain a rejected local key, and stop it from blocking the fallback.

    A 401 from the local API means the key is invalid, revoked, or consumed —
    it will never work again. Dropping it here is what lets the next write
    resolve somewhere useful: back to web credentials if the user has them,
    instead of failing forever against a key we know is dead.
    """
    was_single_use = False
    try:
        # probe=False: this runs while formatting an error, and the answer
        # doesn't depend on the capability probe. No network from here.
        caps = _client.get_write_capabilities(probe=False)
        was_single_use = caps.get("local_key_remember") is False
        had_web_fallback = caps.get("has_web_credentials")
        _client.clear_local_write_credentials()
    except Exception:
        had_web_fallback = False

    detail = (
        " That key was granted with \"Allow\", so it was only ever valid for one write."
        if was_single_use
        else ""
    )
    recovery = (
        " Web API credentials are configured, so the next write will use those; "
        "re-authorize to go back to writing locally."
        if had_web_fallback
        else f" {_REAUTHORIZE}"
    )
    return (
        "Zotero rejected the write: the local API key is missing, expired or "
        "already used. A key granted with \"Allow\" rather than \"Always Allow\" "
        "is single-use and is consumed by the first successful write."
        + detail
        + recovery
    )


def _server_id_mismatch_message() -> str:
    # The key is bound to one Zotero database, so a mismatch means the stored
    # one can never work again. Drop it rather than making the user guess.
    try:
        _client.clear_local_write_credentials()
    except Exception:
        pass
    return (
        "The stored local API key belongs to a different Zotero database "
        "(a switched profile, or a restored backup). The stored credentials "
        "have been cleared. " + _REAUTHORIZE
    )


# pyzotero addresses its local API as localhost before 1.15.2 and 127.0.0.1 after.
_LOCAL_API_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_local_connection_error(exc: Exception) -> bool:
    """Whether *exc* is a refused connection to the local Zotero server.

    None of the ``format_zotero_error`` call sites pass ``zot``, so this can't
    ask whether the client is local. It matches on the request URL instead:
    only the local API listens on port 23119 of the loopback host, so a
    web-API outage (or a refusal to any other host) is left to fall through to
    ``str(exc)`` rather than being misreported as "Zotero is not running".

    The exception class comes from whichever HTTP library pyzotero is built
    against (``httpx2`` on pyzotero >= 1.15, ``httpx`` before), so resolve it
    through the client's own helper, as ``_make_local_http_client`` does (#512).
    """
    try:
        if not isinstance(exc, _client._pyzotero_httpx().ConnectError):
            return False
        url = exc.request.url  # raises when no request is attached
        return url.host in _LOCAL_API_HOSTS and url.port == 23119
    except Exception:
        return False


def format_zotero_error(exc: Exception, zot=None) -> str:
    """Turn a pyzotero exception into advice a user can act on."""
    local = bool(getattr(zot, "local", False))
    if _is_local_connection_error(exc):
        return (
            "Zotero is not running (nothing listening on 127.0.0.1:23119). "
            "Start Zotero and retry, or set ZOTERO_LOCAL=false to use the web API."
        )
    if isinstance(exc, LocalAPIKeyRequiredError):
        return _local_key_rejected_message()
    if isinstance(exc, LocalAPIDeniedError):
        return (
            "Zotero denied the local API authorization request. Re-run it and "
            "choose \"Allow\" or \"Always Allow\" in the Zotero dialog."
        )
    if isinstance(exc, ServerIDMismatchError):
        return _server_id_mismatch_message()
    if isinstance(exc, ServerIDRequiredError):
        return (
            "Internal error: this write reached the local API without a "
            "Zotero-Server-ID header. Please report it, naming the tool you "
            f"called. ({exc})"
        )
    if isinstance(exc, TooManyRequestsError):
        return (
            "Zotero is rate-limiting requests (authorization prompts are "
            f"capped at about 5 per minute). Wait a moment and retry. ({exc})"
        )
    if isinstance(exc, UnsupportedParamsError) and "Zotero-Server-ID" in str(exc):
        return (
            "This Zotero build does not expose the local write API — that "
            "needs Zotero 10 or newer. Set ZOTERO_API_KEY and "
            "ZOTERO_LIBRARY_ID to write through the web API instead."
        )
    if local and isinstance(exc, CallDoesNotExistError):
        return (
            "The local Zotero API does not implement this endpoint. Please "
            f"report it, naming the tool you called. ({exc})"
        )
    return str(exc)


def describe_write_failure(resp, zot=None) -> str:
    """Describe a failed write response. Counterpart to format_zotero_error.

    Needed because ``Zotero._write`` returns the raw response without raising:
    pyzotero's status checking lives in the ``backoff_check`` decorator on the
    public write methods, which this path deliberately bypasses.
    """
    status = getattr(resp, "status_code", None)
    local = bool(getattr(zot, "local", False))
    body = ""
    try:
        body = (resp.text or "")[:500]
    except Exception:
        pass

    if local and status == 401:
        return _local_key_rejected_message()
    if local and status == 403:
        return (
            "Zotero refused the write (403). The local API may be disabled, or "
            "authorization was denied. " + _REAUTHORIZE
        )
    if local and status == 412 and "Zotero-Server-ID" in body:
        return _server_id_mismatch_message()
    if status == 412:
        return (
            "The item changed in Zotero since it was read (412). Retry the "
            "operation so it picks up the current version."
        )
    if local and status == 428:
        return (
            "Internal error: this write reached the local API without a "
            "Zotero-Server-ID header (428). Please report it, naming the tool "
            "you called."
        )
    if status == 429:
        return "Zotero is rate-limiting requests (429). Wait a moment and retry."
    return f"HTTP {status}: {body}"


def _get_bibliography_client(ctx=None):
    """Return a client able to render CSL bibliographies/citations.

    The local API *does* have a citation engine; what it lacks is Atom. The
    original diagnosis of #371 confused the two, because the only rendering
    request we made was ``content=bib``/``citation``/``bibtex``, and ``content``
    implies ``format=atom`` — which the local API answers with 501 "Local API
    does not support Atom output". That was read as "no citation engine", and
    rendering was routed through the web API, which locked local-only users out
    of a feature their own Zotero could serve.

    Asking the JSON way instead (``include=bib``/``citation`` with ``style``,
    or the top-level ``format=bibtex`` export) works against the local API with
    no credentials at all, so every mode can now use its normal client.
    """
    # Rendering needs Zotero's citation engine and translators; SQLite has neither.
    return _strict_sqlite.exempt(_client.get_zotero_client(), "citation rendering")


def fetch_trashed_collections(zot) -> list[dict]:
    """Return collections in the active library's trash, or [] on failure.

    Zotero's REST API exposes trashed collections at
    ``/{users|groups}/{id}/collections/trash``. pyzotero doesn't have a
    dedicated method for it (only ``trash()``, which returns items), so
    fall back to ``_retrieve_data``. Non-fatal — callers should treat
    failures as "no trash data available" rather than raising.
    """
    try:
        resp = zot._retrieve_data(
            f"/{zot.library_type}/{zot.library_id}/collections/trash"
        )
    except Exception:
        return []
    try:
        data = resp.json()
    except Exception:
        return []
    return data if isinstance(data, list) else []


def is_collection_trashed(zot, collection_key: str) -> bool | None:
    """Return True if a collection is in the trash, False if live, None on error.

    Reads a single collection by key and inspects ``data.deleted``. Used to
    pre-validate ``zotero_set_item_collections`` calls so the tool returns a
    clear error instead of silently filing items into trashed parents.
    """
    try:
        coll = zot.collection(collection_key)
    except Exception:
        return None
    return bool(coll.get("data", {}).get("deleted"))


# Fields the Zotero reader/server sets on items but pyzotero's check_items()
# whitelist (pyzotero/_client.py: check_items) does not include. Any fetched
# item that carries one of these will be rejected client-side with
# "Invalid keys present in item N: <field>" when passed back to update_item().
# The canonical fetch→mutate→update flow then breaks on attachments that have
# been opened in the Zotero PDF reader (which writes lastRead).
_UNWRITABLE_ITEM_FIELDS = frozenset({"lastRead"})


def _strip_unwritable_fields(item: dict) -> dict:
    """Remove fields that pyzotero's check_items() rejects from a fetched item.

    Mutates ``item["data"]`` in place and returns the same dict so the caller
    can chain. Safe to call on any item type — fields not present are ignored.
    """
    data = item.get("data")
    if isinstance(data, dict):
        for field in _UNWRITABLE_ITEM_FIELDS:
            data.pop(field, None)
    return item


def _handle_write_response(response, ctx=None):
    """Check if a pyzotero write operation succeeded."""
    if hasattr(response, "status_code"):
        ok = response.status_code in (200, 204)
        if not ok and ctx is not None:
            ctx.error(f"Write failed ({response.status_code}): {response.text[:500]}")
        return ok
    if isinstance(response, dict):
        return bool(response.get("success"))
    return bool(response)


_MAX_VERSION_CONFLICT_RETRIES = 3


def _update_item_with_version_retry(write_zot, item_key, mutate_fn, ctx=None):
    """Fetch *item_key*, apply *mutate_fn* to it, and write it back —
    retrying on HTTP 412 (stale version) by re-fetching and re-applying.

    Callers already re-fetch the item once before writing, to pick up the
    web API's version number before mutating. That closes the common case
    but not the race: another writer (a concurrent MCP call, Zotero
    Desktop, or sync) can update the item again between that re-fetch and
    this write, and pyzotero raises PreConditionFailedError for exactly
    that window. A bounded retry — re-fetch, re-apply, re-send — closes it;
    any other exception propagates immediately, unretried.

    *mutate_fn* receives the freshly-fetched item dict and mutates it (or
    its ``data``) in place. Returns the raw pyzotero response from
    ``update_item``.
    """
    last_error = None
    for attempt in range(_MAX_VERSION_CONFLICT_RETRIES):
        item = write_zot.item(item_key)
        mutate_fn(item)
        try:
            return write_zot.update_item(item)
        except PreConditionFailedError as e:
            last_error = e
            if ctx is not None:
                ctx.info(
                    f"Version conflict updating item {item_key} (attempt "
                    f"{attempt + 1}/{_MAX_VERSION_CONFLICT_RETRIES}); "
                    "re-fetching and retrying."
                )
    raise last_error


def ensure_collection_membership(
    write_zot, item_key: str, coll_keys: list[str], ctx=None, *, stop_on_rate_limit: bool = False
) -> list[str]:
    """Force *item_key* into each collection in *coll_keys*; return keys we couldn't file.

    Setting ``item["collections"]`` on ``create_items`` is supposed to atomically
    file the new item, but reports show it intermittently no-ops — the item
    lands in My Library root despite the request (#235). This is the
    deterministic backstop: read the item back, diff against the requested
    set, and ``addto_collection`` for any that didn't take. With
    ``stop_on_rate_limit``, propagate throttling to the caller's batch loop.
    """
    if not coll_keys:
        return []
    try:
        item = write_zot.item(item_key)
    except Exception as e:
        if stop_on_rate_limit and isinstance(e, TooManyRequestsError | TooManyRetriesError):
            raise
        if ctx is not None:
            ctx.warning(f"Could not re-fetch item {item_key} to verify collection membership: {e}")
        return list(coll_keys)
    actual = set(item.get("data", {}).get("collections") or [])
    failed: list[str] = []
    stale = False
    for coll_key in coll_keys:
        if coll_key in actual:
            continue
        try:
            if stale:  # each add bumps the version the next one must send
                item = write_zot.item(item_key)
            write_zot.addto_collection(coll_key, item)
            actual.add(coll_key)
            stale = True
        except Exception as e:
            if stop_on_rate_limit and isinstance(e, TooManyRequestsError | TooManyRetriesError):
                raise
            failed.append(coll_key)
            if ctx is not None:
                ctx.warning(f"Could not file {item_key} in collection {coll_key}: {e}")
    return failed


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

def _normalize_limit(limit: int | str | None, default: int = 10, max_val: int = 100) -> int:
    """Coerce *limit* to a bounded int.

    A limit of zero or below is meaningless rather than minimal, so it falls
    back to *default*. Clamping it to 1 (the previous behaviour) answered
    `limit=0` with a single item and no indication why, which reads as a
    one-item collection (#453).
    """
    if limit is None:
        return default
    if isinstance(limit, str):
        limit = limit.strip()
        if not limit:
            return default
        limit = int(limit)
    if limit <= 0:
        return default
    return min(limit, max_val)


def _normalize_offset(offset: int | str | None, default: int = 0) -> int:
    """Coerce *offset* to a non-negative int.

    Companion to :func:`_normalize_limit` for tools that page through a
    result set. Unlike the limit there is no ceiling: an offset past the end
    is not an error, it just yields an empty page, and the caller is expected
    to report the total so it can tell the difference.
    """
    if offset is None:
        return default
    if isinstance(offset, str):
        offset = offset.strip()
        if not offset:
            return default
        offset = int(offset)
    return max(0, int(offset))


def global_search_error() -> str | None:
    """None when a global search can run here, else why it cannot (#163).

    Global search is served exclusively by direct SQL over ``zotero.sqlite``:
    one query covering every library at once. The Zotero API has no
    equivalent — the best it could do is replay a single-library search
    against each library in turn, which is a different (and far slower)
    operation than the one the caller asked for. Refusing is therefore the
    honest answer, and the message says what to change.
    """
    if _utils.get_search_backend() != "sqlite":
        return (
            "Error: global search requires the SQLite backend. The Zotero API "
            "cannot search across libraries in one query, so this is refused "
            "rather than emulated by searching each library in turn. Run the "
            "server in local mode (ZOTERO_LOCAL=true), where SQLite is the "
            "default unless ZOTERO_BACKEND=api, or search one library at a time with "
            "zotero_switch_library."
        )
    reader = get_local_zotero_reader()
    if reader is None:
        return (
            "Error: global search needs to read zotero.sqlite directly, but the "
            "local database is not available. Set ZOTERO_LOCAL=true (and "
            "ZOTERO_DB_PATH if your Zotero data directory is in a custom "
            "location), or search one library at a time with "
            "zotero_switch_library."
        )
    reader.close()
    return None


def _parse_library_id_param(value: int | str | None) -> int | None:
    """Parse a `library_id` filter param into a group_id (0=personal library).

    Accepts an int, a numeric string (the Zotero groupID), "0"/"user" for
    the personal library, or None (no filter — search all indexed
    libraries). This is the single-parameter convention `zotero_semantic_search`
    exposes; `zotero_switch_library` instead takes separate library_id +
    library_type args since it must also validate library_type ("feed" has
    no meaning here — feed libraries are never semantically indexed).
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.lower() == "user":
            return 0
        try:
            return int(stripped)
        except ValueError:
            raise ValueError(
                f"Invalid library_id: {value!r}. Use an integer groupID, 0, or 'user'."
            ) from None
    return int(value)


def _sanitize_item_for_creation(
    source_data: dict,
    target_write_zot: Any,
    copy_tags: bool = True,
) -> dict:
    """Prepare a source item's data dict for creation in the destination library.

    Strips read-only and library-specific fields (key, version, collections,
    relations, dateAdded, dateModified, deleted, parentItem), fetches the
    template for the itemType, and copies over valid metadata fields.
    """
    from zotero_mcp import schema as _schema

    item_type = source_data.get("itemType")
    if not item_type:
        raise ValueError("Source item is missing 'itemType'.")

    template = item_template_for(target_write_zot, item_type)
    payload = copy.deepcopy(template)

    excluded_keys = {
        "key", "version", "dateAdded", "dateModified",
        "collections", "relations", "deleted", "parentItem"
    }
    for k in excluded_keys:
        payload.pop(k, None)

    valid_fields = _schema.valid_fields(item_type)
    for key, value in source_data.items():
        if key in excluded_keys:
            continue
        if key in payload or (valid_fields and key in valid_fields):
            payload[key] = copy.deepcopy(value)

    if "creators" in source_data and "creators" in payload:
        payload["creators"] = copy.deepcopy(source_data["creators"])

    if copy_tags and "tags" in source_data:
        payload["tags"] = copy.deepcopy(source_data["tags"])
    elif not copy_tags:
        payload["tags"] = []

    return payload



def _normalize_float_list_input(value, length, field_name="value"):
    """Normalize a fixed-length numeric list that MCP clients may stringify.

    Mirrors ``_normalize_str_list_input``: some MCP transports stringify
    untyped/loosely-typed arguments before dispatch, so a client-side
    ``[x, y, w, h]`` list can arrive here as the JSON text ``"[x, y, w, h]"``
    instead. Returns ``None`` (never raises) when ``value`` is not a JSON
    array of exactly ``length`` numbers, so callers keep their own
    user-facing error message for the invalid-shape case.
    """
    if isinstance(value, (list, tuple)):
        candidate = value
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, list):
            return None
        candidate = parsed
    else:
        return None

    if len(candidate) != length:
        return None
    try:
        return [float(v) for v in candidate]
    except (TypeError, ValueError):
        return None


def _normalize_str_list_input(value, field_name="value"):
    """Normalize list-like user input into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
            if isinstance(parsed, str):
                s = parsed.strip()
                return [s] if s else []
            if isinstance(parsed, dict):
                raise ValueError(
                    f"{field_name} must be a list of strings or a string, "
                    f"got JSON {type(parsed).__name__}"
                )
            # A bare JSON scalar (int/float/bool/null) — e.g. an all-digit
            # ISBN parses as a JSON number. That's plain text, not structured
            # input; fall through to the raw-string handling below instead
            # of rejecting it.
        except json.JSONDecodeError:
            pass
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) > 1:
            return parts
        return [raw]
    raise ValueError(f"{field_name} must be a list of strings or a string")


def _apply_tag_changes(existing, add=None, remove=None):
    """Return a new tag list: *existing* kept verbatim (incl. ``type``),
    names in *remove* dropped, and *add* tags not already present appended.

    *add* is a list of tag dicts (``{"tag": name}``, optionally with
    ``type``); *remove* an iterable of names. Never rebuilds existing tags from their names,
    which would silently turn automatic (type 1) tags into manual ones.
    """
    remove_set = set(remove or ())
    result = [
        dict(t) for t in (existing or [])
        if isinstance(t, dict) and t.get("tag") not in remove_set
    ]
    present = {t.get("tag") for t in result}
    for t in add or ():
        if t["tag"] not in present and t["tag"] not in remove_set:
            result.append(dict(t))
            present.add(t["tag"])
    return result


def _normalize_tag_filter(value):
    """Normalize a tag-filter argument into a list[str] for pyzotero.

    Accepts every shape we've seen clients produce:
    - None / empty                 → []
    - ["a", "b"]                   → ["a", "b"]   (canonical)
    - [{"tag": "a"}, {"tag": "b"}] → ["a", "b"]   (common LLM mis-shape)
    - "a"                          → ["a"]
    - '["a", "b"]'                 → ["a", "b"]   (JSON list of strings)
    - '[{"tag": "a"}]'             → ["a"]        (JSON list of dicts, #237)

    MCP runtimes sometimes stringify array arguments before they reach the
    pydantic validator, and agents sometimes pass the dict-shape that Zotero
    uses INSIDE an item (``{"tag": "X"}``) rather than the bare-string form
    pyzotero's ``tag=`` parameter expects. Either path ended up rejected
    upstream of the search logic. This normalizer collapses them all.
    """
    def _extract(v):
        if isinstance(v, dict):
            for key in ("tag", "name", "value"):
                if key in v and str(v[key]).strip():
                    return str(v[key]).strip()
            return ""
        return str(v).strip()

    if value is None:
        return []
    if isinstance(value, list):
        return [s for s in (_extract(v) for v in value) if s]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return [raw]
        if isinstance(parsed, list):
            return [s for s in (_extract(v) for v in parsed) if s]
        if isinstance(parsed, dict):
            s = _extract(parsed)
            return [s] if s else []
        if isinstance(parsed, str):
            s = parsed.strip()
            return [s] if s else []
        return []
    return []


def _normalize_item_tags(value):
    """Normalize tags read off an item/annotation into Zotero's dict shape.

    Zotero stores tags as ``[{"tag": "name", "type": 1}, ...]`` and the
    rendering layers index them with ``t["tag"]``. Annotation sources other
    than the web API hand tags back in looser shapes — Better BibTeX's
    JSON-RPC returns bare strings, pdfannots2json omits the field entirely —
    so normalize to the dict shape (preserving ``type`` when present) and
    drop empties rather than letting a renderer KeyError (#377).
    """
    if not value:
        return []
    if isinstance(value, (str, dict)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []

    normalized: list[dict] = []
    for entry in value:
        if isinstance(entry, dict):
            name = next(
                (
                    str(entry[key]).strip()
                    for key in ("tag", "name", "value")
                    if entry.get(key) is not None and str(entry[key]).strip()
                ),
                "",
            )
            if not name:
                continue
            tag = {"tag": name}
            if entry.get("type") is not None:
                tag["type"] = entry["type"]
            normalized.append(tag)
            continue
        name = str(entry).strip()
        if name:
            normalized.append({"tag": name})
    return normalized


def _resolve_collection_names(zot, names, ctx=None, collections=None):
    """Resolve collection names to keys (case-insensitive).

    ``collections`` is an already-fetched list (a backend's
    ``list_collections()``); without it they are paged from ``zot``.
    """
    if not names:
        return []
    all_collections = collections if collections is not None else _paginate(zot.collections)
    results = []
    for name in names:
        name_lower = name.lower()
        matches = [
            c["key"] for c in all_collections
            if c.get("data", {}).get("name", "").lower() == name_lower
        ]
        if not matches:
            raise ValueError(f"No collection found matching name '{name}'")
        if len(matches) > 1 and ctx is not None:
            ctx.warning(
                f"Multiple collections match '{name}': {matches}. "
                "Using all. Pass collection keys directly to disambiguate."
            )
        results.extend(matches)
    return results


_COLLECTION_KEY_RE = re.compile(r"^[A-Z0-9]{8}$")


def build_collection_paths(collections) -> dict[str, list[str]]:
    """Map collection key → full path segments ``[root, ..., name]``.

    Built from ``data.parentCollection`` links. A parent that isn't in the
    fetched set (e.g. trashed) or a parent cycle degrades to a shorter path
    rather than failing.
    """
    by_key = {c["key"]: c for c in collections if c.get("key")}
    paths: dict[str, list[str]] = {}

    def _segments(key: str, seen: set[str]) -> list[str]:
        if key in paths:
            return paths[key]
        coll = by_key[key]
        name = coll.get("data", {}).get("name") or key
        parent = coll.get("data", {}).get("parentCollection")
        if parent in by_key and parent not in seen:
            seen.add(key)
            segs = _segments(parent, seen) + [name]
        else:
            segs = [name]
        paths[key] = segs
        return segs

    for key in by_key:
        _segments(key, {key})
    return paths


def collection_descendants(collections, collection_key: str) -> list[str]:
    """``collection_key`` plus every collection nested beneath it, breadth-first.

    Pure: takes an already-fetched collection list so it can be tested without
    a client. Built from the same ``data.parentCollection`` links
    :func:`build_collection_paths` uses.

    An unknown key returns ``[collection_key]`` unchanged rather than an empty
    list — the caller's existing "collection not found" handling should decide
    what that means, not this function. A parent cycle terminates instead of
    looping: Zotero's own schema should not produce one, but a partially
    synced or hand-edited database can, and this walk is cheap to make safe.
    """
    children: dict[str, list[str]] = {}
    for coll in collections:
        key = coll.get("key")
        if not key:
            continue
        parent = coll.get("data", {}).get("parentCollection")
        if parent:  # False/None/"" all mean top level
            children.setdefault(parent, []).append(key)

    ordered = [collection_key]
    seen = {collection_key}
    queue = [collection_key]
    while queue:
        current = queue.pop(0)
        for child in children.get(current, []):
            if child in seen:
                continue
            seen.add(child)
            ordered.append(child)
            queue.append(child)
    return ordered


def expand_collection_scope(zot, collection_key: str, include_subcollections: bool) -> list[str]:
    """Collection keys a scoped query should cover.

    Returns ``[collection_key]`` unless subcollections were asked for, so the
    default path costs nothing. Fetching the collection list is one extra API
    round-trip, paid only when the caller opts in.
    """
    if not include_subcollections:
        return [collection_key]
    collections = _utils._paginate(zot.collections)
    return collection_descendants(collections, collection_key)


def resolve_collection_specs(
    zot,
    specs,
    *,
    create_missing: bool = False,
    write_zot=None,
    ctx=None,
) -> list[str]:
    """Resolve collection *specs* — keys, names, or '/'-paths — to live keys.

    Resolution order per spec:

    1. **Key**: 8-char uppercase-alphanumeric AND currently a live collection
       key → used as-is. Existence is checked, not just shape, so trashed or
       bogus keys fail loudly here instead of producing an invisibly-filed or
       unfiled item after creation (#233/#235).
    2. **Name/path**: the spec is split on '/' and matched case-insensitively
       against the *trailing* path segments of every collection, so a bare
       name matches anywhere in the tree and 'parent/name' disambiguates
       same-named leaves.

    An ambiguous spec raises ValueError listing every candidate. An unknown
    spec raises ValueError with near-miss suggestions — unless
    ``create_missing`` is True, in which case the collection (including any
    missing intermediate path segments) is created via ``write_zot``.

    Returns resolved keys in input order, deduplicated.
    """
    cleaned = [str(s).strip() for s in (specs or []) if str(s).strip()]
    if not cleaned:
        return []

    paths = build_collection_paths(_paginate(zot.collections))

    resolved: list[str] = []
    for spec in cleaned:
        if _COLLECTION_KEY_RE.match(spec) and spec in paths:
            resolved.append(spec)
            continue

        wanted = [seg.strip().lower() for seg in spec.split("/") if seg.strip()]
        if not wanted:
            raise ValueError(f"Collection spec '{spec}' is empty.")

        matches = [
            key for key, segs in paths.items()
            if len(segs) >= len(wanted)
            and [s.lower() for s in segs[-len(wanted):]] == wanted
        ]

        if len(matches) > 1:
            candidates = "; ".join(
                f"'{'/'.join(paths[k])}' ({k})"
                for k in sorted(matches, key=lambda k: paths[k])
            )
            raise ValueError(
                f"Collection spec '{spec}' is ambiguous — it matches: "
                f"{candidates}. Disambiguate with a longer path or the "
                "8-character collection key."
            )
        if matches:
            resolved.append(matches[0])
            continue

        if create_missing:
            if write_zot is None:
                raise ValueError(
                    f"Collection '{spec}' not found and no writable client "
                    "is available to create it."
                )
            resolved.append(
                _create_collection_path(write_zot, paths, spec, ctx=ctx)
            )
            continue

        raise ValueError(_collection_not_found_message(zot, spec, paths))

    seen: set[str] = set()
    return [k for k in resolved if not (k in seen or seen.add(k))]


def _create_collection_path(write_zot, paths, spec, ctx=None) -> str:
    """Create the collections needed to satisfy *spec*; return the leaf key.

    The longest prefix of the path that already resolves (unique trailing-
    segment match) anchors the chain; remaining segments are created beneath
    it, or at the library root when nothing resolves. Mutates *paths* with
    the created entries so later specs in the same call see them.
    """
    names = [seg.strip() for seg in spec.split("/") if seg.strip()]

    parent_key = None
    start = 0
    for i in range(len(names) - 1, 0, -1):
        prefix = [s.lower() for s in names[:i]]
        matches = [
            key for key, segs in paths.items()
            if len(segs) >= len(prefix)
            and [s.lower() for s in segs[-len(prefix):]] == prefix
        ]
        if len(matches) > 1:
            candidates = "; ".join(f"'{'/'.join(paths[k])}' ({k})" for k in matches)
            raise ValueError(
                f"Cannot create '{spec}': parent path "
                f"'{'/'.join(names[:i])}' is ambiguous — it matches: "
                f"{candidates}."
            )
        if matches:
            parent_key = matches[0]
            start = i
            break

    for name in names[start:]:
        payload = {"name": name, "parentCollection": parent_key or False}
        result = write_zot.create_collections([payload])
        if not (isinstance(result, dict) and result.get("success")):
            raise ValueError(f"Failed to create collection '{name}': {result}")
        new_key = next(iter(result["success"].values()))
        paths[new_key] = (paths[parent_key] if parent_key else []) + [name]
        if ctx is not None:
            ctx.info(f"Created collection '{'/'.join(paths[new_key])}' ({new_key})")
        parent_key = new_key
    return parent_key


def fulltext_hit_parents(zot, query: str, item_type: str, tag, limit: int, exclude: set[str]) -> list[dict]:
    """The parent items of the attachments whose indexed full text matches ``query``.

    Zotero answers an ``everything`` search with the attachment whose text
    matched, not with its parent item (the Web API and the local API alike),
    so a search that excludes attachments -- the default ``-attachment`` --
    drops every full-text hit. This asks for the matching attachments and
    returns their parents, filtered by the caller's ``item_type`` and ``tag``,
    in the order of the hits. Parents whose key is in ``exclude`` (already
    found by the caller) are skipped.
    """
    zot.add_parameters(q=query, qmode="everything", itemType="attachment", limit=limit)
    hits = zot.items() or []
    parent_keys = list(dict.fromkeys(
        parent for hit in hits
        if (parent := hit.get("data", {}).get("parentItem")) and parent not in exclude
    ))[:50]  # the APIs' itemKey cap
    if not parent_keys:
        return []
    params: dict = {"itemKey": ",".join(parent_keys), "limit": len(parent_keys)}
    if item_type:
        params["itemType"] = item_type
    if tag:
        params["tag"] = tag
    zot.add_parameters(**params)
    by_key = {item.get("key"): item for item in zot.items() or []}
    return [by_key[key] for key in parent_keys if key in by_key]


def _title_search_query(title):
    """Reduce a freshly-fetched title to something quick search can match.

    Zotero's quick search splits the query on whitespace and requires EVERY
    token to match (measured: reordering the words of a title still finds
    it, appending one junk word drops it to zero hits). That makes the
    fallback query only as good as the title handed to it, and a title
    arrives in the shape its *source* stores it, not the shape Zotero does.
    A real ``<i>``, ``<sub>`` or ``&amp;`` in the query is a token that
    matches nothing, so one italicised species name takes the whole lookup
    to zero against an item whose stored title is clean. Tags are therefore
    removed and entities resolved before the query is built.

    A tag is replaced by a space, not deleted, because Zotero may have
    stored the title with its markup or without it, and every token has to
    occur in either. Deleting the tags in ``DREAM<sub>(D)</sub>:`` glues
    ``DREAM(D):`` into one token, and measured against the Web API that
    finds nothing for an item stored with the ``<sub>`` still in place.
    Splitting there leaves ``DREAM``, ``(D)`` and ``:``, which occur in both.

    The DOI path's title has already been through
    ``utils.strip_unsupported_markup`` and ``utils.repair_crossref_string``,
    and neither makes it a search key. The first deliberately keeps the
    markup Zotero renders — ``<i>``, ``<b>``, ``<sub>``, ``<sup>``, and small
    caps as a styled ``<span>`` — which is exactly the markup that zeroes a
    query. The second repairs CrossRef deposits, and deletes newlines
    outright where a query wants them as spaces. Titles from arXiv, Open
    Library, a landing page or a BibTeX/CSL-JSON entry pass through neither.

    Runs of whitespace are collapsed as well. That one is free rather than
    load-bearing — quick search tokenizes, so it already ignores them — but
    arXiv's wrapped Atom titles reach us full of them and a query string
    that reads like the title it is searching for is easier to debug.

    Returns None when nothing usable survives, which the caller reads as
    "no title supplied" and skips the fallback entirely.
    """
    if not title:
        return None
    # Strip tags before resolving entities: an escaped '&lt;i&gt;' is
    # literal text in a title and must survive, which it would not if
    # unescaping ran first and handed a real tag to the tag stripper.
    cleaned = _html.unescape(TITLE_TAG_RE.sub(" ", str(title)))
    return " ".join(cleaned.split()) or None


def _sqlite_doi_candidate_keys(doi, ctx=None) -> list[str] | None:
    """Keys of items whose DOI field contains `doi`, read from zotero.sqlite.

    None means "cannot answer here" and the caller falls back to the API
    search. That fallback is a ``qmode='everything'`` quick search, which the
    Web API needs because it cannot search the DOI field — but against the
    local API it is a full-text scan of the whole library, run once per DOI.
    On a large library a batch of 11 DOIs held Zotero at 100% CPU for
    minutes. In local mode the DOI is a column we can read directly.

    ``contains`` rather than ``is`` so a stored ``https://doi.org/…`` form is
    still a candidate; the caller's exact normalized comparison decides.
    """
    if not _utils.is_local_mode() or _utils.get_search_backend() != "sqlite":
        return None
    from zotero_mcp.library import _sqlite_reader

    try:
        reader = _sqlite_reader()
        if reader is None:
            return None
        rows = reader.advanced_search_sql(
            [{"field": "DOI", "operation": "contains", "value": doi}],
            group_id=_client.get_active_group_id(),
        )
    except Exception as e:
        if ctx is not None:
            ctx.warning(f"SQLite DOI lookup failed (using the API search): {e}")
        return None
    if rows is None:
        return None
    return [row["key"] for row in rows]


def find_existing_items(zot, *, doi=None, arxiv_id=None, isbn=None, url=None,
                        title=None, item_type=None, recheck=False,
                        ctx=None) -> list[dict]:
    """Find non-attachment items already in the library by a normalized id.

    Exactly one of doi / arxiv_id / isbn / url should be given (already
    normalized via the corresponding ``_normalize_*`` helper, except url).
    ``title`` is optional and additive: see below.

    A server-side quick search narrows candidates cheaply; a client-side
    normalized comparison confirms real matches. The items endpoint excludes
    the Trash, so a trashed copy never blocks a re-add.

    **The identifier query alone cannot be relied on.** Zotero's ``q``
    parameter "searches titles and individual creator fields", and the API
    documentation notes that "searching of other fields will be possible in
    the future" — so DOI, url, archiveID and extra are NOT searchable server
    side. Against the Web API an identifier query therefore returns zero
    candidates for an item that IS present, the caller reads that as "not in
    the library", and ``if_exists='file'`` creates a duplicate.

    So when ``title`` is given and the identifier query confirms nothing, a
    second pass queries the title — which the API does index — and runs the
    same identifier comparison over those candidates. The identifier still
    decides, so this widens the net without loosening the test: a
    same-title-different-paper is rejected exactly as before. Callers that
    have already fetched metadata should pass it.

    Be clear about what that costs. Because the identifier query almost
    never matches against the Web API, "only on a miss" means "on nearly
    every call": passing a title should be expected to cost two searches per
    check, not one. It is still worth keeping the identifier query in front
    rather than skipping it when a title is available, because the two cover
    different things — ``qmode='everything'`` also searches child-attachment
    full text, where a paper's own DOI genuinely does appear, and it finds an
    item stored under a title that no longer matches the one just fetched.
    The title query cannot do either.

    **An ISBN or a URL does not identify a work on its own**, as a DOI or an
    arXiv ID does. Every chapter of a book carries the book's ISBN and often
    its URL, so matching on either alone called a second chapter "already in
    the library" (and a library copy skipped it). An ISBN match is therefore
    the same item only when both are books (``item_type`` is the type about
    to be created, None meaning a book) or the titles agree; a URL match
    only when the titles agree, the stored item has no title of its own (a
    bare webpage item is titled with its URL), or no ``title`` was given.

    ``recheck`` is for a caller repeating, under its identifier lock, a
    lookup it made moments ago: with a title to search by, the identifier
    query is not sent again. It "almost never matches" (above) and has just
    run, so repeating it cost one search per item for nothing; an item a
    concurrent add created in between is found by its title.

    Returns full item dicts (with ``key``/``version``/``data``) so callers
    can update them without re-fetching. Returns [] on search failure —
    callers treat that as "nothing found" and proceed to create — except when
    Zotero rate-limited the search, which propagates rather than masquerading
    as "nothing found" and duplicating an item that exists.
    """
    if doi:
        query = doi
        # doi_match_key case-folds both sides so a stored DOI in a different
        # case (Zotero preserves whatever case an item arrived with; DOIs are
        # case-insensitive for resolution) still matches. The ``or
        # doi.lower()`` fallback does not widen anything — a malformed `doi`
        # matches no stored DOI with it or without it. Its job is to keep
        # ``want`` from being None, which is what a malformed `doi` would
        # otherwise leave it as: every candidate whose DOI field is empty or
        # equally unparseable keys to None too, so the comparison below would
        # report unrelated items as the existing copy, and an
        # ``if_exists='update'`` add would overwrite one of them.
        want = doi_match_key(doi) or doi.lower()
        def _matches(data):
            return doi_match_key(data.get("DOI")) == want
    elif arxiv_id:
        # Compare on the version-independent identity, and search on it too:
        # quick-search is a substring match, so the bare id finds a stored
        # 'arXiv:2401.00001v2' while the versioned form would miss a stored
        # bare one.
        ident = arxiv_identity(arxiv_id) or arxiv_id
        query = ident
        def _matches(data):
            # Zotero stores an arXiv identity in up to four places depending
            # on how the item arrived (connector, DOI add, arXiv add, manual).
            # Checking only url+extra misses connector- and DOI-sourced items,
            # which is how a re-add duplicates a paper already in the library.
            for field in ("url", "archiveID", "DOI"):
                if arxiv_identity(data.get(field) or "") == ident:
                    return True
            return f"arxiv:{ident}".lower() in (data.get("extra") or "").lower()
    elif isbn:
        query = isbn
        def _matches(data):
            if isbn not in isbn_match_keys(data.get("ISBN")):
                return False
            both_books = data.get("itemType") == "book" and item_type in (None, "book")
            return both_books or _same_title(data)
    elif url:
        query = url
        def _matches(data):
            if (data.get("url") or "").rstrip("/") != url.rstrip("/"):
                return False
            stored = (data.get("title") or "").strip()
            return not want_title or not stored or stored == data.get("url") or _same_title(data)
    else:
        return []

    want_title = normalize_title_for_matching(title)

    def _same_title(data):
        return bool(want_title) and normalize_title_for_matching(data.get("title")) == want_title

    def _search(q, qmode):
        try:
            # 100 is the API maximum, and the window is load-bearing now that
            # a title query is in play. Quick search matches each token as a
            # SUBSTRING, so a short title pulls in far more than it looks
            # like it should — 'Dependence' matches 91 items in a 16.8k
            # library, 'Noise' 87. Results come back sorted by dateModified
            # descending, and that ordering runs against us: the item being
            # deduped against is by definition already in the library, so it
            # is competing for the window with everything touched since.
            # Measured at limit=50 a real book ('Stochastic Processes', 83
            # matches) fell outside it and would have been duplicated; every
            # over-50 title in that library fits under 100.
            return zot.items(
                q=q, qmode=qmode, itemType="-attachment", limit=100
            )
        except (TooManyRetriesError, TooManyRequestsError):
            # A rate-limited search is deliberately not swallowed. Every other
            # failure here degrades to "no match" and the caller creates the
            # item, which is the right trade for a genuinely failed search —
            # but a throttled search hasn't answered the question, and reading
            # it as "not present" silently creates duplicates of items that
            # are. pyzotero >=1.13.5 has already retried and waited out the
            # server's backoff by the time it raises, so there is nothing left
            # to do but propagate.
            raise
        except Exception as e:
            if ctx is not None:
                ctx.warning(f"Existing-item search failed (treating as no match): {e}")
            return None

    def _fetch(key):
        # Same policy as _search: a throttle propagates, any other failure
        # (e.g. a key the DB snapshot has but the API no longer does) costs
        # this one candidate, not the import.
        try:
            return zot.item(key)
        except (TooManyRetriesError, TooManyRequestsError):
            raise
        except Exception as e:
            if ctx is not None:
                ctx.warning(f"Could not fetch dedup candidate {key}: {e}")
            return None

    def _confirm(candidates):
        matches = []
        for item in candidates or []:
            # Skip anything that isn't a well-formed item dict. _search only
            # wraps the call, not this iteration, so a malformed entry would
            # raise here and abort the whole import instead of costing one
            # dedup match. The known cause of that is fixed in pyzotero
            # >=1.13.5, which this package now requires, but this stays as a
            # backstop: nothing about the contract of a search result
            # guarantees every entry is a dict.
            if not isinstance(item, dict):
                continue
            data = item.get("data")
            if not isinstance(data, dict):
                continue
            if data.get("itemType") in ("attachment", "note", "annotation"):
                continue
            if _matches(data):
                matches.append(item)
        return matches

    if doi:
        keys = _sqlite_doi_candidate_keys(doi, ctx)
        if keys is not None:
            # The DOI field itself was searched, so a miss is final: neither
            # pass below could confirm anything this lookup did not find.
            # Candidates are fetched through ``zot`` so the versions returned
            # are the ones the write path will be checked against.
            return _confirm(_fetch(k) for k in keys)

    title_query = _title_search_query(title)
    if not (recheck and title_query):
        matches = _confirm(_search(query, "everything"))
        if matches:
            return matches

    if not title_query:
        return []

    # The identifier is not server-side searchable (see the docstring), so
    # fall back to the one field that is. The identifier comparison in
    # _confirm still decides which of these candidates is really the item.
    return _confirm(_search(title_query, "titleCreatorYear"))


def _collection_not_found_message(zot, spec, paths) -> str:
    """Build the error message for an unresolvable collection spec."""
    if _COLLECTION_KEY_RE.match(spec):
        try:
            trashed = {c.get("key") for c in fetch_trashed_collections(zot)}
        except Exception:
            trashed = set()
        if spec in trashed:
            return (
                f"Collection '{spec}' is in the Zotero Trash. Restore it in "
                "Zotero (or use another collection) before filing items into it."
            )
    msg = (
        f"Collection '{spec}' not found in the active library "
        "(tried key, name, and path matching)."
    )
    words = [w for w in spec.lower().replace("/", " ").split() if w]
    suggestions = [
        key for key, segs in paths.items()
        if all(w in "/".join(segs).lower() for w in words)
    ]
    if suggestions:
        shown = ", ".join(
            f"'{'/'.join(paths[k])}' ({k})"
            for k in sorted(suggestions, key=lambda k: paths[k])[:5]
        )
        msg += f" Close matches: {shown}."
    else:
        msg += (
            " Use zotero_search_collections (or `zotero-cli collections "
            "search`) to list available collections."
        )
    return msg


#: Compatibility alias. The implementation moved to the public,
#: stdlib-only :mod:`zotero_mcp.identifiers` so consumers can import it
#: without pulling in the tool layer. Existing callers keep working.
_normalize_doi = normalize_doi


# ---------------------------------------------------------------------------
# Per-identifier serialization of adds (#486)
#
# The Zotero API lock exists to protect the single-threaded local API on port
# 23119. It never promised to make check-then-create atomic; that was a side
# effect of how wide it used to be. Narrowing it — correctly, to keep CrossRef
# and page fetches out of a held lock — removed that side effect wherever a
# fetch now sits between the dedup check and the create, so two callers can
# both pass the check and both create. The version-checked retry cannot close
# it: two ``create_items()`` POSTs produce two new keys and no version to
# conflict on.
#
# These locks are keyed on the *normalized* identifier, so ISBN-10 and ISBN-13
# of one book take the same lock, and held across a re-check and the create
# only — never across third-party network work, which is the whole point of
# the narrowing.
#
# IN-PROCESS ONLY, and worth saying plainly: this serializes parallel tool
# calls within one server, which is the reported case. Two servers against one
# library still race, and nothing here changes that.
# ---------------------------------------------------------------------------

#: key -> [lock, waiter_count]. Entries are dropped once the last holder
#: leaves, so a long indexing run does not accumulate one lock per identifier
#: it has ever seen.
_identifier_locks = {}
_identifier_locks_guard = threading.Lock()


def identifier_lock_key(kind, raw):
    """Canonical lock key for an identifier, or ``None`` if it has none.

    ``None`` means "take no lock": an identifier that cannot be normalized
    cannot dedup-match anything either, so serializing on it buys nothing and
    would make a batch of junk tokens queue behind each other. Kinds are part
    of the key so a DOI and a URL that happen to stringify alike stay apart.
    """
    if raw is None:
        return None
    if kind == "doi":
        normalized = normalize_doi(raw)
    elif kind == "isbn":
        normalized = _normalize_isbn(raw)
    elif kind == "arxiv":
        normalized = _normalize_arxiv_id(raw)
    elif kind == "url":
        # URLs have no normalizer, so this is exact-after-strip, matching what
        # #443 settled on for collapsing repeats. Deliberately no case or
        # trailing-slash folding: either can be a genuinely different page.
        normalized = str(raw).strip() or None
    else:
        raise ValueError(f"unknown identifier kind {kind!r}")
    return None if normalized is None else f"{kind}:{normalized}"


@contextlib.contextmanager
def identifier_lock(kind, raw):
    """Serialize check-then-create for one identifier within this process.

    Yields the lock key, or ``None`` when the identifier is unnormalizable and
    no lock was taken. Re-entrant, because the add paths call into helpers
    that may take the same identifier again — a plain ``Lock`` there would
    wedge the process rather than fail loudly.
    """
    key = identifier_lock_key(kind, raw)
    if key is None:
        yield None
        return

    with _identifier_locks_guard:
        entry = _identifier_locks.get(key)
        if entry is None:
            entry = _identifier_locks[key] = [threading.RLock(), 0]
        entry[1] += 1

    entry[0].acquire()
    try:
        yield key
    finally:
        entry[0].release()
        with _identifier_locks_guard:
            entry[1] -= 1
            if entry[1] == 0:
                # Only drop it if nobody re-created it in the meantime.
                if _identifier_locks.get(key) is entry:
                    del _identifier_locks[key]


#: Compatibility aliases. The implementations moved to the public,
#: stdlib-only :mod:`zotero_mcp.identifiers` so consumers can import them
#: without pulling in the tool layer. Existing callers keep working.
_normalize_isbn = normalize_isbn
_normalize_arxiv_id = normalize_arxiv_id
_arxiv_identity = arxiv_identity


# ---------------------------------------------------------------------------
# PDF / open-access helpers
# ---------------------------------------------------------------------------

_MAX_PDF_REDIRECTS = 5
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}

#: Ceiling on one downloaded PDF. The URL comes from the caller or a
#: third-party metadata API, and the download runs under the global API lock,
#: so without a ceiling a huge or endless response fills the disk and keeps
#: every other write tool waiting until it ends. Generous on purpose: scanned
#: books run to a few hundred MB.
_PDF_MAX_BYTES = 500 * 1024 * 1024
#: Wall-clock ceiling on one download. ``requests``' timeout only bounds each
#: read, so a server that sends a byte every few seconds never trips it. With
#: the size cap in place this only has to catch a stalled server.
_PDF_DOWNLOAD_DEADLINE = 300.0


class PdfDownloadError(Exception):
    """A PDF download was stopped for being too large or too slow."""


#: A single page range, "2137-2143", "S12-S20" or the abbreviated "123-45".
_PAGE_RANGE_RE = re.compile(r"^\s*([A-Za-z]*)(\d+)\s*[-\u2010-\u2015]+\s*([A-Za-z]*)(\d+)\s*$")

#: A PDF with fewer pages than this share of the item's page range is taken
#: for a preview. Publishers' previews are one or two pages of the article,
#: so the ratio only needs to separate "a fraction" from "all of it", and it
#: leaves room for a preprint typeset more tightly than the journal.
_PREVIEW_PAGE_RATIO = 0.6


def _expected_page_count(pages):
    """Number of pages a ``pages`` field like ``"2137-2143"`` spans, or ``None``.

    ``None`` for anything that is not one plain range: a single page, an
    article number, a list of ranges, roman numerals, or a range whose
    prefixes differ. ``None`` turns the preview check off, so a guess here
    would only ever cost a real PDF.
    """
    m = _PAGE_RANGE_RE.match(str(pages or ""))
    if not m:
        return None
    first_prefix, first, last_prefix, last = m.groups()
    if last_prefix and last_prefix.lower() != first_prefix.lower():
        return None
    if len(last) < len(first) and int(last) < int(first):
        last = first[:len(first) - len(last)] + last
    count = int(last) - int(first) + 1
    if count < 2 or count > 1000:
        return None
    return count


def _looks_like_preview(filepath, expected_pages, ctx):
    """True when the PDF at ``filepath`` has well under ``expected_pages``.

    A PDF that cannot be counted is given the benefit of the doubt.
    """
    try:
        actual = pdf_page_count(filepath)
    except Exception:
        return False
    if actual < 1 or actual >= expected_pages * _PREVIEW_PAGE_RATIO:
        return False
    ctx.info(
        f"Downloaded PDF has {actual} page(s) but the item spans "
        f"{expected_pages}, likely a preview. Not attaching it"
    )
    return True


def _stream_pdf_download(resp, filepath: str, deadline: float = _PDF_DOWNLOAD_DEADLINE) -> None:
    """Write a streamed PDF response to ``filepath``.

    Raises ``PdfDownloadError`` (after closing the response) once the body
    passes the size ceiling or the download runs past ``deadline`` seconds.
    The caller's temp directory removes the partial file.
    """
    max_bytes = _PDF_MAX_BYTES
    limit_mb = max_bytes // (1024 * 1024)
    try:
        declared = int(resp.headers.get("Content-Length") or 0)
    except (TypeError, ValueError):
        declared = 0
    if declared > max_bytes:
        resp.close()
        raise PdfDownloadError(
            f"PDF is {declared // (1024 * 1024)} MB, over the {limit_mb} MB limit"
        )
    started = time.monotonic()
    total = 0
    with open(filepath, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > max_bytes:
                resp.close()
                raise PdfDownloadError(
                    f"PDF download passed the {limit_mb} MB limit"
                )
            if time.monotonic() - started > deadline:
                resp.close()
                raise PdfDownloadError(
                    f"PDF download took longer than {int(deadline)} s"
                )
            f.write(chunk)


def _url_resolves_to_public_host(url: str) -> bool:
    """Return ``True`` only if ``url`` is http(s) and its host resolves
    entirely to globally-routable IP addresses.

    SSRF guard for the open-access PDF download path: the candidate URL comes
    from third-party metadata APIs (Unpaywall / Semantic Scholar) and is
    therefore attacker-influenceable (a hostile paper record, or prompt
    injection steering ``zotero_add_item``). We reject non-http(s) schemes
    and any host that resolves to a private, loopback, link-local, reserved,
    or otherwise non-global address — including the 169.254.169.254
    cloud-metadata endpoint, which matters for HTTP/SSE-transport deployments.

    Note: a determined DNS-rebinding attacker could still flip the record
    between this check and the socket connect. Re-validating every redirect
    hop (see ``_guarded_pdf_get``) and rejecting on the first non-global
    result narrows that window to a non-practical vector for this tool's
    threat model; full pinning would require a custom connection adapter.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or None)
    except (socket.gaierror, UnicodeError, ValueError):
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        try:
            ip = ip_address(sockaddr[0])
        except ValueError:
            return False
        if not ip.is_global or ip.is_reserved or ip.is_multicast:
            return False
    return True


def _guarded_pdf_get(pdf_url, ctx):
    """GET ``pdf_url`` with SSRF protection.

    Validates that the host resolves to public IPs, follows redirects
    manually (re-validating each hop), and returns the final ``requests``
    response, or ``None`` if any URL in the chain is rejected or there are
    too many redirects.
    """
    current = pdf_url
    for _ in range(_MAX_PDF_REDIRECTS + 1):
        if not _url_resolves_to_public_host(current):
            ctx.info(f"PDF URL rejected by SSRF guard: {current}")
            return None
        resp = requests.get(current, timeout=30, stream=True,
                            allow_redirects=False,
                            headers={"User-Agent": _utils.USER_AGENT})
        if resp.status_code in _REDIRECT_STATUSES:
            location = resp.headers.get("Location")
            try:
                resp.close()
            except Exception:
                pass
            if not location:
                return None
            current = urljoin(current, location)
            continue
        return resp
    ctx.info("Too many redirects while fetching PDF")
    return None


def _download_and_attach_pdf(write_zot, item_key, pdf_url, doi, ctx, expected_pages=None):
    """Download a PDF from a URL and attach it to a Zotero item.

    The URL is fetched through ``_guarded_pdf_get`` (SSRF guard + manual
    redirect re-validation), since it originates from third-party metadata
    APIs rather than the user.

    ``expected_pages`` is how many pages the item's page range spans, when
    known. A download with far fewer is a publisher preview and is not
    attached; see ``_looks_like_preview``.

    Returns the WebDAV-status suffix string on success (``""`` when WebDAV
    is not configured, otherwise something like ``" (uploaded to WebDAV
    as <key>.zip)"`` or a warning if the PUT failed). Returns ``None``
    on failure so callers can branch with ``if suffix is not None``.
    """
    try:
        pdf_resp = _guarded_pdf_get(pdf_url, ctx)
        if pdf_resp is None:
            return None
        pdf_resp.raise_for_status()

        content_type = pdf_resp.headers.get("Content-Type", "")
        if "pdf" not in content_type and "octet-stream" not in content_type:
            ctx.info(f"URL did not return a PDF (Content-Type: {content_type})")
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            filename = f"{doi.replace('/', '_')}.pdf"
            filepath = os.path.join(tmpdir, filename)
            _stream_pdf_download(pdf_resp, filepath)

            if os.path.getsize(filepath) < 1000:
                ctx.info("Downloaded file too small, likely not a real PDF")
                return None

            # Content-Type is the server's claim about the bytes, not the
            # bytes. Cloudflare interstitials and "PDF viewer" endpoints --
            # exactly what a publisher's citation_pdf_url points at -- serve
            # HTML under application/pdf, and without this they are attached
            # as if they were the paper.
            with open(filepath, "rb") as f:
                if not f.read(5).startswith(b"%PDF"):
                    ctx.info("Downloaded file is not a PDF (no %PDF header)")
                    return None

            # A first-page preview passes every check above. Its page count
            # is the one thing that gives it away, and only when the item
            # says how long the article is.
            if expected_pages and _looks_like_preview(filepath, expected_pages, ctx):
                return None

            suffix = _webdav_first_attach(
                write_zot,
                filename,
                filepath,
                item_key,
                ctx,
                content_type="application/pdf",
            )
            if suffix is not None:
                return suffix
            ok, suffix, _key = _attach_and_verify(
                write_zot,
                filename,
                filepath,
                item_key,
                ctx,
                content_type="application/pdf",
            )
            if not ok:
                ctx.info(f"PDF attach failed: {suffix}")
                return None
            return suffix
    except Exception as e:
        ctx.info(f"PDF download/attach failed: {e}")
        return None


def _is_group_client(write_zot) -> bool:
    """True when *write_zot* writes to a group library.

    Group libraries always store files in Zotero Storage; WebDAV can only be
    configured for My Library. A configured WebDAV therefore never applies to
    a group upload (#591).
    """
    return str(getattr(write_zot, "library_type", "") or "").startswith("group")


def _guess_content_type(filename):
    """Guess a Zotero ``contentType`` from a filename's extension.

    Covers the file types ``add_from_file`` accepts (PDF, EPUB, DJVU, plus a
    few common extras), then falls back to Python's MIME database for other
    attachments. Returns ``None`` when there is no useful guess.
    """
    if not filename:
        return None
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    return {
        "pdf": "application/pdf",
        "epub": "application/epub+zip",
        "djvu": "image/vnd.djvu",
        "html": "text/html",
        "txt": "text/plain",
        "vtt": "text/vtt",
        **{e.lstrip("."): t for e, t in _TEXT_ATTACHMENT_TYPES.items()},
        "doc": "application/msword",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "rtf": "application/rtf",
        "odt": "application/vnd.oasis.opendocument.text",
    }.get(ext) or mimetypes.guess_type(filename)[0]


def _webdav_first_attach(write_zot, filename, file_path, parent_key, ctx, content_type=None):
    """Create attachment shell + WebDAV upload when WebDAV is configured; else return None.

    Returns a user-facing suffix or None (caller falls back to attachment_both).
    ``content_type``, when given, is written to the attachment shell's
    ``contentType`` field so Zotero renders and opens the file correctly
    (e.g. ``application/pdf``).
    """
    from zotero_mcp import webdav as _webdav

    # An upload through the local API hands the bytes to the running Zotero,
    # which files them in its own storage and syncs them to WebDAV itself;
    # the workaround below is a web-API-only concern.
    if getattr(write_zot, "local", False) or _is_group_client(write_zot):
        return None

    if not _webdav.is_webdav_configured():
        return None

    template = item_template_for(write_zot, "attachment", "imported_file")
    template["title"] = filename
    template["filename"] = filename
    template["parentItem"] = parent_key
    if content_type:
        template["contentType"] = content_type
    result = write_zot.create_items([template])
    if not (isinstance(result, dict) and result.get("success")):
        return " (WARNING: could not create attachment shell)"
    attachment_key = next(iter(result["success"].values()))
    # successVersions is keyed in parallel to success; delete_item() needs the
    # version for its If-Unmodified-Since-Version header. Older pyzotero may
    # omit the field, so fall back to a fetch.
    success_versions = result.get("successVersions") or {}
    attachment_version = next(iter(success_versions.values()), None)

    try:
        uploaded = _webdav.upload_attachment_to_webdav(
            attachment_key=attachment_key, file_path=file_path
        )
        ctx.info(f"WebDAV PUT: {attachment_key}.zip uploaded")
    except Exception as e:
        ctx.info(f"WebDAV PUT failed for {attachment_key}: {e}")
        # A failed PUT leaves the shell with no file bytes — an orphan that
        # confuses the Zotero UI and breaks sync. Clean it up, and only fall
        # back to the "no file bytes" warning if the delete itself fails.
        try:
            if attachment_version is None:
                attachment_version = write_zot.item(attachment_key)["version"]
            write_zot.delete_item({"key": attachment_key, "version": attachment_version})
            ctx.info(f"Cleaned up orphan attachment shell {attachment_key}")
            return f" (WARNING: WebDAV upload failed — {e}; attachment shell {attachment_key} was deleted)"
        except Exception as del_err:
            ctx.info(f"Cleanup of orphan shell {attachment_key} failed: {del_err}")
            return (
                f" (WARNING: WebDAV upload failed — {e}; "
                f"attachment {attachment_key} exists but has no file bytes on WebDAV "
                f"and could not be deleted: {del_err})"
            )
    md5_hex, mtime_ms = uploaded
    _record_file_on_shell(write_zot, attachment_key, md5_hex, mtime_ms, ctx)
    return f" (uploaded to WebDAV as {attachment_key}.zip)" + _cloud_only_note(write_zot)


def _record_file_on_shell(write_zot, attachment_key, md5_hex, mtime_ms, ctx):
    """Write the uploaded file's md5 and mtime onto the attachment shell.

    The desktop client does the same after its own WebDAV sync. Without them the
    record looks like an attachment with no file, to a reader and to
    _scan_child_attachments' md5 match. Best effort: the file is on WebDAV
    either way.
    """

    def _set_file(item):
        item["data"]["md5"] = md5_hex
        item["data"]["mtime"] = int(mtime_ms)

    try:
        _update_item_with_version_retry(write_zot, attachment_key, _set_file, ctx)
    except Exception as e:
        ctx.info(f"Could not record md5/mtime on {attachment_key}: {e}")


def _extract_attachment_key(attach_result):
    """First attachment key in a pyzotero upload result, or ``None``.

    ``Zupload.upload()`` returns ``{"success": [...], "failure": [...],
    "unchanged": [...]}`` with the registered key on each payload entry.
    """
    if not isinstance(attach_result, dict):
        return None
    for status in ("success", "unchanged"):
        for entry in attach_result.get(status, []) or []:
            if isinstance(entry, dict) and entry.get("key"):
                return entry["key"]
    return None


def _describe_attach_failure(attach_result):
    """Short reason string for a pyzotero upload result that landed no file.

    ``attachment_both()`` reports client-side rejections by returning the
    payload in ``failure`` rather than raising (#403), so a caller that
    only checks for exceptions reports success for a file that never
    landed. Returns ``None`` when the result did register an attachment.
    """
    if _extract_attachment_key(attach_result) is not None:
        return None
    if not isinstance(attach_result, dict):
        return f"unexpected upload result: {attach_result!r}"
    failures = attach_result.get("failure") or []
    if failures:
        return f"upload rejected by pyzotero: {failures}"
    return "upload returned no attachment key"


def _assert_upload_capable(write_zot):
    """Raise ValueError if *write_zot* cannot upload file bytes.

    An unauthorized local client cannot: writing to ``localhost:23119``
    without a local API key fails deep inside pyzotero (#403), and failing
    fast here beats a confusing "No endpoint found". A local client that
    holds a key uploads fine on Zotero 10 — ``attach_files`` routes it past
    the missing ``/items/new`` — so it is not rejected.
    """
    if getattr(write_zot, "local", False) and not getattr(write_zot, "local_api_key", None):
        raise ValueError(write_unavailable_message("file attachments"))


def _two_step_attach(write_zot, filename, file_path, parent_key, ctx, content_type=None):
    """Create the attachment item, then upload its bytes; verify md5 landed.

    Fallback for the case in #403 where ``attachment_both()`` fails
    client-side (it puts the full filesystem path in ``filename`` and
    leaves ``md5`` unset). Creating the item with the basename and only
    then uploading with the full path succeeds where the combined call
    does not. Returns ``(attachment_key, None)`` on success or
    ``(None, reason)`` on failure, cleaning up the orphaned shell so a
    failed upload doesn't leave a fileless attachment behind.
    """
    template = item_template_for(write_zot, "attachment", "imported_file")
    template["title"] = filename
    template["filename"] = filename
    template["parentItem"] = parent_key
    if content_type:
        template["contentType"] = content_type

    result = write_zot.create_items([template])
    if not (isinstance(result, dict) and result.get("success")):
        return None, f"could not create attachment item: {result}"
    attachment_key = next(iter(result["success"].values()))
    success_versions = result.get("successVersions") or {}
    attachment_version = next(iter(success_versions.values()), None)

    try:
        attachment = write_zot.item(attachment_key)["data"]
        # The full path is only correct for the upload step; the stored
        # filename stays the basename set on the template above.
        attachment["filename"] = file_path
        upload = write_zot.upload_attachments([attachment])
        if isinstance(upload, dict) and upload.get("failure"):
            raise RuntimeError(f"upload rejected: {upload['failure']}")
        # Only md5 on the stored item proves the bytes actually landed.
        if not write_zot.item(attachment_key)["data"].get("md5"):
            raise RuntimeError("upload reported success but no md5 was stored")
        return attachment_key, None
    except Exception as e:
        try:
            if attachment_version is None:
                attachment_version = write_zot.item(attachment_key)["version"]
            write_zot.delete_item(
                {"key": attachment_key, "version": attachment_version}
            )
            ctx.info(f"Cleaned up orphan attachment shell {attachment_key}")
        except Exception as del_err:
            ctx.info(f"Cleanup of orphan shell {attachment_key} failed: {del_err}")
            return None, (
                f"{e}; attachment {attachment_key} exists but has no file "
                f"bytes and could not be deleted: {del_err}"
            )
        return None, str(e)


def _zotero_file_sync_disabled() -> bool:
    """True when every Zotero profile on this machine has file syncing off.

    A profile whose prefs.js does not mention the preference is at Zotero's
    default, which syncs files, so one such profile is enough to say no.
    """
    from zotero_mcp.local_db import _profile_prefs_files, _read_bool_pref

    prefs_files = _profile_prefs_files()
    if not prefs_files:
        return False
    return all(
        _read_bool_pref(p, "extensions.zotero.sync.storage.enabled") is False
        for p in prefs_files
    )


def _cloud_only_note(write_zot) -> str:
    """Suffix for an upload that will never reach this computer's storage.

    In hybrid mode the file goes to cloud storage (Zotero's or WebDAV) and
    the desktop client downloads it on its next file sync. With file syncing
    turned off that never happens: the attachment row is valid but the file
    is missing locally, and every local tool that resolves the path fails
    later, far from the success message that hid it (#463). A local write
    (Zotero 10) hands the bytes to Zotero itself, so it needs no note.
    """
    if getattr(write_zot, "local", False) or not _utils.is_local_mode():
        return ""
    if not _zotero_file_sync_disabled():
        return ""
    return (
        " (NOTE: the file was uploaded to cloud storage, but file syncing is "
        "off in Zotero, so it will not reach this computer's Zotero storage "
        "and local tools cannot read it. Turn file syncing on, or on Zotero 10 "
        "run `zotero-mcp authorize-local` so uploads go straight to the local "
        "library.)"
    )


def _attach_and_verify(
    write_zot, filename, file_path, parent_key, ctx, content_type=None
):
    """Upload *file_path* onto *parent_key*, confirming the file landed.

    Returns ``(ok, suffix, attachment_key)``. ``suffix`` is the user-facing
    tail to append to a "file attached" message when ``ok``; when not
    ``ok`` it is the reason the attach failed, and the caller must NOT
    claim success (#403, the root cause behind #278 / #306 / #399).

    The file goes to Zotero Storage, or to the running Zotero for a local
    client. Callers try ``_webdav_first_attach`` first, which takes the
    upload when WebDAV is configured.
    """
    _assert_upload_capable(write_zot)

    attach_result = attach_files(
        write_zot,
        [(filename, file_path)],
        parentid=parent_key,
    )
    reason = _describe_attach_failure(attach_result)
    if reason is None:
        return True, _cloud_only_note(write_zot), _extract_attachment_key(attach_result)

    ctx.info(f"attachment upload failed ({reason}); retrying as create + upload")
    attachment_key, fallback_reason = _two_step_attach(
        write_zot, filename, file_path, parent_key, ctx, content_type=content_type
    )
    if attachment_key is None:
        return False, f"{reason}; two-step retry also failed: {fallback_reason}", None

    return True, _cloud_only_note(write_zot), attachment_key


def _file_md5(path):
    """MD5 hex digest of ``path``, or ``None`` if unreadable.

    Non-fatal so content dedupe degrades to filename-only rather than
    failing the attach.
    """
    try:
        digest = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _path_basename(path):
    """Last component of a Zotero attachment ``path`` (either separator), or None.

    Zotero's ``attachments:`` (relative to the linked-file base folder) and
    ``storage:`` prefixes are not part of the name.
    """
    if not path or not isinstance(path, str):
        return None
    path = re.sub(r"^(attachments|storage):", "", path)
    return re.split(r"[\\/]", path)[-1] or None


def _local_storage_dir():
    """Zotero's ``storage`` folder in local mode, else None.

    Building the reader opens no connection; it only resolves the database
    path, next to which the storage folder lives.
    """
    try:
        reader = get_local_zotero_reader()
        return reader._get_storage_dir() if reader is not None else None
    except Exception as e:
        # Not fatal, but attachment checks then rely on md5 alone, which a
        # library that never syncs files lacks: say so rather than guess.
        logger.warning("Could not locate Zotero's storage folder: %s", e)
        return None


_STORED_LINK_MODES = ("imported_file", "imported_url")
_UNSET = object()


def _attachment_has_file(child, storage_dir=_UNSET):
    """Whether an attachment child has its file: True, False, or None if it cannot be told.

    Zotero can keep an attachment item whose file never arrived (a sync that
    left only the item and an empty storage folder), so a child with the
    right filename is not proof the file is there.

    A stored file counts as present when the server holds it (``md5`` set,
    even if this machine has not downloaded it yet) or, in local mode, when
    it sits in ``storage/<key>/``. The second test matters for libraries
    that never sync files: Zotero sets ``md5`` only on a file sync, so there
    every attachment lacks it. A linked file is checked on disk in local
    mode; elsewhere, and for linked URLs, the answer is None.
    """
    data = child.get("data", {}) or {}
    if storage_dir is _UNSET:
        storage_dir = _local_storage_dir()
    mode = data.get("linkMode")
    if _is_linked_file(data):
        path = data.get("path")
        if storage_dir is None or not isinstance(path, str) or not os.path.isabs(path):
            return None
        try:
            return os.path.isfile(path)
        except ValueError:  # NUL in the path
            return False
    if mode is not None and mode not in _STORED_LINK_MODES:
        return None
    if data.get("md5"):
        return True
    if storage_dir is None:
        return False
    return _stored_file_path(child, storage_dir) is not None


def _is_linked_file(data):
    """Whether attachment ``data`` is a linked file: by ``linkMode``, else by shape."""
    mode = data.get("linkMode")
    if mode is not None:
        return mode == "linked_file"
    path = data.get("path")
    return bool(path) and not data.get("filename") and not str(path).startswith("storage:")


def _plain_name(name):
    """True if ``name`` is a single path component.

    Not empty, ``.`` or ``..``; no separator, NUL or drive prefix (on
    Windows ``os.path.join`` would let ``C:x`` escape the folder).
    """
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and "\x00" not in name
        and not re.search(r"[\\/]", name)
        and not os.path.splitdrive(name)[0]
    )


def _attachment_name(data):
    """The file name an attachment child goes by.

    A linked file is named by the ``path`` it points at (its ``filename``,
    if any, is not what is on disk); a stored file by ``filename``, else by
    its ``storage:`` path.
    """
    if _is_linked_file(data):
        return _path_basename(data.get("path"))
    if data.get("filename"):
        return data["filename"]
    path = data.get("path")
    if isinstance(path, str) and path.startswith("storage:"):
        return _path_basename(path)
    return None


def _stored_file_path(child, storage_dir):
    """Path of a stored attachment's file in ``storage_dir``, or None if absent.

    The key and filename come from library data, which a shared group can
    write, so both must be plain names: nothing outside the storage folder
    is ever looked at.
    """
    data = child.get("data", {}) or {}
    key = child.get("key") or data.get("key")
    filename = _attachment_name(data)
    if not (storage_dir and _plain_name(key) and _plain_name(filename)):
        return None
    path = os.path.join(str(storage_dir), key, filename)
    return path if os.path.isfile(path) else None


class _ChildAttachmentScan:
    """What a parent's children say about attaching one more file.

    ``match`` is a child that already holds the file (same content, or the
    same name with its file there); None means attach. ``empty`` lists
    same-name children with no file behind them: the caller attaches anyway
    and names them, so they can be cleaned up by hand.
    """

    def __init__(self):
        self.match = None
        self.empty = []

    def notes(self):
        """Sentences naming the same-name children the upload went past."""
        out = []
        for kid in self.empty:
            key = _child_key(kid)
            key_note = f" (key `{key}`)" if key else ""
            out.append(f"An attachment with the same name{key_note} has no file; it was left in place.")
        return " ".join(out)


def _child_key(child):
    return child.get("key") or (child.get("data", {}) or {}).get("key")


def _scan_child_attachments(write_zot, parent_key, filename=None, file_md5=None, linked_path=None):
    """Find whether ``parent_key`` already has the file about to be attached.

    A child matches by content (``md5`` equal to ``file_md5``) or by name
    (``_attachment_name``). A name match counts only if the child's file can
    be there (``_attachment_has_file`` not False); one with other content
    still counts, since a re-downloaded PDF rarely hashes the same
    (publishers stamp each download) and uploading on every mismatch would
    pile up copies. ``linked_path`` is for creating a link: a linked child
    with an absolute path then matches only if it is that same file. A
    content match wins over an earlier name match.

    Paginates past the API's default page size and ignores trashed children.
    Errors while listing children give an empty scan, so attach flows fall
    back to uploading rather than failing.
    """
    scan = _ChildAttachmentScan()
    try:
        kids = _paginate(write_zot.children, parent_key)
    except Exception:
        return scan
    storage_dir = _local_storage_dir()
    name_match = None
    for kid in kids:
        data = kid.get("data", {}) or {}
        if data.get("deleted"):
            continue
        if file_md5 is not None and data.get("md5") == file_md5:
            scan.match = kid
            return scan
        if filename is None or name_match is not None:
            continue
        # A linked-file child is named by the ``path`` it points at (absolute,
        # or ``attachments:``-relative); the API's JSON gives it no
        # ``filename`` or ``md5``.
        path = data.get("path")
        linked = _is_linked_file(data)
        if _attachment_name(data) != filename:
            continue
        if linked and linked_path is not None and isinstance(path, str) and os.path.isabs(path):
            # samefile, not realpath: a broken link can normalise to the new
            # path's text without pointing at anything.
            try:
                if os.path.samefile(path, linked_path):
                    name_match = kid
            except (OSError, ValueError):  # missing target; NUL in the path
                pass
            continue
        if _attachment_has_file(kid, storage_dir) is False:
            scan.empty.append(kid)
            continue
        name_match = kid
    scan.match = name_match
    return scan


def _attach_pdf_linked_url(write_zot, pdf_url, parent_key, ctx):
    """Create a linked-URL attachment (bookmarks the PDF URL without downloading).

    Scheme-checked, because this branch never fetches and so never reaches
    ``_guarded_pdf_get``. Every URL that arrives here came from outside:
    an aggregator's JSON, or -- since the publisher source was added -- a
    ``citation_pdf_url`` meta tag on an arbitrary page. A "file:///etc/passwd"
    in that tag would otherwise be written into the library verbatim.
    """
    if urlparse(pdf_url).scheme not in ("http", "https"):
        ctx.info(f"Refusing to link a non-http(s) URL: {pdf_url}")
        return False
    try:
        template = item_template_for(write_zot, "attachment", "linked_url")
        template["url"] = pdf_url
        template["title"] = "PDF (linked URL)"
        template["contentType"] = "application/pdf"
        template["parentItem"] = parent_key
        result = write_zot.create_items([template])
        if result.get("success"):
            ctx.info(f"Linked URL attachment created for {pdf_url}")
            return True
        return False
    except Exception as e:
        ctx.info(f"Linked URL attachment failed: {e}")
        return False


def _try_unpaywall(doi, ctx):
    """Try Unpaywall API for open-access PDF URLs."""
    try:
        resp = requests.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": "zotero-mcp@users.noreply.github.com"},
            timeout=10,
        )
        if resp.status_code != 200:
            return None

        oa_data = resp.json()

        best = oa_data.get("best_oa_location") or {}
        pdf_url = best.get("url_for_pdf")
        if pdf_url:
            ctx.info("Unpaywall: found PDF via best_oa_location")
            return pdf_url

        for loc in oa_data.get("oa_locations", []):
            pdf_url = loc.get("url_for_pdf")
            if pdf_url:
                ctx.info("Unpaywall: found PDF via alternate oa_location")
                return pdf_url

        landing = best.get("url")
        if landing:
            ctx.info("Unpaywall: no direct PDF URL, trying landing page")
            return landing

        return None
    except Exception as e:
        ctx.info(f"Unpaywall lookup failed: {e}")
        return None


def _openalex_pdf_urls(work):
    """Every ``pdf_url`` in an OpenAlex work record, best first, no repeats.

    ``best_oa_location`` leads, then the open-access locations, then the
    rest. Closed locations are kept because OpenAlex marks a location closed
    when it cannot read a licence for it, and such a copy often downloads
    fine. The GEOMAR repository copy of 10.1175/jcli-d-12-00821.1 is one, on
    a work whose ``open_access.is_oa`` is false and for which Unpaywall has
    nothing.
    """
    locations = [loc for loc in (work.get("locations") or []) if isinstance(loc, dict)]
    ordered = [work.get("best_oa_location") or {}]
    ordered += [loc for loc in locations if loc.get("is_oa")]
    ordered += [loc for loc in locations if not loc.get("is_oa")]

    urls = []
    for loc in ordered:
        pdf_url = loc.get("pdf_url")
        if pdf_url and pdf_url not in urls:
            urls.append(pdf_url)
    return urls


def _try_openalex(doi, ctx):
    """Try OpenAlex for PDF URLs across all the locations it knows of.

    Unlike the other sources this returns a list or ``None``, because
    OpenAlex often lists several copies and the first can be the paywalled
    publisher one.
    """
    try:
        resp = requests.get(
            f"https://api.openalex.org/works/https://doi.org/{doi}",
            params={"mailto": "zotero-mcp@users.noreply.github.com",
                    "select": "best_oa_location,locations"},
            headers={"User-Agent": _utils.USER_AGENT},
            timeout=10,
        )
        if resp.status_code != 200:
            return None

        urls = _openalex_pdf_urls(resp.json())
        if urls:
            ctx.info(f"OpenAlex: found {len(urls)} PDF location(s)")
            return urls
        return None
    except Exception as e:
        ctx.info(f"OpenAlex lookup failed: {e}")
        return None


def _try_arxiv_from_crossref(crossref_metadata, ctx):
    """Check CrossRef metadata for an arXiv ID and return a PDF URL."""
    if not crossref_metadata:
        return None
    try:
        relations = crossref_metadata.get("relation", {})
        for rel_type in ("has-preprint", "is-preprint-of", "is-identical-to",
                         "is-version-of", "has-version"):
            for rel in relations.get(rel_type, []):
                rel_id = rel.get("id", "")
                if rel.get("id-type") == "arxiv" and rel_id:
                    ctx.info(f"CrossRef relation contains arXiv ID: {rel_id}")
                    return f"https://arxiv.org/pdf/{rel_id}.pdf"
                if rel.get("id-type") == "doi" and "arxiv" in rel_id.lower():
                    m = re.search(r"arXiv\.(\d{4}\.\d{4,5}(?:v\d+)?)", rel_id, re.IGNORECASE)
                    if m:
                        arxiv_id = m.group(1)
                        ctx.info(f"CrossRef relation contains arXiv DOI: {rel_id} -> {arxiv_id}")
                        return f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        for alt_id in crossref_metadata.get("alternative-id", []):
            if re.match(r"\d{4}\.\d{4,5}", str(alt_id)):
                ctx.info(f"CrossRef alternative-id looks like arXiv: {alt_id}")
                return f"https://arxiv.org/pdf/{alt_id}.pdf"

        for link in crossref_metadata.get("link", []):
            url = link.get("URL", "")
            if "arxiv.org" in url:
                m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)", url)
                if m:
                    ctx.info("CrossRef link contains arXiv URL")
                    return f"https://arxiv.org/pdf/{m.group(1)}.pdf"

        return None
    except Exception as e:
        ctx.info(f"arXiv-from-CrossRef check failed: {e}")
        return None


def _try_semantic_scholar(doi, ctx):
    """Try Semantic Scholar API for an open-access PDF URL."""
    try:
        resp = requests.get(
            f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
            params={"fields": "openAccessPdf"},
            timeout=10,
        )
        if resp.status_code != 200:
            return None

        data = resp.json()
        oa_pdf = data.get("openAccessPdf") or {}
        pdf_url = oa_pdf.get("url")
        if pdf_url:
            ctx.info("Semantic Scholar: found OA PDF")
            return pdf_url
        return None
    except Exception as e:
        ctx.info(f"Semantic Scholar lookup failed: {e}")
        return None


def _try_pmc(doi, ctx):
    """Try PubMed Central for a free PDF via DOI-to-PMCID conversion."""
    try:
        conv_resp = requests.get(
            "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
            params={"ids": doi, "format": "json", "tool": "zotero-mcp",
                    "email": "zotero-mcp@users.noreply.github.com"},
            timeout=10,
        )
        if conv_resp.status_code != 200:
            return None

        records = conv_resp.json().get("records", [])
        if not records:
            return None

        pmcid = records[0].get("pmcid")
        if not pmcid:
            return None

        ctx.info(f"PMC: found PMCID {pmcid}")
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"

    except Exception as e:
        ctx.info(f"PMC lookup failed: {e}")
        return None


class OaPdfRequiredError(Exception):
    """Raised by _try_attach_oa_pdf when attach_mode='required' finds no PDF.

    Signals that the caller should fail (or flag) the entry rather than
    report silent success — the item may already be created in Zotero, but
    without the PDF the caller promised.
    """


def _try_attach_oa_pdf(write_zot, item_key, doi, ctx, crossref_metadata=None,
                       attach_mode="auto", page_pdf_url=None, pages=None):
    """Attempt to find and attach an open-access PDF for a DOI.

    attach_mode: 'auto' downloads and uploads the first working OA PDF;
    'linked_url' bookmarks the PDF URL instead of uploading the binary;
    'none' skips the OA lookup entirely; 'required' behaves like 'auto' but
    raises OaPdfRequiredError instead of returning a status string when no
    OA PDF could be attached.

    page_pdf_url: the ``citation_pdf_url`` the article's own landing page
    advertised, when one was read. Publishers running OJS, Atypon,
    Silverchair, Highwire and Springer all publish it, and it is how the
    browser connector finds a PDF the aggregators below have never heard
    of. Tried after Unpaywall and OpenAlex; see the source list.

    pages: the item's Zotero ``pages`` field, for example ``"2137-2143"``.
    Falls back to CrossRef's ``page``. When either gives a page range, a
    download with well under that many pages is taken for a preview and the
    cascade moves on to the next source.
    """
    if attach_mode == "none":
        return "skipped (attach_mode=none)"

    # The publisher's page goes after Unpaywall, not before it.
    #
    # The case for first was that citation_pdf_url names the version of
    # record. The case against is stronger: it is also the URL most likely
    # to answer with an access-denied page, a cover sheet or a first-page
    # preview -- a real PDF, of the right content type, above the size
    # floor -- and the cascade returns on the first success, so a stub
    # would win outright over the full text Unpaywall had. Losing a known
    # open-access copy to a paywall stub is a worse failure than not having
    # the publisher's pagination.
    #
    # Behind Unpaywall it still does the thing it was added for: for a
    # paper no aggregator has indexed, it is the only source there is.
    #
    # OpenAlex sits between the two for the same reason. It knows of
    # repository copies in institutional archives that Unpaywall does not
    # count as open access, and those are full text.
    sources = [
        ("Unpaywall", lambda: _try_unpaywall(doi, ctx)),
        ("OpenAlex", lambda: _try_openalex(doi, ctx)),
    ]
    if page_pdf_url:
        sources.append(("the publisher's page", lambda: page_pdf_url))
    sources += [
        ("arXiv (via CrossRef)", lambda: _try_arxiv_from_crossref(crossref_metadata, ctx)),
        ("Semantic Scholar", lambda: _try_semantic_scholar(doi, ctx)),
        ("PubMed Central", lambda: _try_pmc(doi, ctx)),
    ]

    expected_pages = _expected_page_count(
        pages or (crossref_metadata or {}).get("page")
    )

    found_urls = []  # Track URLs found but not downloadable
    # OpenAlex usually lists the publisher's PDF too, the same URL the
    # landing page advertises; one failed download of it is enough.
    tried_urls = set()

    for source_name, find_url in sources:
        try:
            found = find_url()
            # OpenAlex returns a list, every other source one URL or None.
            candidates = [found] if isinstance(found, str) else list(found or [])
            for pdf_url in candidates:
                if pdf_url in tried_urls:
                    continue
                tried_urls.add(pdf_url)
                ctx.info(f"Trying PDF from {source_name}: {pdf_url}")
                found_urls.append((source_name, pdf_url))

                if attach_mode == "linked_url":
                    if _attach_pdf_linked_url(write_zot, pdf_url, item_key, ctx):
                        return f"PDF linked (source: {source_name})"
                else:  # "auto" or "required" — try download only
                    webdav_suffix = _download_and_attach_pdf(
                        write_zot, item_key, pdf_url, doi, ctx,
                        expected_pages=expected_pages,
                    )
                    if webdav_suffix is not None:
                        return f"PDF attached (source: {source_name}){webdav_suffix}"

                ctx.info(f"{source_name} URL didn't yield a valid PDF, trying next source")
        except Exception as e:
            ctx.info(f"{source_name} failed: {e}")

    if found_urls:
        # URLs were found but couldn't be downloaded — report them so the user
        # can access the paper through their university library
        url_info = found_urls[0][1]  # Best URL found
        message = (
            f"no open-access PDF could be downloaded, but a URL was found: {url_info} — "
            "you may be able to access it through your university library or VPN"
        )
    else:
        checked = ", ".join(name for name, _ in sources)
        message = f"no open-access PDF found (checked {checked})"

    if attach_mode == "required":
        raise OaPdfRequiredError(message)
    return message


# ---------------------------------------------------------------------------
# Citation key helpers
# ---------------------------------------------------------------------------

def _extra_has_citekey(extra: str, citekey: str) -> bool:
    """Check if the Extra field contains the given citation key."""
    for line in extra.splitlines():
        lower = line.lower().strip()
        if lower.startswith("citation key:") or lower.startswith("citationkey:"):
            value = line.split(":", 1)[1].strip()
            if value == citekey:
                return True
    return False


def _format_citekey_result(item: dict, citekey: str) -> str:
    """Format a Zotero item found by citation key as markdown."""
    extra = {"Citation Key": citekey}
    if doi := item.get("data", {}).get("DOI"):
        extra["DOI"] = doi
    lines = [f"# Citation Key: {citekey}", ""]
    lines.extend(_utils.format_item_result(item, extra_fields=extra))
    return "\n".join(lines)


def _format_bbt_result(bbt_item: dict, citekey: str) -> str:
    """Format a BetterBibTeX search result."""
    title = bbt_item.get("title", "Untitled")
    year = bbt_item.get("year", "N/A")
    creators_str = _utils.format_creators(bbt_item.get("creators", []))

    output = [
        f"# Citation Key: {citekey}",
        "",
        f"## {title}",
        f"**Citation Key:** {citekey}",
        f"**Year:** {year}",
        f"**Authors:** {creators_str}",
        "",
        "*Note: Item found via BetterBibTeX. Use the citation key with other tools for full details.*",
        "",
    ]
    return "\n".join(output)


# ---------------------------------------------------------------------------
# Token estimation helpers
# ---------------------------------------------------------------------------

def _estimate_tokens(text: str) -> int:
    """Rough token estimate at ~4 characters per token."""
    return len(text) // 4


def _format_hint(ctx: object, hint: str, *, cli: str | None = None) -> str:
    """Let the CLI choose wording for advice that the tool generated."""
    formatter = getattr(type(ctx), "format_hint", None)
    return formatter(ctx, hint, cli=cli) if formatter is not None else hint


def _prepend_size_warning(text: str, suggestions: str = "") -> str:
    """If text exceeds ~5K tokens, prepend a size warning header."""
    est = _estimate_tokens(text)
    if est < 5000:
        return text
    suggestion_text = f" {suggestions}" if suggestions else ""
    warning = f"*Response size: ~{est // 1000}K tokens.{suggestion_text}*\n\n"
    return warning + text
