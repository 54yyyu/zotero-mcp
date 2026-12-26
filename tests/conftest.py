"""Shared test fixtures for Zotero MCP tests."""

import mimetypes
import os
import sys
from pathlib import Path

import pytest
from pyzotero.zotero import Zotero
from pyzotero.errors import CallDoesNotExistError

# Always exercise the source tree that these tests live in, not whatever
# `zotero_mcp` an editable install happens to resolve to. Without this, running
# the suite from a git worktree silently imports the *main* checkout's package,
# so edits under test are never executed and results are meaningless.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))
    for _name in [n for n in sys.modules if n == "zotero_mcp" or n.startswith("zotero_mcp.")]:
        del sys.modules[_name]

# Load the MIME table now. Some tests make os.path.isfile() always true, and a
# first load inside one of them opens /etc/mime.types whether it exists or not,
# so they passed or failed depending on which tests ran before.
mimetypes.init()

# Marker for tests that use tmp_path and fail on GitHub Actions
skip_on_ci = pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="tmp_path fixture unreliable on GitHub Actions"
)

# Marker for tests whose *fixtures* hardcode POSIX paths ("/Users/test/x.pdf",
# "file:///…"). The code under test is cross-platform; the assertions are not,
# because Windows resolves those strings to "D:\Users\test\x.pdf". Skipped
# rather than deleted so the coverage stays real on Linux and macOS —
# rewriting them platform-neutrally is worth doing but is not this change.
skip_on_windows = pytest.mark.skipif(
    sys.platform == "win32",
    reason="fixture hardcodes POSIX paths; the behaviour under test is not platform-specific",
)


def pyzotero_http_module():
    """The HTTP library pyzotero builds its own client from.

    pyzotero 1.15 swapped ``httpx`` for ``httpx2`` — httpx 2.x, published
    under its own package name, with a disjoint class hierarchy. Anything a
    test hands pyzotero, a client or a canned response, has to come from the
    same one, or its ``except httpx2.HTTPError`` never fires and the error
    handling under test is silently skipped (#511, #512).

    Read off a client pyzotero constructs for itself rather than inferred from
    a version number or an import name, so it stays correct across the whole
    ``pyzotero>=1.13.5`` range the floor allows — and so a test asserting that
    *our* client matches pyzotero's is not just restating how our code picks.
    Constructing a Zotero performs no I/O.
    """
    zot = Zotero(library_id="0", library_type="user", api_key=None, local=True)
    try:
        return sys.modules[type(zot.client).__module__.partition(".")[0]]
    finally:
        zot.client.close()


def pyzotero_local_endpoint():
    """The base URL pyzotero itself builds for a local client.

    pyzotero 1.15.2 moved the local API off ``localhost`` onto
    ``127.0.0.1``.
    We pass ``local=True`` and never set the endpoint ourselves, so reading it
    back off pyzotero keeps the assertion on *our* choice — that this client
    addresses the local API rather than the web one — instead of restating a
    host upstream is free to change again.
    """
    zot = Zotero(library_id="0", library_type="user", api_key=None, local=True)
    try:
        return zot.endpoint
    finally:
        zot.client.close()


@pytest.fixture(autouse=True)
def isolate_home_and_local_zotero(monkeypatch, tmp_path):
    """Keep every test away from the developer's home, config and zotero.sqlite.

    Semantic search resolves hits through zotero.sqlite whenever local mode is
    on (#826), and LocalZoteroReader finds that database from ZOTERO_DB_PATH,
    the Zotero profile under the home directory, or ~/Zotero. A shell with
    ZOTERO_LOCAL=true would otherwise point any test that builds a search at
    the real library, and ~/.config/zotero-mcp at the real index settings.
    Tests that need local mode or a home of their own set it after this runs.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)
    for var in ("ZOTERO_LOCAL", "ZOTERO_DB_PATH", "APPDATA"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def isolate_local_write_state(monkeypatch, tmp_path):
    """Keep local-write config and capability probing out of the tests.

    Two things would otherwise leak the developer's machine into the results:
    the local API key is read from ~/.config/zotero-mcp/config.json, so anyone
    who has authorized local writes would resolve a different write client
    than CI does; and the capability probe makes a real request to
    localhost:23119, so the outcome would depend on whether Zotero happens to
    be running. Both are pinned here; tests that exercise them override.
    """
    import time

    from zotero_mcp import client as _client

    # Cached for the whole process: resolve it before a test swaps zotero.Zotero
    # for a stub, or every later test gets the fallback library.
    _client._pyzotero_httpx()

    monkeypatch.setattr(_client, "ZOTERO_MCP_CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(_client, "_local_write_state", {})
    # Seed the probe cache with a negative answer rather than stubbing the
    # function, so tests can opt into either behaviour by editing the cache:
    # clear() to exercise the probe itself, or write a server_id to pretend
    # Zotero 10 is running.
    monkeypatch.setattr(
        _client,
        "_local_probe_cache",
        {"server_id": None, "checked_at": time.monotonic()},
    )
    # A developer's own WebDAV settings would send web-API uploads to WebDAV.
    for var in (
        "ZOTERO_LOCAL_API_KEY",
        "ZOTERO_LOCAL_SERVER_ID",
        "ZOTERO_LOCAL_WRITE",
        "ZOTERO_MCP_EXPOSE_LOCAL_PATHS",
        "ZOTERO_WEBDAV_URL",
        "ZOTERO_WEBDAV_USERNAME",
        "ZOTERO_WEBDAV_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)


class DummyContext:
    """No-op MCP context for unit tests."""

    def info(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None


class FakeZotero:
    """Minimal pyzotero client stub. Extend per test file as needed."""

    # pyzotero sets this on the instance; several helpers branch on it to tell
    # a local client from a web one.
    local = False
    endpoint = "https://api.zotero.org"

    def __init__(self):
        self.created = []
        self.updated = []
        self._items = []
        self._collections = []
        self._children = {}
        self.attached = []
        self.uploaded = []
        self.library_id = "12345"
        self.library_type = "user"

    def item(self, item_key):
        for it in self._items:
            if it.get("key") == item_key:
                return it
        return {"key": item_key, "version": 1, "data": {"title": "Item " + item_key}}

    def items(self, **kwargs):
        return self._items

    def top(self, **kwargs):
        """Top-level items, as /items/top does: no child items.

        A standalone attachment or note has no parent and so is top-level,
        which is why this filters on parentItem rather than on itemType.
        """
        return [it for it in self.items(**kwargs)
                if not it.get("data", {}).get("parentItem")]

    def num_items(self, **kwargs):
        """Total top-level items, matching what top() pages."""
        return len(self.top())

    def collections(self, **kwargs):
        return self._collections

    def children(self, item_key, **kwargs):
        return self._children.get(item_key, [])

    def create_items(self, items, **kwargs):
        self.created.extend(items)
        result = {}
        for i, item in enumerate(items):
            result[str(i)] = f"KEY{i:04d}"
        return {"success": result, "successful": {}, "failed": {}}

    def create_collections(self, colls, **kwargs):
        result = {}
        for i, c in enumerate(colls):
            result[str(i)] = f"COL{i:04d}"
        return {"success": result, "successful": {}, "failed": {}}

    def update_item(self, item, **kwargs):
        self.updated.append(item)
        # Simulate httpx.Response
        return _FakeResponse(204)

    def item_template(self, item_type, linkmode=None):
        """Return a minimal Zotero item template."""
        base = {
            "itemType": item_type,
            "title": "",
            "creators": [],
            "tags": [],
            "collections": [],
            "relations": {},
            "date": "",
            "abstractNote": "",
            "url": "",
            "DOI": "",
            "extra": "",
        }
        if item_type in ("journalArticle", "preprint"):
            base.update({
                "publicationTitle": "",
                "volume": "",
                "issue": "",
                "pages": "",
                "ISSN": "",
                "publisher": "",
                "language": "",
                "shortTitle": "",
            })
        if item_type == "book":
            base.update({
                "publisher": "",
                "place": "",
                "ISBN": "",
                "numPages": "",
                "edition": "",
                "volume": "",
                "ISSN": "",
                "language": "",
                "shortTitle": "",
            })
        if item_type == "bookSection":
            base.update({
                "bookTitle": "",
                "series": "",
                "seriesNumber": "",
                "publisher": "",
                "place": "",
                "ISBN": "",
                "pages": "",
                "edition": "",
                "volume": "",
                "ISSN": "",
                "language": "",
                "shortTitle": "",
            })
        return base

    def addto_collection(self, collection_key, items, **kwargs):
        return _FakeResponse(204)

    def deletefrom_collection(self, collection_key, item, **kwargs):
        return _FakeResponse(204)

    def everything(self, method, *args, **kwargs):
        if callable(method):
            return method(*args, **kwargs)
        return method

    def collection_items(self, key, **kwargs):
        return [it for it in self._items
                if key in it.get("data", {}).get("collections", [])]

    def collection_items_top(self, key, **kwargs):
        return [it for it in self.collection_items(key, **kwargs)
                if not it.get("data", {}).get("parentItem")]

    def file(self, key, **kwargs):
        return b""

    def dump(self, key, filename=None, path=None):
        """Create a dummy file so code that checks os.path.exists passes."""
        if path and filename:
            import os
            filepath = os.path.join(path, filename)
            with open(filepath, "wb") as f:
                f.write(b"%PDF-1.4 fake")
        return None

    def num_collectionitems(self, key):
        return len(self.collection_items(key))

    def attachment_both(self, pairs, parentid=None):
        self.attached.append((list(pairs), parentid))
        return {"success": [{"key": "ATT00001"}], "unchanged": [], "failure": []}

    def upload_attachments(self, attachments, parentid=None, basedir=None):
        self.uploaded.append((list(attachments), parentid))
        return {"success": [{"key": "ATT00001"}], "unchanged": [], "failure": []}

    def item_types(self):
        return [{"itemType": "journalArticle", "localized": "Journal Article"}]

    def item_type_fields(self, item_type):
        return [{"field": "title"}, {"field": "date"}, {"field": "abstractNote"}]

    def item_creator_types(self, item_type):
        return [{"creatorType": "author", "localized": "Author"}]


class FakeLocalZotero(FakeZotero):
    """A FakeZotero that behaves like a client talking to the local API.

    The local API has no /items/new, so pyzotero raises CallDoesNotExistError
    from item_template() — and, transitively, from attachment_both(). Writes
    go through _write(), which is what attaches the server-id and key headers.
    """

    local = True
    endpoint = "http://localhost:23119/api"

    def __init__(self, write_status=204):
        super().__init__()
        self.library_id = "0"
        self.library_type = "users"
        self.server_id = "test-server-id"
        self.local_api_key = "test-key"
        self.writes = []
        self.authorized = []
        self._write_status = write_status

    def item_template(self, item_type, linkmode=None):
        raise CallDoesNotExistError(
            "The local Zotero API doesn't implement the /items/new template endpoint"
        )

    def attachment_both(self, pairs, parentid=None):
        # Fails transitively through item_template, exactly as pyzotero does.
        return self.item_template("attachment", "imported_file")

    def _write(self, method, url, **kwargs):
        self.writes.append((method, url, kwargs))
        return _FakeResponse(self._write_status)

    def authorize_local(self, app_name):
        self.authorized.append(app_name)
        return {"key": "granted-key", "remember": True}


class _FakeResponse:
    """Minimal httpx.Response stub."""

    def __init__(self, status_code, text=""):
        self.status_code = status_code
        self.text = text

    @property
    def is_success(self):
        return 200 <= self.status_code < 300


class _FakeCrossrefResponse:
    """Minimal requests.Response stub for the CrossRef API."""

    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


# CrossRef's real default page size. The fake honors it so that dropping the
# explicit `rows` param from a batched request fails the suite the same way it
# failed in production: the first 20 DOIs resolve and the rest look absent.
CROSSREF_DEFAULT_ROWS = 20


def fake_crossref_get(message_for):
    """Build a ``requests.get`` replacement serving both CrossRef shapes.

    ``message_for(doi)`` returns the ``/works`` message dict for a DOI, or
    None if CrossRef doesn't have it. Dispatches on the URL: ``/works/<doi>``
    is the single-DOI endpoint, bare ``/works`` is the batched
    ``filter=doi:...`` query, whose response is paged by ``rows`` exactly as
    the real API pages it.
    """
    def _get(url, params=None, **_kwargs):
        params = params or {}

        if "/works/" in url:
            doi = url.split("/works/", 1)[1]
            msg = message_for(doi)
            if msg is None:
                return _FakeCrossrefResponse(404)
            return _FakeCrossrefResponse(200, {"status": "ok", "message": msg})

        dois = [tok[4:] for tok in (params.get("filter") or "").split(",")
                if tok.startswith("doi:")]
        found = [msg for msg in (message_for(d) for d in dois) if msg is not None]
        rows = int(params.get("rows", CROSSREF_DEFAULT_ROWS))
        return _FakeCrossrefResponse(200, {
            "status": "ok",
            "message": {"total-results": len(found), "items": found[:rows]},
        })

    return _get


@pytest.fixture
def dummy_ctx():
    return DummyContext()


@pytest.fixture
def fake_zot():
    return FakeZotero()


@pytest.fixture
def fake_local_zot():
    return FakeLocalZotero()


def extracted_doc(text, *, page_count=1, source="pdf", truncated=False):
    """Build an :class:`~zotero_mcp.extract.ExtractedDoc` for stubbing the
    parser seam (``LocalZoteroReader._extract_doc_from_file``).

    Tests that stub extraction are usually about attachment *selection*, so
    they only care about the text; the page fields carry harmless defaults.
    """
    from zotero_mcp.extract import ExtractedDoc

    return ExtractedDoc(
        text=text,
        pages=(text,),
        page_numbers=(0,),
        page_count=page_count,
        source=source,
        truncated=truncated,
    )


@pytest.fixture(autouse=True)
def _api_read_backend_unless_chosen(monkeypatch):
    """Pin the API read backend unless the environment already picks one.

    SQLite is the default read backend in local mode. Unit tests fake local
    mode against fake clients, and without this they would read the
    developer's real zotero.sqlite. Tests that want SQLite set
    ZOTERO_BACKEND / ZOTERO_SEARCH_BACKEND or patch get_search_backend.
    """
    if not os.environ.get("ZOTERO_BACKEND") and not os.environ.get("ZOTERO_SEARCH_BACKEND"):
        monkeypatch.setenv("ZOTERO_BACKEND", "api")



@pytest.fixture(autouse=True)
def _isolated_update_lock(tmp_path, monkeypatch):
    """Keep update_database() off the user's real update lock.

    It lives under ~/.config/zotero-mcp. Shared, a second test run (or a
    real update-db) holding it made the indexing tests skip their work and
    fail at random.
    """
    try:
        from zotero_mcp import semantic_search
    except ImportError:  # no [semantic] extra: nothing here takes the lock
        return
    monkeypatch.setattr(
        semantic_search, "_update_lock_path", lambda: tmp_path / "update.lock"
    )


@pytest.fixture(autouse=True)
def _chromadb_in_process(monkeypatch):
    """Keep ChromaDB in the test process unless a test asks for the worker.

    Running the server lifespan switches the whole process to worker-backed
    clients; without this a test that ran it would silently move every later
    test's ChromaDB calls into worker processes.
    """
    from zotero_mcp import chroma_worker

    monkeypatch.setattr(chroma_worker, "_enabled", False)
    monkeypatch.setattr(chroma_worker, "_shared", {})
    yield
    chroma_worker.stop_all()


@pytest.fixture(autouse=True)
def _release_chromadb_clients():
    """Close the files of every ChromaDB client a test opened.

    ChromaDB caches one client per index path for the life of the process, and
    each holds its SQLite and HNSW files open. A suite that builds hundreds of
    temp indexes then runs out of file handles on Windows (512 by default).
    Only when chromadb is already loaded, so other tests pay nothing.
    """
    yield
    if "chromadb" in sys.modules:
        from zotero_mcp.chroma_client import release_chroma_clients

        release_chroma_clients()
