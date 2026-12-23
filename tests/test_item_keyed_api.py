"""The API paths write the item-keyed shape (#826).

Over the Zotero API (web, or the local API) every file the attachment
priority selects becomes an attachment record under its own key, standalone
files included, in full scans and in incremental runs. Text comes from the
attachment's fulltext endpoint, and only for an attachment whose record is not
already current.

A real ChromaDB index in a temp directory, an embedding function that records
what it embeds, and a fake Zotero API client that counts its calls. HOME,
Path.home and the config path all point into tmp_path.
"""

import importlib.util
import json
import sys
import traceback
from pathlib import Path

import pytest

if sys.version_info >= (3, 14):
    pytest.skip(
        "chromadb currently relies on pydantic v1 paths that are incompatible with Python 3.14+",
        allow_module_level=True,
    )

if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb not installed", allow_module_level=True)

from chromadb import EmbeddingFunction  # noqa: E402
from pyzotero.zotero_errors import ResourceNotFoundError  # noqa: E402

from zotero_mcp import semantic_search  # noqa: E402
from zotero_mcp.chroma_client import ChromaClient  # noqa: E402

NAME = "item_keyed_api"
DATE = "2024-01-01T00:00:00Z"
TEXT = " ".join(f"Body sentence {i} of the paper." for i in range(100))


class RecordingEF(EmbeddingFunction):
    def __init__(self):
        self.embedded: list[str] = []

    def __call__(self, input):
        self.embedded.extend(input)
        return [[1.0, 0.0] for _ in input]

    def truncate(self, text, max_tokens):
        return text


class RecordingClient(ChromaClient):
    def _create_embedding_function(self):
        return RecordingEF()

    @property
    def embedded(self):
        return self.embedding_function.embedded


def paper(key, date=DATE, version=1):
    return {
        "key": key,
        "version": version,
        "data": {
            "key": key,
            "itemType": "journalArticle",
            "title": f"Paper {key}",
            "abstractNote": "An abstract.",
            "creators": [{"creatorType": "author", "firstName": "A", "lastName": "Author"}],
            "dateAdded": DATE,
            "dateModified": date,
        },
    }


def attachment(
    key,
    parent=None,
    ctype="application/pdf",
    filename=None,
    md5=None,
    mtime="100",
    date=DATE,
    version=1,
    deleted=False,
    link_mode="imported_file",
):
    data = {
        "key": key,
        "itemType": "attachment",
        "title": filename or key,
        "contentType": ctype,
        "filename": filename or (f"{key}.pdf" if ctype == "application/pdf" else f"{key}.html"),
        "linkMode": link_mode,
        "md5": md5 or f"md5{key}",
        "mtime": mtime,
        "dateModified": date,
    }
    if parent:
        data["parentItem"] = parent
    if deleted:
        data["deleted"] = 1
    return {"key": key, "version": version, "data": data}


class FakeZotero:
    """A library that counts the calls made to it."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.texts: dict[str, str] = {}
        self.version = 5
        self.calls: list[tuple] = []
        # Whether item_versions() still lists trashed items.
        self.trashed_in_versions = False

    def put(self, *rows, version=None):
        version = version or self.version
        for row in rows:
            row["version"] = version
            self.rows[row["key"]] = row
        self.version = max(self.version, version)

    def live(self):
        return [r for r in self.rows.values() if not r["data"].get("deleted")]

    def items(self, start=0, limit=100, **kwargs):
        self.calls.append(("items", kwargs.get("itemType")))
        rows = self.live()
        if kwargs.get("itemType") == "attachment":
            rows = [r for r in rows if r["data"]["itemType"] == "attachment"]
        return rows[start : start + limit]

    def top(self, start=0, limit=100, **kwargs):
        """Top-level items only, as the API lists them: children are left out."""
        self.calls.append(("top", None))
        rows = [r for r in self.live() if not r["data"].get("parentItem")]
        return rows[start : start + limit]

    def item(self, key):
        self.calls.append(("item", key))
        return self.rows[key]

    def children(self, key, start=0, limit=25, **kwargs):
        self.calls.append(("children", key))
        kids = [r for r in self.live() if r["data"].get("parentItem") == key]
        return kids[int(start) : int(start) + int(limit)]

    def fulltext_item(self, key):
        self.calls.append(("fulltext_item", key))
        if key not in self.texts:
            raise ResourceNotFoundError("no text")
        return {"content": self.texts[key]}

    def item_versions(self, since=None, **kwargs):
        self.calls.append(("item_versions", since))
        rows = self.rows.values() if self.trashed_in_versions else self.live()
        return {r["key"]: r["version"] for r in rows if since is None or r["version"] > since}

    def last_modified_version(self, **kwargs):
        return self.version

    def fulltext_keys(self):
        return [c[1] for c in self.calls if c[0] == "fulltext_item"]


@pytest.fixture()
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: False)
    config_path = tmp_path / "config.json"

    def write_config(priority=None):
        extraction = {"attachment_priority": priority} if priority else {}
        config_path.write_text(
            json.dumps(
                {
                    "semantic_search": {
                        "index_schema_version": semantic_search._INDEX_SCHEMA_VERSION,
                        "chunking": {"enabled": True, "chunk_size": 400, "overlap": 50, "max_chunks_per_item": 5},
                        "extraction": extraction,
                    }
                }
            )
        )

    write_config()
    persist = str(tmp_path / "chroma")

    class Env:
        zot = FakeZotero()
        config = str(config_path)
        set_priority = staticmethod(write_config)

        def search(self):
            monkeypatch.setattr(semantic_search, "get_zotero_client", lambda: self.zot)
            client = RecordingClient(collection_name=NAME, persist_directory=persist)
            return semantic_search.ZoteroSemanticSearch(chroma_client=client, config_path=str(config_path))

        def forget_sync_version(self):
            """The next run is a full scan again."""
            config = json.loads(Path(self.config).read_text())
            for key in ("last_sync_version", "last_sync_versions"):
                config["semantic_search"].pop(key, None)
            Path(self.config).write_text(json.dumps(config))

        def update(self, **kwargs):
            search = self.search()
            self.zot.calls.clear()
            stats = search.update_database(**kwargs)
            assert stats.get("error") is None, stats
            self.last = search
            return search, stats

    return Env()


def ids(search, name=NAME):
    try:
        return set(search.chroma_client.client.get_collection(name).get(include=[])["ids"])
    except Exception:  # no such collection: the index has no separate passages
        return set()


def all_ids(search):
    return ids(search) | ids(search, f"{NAME}_passages")


def records(search):
    """Record ids that are not passages."""
    return {i for i in all_ids(search) if "#" not in i}


def meta(search, doc_id):
    return search.chroma_client.get_document_metadata(doc_id)


def library(env, *rows, **texts):
    env.zot.put(*rows)
    env.zot.texts.update(texts)


# --- selection ----------------------------------------------------------------


def test_every_selected_pdf_is_an_attachment_record_and_the_snapshot_is_skipped(env):
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0001"),
        attachment("SNAPSHOT", "ITEM0001", ctype="text/html"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
        SNAPSHOT=TEXT,
    )

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA", "PDFBBBBB"}
    assert sorted(env.zot.fulltext_keys()) == ["PDFAAAAA", "PDFBBBBB"]
    assert meta(search, "PDFAAAAA")["file_stamp"] == "api:md5PDFAAAAA:100"
    assert "file_stamp" not in meta(search, "ITEM0001")


def test_an_automatic_run_leaves_an_items_other_files_for_the_first_explicit_run(env):
    """Before #826 one file per item was indexed: the others are new across the library."""
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0001"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
    )

    search, stats = env.update(automatic=True)

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert env.zot.fulltext_keys() == ["PDFAAAAA"]
    assert stats["extra_files_held"] == 1

    env.forget_sync_version()
    search, stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA", "PDFBBBBB"}
    assert env.zot.fulltext_keys() == ["PDFBBBBB"]
    assert "extra_files_held" not in stats


def test_the_files_an_automatic_run_holds_are_recorded_for_db_status_until_an_explicit_run(env):
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0001"),
        attachment("LONEPDF1"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
        LONEPDF1=TEXT,
    )

    search, _stats = env.update(automatic=True)

    waiting = json.loads(Path(env.config).read_text())["semantic_search"]["update_config"]["files_held"]
    assert waiting == {"0": {"extra": 1, "standalone": 1}}

    env.forget_sync_version()
    env.update()

    assert json.loads(Path(env.config).read_text())["semantic_search"]["update_config"]["files_held"] == {}


def test_an_automatic_run_embeds_the_file_017_would_have_read_not_the_first_by_key(env):
    """Zotero lists the main PDF first; the supplement merely sorts first by key."""
    library(
        env,
        paper("ITEM0001"),
        attachment("ZMAINPDF", "ITEM0001"),
        attachment("ASUPPLEM", "ITEM0001"),
        ZMAINPDF=TEXT,
        ASUPPLEM=TEXT,
    )

    search, stats = env.update(automatic=True)

    assert records(search) == {"ITEM0001", "ZMAINPDF"}
    assert env.zot.fulltext_keys() == ["ZMAINPDF"]
    assert stats["extra_files_held"] == 1

    env.forget_sync_version()
    search, stats = env.update()

    assert records(search) == {"ITEM0001", "ZMAINPDF", "ASUPPLEM"}
    assert "extra_files_held" not in stats


def test_an_automatic_run_holds_a_new_sibling_of_an_indexed_file_whichever_sorts_first(env):
    library(env, paper("ITEM0001"), attachment("ZMAINPDF", "ITEM0001"), ZMAINPDF=TEXT)
    env.update(automatic=True)
    library(env, attachment("AEARLIER", "ITEM0001"), AEARLIER=TEXT)
    env.forget_sync_version()

    search, stats = env.update(automatic=True)

    assert records(search) == {"ITEM0001", "ZMAINPDF"}
    assert "AEARLIER" not in env.zot.fulltext_keys()
    assert stats["extra_files_held"] == 1

    env.forget_sync_version()
    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "ZMAINPDF", "AEARLIER"}


def test_an_automatic_run_does_not_read_a_snapshot_or_text_file_before_the_first_explicit_run(env):
    """0.17 read only PDFs over the API."""
    env.set_priority(["html", "pdf", "other"])
    library(
        env,
        paper("ITEM0001"),
        attachment("SNAPSHOT", "ITEM0001", ctype="text/html"),
        paper("ITEM0002"),
        attachment("NOTESTXT", "ITEM0002", ctype="text/plain", filename="notes.txt"),
        SNAPSHOT=TEXT,
        NOTESTXT=TEXT,
    )

    search, stats = env.update(automatic=True)

    assert env.zot.fulltext_keys() == []
    assert records(search) <= {"ITEM0001", "ITEM0002"}
    assert stats["extra_files_held"] == 2

    env.forget_sync_version()
    search, _stats = env.update()

    assert {"SNAPSHOT", "NOTESTXT"} <= records(search)


def test_a_snapshot_is_indexed_when_the_priority_prefers_html(env):
    env.set_priority(["html", "pdf", "other"])
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("SNAPSHOT", "ITEM0001", ctype="text/html"),
        PDFAAAAA=TEXT,
        SNAPSHOT=TEXT,
    )

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "SNAPSHOT"}


def test_an_attachment_without_text_gets_no_record_and_is_asked_again_by_a_full_scan(env):
    """Zotero extracts text after the file arrives, with the stamp unchanged: no failure marker."""
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"))
    search, _stats = env.update()
    assert env.zot.fulltext_keys() == ["PDFAAAAA"]
    assert records(search) == {"ITEM0001"}
    env.zot.texts["PDFAAAAA"] = TEXT
    env.forget_sync_version()

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}


# --- standalone attachments -------------------------------------------------------


def test_a_standalone_pdf_is_indexed_in_a_full_scan(env):
    library(env, paper("ITEM0001"), attachment("LONEPDF1"), LONEPDF1=TEXT)

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "LONEPDF1"}
    assert meta(search, "LONEPDF1")["file_stamp"] == "api:md5LONEPDF1:100"


def test_a_standalone_pdf_is_indexed_by_an_incremental_run(env):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(attachment("LONEPDF1"), version=6)
    env.zot.texts["LONEPDF1"] = TEXT

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "LONEPDF1"}
    assert env.zot.fulltext_keys() == ["LONEPDF1"]


def test_a_full_scan_keeps_standalone_records_and_deletes_a_trashed_one(env):
    library(env, paper("ITEM0001"), attachment("LONEPDF1"), attachment("LONEPDF2"), LONEPDF1=TEXT, LONEPDF2=TEXT)
    env.update()
    env.zot.rows["LONEPDF2"]["data"]["deleted"] = 1
    env.forget_sync_version()

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "LONEPDF1"}
    assert not any(i.startswith("LONEPDF2") for i in all_ids(search))


def test_one_librarys_explicit_run_does_not_release_anothers_held_files(env, monkeypatch):
    search = env.search()
    search._automatic_run = True
    search.update_config["standalone_files_indexed"] = {"0": True}

    monkeypatch.setattr(search, "_active_library_key", lambda: "0")
    assert search._standalone_files_wait() is False
    monkeypatch.setattr(search, "_active_library_key", lambda: "7")
    assert search._standalone_files_wait() is True

    search._mark_standalone_files_indexed()

    assert search.update_config["standalone_files_indexed"] == {"0": True, "7": True}


def test_the_old_single_flag_is_not_trusted_for_any_library(env):
    search = env.search()
    search._automatic_run = True
    search.update_config["standalone_files_indexed"] = True

    assert search._standalone_files_wait() is True
    search._mark_standalone_files_indexed()
    assert search.update_config["standalone_files_indexed"] == {"0": True}


def test_a_full_scan_keeps_the_records_of_items_its_paging_skipped(env, monkeypatch):
    """An edit during the scan shifts the offsets and a page misses items; item_versions() still lists them (review of #842)."""
    library(
        env,
        paper("ITEM0001"),
        paper("ITEM0002"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0002"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
    )
    env.update()
    assert records(env.last) == {"ITEM0001", "ITEM0002", "PDFAAAAA", "PDFBBBBB"}
    env.forget_sync_version()
    original = env.zot.items
    skipped = {"ITEM0002", "PDFBBBBB"}
    monkeypatch.setattr(
        env.zot, "items", lambda **kw: [r for r in original(**kw) if r["key"] not in skipped]
    )

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "ITEM0002", "PDFAAAAA", "PDFBBBBB"}
    assert any(i.startswith("PDFBBBBB#") for i in all_ids(search))


# --- incremental runs ---------------------------------------------------------------


def test_a_new_pdf_on_an_existing_item_embeds_only_that_file(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    env.update()
    env.zot.put(attachment("PDFBBBBB", "ITEM0001"), version=6)
    env.zot.texts["PDFBBBBB"] = TEXT + " extra"

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA", "PDFBBBBB"}
    assert env.zot.fulltext_keys() == ["PDFBBBBB"]


def test_a_replaced_pdf_is_embedded_again(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001", md5="newmd5", mtime="200", date="2024-02-01T00:00:00Z"), version=6)
    env.zot.texts["PDFAAAAA"] = "Replacement text " + TEXT

    search, _stats = env.update()

    assert meta(search, "PDFAAAAA")["file_stamp"] == "api:newmd5:200"
    assert env.zot.fulltext_keys() == ["PDFAAAAA"]
    stored = search.chroma_client.client.get_collection(NAME).get(ids=["PDFAAAAA"])["documents"][0]
    assert stored.startswith("Replacement text")


def test_an_outranking_pdf_removes_the_snapshot_records(env):
    library(env, paper("ITEM0001"), attachment("SNAPSHOT", "ITEM0001", ctype="text/html"), SNAPSHOT=TEXT)
    search, _stats = env.update()
    assert records(search) == {"ITEM0001", "SNAPSHOT"}
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    env.zot.texts["PDFAAAAA"] = TEXT
    env.forget_sync_version()

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert not any(i.startswith("SNAPSHOT") for i in all_ids(search))


def test_a_trashed_attachment_loses_its_records(env):
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0001"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
    )
    env.update()
    # Trashed, but still listed by item_versions(since=...) and fetchable.
    env.zot.rows["PDFBBBBB"]["data"]["deleted"] = 1
    env.zot.rows["PDFBBBBB"]["version"] = 6
    env.zot.version = 6
    env.zot.trashed_in_versions = True

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert not any(i.startswith("PDFBBBBB") for i in all_ids(search))


def test_an_attachment_moved_between_parents_writes_nothing_when_the_records_are_current(env):
    library(
        env,
        paper("ITEM0001"),
        paper("ITEM0002"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFXXXXX", "ITEM0002"),
        PDFAAAAA=TEXT,
        PDFXXXXX=TEXT,
    )
    search, _stats = env.update()
    before = records(search)
    env.zot.put(attachment("PDFAAAAA", "ITEM0002"), version=6)

    search, _stats = env.update()

    # A changed PDF makes its parent be looked at again (an incremental sync
    # loses no change); both of ITEM0002's files are indexed and both records
    # are current, so nothing is embedded and no text is read.
    assert records(search) == before
    assert search.chroma_client.embedded == []
    assert env.zot.fulltext_keys() == []


def test_a_files_text_is_cut_to_what_its_records_can_use(env, monkeypatch):
    """A scan holds each file's text until it is written; the part no record reads is dropped."""
    seen = []
    real = semantic_search.ZoteroSemanticSearch._build_item_records

    def spy(self, item, **kwargs):
        if item.get("unit"):
            seen.append((len(item.get("text") or ""), self._fulltext_char_cap()))
        return real(self, item, **kwargs)

    monkeypatch.setattr(semantic_search.ZoteroSemanticSearch, "_build_item_records", spy)
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA="A sentence of the body. " * 40000)

    env.update()

    # (The text is parked on disk between steps, so a unit may show none.)
    assert seen and all(length <= cap for length, cap in seen)
    assert any(length == cap for length, cap in seen)


def test_a_top_level_listing_still_purges_records_of_child_notes_and_annotations(env):
    """A listing of top-level items never shows children, so their stale records are typed by asking (#604)."""
    note = {"key": "NOTE0001", "version": 1, "data": {"key": "NOTE0001", "itemType": "note", "note": "x", "parentItem": "ITEM0001", "dateModified": DATE}}
    ann = {"key": "ANNO0001", "version": 1, "data": {"key": "ANNO0001", "itemType": "annotation", "parentItem": "PDFAAAAA", "dateModified": DATE}}
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), note, ann, PDFAAAAA=TEXT)
    env.update()
    search = env.search()
    _legacy_record(search, "NOTE0001")
    _legacy_record(search, "ANNO0001")
    env.forget_sync_version()

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert not {"NOTE0001", "ANNO0001"} & set(all_ids(search))
    assert [c for c in env.zot.calls if c[0] == "top"]


def test_unchanged_files_cost_no_fulltext_requests(env):
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("LONEPDF1"),
        PDFAAAAA=TEXT,
        LONEPDF1=TEXT,
    )
    env.update()
    env.forget_sync_version()

    search, _stats = env.update()

    assert env.zot.fulltext_keys() == []
    assert search.chroma_client.embedded == []


# --- legacy records ---------------------------------------------------------------------


def _legacy_record(search, key, date=DATE):
    search.chroma_client.upsert_documents(
        ["Paper with its text"],
        [{"item_key": key, "title": "Paper", "group_id": 0, "date_modified": date, "has_fulltext": True}],
        [key],
    )


def test_an_unchanged_legacy_item_writes_nothing(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_record(search, "ITEM0001")

    search, _stats = env.update()

    assert env.zot.fulltext_keys() == []
    assert search.chroma_client.embedded == []
    assert records(search) == {"ITEM0001"}
    assert "title" in meta(search, "ITEM0001")


def test_a_legacy_item_lacking_only_passages_gets_them_under_its_attachment(env):
    """Chunking turned on over an untouched 0.17 index pays for the passages and nothing else (review of #839)."""
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_record(search, "ITEM0001")
    before = dict(meta(search, "ITEM0001"))
    # The sync version 0.17 left behind: the run is incremental, and fills gaps.
    search._save_update_config(last_sync_version=env.zot.version)

    search, _stats = env.update()

    passages = {i for i in all_ids(search) if "#" in i}
    assert passages and all(i.startswith("PDFAAAAA#") for i in passages)
    # Only passages were embedded: no article, bibliographic or attachment record.
    assert len(search.chroma_client.embedded) == len(passages)
    assert records(search) == {"ITEM0001"}
    assert meta(search, "ITEM0001") == {**before, "rekeyed_to": "PDFAAAAA"}

    # Neither the next run nor a full one has anything left to embed.
    for forget in (False, True):
        if forget:
            env.forget_sync_version()
        again, _stats = env.update()
        assert again.chroma_client.embedded == []
        assert {i for i in all_ids(again) if "#" in i} == passages
        assert records(again) == {"ITEM0001"}


def test_a_legacy_item_lacking_passages_gets_them_from_the_file_017_indexed_not_the_first_by_key(env):
    """0.17.1 read the first PDF with text in listing order; a supplement may sort before the main PDF by key."""
    library(
        env,
        paper("ITEM0001"),
        attachment("ZMAINPDF", "ITEM0001"),
        attachment("ASUPPLMT", "ITEM0001"),
        ZMAINPDF=TEXT,
        ASUPPLMT=TEXT,
    )
    search = env.search()
    _legacy_record(search, "ITEM0001")
    search._save_update_config(last_sync_version=env.zot.version)

    # An automatic run leaves the whole library's passage gaps to an explicit one.
    search, _stats = env.update(automatic=True)
    assert search.chroma_client.embedded == []

    for forget in (False, True):
        if forget:
            env.forget_sync_version()
        search, _stats = env.update()
        passages = {i for i in all_ids(search) if "#" in i}
        assert passages and all(i.startswith("ZMAINPDF#") for i in passages)
        # The item's other file is not indexed: an untouched legacy item keeps what 0.17 had.
        assert not any(i.startswith("ASUPPLMT") for i in all_ids(search))
        assert "ASUPPLMT" not in env.zot.fulltext_keys()


@pytest.mark.parametrize("mark_landed", [True, False], ids=["marked", "run-stopped-before-the-mark"])
@pytest.mark.parametrize("forget", [False, True], ids=["incremental", "full-scan"])
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_passages_filled_under_an_attachment_never_cost_an_attachment_record(automatic, forget, mark_landed, env):
    """The passages-only fill leaves its attachment without a record of its own, as migrate-index does (review of #839, item 3)."""
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_record(search, "ITEM0001")
    search._save_update_config(last_sync_version=env.zot.version)
    search, _stats = env.update()
    passages = {i for i in all_ids(search) if "#" in i}
    assert passages and records(search) == {"ITEM0001"}
    if not mark_landed:
        # The run died after the passages were stored and before the legacy record was marked.
        collection = search.chroma_client.client.get_collection(NAME)
        stored = collection.get(ids=["ITEM0001"], include=["documents", "embeddings", "metadatas"])
        unmarked = {k: v for k, v in stored["metadatas"][0].items() if k != "rekeyed_to"}
        collection.upsert(
            ids=["ITEM0001"], metadatas=[unmarked], documents=stored["documents"], embeddings=stored["embeddings"]
        )
    if forget:
        env.forget_sync_version()

    again, _stats = env.update(automatic=automatic)

    assert again.chroma_client.embedded == []
    assert {i for i in all_ids(again) if "#" in i} == passages
    assert records(again) == {"ITEM0001"}
    assert meta(again, "ITEM0001").get("rekeyed_to") == "PDFAAAAA"


def test_a_changed_legacy_item_is_rewritten_in_the_new_shape(env):
    library(env, paper("ITEM0001", date="2024-03-01T00:00:00Z"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_record(search, "ITEM0001")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert "title" not in meta(search, "ITEM0001")


# --- file stamps ----------------------------------------------------------------------------


class LocalFiles:
    """The part of LocalZoteroReader the API paths use to find a file on this machine."""

    def __init__(self, files):
        self.files = files

    def resolve_attachment_file(self, key):
        return self.files.get(key)

    def close(self):
        pass


def test_a_file_on_this_machine_gets_the_local_stamp(env, monkeypatch, tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"pdf bytes")
    stat = pdf.stat()
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    monkeypatch.setattr(semantic_search, "LocalZoteroReader", lambda *a, **kw: LocalFiles({"PDFAAAAA": pdf}))
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)

    search, _stats = env.update()

    stored = meta(search, "PDFAAAAA")
    assert stored["file_stamp"] == f"{stat.st_mtime_ns}:{stat.st_size}"
    assert stored["file_hash"]


class CountingFiles:
    """LocalFiles that counts attachment queries, like the real reader's one-query map."""

    def __init__(self, files):
        self.files = files
        self.queries = 0
        self.single_lookups = 0

    def get_attachment_files(self):
        self.queries += 1
        return {key: (f"storage:{path.name}", "application/pdf") for key, path in self.files.items()}

    def resolve_attachment_file(self, key, row=None):
        if row is None:
            self.single_lookups += 1
            self.queries += 1
        return self.files.get(key)

    def close(self):
        pass


def test_a_full_local_update_asks_for_the_attachments_once(env, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pdfs = {}
    for n in range(3):
        pdf = tmp_path / f"{n}.pdf"
        pdf.write_bytes(b"pdf bytes %d" % n)
        pdfs[f"PDFAAAA{n}"] = pdf
    readers = []

    def make_reader(*a, **kw):
        readers.append(CountingFiles(pdfs))
        return readers[-1]

    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    monkeypatch.setattr(semantic_search, "LocalZoteroReader", make_reader)
    rows = [paper("ITEM0001")] + [attachment(key, "ITEM0001") for key in pdfs]
    library(env, *rows, **{key: TEXT for key in pdfs})
    env.update()
    readers.clear()
    env.forget_sync_version()

    env.update()

    assert [(r.queries, r.single_lookups) for r in readers] == [(1, 0)]

    pdfs["PDFAAAA1"].write_bytes(b"a replacement, longer")
    env.forget_sync_version()
    env.zot.put(attachment("PDFAAAA1", "ITEM0001"), version=7)
    readers.clear()
    before = env.zot.fulltext_keys()

    env.update()

    assert readers[0].queries == 1
    assert env.zot.fulltext_keys()[len(before):] == ["PDFAAAA1"]


def test_a_replaced_local_file_is_embedded_again(env, monkeypatch, tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"pdf bytes")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    monkeypatch.setattr(semantic_search, "LocalZoteroReader", lambda *a, **kw: LocalFiles({"PDFAAAAA": pdf}))
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    env.update()
    pdf.write_bytes(b"replacement pdf bytes, longer")
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)

    search, _stats = env.update()

    assert env.zot.fulltext_keys() == ["PDFAAAAA"]
    assert meta(search, "PDFAAAAA")["file_stamp"].endswith(f":{pdf.stat().st_size}")


def test_web_mode_uses_the_api_stamp(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001", md5="abc", mtime="7"), PDFAAAAA=TEXT)

    search, _stats = env.update()

    assert meta(search, "PDFAAAAA")["file_stamp"] == "api:abc:7"


def test_a_stamp_of_the_other_kind_is_not_a_change_by_itself(env, monkeypatch, tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"pdf bytes")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    monkeypatch.setattr(semantic_search, "LocalZoteroReader", lambda *a, **kw: LocalFiles({"PDFAAAAA": pdf}))
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search, _stats = env.update()
    local_stamp = meta(search, "PDFAAAAA")["file_stamp"]
    # The same index seen from a machine without the file: an API stamp.
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: False)
    env.forget_sync_version()

    search, _stats = env.update()

    assert env.zot.fulltext_keys() == []
    assert meta(search, "PDFAAAAA")["file_stamp"] == local_stamp

    # Its own dateModified moved: now it is a change.
    env.zot.put(attachment("PDFAAAAA", "ITEM0001", date="2024-05-05T00:00:00Z"), version=6)

    search, _stats = env.update()

    assert env.zot.fulltext_keys() == ["PDFAAAAA"]
    assert meta(search, "PDFAAAAA")["file_stamp"] == "api:md5PDFAAAAA:100"


def test_unit_currency_across_stamp_kinds():
    unit = semantic_search._attachment_unit(
        "PDFAAAAA", "t", file_stamp="api:m:1", date_modified="2024-01-01T00:00:00Z", group_id=0
    )
    current = semantic_search.ZoteroSemanticSearch._unit_is_current
    same_day = {"item_key": "PDFAAAAA", "group_id": 0, "file_stamp": "5:9", "date_modified": "2024-01-01 00:00:00"}
    assert current(unit, same_day)
    assert not current(unit, {**same_day, "date_modified": "2024-02-01 00:00:00"})
    assert not current(unit, {**same_day, "date_modified": ""})
    # Two stamps of one kind that differ are a changed file.
    assert not current(unit, {**same_day, "file_stamp": "api:m:2"})
    assert not current({**unit, "file_stamp": "6:9"}, same_day)


def test_a_changed_attachment_counts_as_a_change_of_its_legacy_parent(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_record(search, "ITEM0001")
    # The parent is unchanged, but a file under it is new: only the child is listed since the watermark.
    env.zot.put(paper("ITEM0001"), version=5)
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    config = json.loads(Path(env.config).read_text())
    config["semantic_search"]["last_sync_version"] = 5
    Path(env.config).write_text(json.dumps(config))

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert "title" not in meta(search, "ITEM0001")


def _legacy_with_files(search, key="ITEM0001", attachment_keys="PDFAAAAA"):
    search.chroma_client.upsert_documents(
        ["Paper with its text"],
        [
            {
                "item_key": key, "title": "Paper", "group_id": 0, "date_modified": DATE,
                "has_fulltext": True, "attachment_keys": attachment_keys,
            }
        ],
        [key],
    )


def _only_children_changed_since(env, *rows):
    env.zot.put(paper("ITEM0001"), version=5)
    env.zot.put(*rows, version=6)
    config = json.loads(Path(env.config).read_text())
    config["semantic_search"]["last_sync_version"] = 5
    Path(env.config).write_text(json.dumps(config))


@pytest.mark.parametrize(
    "changed",
    [
        {"filename": "renamed.pdf"},
        {"title": "A new title for the file"},
        {"filename": "moved/by/zotmoov.pdf", "date": "2024-06-01T00:00:00Z"},
    ],
    ids=["renamed", "retitled", "moved"],
)
def test_a_renamed_attachment_does_not_re_embed_its_legacy_parent(env, changed):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_with_files(search)
    # Same md5 and mtime: the file's bytes are the same.
    row = attachment("PDFAAAAA", "ITEM0001", filename=changed.get("filename"), date=changed.get("date", DATE))
    if "title" in changed:
        row["data"]["title"] = changed["title"]
    _only_children_changed_since(env, row)

    search, _stats = env.update()

    assert search.chroma_client.embedded == []
    assert records(search) == {"ITEM0001"}
    assert "title" in meta(search, "ITEM0001")


def test_a_new_attachment_still_counts_against_a_legacy_parent_with_known_files(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_with_files(search)
    env.zot.texts["PDFBBBBB"] = TEXT + " more"
    _only_children_changed_since(env, attachment("PDFBBBBB", "ITEM0001"))

    search, _stats = env.update()

    assert records(search) >= {"ITEM0001", "PDFBBBBB"}
    assert "title" not in meta(search, "ITEM0001")


def test_a_trashed_attachment_still_counts_against_a_legacy_parent(env):
    library(env, paper("ITEM0001"), attachment("PDFAAAAA", "ITEM0001"), PDFAAAAA=TEXT)
    search = env.search()
    _legacy_with_files(search)
    env.zot.put(paper("ITEM0001"), version=5)
    env.zot.rows["PDFAAAAA"]["data"]["deleted"] = 1
    env.zot.rows["PDFAAAAA"]["version"] = 6
    env.zot.version = 6
    env.zot.trashed_in_versions = True
    config = json.loads(Path(env.config).read_text())
    config["semantic_search"]["last_sync_version"] = 5
    Path(env.config).write_text(json.dumps(config))

    search, _stats = env.update()

    assert "title" not in meta(search, "ITEM0001")


def test_a_trashed_standalone_attachment_is_removed_by_an_incremental_run(env):
    library(env, paper("ITEM0001"), attachment("LONEPDF1"), LONEPDF1=TEXT)
    search, _stats = env.update()
    assert "LONEPDF1" in records(search)
    env.zot.rows["LONEPDF1"]["data"]["deleted"] = 1
    env.zot.rows["LONEPDF1"]["version"] = 6
    env.zot.version = 6
    env.zot.trashed_in_versions = True

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert not any(i.startswith("LONEPDF1") for i in all_ids(search))


def _watermark(env):
    return env.search()._load_last_sync_version()


def _fail_once_then_recover(env, monkeypatch, name, only=None):
    """Make ``env.zot.<name>`` raise a non-404 error (for ``only``, if given) until the returned flag is cleared."""
    original = getattr(env.zot, name)
    broken = {"on": True}

    def flaky(*args, **kwargs):
        if broken["on"] and (only is None or args[0] == only):
            raise RuntimeError("503 service unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(env.zot, name, flaky)
    return broken


def test_a_failed_fulltext_request_holds_back_the_sync_version_and_is_retried(env, monkeypatch):
    library(env, paper("ITEM0001"))
    env.update()
    assert _watermark(env) == 5
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    env.zot.texts["PDFAAAAA"] = TEXT
    broken = _fail_once_then_recover(env, monkeypatch, "fulltext_item")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert _watermark(env) == 5

    broken["on"] = False
    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert _watermark(env) == 6


def test_a_failed_children_request_holds_back_the_sync_version_and_is_retried(env, monkeypatch):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    env.zot.texts["PDFAAAAA"] = TEXT
    broken = _fail_once_then_recover(env, monkeypatch, "children")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert _watermark(env) == 5

    broken["on"] = False
    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert _watermark(env) == 6


def test_a_failed_parent_request_holds_back_the_sync_version_and_is_retried(env, monkeypatch):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    env.zot.texts["PDFAAAAA"] = TEXT
    broken = _fail_once_then_recover(env, monkeypatch, "item", only="ITEM0001")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert _watermark(env) == 5

    broken["on"] = False
    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}
    assert _watermark(env) == 6


def test_a_failed_item_request_holds_back_the_sync_version_and_is_retried(env, monkeypatch):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(paper("ITEM0002"), version=6)
    broken = _fail_once_then_recover(env, monkeypatch, "item", only="ITEM0002")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert _watermark(env) == 5

    broken["on"] = False
    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "ITEM0002"}
    assert _watermark(env) == 6
    assert "fetch_failures" not in json.loads(Path(env.config).read_text())["semantic_search"] or not json.loads(
        Path(env.config).read_text()
    )["semantic_search"]["fetch_failures"]


def test_a_request_that_keeps_failing_is_given_up_on_after_three_runs(env, monkeypatch, caplog):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(paper("ITEM0002"), version=6)
    _fail_once_then_recover(env, monkeypatch, "item", only="ITEM0002")

    with caplog.at_level("WARNING"):
        env.update()
        assert _watermark(env) == 5
        env.update()
        assert _watermark(env) == 5
        assert "Giving up" not in caplog.text
        env.update()

    assert _watermark(env) == 6
    assert "Giving up on ITEM0002" in caplog.text
    counts = json.loads(Path(env.config).read_text())["semantic_search"]["fetch_failures"]
    assert counts == {"0": {"ITEM0002": 3}}


def test_zoteros_no_text_answer_does_not_hold_back_the_sync_version(env):
    library(env, paper("ITEM0001"))
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)

    env.update()

    assert _watermark(env) == 6


def test_a_full_web_scan_purges_stale_note_and_annotation_records(env):
    """The deletion pass keeps what item_versions() lists, but notes and annotations are never indexed (#604)."""
    note = {"key": "NOTE0001", "version": 1, "data": {"key": "NOTE0001", "itemType": "note", "note": "x", "dateModified": DATE}}
    ann = {"key": "ANNO0001", "version": 1, "data": {"key": "ANNO0001", "itemType": "annotation", "dateModified": DATE}}
    library(env, paper("ITEM0001"), paper("ITEM0002"), paper("ITEM0003"), note, ann)
    search = env.search()
    _legacy_record(search, "NOTE0001")
    _legacy_record(search, "ANNO0001")

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "ITEM0002", "ITEM0003"}
    assert not {"NOTE0001", "ANNO0001"} & set(all_ids(search))


def test_a_clean_full_web_scan_reads_no_metadata_to_type_unlisted_records(env, monkeypatch):
    """An attachment's own record is accounted for by the scan, so it is not asked about (#604)."""
    library(
        env,
        paper("ITEM0001"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0001", ctype="text/html"),
        PDFAAAAA=TEXT,
    )
    env.update()
    env.forget_sync_version()
    asked: list[list[str]] = []
    original = RecordingClient.get_metadatas

    def spy(self, ids):
        if any(frame.name == "_type_unlisted_records" for frame in traceback.extract_stack()):
            asked.append(list(ids))
        return original(self, ids)

    monkeypatch.setattr(RecordingClient, "get_metadatas", spy)

    search, _stats = env.update()

    assert "PDFAAAAA" in records(search)
    assert asked == []


def test_a_parent_that_could_not_be_fetched_is_not_asked_for_again_for_its_changed_file(env, monkeypatch):
    library(
        env,
        paper("ITEM0001"),
        paper("ITEM0002"),
        attachment("PDFAAAAA", "ITEM0001"),
        attachment("PDFBBBBB", "ITEM0002"),
        PDFAAAAA=TEXT,
        PDFBBBBB=TEXT,
    )
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001", mtime="200"), attachment("PDFBBBBB", "ITEM0002", mtime="200"), version=6)
    original = env.zot.item

    def flaky(key):
        if key in ("ITEM0001", "ITEM0002"):
            env.zot.calls.append(("item", key))
            raise RuntimeError("503 service unavailable")
        return original(key)

    monkeypatch.setattr(env.zot, "item", flaky)
    original_items = env.zot.items

    def flaky_items(*args, **kwargs):
        if "ITEM0001" in str(kwargs.get("itemKey")):
            raise RuntimeError("503 service unavailable")
        return original_items(*args, **kwargs)

    monkeypatch.setattr(env.zot, "items", flaky_items)

    search, _stats = env.update()

    for parent in ("ITEM0001", "ITEM0002"):
        assert env.zot.calls.count(("item", parent)) == 1
    assert _watermark(env) == 5


def test_changed_files_read_their_parents_stored_metadata_in_one_request(env, monkeypatch):
    parents = [f"ITEM000{i}" for i in range(1, 4)]
    files = [f"PDFAAAA{i}" for i in range(1, 4)]
    library(
        env,
        *[paper(p) for p in parents],
        *[attachment(f, p) for f, p in zip(files, parents)],
        **{f: TEXT for f in files},
    )
    search = env.search()
    for p in parents:
        _legacy_with_files(search, p, "")
    for p in parents:
        env.zot.put(paper(p), version=5)
    env.zot.put(*[attachment(f, p, mtime="200") for f, p in zip(files, parents)], version=6)
    config = json.loads(Path(env.config).read_text())
    config["semantic_search"]["last_sync_version"] = 5
    Path(env.config).write_text(json.dumps(config))
    reads: list[str] = []

    def spy(name):
        original = getattr(RecordingClient, name)

        def wrapper(self, *args, **kwargs):
            if any(f.name == "_flag_owners_of_changed_attachments" for f in traceback.extract_stack()):
                reads.append(name)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(RecordingClient, name, wrapper)

    spy("get_document_metadata")
    spy("get_documents_metadata")

    search, _stats = env.update()

    assert reads == ["get_documents_metadata"]
    assert all("title" not in meta(search, p) for p in parents)


# --- the API path and the local scan agree on which files are indexed ----------


def epub(key, parent=None, **kwargs):
    return attachment(key, parent, ctype="application/epub+zip", filename=f"{key}.epub", **kwargs)


@pytest.mark.parametrize("full_scan", [False, True], ids=["incremental", "full-scan"])
def test_an_epub_indexed_by_the_local_scan_keeps_its_records(env, full_scan):
    """The local scan indexes an EPUB from Zotero's text cache. The API path
    called it outranked and deleted its records, though nothing had changed."""
    library(env, paper("ITEM0001"), epub("EPUBAAAA", "ITEM0001"), EPUBAAAA=TEXT)
    search = env.search()
    unit = semantic_search._attachment_unit(
        "EPUBAAAA", TEXT, file_stamp="ftcache:100:200", date_modified=DATE, group_id=0,
        owner_key="ITEM0001", label="Paper ITEM0001", extractor=semantic_search.ZOTERO_TEXT,
    )
    search._process_item_batch([unit])
    before = {i for i in all_ids(search) if i.startswith("EPUBAAAA")}
    assert "EPUBAAAA" in before and "EPUBAAAA#0" in before
    env.update()
    # The item changes; its file does not.
    env.zot.put(paper("ITEM0001", date="2024-06-01T00:00:00Z"), version=6)
    if full_scan:
        env.forget_sync_version()

    search, _stats = env.update()

    assert {i for i in all_ids(search) if i.startswith("EPUBAAAA")} == before
    assert meta(search, "EPUBAAAA")["file_stamp"] == "ftcache:100:200", "it was embedded again"


def test_an_epub_is_indexed_from_zoteros_text_over_the_api(env):
    library(env, paper("ITEM0001"), epub("EPUBAAAA", "ITEM0001"), EPUBAAAA=TEXT)

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "EPUBAAAA"}


def test_a_pdf_with_text_still_outranks_an_epub(env):
    library(env, paper("ITEM0001"), epub("EPUBAAAA", "ITEM0001"), EPUBAAAA=TEXT)
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    env.zot.texts["PDFAAAAA"] = TEXT

    search, _stats = env.update()

    assert records(search) == {"ITEM0001", "PDFAAAAA"}


def test_a_file_we_cannot_read_and_zotero_does_not_is_not_asked_for(env):
    library(env, paper("ITEM0001"), attachment("VIDEOAAA", "ITEM0001", ctype="video/mp4", filename="talk.mp4"))

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
    assert env.zot.fulltext_keys() == []


@pytest.mark.parametrize("full_scan", [False, True], ids=["incremental", "full-scan"])
def test_a_pdf_without_text_does_not_remove_the_snapshot_records(env, full_scan):
    """A PDF that was never downloaded outranked the snapshot beside it, and the
    item lost the only text it had in the index."""
    library(env, paper("ITEM0001"), attachment("SNAPSHOT", "ITEM0001", ctype="text/html"), SNAPSHOT=TEXT)
    search, _stats = env.update()
    before = all_ids(search)
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), version=6)
    if full_scan:
        env.forget_sync_version()

    search, _stats = env.update()
    assert all_ids(search) == before

    # Once Zotero has the PDF's text, the PDF takes over.
    env.zot.put(env.zot.rows["PDFAAAAA"], version=7)
    env.zot.texts["PDFAAAAA"] = TEXT
    search, _stats = env.update()
    assert records(search) == {"ITEM0001", "PDFAAAAA"}


def test_a_trashed_snapshot_goes_even_when_the_pdf_has_no_text(env):
    library(env, paper("ITEM0001"), attachment("SNAPSHOT", "ITEM0001", ctype="text/html"), SNAPSHOT=TEXT)
    env.update()
    env.zot.put(attachment("PDFAAAAA", "ITEM0001"), attachment("SNAPSHOT", "ITEM0001", ctype="text/html", deleted=True), version=6)
    env.zot.trashed_in_versions = True

    search, _stats = env.update()

    assert records(search) == {"ITEM0001"}
