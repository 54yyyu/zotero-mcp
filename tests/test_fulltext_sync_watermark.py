"""Tests for issue #292: `update-db --fulltext` must not advance the sync
watermark past items the local sqlite snapshot never saw.

The local-extraction path reads zotero.sqlite with `immutable=1`, which
cannot see rows that are still in Zotero's WAL. The API-derived
`last_sync_version` watermark, however, *does* cover those rows, so
promoting it unconditionally makes later incremental updates skip the
missed items forever.
"""

import json
import sqlite3

from zotero_mcp.local_db import LocalZoteroReader
from zotero_mcp.semantic_search import ZoteroSemanticSearch


def make_zotero_db(path, keys):
    """Create a minimal zotero.sqlite with the given item keys."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT)"
    )
    conn.execute("INSERT INTO itemTypes VALUES (1, 'journalArticle')")
    conn.execute(
        """CREATE TABLE items (
            itemID INTEGER PRIMARY KEY, itemTypeID INT, dateAdded TEXT,
            dateModified TEXT, clientDateModified TEXT, libraryID INT,
            key TEXT UNIQUE, version INT, synced INT
        )"""
    )
    for i, key in enumerate(keys, start=1):
        conn.execute(
            "INSERT INTO items VALUES (?, 1, '2026-01-01 00:00:00', "
            "'2026-01-01 00:00:00', '2026-01-01 00:00:00', 1, ?, 1, 0)",
            (i, key),
        )
    # libraries/groups: required by LocalZoteroReader.get_key_group_map (#163),
    # which every local-db item scan now runs to attribute items to a library.
    conn.execute(
        "CREATE TABLE libraries (libraryID INTEGER PRIMARY KEY, type TEXT, "
        "editable INT, filesEditable INT)"
    )
    conn.execute("INSERT INTO libraries VALUES (1, 'user', 1, 1)")
    conn.execute(
        "CREATE TABLE groups (groupID INTEGER PRIMARY KEY, libraryID INT UNIQUE, "
        "name TEXT, description TEXT, version INT)"
    )
    # Empty side tables referenced by get_items_with_text / get_item_count
    conn.execute("CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE itemTags (itemID INT, tagID INT, type INT)")
    conn.execute(
        "CREATE TABLE itemData (itemID INT, fieldID INT, valueID INT)"
    )
    # get_items_with_text resolves title per item type through this table
    # (#570). Empty: no type in this fixture remaps anything.
    conn.execute(
        "CREATE TABLE baseFieldMappingsCombined ("
        "itemTypeID INT, baseFieldID INT, fieldID INT, "
        "PRIMARY KEY (itemTypeID, baseFieldID, fieldID))"
    )
    conn.execute(
        "CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT)"
    )
    conn.execute(
        "CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT)"
    )
    conn.execute(
        "CREATE TABLE itemNotes (itemID INT, parentItemID INT, note TEXT)"
    )
    conn.execute("CREATE TABLE itemCreators (itemID INT, creatorID INT, orderIndex INT)")
    conn.execute(
        "CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, "
        "firstName TEXT, lastName TEXT)"
    )
    conn.commit()
    conn.close()


class FakeVersionsZotero:
    """pyzotero stub exposing item_versions / last_modified_version."""

    def __init__(self, versions, error=None, library_version=12):
        self._versions = versions
        self._error = error
        self._library_version = library_version

    def item_versions(self, **kwargs):
        if self._error:
            raise self._error
        return dict(self._versions)

    def last_modified_version(self):
        return self._library_version


class FakeChroma:
    """ChromaClient stub for update_database runs with no items."""

    def read_error(self):
        return None

    def reset_collection(self):
        raise AssertionError("reset_collection should not be called")

    def get_all_ids(self, where=None):
        return set()

    def iter_metadatas(self, batch_size=500):
        return iter(())

    def update_metadatas(self, ids, metadatas):
        pass


def make_search(db_path, zotero, config_path=None):
    """Build a ZoteroSemanticSearch without touching Chroma or pyzotero."""
    s = object.__new__(ZoteroSemanticSearch)
    s.zotero_client = zotero
    s.db_path = str(db_path)
    s.config_path = str(config_path) if config_path else None
    s.chroma_client = FakeChroma()
    s.update_config = {"auto_update": False, "update_frequency": "manual"}
    return s


def test_get_all_item_keys_returns_every_key(tmp_path):
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111", "BBBB2222", "CCCC3333"])
    with LocalZoteroReader(db_path=str(db)) as reader:
        assert reader.get_all_item_keys() == {"AAAA1111", "BBBB2222", "CCCC3333"}


def test_watermark_promoted_when_snapshot_complete(tmp_path):
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111", "BBBB2222"])
    s = make_search(db, FakeVersionsZotero({"AAAA1111": 5, "BBBB2222": 7}))
    assert s._verify_local_snapshot_version(42) == 42


def test_watermark_held_back_when_api_sees_unseen_item(tmp_path):
    """An item visible via the API but absent from the sqlite snapshot
    (e.g. still in the WAL) must block watermark promotion."""
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    s = make_search(
        db, FakeVersionsZotero({"AAAA1111": 5, "WALHIDDEN1": 12})
    )
    assert s._verify_local_snapshot_version(42) is None


def test_watermark_held_back_on_api_error(tmp_path):
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    s = make_search(
        db, FakeVersionsZotero({}, error=RuntimeError("api down"))
    )
    assert s._verify_local_snapshot_version(42) is None


def test_watermark_uses_scan_time_snapshot_keys(tmp_path):
    """A checkpoint can land *during* the (minutes-long) extraction scan,
    making a fresh sqlite read look complete even though the scan itself
    missed the item. Verification must compare against the keys captured
    at scan time, not a fresh snapshot."""
    db = tmp_path / "zotero.sqlite"
    # Disk state AFTER the mid-scan checkpoint: WALHIDDEN1 is now visible
    make_zotero_db(db, ["AAAA1111", "WALHIDDEN1"])
    s = make_search(
        db, FakeVersionsZotero({"AAAA1111": 5, "WALHIDDEN1": 12})
    )
    # ...but the scan only ever saw AAAA1111
    s._last_scan_snapshot_keys = {"AAAA1111"}
    assert s._verify_local_snapshot_version(42) is None


def test_get_items_from_local_db_captures_snapshot_keys(tmp_path):
    """The metadata scan must record the key set its own connection saw,
    so verification later compares against the same snapshot."""
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111", "BBBB2222"])
    s = make_search(db, FakeVersionsZotero({}))
    s._get_items_from_local_db(extract_fulltext=False)
    assert s._last_scan_snapshot_keys == {"AAAA1111", "BBBB2222"}


def _write_config(path, last_sync_version):
    path.write_text(
        json.dumps(
            {
                "semantic_search": {
                    "update_config": {
                        "auto_update": False,
                        "update_frequency": "manual",
                    },
                    "last_sync_version": last_sync_version,
                }
            }
        )
    )


def test_update_database_holds_watermark_when_snapshot_stale(
    tmp_path, monkeypatch
):
    """End-to-end through update_database: a WAL-hidden item must keep
    last_sync_version at its previous value."""
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    config = tmp_path / "config.json"
    _write_config(config, last_sync_version=10)

    s = make_search(
        db,
        FakeVersionsZotero(
            {"AAAA1111": 5, "WALHIDDEN1": 12}, library_version=12
        ),
        config_path=config,
    )
    monkeypatch.setattr(s, "_get_items_from_source", lambda **kw: [])

    s.update_database(extract_fulltext=True, include_fulltext=False)

    saved = json.loads(config.read_text())
    assert saved["semantic_search"]["last_sync_version"] == 10


def test_update_database_promotes_watermark_when_snapshot_complete(
    tmp_path, monkeypatch
):
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    config = tmp_path / "config.json"
    _write_config(config, last_sync_version=10)

    s = make_search(
        db,
        FakeVersionsZotero({"AAAA1111": 5}, library_version=12),
        config_path=config,
    )
    monkeypatch.setattr(s, "_get_items_from_source", lambda **kw: [])

    s.update_database(extract_fulltext=True, include_fulltext=False)

    saved = json.loads(config.read_text())
    assert saved["semantic_search"]["last_sync_version"] == 12


class FailingUpsertChroma(FakeChroma):
    """FakeChroma whose upserts always fail, as when the embedder is down."""

    embedding_function = None

    def upsert_documents(self, documents, metadatas, ids):
        raise RuntimeError("embedding provider unavailable")


def test_update_database_holds_watermark_when_items_still_failed(
    tmp_path, monkeypatch
):
    """#610: an item whose embed failed in both the batch and the end-of-run
    retry must not be dropped by promoting the watermark past it."""
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    config = tmp_path / "config.json"
    _write_config(config, last_sync_version=10)

    s = make_search(
        db,
        FakeVersionsZotero({"AAAA1111": 5}, library_version=12),
        config_path=config,
    )
    s.chroma_client = FailingUpsertChroma()
    item = {"key": "AAAA1111", "data": {"title": "T"}}
    monkeypatch.setattr(s, "_get_items_from_source", lambda **kw: [item])

    def failing_batch(batch, force_rebuild, failed_docs):
        failed_docs.append(("text", {"item_key": "AAAA1111"}, "AAAA1111"))
        return {"processed": 1, "added": 0, "updated": 0, "skipped": 0, "errors": 1}

    monkeypatch.setattr(s, "_process_item_batch", failing_batch)

    s.update_database(extract_fulltext=True, include_fulltext=False)

    saved = json.loads(config.read_text())
    assert saved["semantic_search"]["last_sync_version"] == 10


class RecordingChroma(FakeChroma):
    """FakeChroma that records upserts and prunes; upserts of ``bad_ids`` fail."""

    embedding_function = None

    def __init__(self, bad_ids=()):
        super().__init__()
        self.bad_ids = set(bad_ids)
        self.upserted = []
        self.pruned = []

    def upsert_documents(self, documents, metadatas, ids):
        if self.bad_ids & set(ids):
            raise RuntimeError("embedding provider unavailable")
        self.upserted.extend(ids)

    def prune_item_chunks(self, item_key, keep):
        self.pruned.append((item_key, keep))


def _retry_run(tmp_path, monkeypatch, chroma, passages):
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    config = tmp_path / "config.json"
    _write_config(config, last_sync_version=10)
    s = make_search(
        db,
        FakeVersionsZotero({"AAAA1111": 5}, library_version=12),
        config_path=config,
    )
    s.chroma_client = chroma
    item = {"key": "AAAA1111", "data": {"title": "T"}}
    monkeypatch.setattr(s, "_get_items_from_source", lambda **kw: [item])

    def failing_batch(batch, force_rebuild, failed_docs):
        for i in range(passages):
            # Passages carry their own record key as item_key (#826).
            meta = {"item_key": "AAAA1111", "chunk_index": i, "n_chunks": passages}
            failed_docs.append((f"text {i}", meta, f"AAAA1111#{i}"))
        return {"processed": 1, "added": 0, "updated": 0, "skipped": 0, "errors": passages}

    monkeypatch.setattr(s, "_process_item_batch", failing_batch)
    s.update_database(extract_fulltext=True, include_fulltext=False)
    return json.loads(config.read_text())


def test_retry_prunes_once_per_item_not_per_passage(tmp_path, monkeypatch):
    """The end-of-run retry writes every passage, then prunes the item once."""
    chroma = RecordingChroma()
    saved = _retry_run(tmp_path, monkeypatch, chroma, passages=3)
    assert len(chroma.upserted) == 3
    assert chroma.pruned == [("AAAA1111", 3)]
    assert saved["semantic_search"]["last_sync_version"] == 12


def test_retry_does_not_prune_item_with_remaining_failure(tmp_path, monkeypatch):
    """An item with a passage that still fails keeps its old passages."""
    chroma = RecordingChroma(bad_ids={"AAAA1111#1"})
    saved = _retry_run(tmp_path, monkeypatch, chroma, passages=3)
    assert chroma.pruned == []
    assert saved["semantic_search"]["last_sync_version"] == 10


class CountingRetryChroma(RecordingChroma):
    def __init__(self, bad_ids=()):
        super().__init__(bad_ids)
        self.upsert_sizes = []

    def upsert_documents(self, documents, metadatas, ids):
        self.upsert_sizes.append(len(ids))
        super().upsert_documents(documents, metadatas, ids)


def test_retry_writes_failed_documents_a_batch_at_a_time(tmp_path, monkeypatch):
    """One request per failed document was 120 embedding requests here."""
    chroma = CountingRetryChroma()
    saved = _retry_run(tmp_path, monkeypatch, chroma, passages=120)
    assert chroma.upsert_sizes == [50, 50, 20]
    assert len(chroma.upserted) == 120
    assert chroma.pruned == [("AAAA1111", 120)]
    assert saved["semantic_search"]["last_sync_version"] == 12


def test_a_batch_that_fails_again_is_retried_one_document_at_a_time(tmp_path, monkeypatch):
    chroma = CountingRetryChroma(bad_ids={"AAAA1111#60"})
    saved = _retry_run(tmp_path, monkeypatch, chroma, passages=120)
    # The second batch holds the bad document: its other 49 are still written.
    assert chroma.upsert_sizes == [50, 50, 20] + [1] * 50
    assert sorted(chroma.upserted) == sorted(f"AAAA1111#{i}" for i in range(120) if i != 60)
    assert chroma.pruned == []
    assert saved["semantic_search"]["last_sync_version"] == 10


def test_a_full_text_scan_lists_the_library_once(tmp_path, monkeypatch):
    """The snapshot check and the deletion pass each listed every item key."""
    db = tmp_path / "zotero.sqlite"
    make_zotero_db(db, ["AAAA1111"])
    config = tmp_path / "config.json"
    _write_config(config, last_sync_version=10)
    zotero = FakeVersionsZotero({"AAAA1111": 5}, library_version=12)
    listings = []
    real = zotero.item_versions
    zotero.item_versions = lambda **kwargs: (listings.append(kwargs), real(**kwargs))[1]
    s = make_search(db, zotero, config_path=config)
    seen = []
    monkeypatch.setattr(s, "_get_items_from_source", lambda **kw: [])
    monkeypatch.setattr(
        s, "_run_deletion_pass", lambda stats, keys, allow: seen.append(keys)
    )

    s.update_database(extract_fulltext=True, include_fulltext=False)

    assert seen == [{"AAAA1111"}]
    assert len([k for k in listings if "since" not in k]) == 1
    # The next run lists again: nothing is kept between runs.
    assert s._library_keys_seen is None
