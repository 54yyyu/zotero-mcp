"""Files of unchanged 0.17-layout items that no update indexes are counted and named (0.18 upgrade).

0.17 indexed one file per item. An update leaves an unchanged item whose
record is in the 0.17 layout (a bare record carrying ``title``, re-keyed by
``migrate-index`` or not) as it is, so its other files of the chosen kind stay
unindexed until the item changes or ``update-db --force-rebuild``. The update
summary and the status displays say how many, and the run embeds nothing for
them. Real Chroma in a temp dir, a recording embedder, a fake reader.
"""

import json
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb needs pydantic v1 paths on 3.14+", allow_module_level=True)

import test_item_keyed_api as api  # noqa: E402
from _fresh_process import as_fresh_process  # noqa: E402
from _scan_fakes import target  # noqa: E402
from test_item_keyed_api import env  # noqa: E402,F401  (the web-mode fixture)
from test_item_keyed_local_scan import DATE, Item  # noqa: E402
from test_rekeyed_index_updates import ATT, ITEM, NAME, Reader, World  # noqa: E402

from zotero_mcp import semantic_search  # noqa: E402
from zotero_mcp.chroma_client import ChromaClient, legacy_status_note, read_collection_status  # noqa: E402
from zotero_mcp.index_migration import legacy_records_note  # noqa: E402

OTHER = "PDFBBBBB"


@pytest.fixture()
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    return World(monkeypatch, tmp_path)


def _chunking(world, enabled):
    config = json.loads(Path(world.config).read_text())
    config["semantic_search"]["chunking"]["enabled"] = enabled
    Path(world.config).write_text(json.dumps(config))


def _reader(date_modified=DATE):
    rows = {1: [[ATT, "storage:a.pdf", "application/pdf"], [OTHER, "storage:b.pdf", "application/pdf"]]}
    return Reader([Item(ITEM, 1, date_modified=date_modified)], targets={1: [target(ATT), target(OTHER)]}, rows=rows)


def _seed_unchunked_017(world):
    """An unchunked 0.17 index: one bare article record per item, nothing else."""
    client = ChromaClient(collection_name=NAME, persist_directory=world.directory)
    meta = {
        "item_key": ITEM, "title": "A paper", "item_type": "journalArticle", "group_id": 0,
        "date_modified": DATE, "has_fulltext": True, "fulltext_source": "pdf",
        "attachment_keys": f"{ATT},{OTHER}", "attachment_priority": "pdf,html,other",
    }
    client.upsert_embeddings(documents=["legacy"], metadatas=[meta], ids=[ITEM], embeddings=[[0.5, 0.1]])
    client = None
    as_fresh_process()


def _held(search):
    return (search.update_config.get("legacy_files_unindexed") or {}).get("0")


@pytest.mark.parametrize("shape", ["unchunked", "rekeyed"])
def test_an_explicit_update_counts_the_files_it_leaves_and_embeds_nothing(world, shape):
    reader = _reader()
    if shape == "unchunked":
        _chunking(world, False)
        _seed_unchunked_017(world)
    else:
        world.seed_pre_0_17(att_keys=f"{ATT},{OTHER}", bare=True)
    world.migrate(reader)
    world.embedded.clear()

    search, stats = world.update(reader)

    assert world.embedded == [] and reader.extracted == [], "nothing is embedded for an unchanged 0.17 item"
    assert stats["legacy_files_unindexed"] == {"items": 1, "files": 1}
    assert _held(search) == {"items": 1, "files": 1}
    assert _held(world.search(reader)) == {"items": 1, "files": 1}, "kept in the update state on disk"
    info = read_collection_status(world.config)
    note = " ".join(legacy_status_note(info, search.update_config))
    assert "1 article records are in the layout of 0.17 and earlier" in note
    assert "1 more file(s) of 1 items with several are not indexed" in note
    assert "update-db --force-rebuild" in note and "paid embedding API bills" in note


def test_an_automatic_update_counts_them_too(world):
    reader = _reader()
    _chunking(world, False)
    _seed_unchunked_017(world)

    search, _stats = world.update(reader, automatic=True)

    assert world.embedded == []
    assert _held(search) == {"items": 1, "files": 1}


def test_a_changed_item_is_rewritten_with_every_file_and_the_count_goes(world):
    _chunking(world, False)
    _seed_unchunked_017(world)
    search, _stats = world.update(_reader())
    assert _held(search) == {"items": 1, "files": 1}

    reader = _reader(date_modified="2025-05-05 00:00:00")
    search, stats = world.update(reader)

    assert sorted(reader.extracted) == [ATT, OTHER]
    assert "legacy_files_unindexed" not in stats
    assert _held(search) is None


def test_a_pre_0_17_index_of_passages_only_indexes_every_file_and_counts_none(world):
    reader = _reader()
    world.seed_pre_0_17(att_keys=f"{ATT},{OTHER}", bare=False)
    world.migrate(reader)

    search, stats = world.update(reader)

    assert set(world.stored(NAME)) == {ITEM, ATT, OTHER}
    assert "legacy_files_unindexed" not in stats
    assert _held(search) is None


def test_the_update_summary_names_the_files_and_the_cost(capsys):
    from zotero_mcp.cli import _print_update_stats

    _print_update_stats({"legacy_files_unindexed": {"items": 14, "files": 16}})

    out = capsys.readouterr().out
    assert "Not indexed: 16 more file(s) of 14 items with several" in out
    assert "update-db --force-rebuild" in out and "paid embedding API bills" in out


def test_the_legacy_records_note():
    assert legacy_records_note(0, {"0": {"items": 1, "files": 2}}) == []
    lines = legacy_records_note(174, {"0": {"items": 14, "files": 16}, "7": {"items": 1, "files": 1}, "9": {}})
    assert lines[0].startswith("174 article records are in the layout of 0.17 and earlier")
    assert "16 more file(s) of 14 items with several are not indexed:" in lines[1]
    assert "(group library 7)" in lines[2]
    assert len(lines) == 3


def test_migrate_index_says_why_an_unchunked_0_17_index_has_nothing_to_migrate(world, capsys):
    from zotero_mcp.cli import _print_migration_report

    _chunking(world, False)
    _seed_unchunked_017(world)

    report = world.migrate(_reader())
    _print_migration_report(report)

    out = capsys.readouterr().out
    assert "never chunked, so it has no passages to re-key" in out
    assert "Its 1 article records are in the layout of 0.17 and earlier" in out
    assert "keep working as they are" in out
    assert "paid embedding API bills" in out


def test_migrate_index_on_a_new_shape_index_says_nothing_about_legacy_records(capsys):
    from zotero_mcp.cli import _print_migration_report
    from zotero_mcp.index_migration import MigrationReport

    _print_migration_report(MigrationReport(persist_directory="x", dry_run=False))

    out = capsys.readouterr().out
    assert out.startswith("Nothing to migrate: this index already keeps passages")
    assert "0.17" not in out


def test_a_web_api_update_counts_them_too(env):  # noqa: F811
    api.library(
        env, api.paper("ITEM0001"), api.attachment("PDFAAAAA", "ITEM0001"), api.attachment("PDFBBBBB", "ITEM0001"),
        PDFAAAAA=api.TEXT, PDFBBBBB=api.TEXT,
    )
    api._legacy_record(env.search(), "ITEM0001")

    search, stats = env.update()

    assert search.chroma_client.embedded == []
    assert stats["legacy_files_unindexed"] == {"items": 1, "files": 1}


def test_a_local_scan_without_zotero_running_says_so_in_one_line(world, monkeypatch, caplog):
    import test_item_keyed_local_scan as local_scan

    def refused(self, **kwargs):
        raise ConnectionRefusedError("[Errno 61] Connection refused")

    monkeypatch.setattr(local_scan.FakeZotero, "last_modified_version", refused)
    _chunking(world, False)
    _seed_unchunked_017(world)

    with caplog.at_level("WARNING", logger="zotero_mcp.semantic_search"):
        world.update(_reader())

    assert "Zotero is not running; reading the local database only" in caplog.text
    assert "last_modified_version() failed" not in caplog.text
