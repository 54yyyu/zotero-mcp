"""``migrate-index``: moving an unsplit chunked index to two collections (#769).

Real persisted indexes in temp directories, with given vectors, so nothing embeds.
"""

import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

if sys.version_info >= (3, 14):
    pytest.skip(
        "chromadb currently relies on pydantic v1 paths that are incompatible with Python 3.14+",
        allow_module_level=True,
    )

if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb not installed", allow_module_level=True)

import numpy as np

from zotero_mcp import chroma_client, index_migration
from zotero_mcp.chroma_client import ChromaClient, read_index_layout, release_chroma_clients
from zotero_mcp.index_migration import MigrationError, migrate_index

NAME = "zotero_library"
PASSAGES = "zotero_library_passages"
QUIET = {"progress": lambda _m: None}


def _meta(key, **extra):
    return {"group_id": 0, "item_key": key, **extra}


def _passage_meta(key, index, total):
    return _meta(key, parent_item_key=key, chunk_index=index, n_chunks=total)


def _vectors(ids):
    rng = np.random.default_rng(3)
    return {doc_id: rng.normal(size=4).astype(float).tolist() for doc_id in ids}


def _write(client, ids, metadatas, vectors):
    """Write as another process would (a server, an older version), and let it go.

    ChromaDB writes a collection's HNSW files lazily; a migration that opened
    the index while this client still held unflushed vectors could find
    "Nothing found on disk" (seen on Windows CI). In real use the writer is a
    separate process that has exited, so its files are on disk.
    """
    client.upsert_embeddings(
        documents=[f"text of {i}" for i in ids],
        metadatas=metadatas,
        ids=ids,
        embeddings=[vectors[i] for i in ids],
    )
    release_chroma_clients()


@pytest.fixture()
def index(tmp_path):
    directory = tmp_path / "chroma"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"semantic_search": {
        "persist_directory": str(directory),
        "embedding_model": "default",
    }}))
    return str(directory), str(config)


def _legacy_client(directory):
    client = ChromaClient(collection_name=NAME, persist_directory=directory)
    client.route_passages = False
    return client


def _seed_chunked(directory, items=("AAA", "BBB"), chunks=2, extra_bare=()):
    client = _legacy_client(directory)
    ids = [f"{k}#{n}" for k in items for n in range(chunks)]
    metas = [_passage_meta(k, n, chunks) for k in items for n in range(chunks)]
    ids += list(extra_bare)
    metas += [_meta(k) for k in extra_bare]
    vectors = _vectors(ids)
    _write(client, ids, metas, vectors)
    return vectors


def _migrate(config, **kwargs):
    """Run a migration as a fresh `zotero-mcp migrate-index` process would.

    A previous run (or an interrupted one) in this process can leave ChromaDB
    clients cached with unflushed HNSW files; a real run starts with none.
    Windows CI saw "Nothing found on disk" without this.
    """
    release_chroma_clients()
    return migrate_index(config, **kwargs)


def _read(directory, name):
    # The migration's own client can still hold unflushed HNSW files; in real
    # use migrate-index is a process that has exited by the time anything reads
    # the index. Without this, Windows CI saw "Nothing found on disk".
    release_chroma_clients()
    client = ChromaClient(collection_name=NAME, persist_directory=directory)
    got = client.client.get_collection(name).get(include=["embeddings", "documents", "metadatas"])
    return {
        doc_id: (doc, meta, [float(x) for x in emb])
        for doc_id, doc, meta, emb in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"])
    }


def test_passages_move_with_their_vectors_and_nothing_embeds(index):
    directory, config = index
    vectors = _seed_chunked(directory)

    report = _migrate(config, **QUIET)

    assert report.renamed is True
    stored = _read(directory, PASSAGES)
    assert set(stored) == {"AAA#0", "AAA#1", "BBB#0", "BBB#1"}
    for doc_id, (doc, meta, emb) in stored.items():
        assert doc == f"text of {doc_id}"
        assert meta["parent_item_key"] == doc_id.split("#")[0]
        assert emb == pytest.approx(vectors[doc_id], abs=1e-5)
    assert _read(directory, NAME) == {}


def test_report_says_how_many_article_vectors_are_left_to_embed(index):
    directory, config = index
    _seed_chunked(directory)

    report = _migrate(config, **QUIET)

    assert report.items_needing_articles == 2
    assert report.passage_records == 4


def test_a_migrated_index_is_recognised_as_split(index):
    directory, config = index
    _seed_chunked(directory)

    _migrate(config, **QUIET)

    layout = read_index_layout(directory, NAME)
    assert layout["unmigrated_passages"] == 0
    assert layout["passage_records"] == 4
    client = ChromaClient(collection_name=NAME, persist_directory=directory)
    assert client.separate_passages() is True


def test_bare_records_in_a_mixed_index_stay_articles(index):
    """Turning chunking on without a rebuild has left indexes with both kinds."""
    directory, config = index
    vectors = _seed_chunked(directory, extra_bare=("OLD",))

    report = _migrate(config, **QUIET)

    assert report.moved_articles == 1
    stored = _read(directory, NAME)
    assert set(stored) == {"OLD"}
    assert stored["OLD"][2] == pytest.approx(vectors["OLD"], abs=1e-5)
    assert "OLD" not in _read(directory, PASSAGES)
    assert report.items_needing_articles == 2


def test_dry_run_changes_nothing(index):
    directory, config = index
    _seed_chunked(directory, extra_bare=("OLD",))

    report = _migrate(config, dry_run=True, **QUIET)

    assert report.renamed is False
    assert report.passage_records == 4
    assert report.moved_articles == 1
    assert report.items_needing_articles == 2
    layout = read_index_layout(directory, NAME)
    assert layout["unmigrated_passages"] == 4
    assert layout["passage_collection_exists"] is False
    assert not Path(f"{directory}.pre-migrate").exists()


def test_item_level_index_has_nothing_to_migrate(index):
    directory, config = index
    client = ChromaClient(collection_name=NAME, persist_directory=directory)
    ids = ["AAA", "BBB"]
    _write(client, ids, [_meta(k) for k in ids], _vectors(ids))

    report = _migrate(config, **QUIET)

    assert report.needed is False
    assert set(_read(directory, NAME)) == {"AAA", "BBB"}
    assert not Path(f"{directory}.pre-migrate").exists()


def test_running_twice_changes_nothing_more(index):
    directory, config = index
    _seed_chunked(directory, extra_bare=("OLD",))
    _migrate(config, **QUIET)

    report = _migrate(config, **QUIET)

    assert report.needed is False
    assert report.renamed is False
    assert set(_read(directory, NAME)) == {"OLD"}


def test_missing_index_is_an_error(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"semantic_search": {"persist_directory": str(tmp_path / "none")}}))

    with pytest.raises(MigrationError, match="no index"):
        migrate_index(str(config), **QUIET)


def test_passages_written_to_the_article_collection_after_a_split_move_over(index):
    """An older version running against a split index writes passages the old way."""
    directory, config = index
    _seed_chunked(directory, items=("AAA",), chunks=1)
    _migrate(config, **QUIET)
    stray = _vectors(["BBB#0"])
    _write(_legacy_client(directory), ["BBB#0"], [_passage_meta("BBB", 0, 1)], stray)
    # The write after the first migration makes the retained backup stale.
    shutil.rmtree(Path(f"{directory}.pre-migrate"), ignore_errors=True)

    report = _migrate(config, **QUIET)

    assert report.needed is True
    assert report.moved_passages == 1
    assert "BBB#0" in _read(directory, PASSAGES)
    assert _read(directory, NAME) == {}


def test_a_stray_passage_does_not_overwrite_a_newer_one(index):
    directory, config = index
    _seed_chunked(directory, items=("AAA",), chunks=1)
    _migrate(config, **QUIET)
    legacy = _legacy_client(directory)
    legacy.collection.upsert(
        ids=["AAA#0"], documents=["old text"], metadatas=[_passage_meta("AAA", 0, 1)], embeddings=[[0.0, 0.0, 0.0, 1.0]]
    )
    del legacy
    release_chroma_clients()  # the stray writer is gone before the migration runs again, as in real use
    # The write after the first migration makes the retained backup stale.
    shutil.rmtree(Path(f"{directory}.pre-migrate"), ignore_errors=True)

    _migrate(config, **QUIET)

    assert _read(directory, PASSAGES)["AAA#0"][0] == "text of AAA#0"
    assert _read(directory, NAME) == {}


def test_interrupted_move_of_bare_records_finishes_on_the_next_run(index, monkeypatch):
    directory, config = index
    vectors = _seed_chunked(directory, extra_bare=("OLD1", "OLD2", "OLD3"))
    monkeypatch.setattr(index_migration, "_MOVE_BATCH", 1)
    real = index_migration._delete_moved
    calls = {"n": 0}

    def fail_second(collection, ids):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("interrupted")
        real(collection, ids)

    monkeypatch.setattr(index_migration, "_delete_moved", fail_second)
    with pytest.raises(MigrationError, match="interrupted") as caught:
        _migrate(config, **QUIET)
    assert isinstance(caught.value.__cause__, RuntimeError)
    monkeypatch.setattr(index_migration, "_delete_moved", real)

    report = _migrate(config, **QUIET)

    assert report.needed is True
    assert set(_read(directory, NAME)) == {"OLD1", "OLD2", "OLD3"}
    stored = _read(directory, NAME)
    assert stored["OLD2"][2] == pytest.approx(vectors["OLD2"], abs=1e-5)
    assert not [i for i in _read(directory, PASSAGES) if "#" not in i]
    assert len(_read(directory, PASSAGES)) == 4


@pytest.mark.parametrize("failure_stage", ["open", "rekey"])
def test_hnsw_failure_keeps_pre_migration_backup(index, monkeypatch, capsys, failure_stage):
    from zotero_mcp import cli, semantic_search

    directory, config = index
    if failure_stage == "rekey":
        ids = ["AAA#0"]
        _write(_legacy_client(directory), ids, [
            _passage_meta("AAA", 0, 1) | {"title": "A paper", "fulltext_source": "web-api:attachment:ATT"},
        ], _vectors(ids))
    else:
        _seed_chunked(directory)
    live = Path(directory)
    backup = live.with_name(f"{live.name}.pre-migrate")
    message = "Failed to apply logs to the hnsw segment writer"

    def snapshot(root):
        return {
            path.relative_to(root): None if path.is_dir() else path.read_bytes()
            for path in root.rglob("*") if path.name != index_migration._BACKUP_ORIGIN
        }

    original = snapshot(live)
    messages = []

    def fail_hnsw(*args, **kwargs):
        (live / "failed-hnsw").write_text("the writable client touched the index")
        raise RuntimeError(message)

    if failure_stage == "open":
        monkeypatch.setattr(chroma_client, "create_chroma_client", fail_hnsw)
    else:
        monkeypatch.setattr(ChromaClient, "upsert_embeddings", fail_hnsw)
        monkeypatch.setattr(sys, "argv", ["zotero-mcp", "migrate-index", "--config-path", config])
        monkeypatch.setattr(cli, "setup_zotero_environment", lambda: None)
        monkeypatch.setattr(semantic_search, "_update_lock_path", lambda: live.parent / "update.lock")
        monkeypatch.setenv("ZOTERO_LOCAL", "false")
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        assert exit_info.value.code == 1
        output = capsys.readouterr()
        assert "Migration completed" not in output.out
        assert message in output.err
        assert f"Pre-migration backup: {backup}" in output.err
        assert "To restore it" in output.err

    for _ in range(2):
        with pytest.raises(MigrationError, match=message) as caught:
            _migrate(config, progress=messages.append)
        assert (live / "failed-hnsw").is_file()
        assert backup.is_dir()
        assert snapshot(backup) == original
        assert isinstance(caught.value, MigrationError)
        assert str(backup) in str(caught.value)
        assert isinstance(caught.value.__cause__, RuntimeError)
    assert f"Using existing pre-migration backup at {backup}" in messages

    if os.name == "posix":
        assert backup.stat().st_mode & 0o077 == 0

    def corrupt_on_open(*args, **kwargs):
        db = live / "chroma.sqlite3"
        db.write_bytes(b"unreadable SQLite")
        index_migration._write_sequence(db)

    monkeypatch.setattr(chroma_client, "create_chroma_client", corrupt_on_open)
    with pytest.raises(MigrationError, match="file is not a database") as caught:
        _migrate(config, **QUIET)
    assert isinstance(caught.value.__cause__, sqlite3.DatabaseError)
    assert str(backup) in str(caught.value)
    assert snapshot(backup) == original
    with pytest.raises(MigrationError, match="file is not a database") as caught:
        _migrate(config, **QUIET)
    assert str(backup) in str(caught.value)
    assert "To restore it" in str(caught.value)


def test_failed_backup_copy_leaves_index_unopened(index, monkeypatch):
    directory, config = index
    _seed_chunked(directory)
    parent = Path(directory).parent

    def fail_copy(source, staging, **kwargs):
        assert source == Path(directory)
        assert staging.parent.parent == parent
        staging.mkdir(exist_ok=True)
        (staging / "partial").touch()
        raise OSError("No space left on device")

    def unexpected_open(*args, **kwargs):
        pytest.fail("ChromaDB was opened after the backup failed")

    monkeypatch.setattr(index_migration.shutil, "copytree", fail_copy)
    monkeypatch.setattr(chroma_client, "create_chroma_client", unexpected_open)
    with pytest.raises(MigrationError, match="No space left on device") as caught:
        _migrate(config, **QUIET)

    assert isinstance(caught.value.__cause__, OSError)
    assert "repair-db --dry-run" in str(caught.value)
    assert not list(parent.glob("*pre-migrate*"))


def test_backup_is_a_sibling_of_the_resolved_index(index, monkeypatch):
    directory, config = index
    _seed_chunked(directory)
    live = Path(directory)
    (live / "sub").mkdir()
    settings = json.loads(Path(config).read_text())
    settings["semantic_search"]["persist_directory"] = str(live / "sub" / "..")
    Path(config).write_text(json.dumps(settings))
    temporary_directory = index_migration.tempfile.TemporaryDirectory

    def sibling_staging(*, prefix, dir):
        assert dir.resolve() == live.parent.resolve()
        return temporary_directory(prefix=prefix, dir=dir)

    monkeypatch.setattr(index_migration.tempfile, "TemporaryDirectory", sibling_staging)
    assert _migrate(config, **QUIET).renamed
    backup = live.with_name(f"{live.name}.pre-migrate")
    assert (backup / "chroma.sqlite3").is_file()
    assert not list(live.glob("*pre-migrate*"))


def test_windows_backup_requires_a_volume_with_acls(index, monkeypatch):
    directory, config = index
    _seed_chunked(directory)
    live = Path(directory)

    def unsupported_volume(path):
        assert path == live.parent.resolve()
        return False

    def unexpected_open(*args, **kwargs):
        pytest.fail("ChromaDB was opened after the backup volume was rejected")

    monkeypatch.setattr(index_migration, "os", SimpleNamespace(name="nt", path=os.path))
    monkeypatch.setattr(index_migration, "_windows_volume_supports_acls", unsupported_volume)
    with monkeypatch.context() as patch:
        patch.setattr(chroma_client, "create_chroma_client", unexpected_open)
        with pytest.raises(MigrationError, match="does not support Windows access control lists") as caught:
            _migrate(config, **QUIET)

    message = str(caught.value)
    assert str(live.resolve()) in message
    assert "owner-only location on another volume" in message
    assert "--no-backup" in message
    assert "repair-db" not in message
    assert not list(live.parent.glob("*pre-migrate*"))
    assert _migrate(config, backup=False, **QUIET).renamed


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL inheritance")
def test_windows_backup_and_sqlite_file_have_owner_only_access(index):
    directory, _config = index
    live = Path(directory)
    _seed_chunked(directory)
    backup = live.with_name(f"{live.name}.pre-migrate")
    index_migration._backup_index(live, backup, NAME, QUIET["progress"])

    result = subprocess.run(
        # .NET calls instead of Get-Acl: Windows PowerShell cannot autoload its
        # security module when a PowerShell 7 PSModulePath is inherited.
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", textwrap.dedent("""
            $ErrorActionPreference = 'Stop'
            $sid = [System.Security.Principal.SecurityIdentifier]
            $here = [System.IO.Path]::GetFullPath('.')
            $acls = @(
                [System.IO.Directory]::GetAccessControl($here),
                [System.IO.File]::GetAccessControl([System.IO.Path]::Combine($here, 'chroma.sqlite3'))
            )
            if (!$acls[0].AreAccessRulesProtected) { exit 1 }
            foreach ($acl in $acls) {
                $rules = $acl.GetAccessRules($true, $true, $sid)
                if ($rules.Count -ne 1) { exit 2 }
                if ($rules[0].IdentityReference.Value -notin ('S-1-3-4', $acl.GetOwner($sid).Value)) { exit 3 }
            }
        """)],
        cwd=backup, capture_output=True, text=True, timeout=15,
        env={k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"},
    )
    assert result.returncode == 0, (result.returncode, result.stderr)


@pytest.mark.parametrize("has_sqlite", [False, True])
def test_invalid_backup_is_left_in_place(index, monkeypatch, has_sqlite):
    directory, config = index
    _seed_chunked(directory)
    backup = Path(f"{directory}.pre-migrate")
    backup.mkdir()
    marker = backup / "keep"
    marker.touch()
    if has_sqlite:
        shutil.copyfile(Path(directory) / "chroma.sqlite3", backup / "chroma.sqlite3")

    def unexpected_open(*args, **kwargs):
        pytest.fail("ChromaDB was opened with an invalid backup")

    monkeypatch.setattr(chroma_client, "create_chroma_client", unexpected_open)
    with pytest.raises(MigrationError, match="Invalid pre-migration backup") as caught:
        _migrate(config, **QUIET)

    assert str(backup) in str(caught.value)
    assert marker.exists()
    assert "To restore it" not in str(caught.value)


@pytest.mark.parametrize("change", ["replace", "add", "update"])
def test_backup_of_changed_index_is_not_reused(index, monkeypatch, change):
    directory, config = index
    live = Path(directory)
    db = live / "chroma.sqlite3"
    _seed_chunked(directory)
    backup = live.with_name(f"{live.name}.pre-migrate")
    index_migration._backup_index(live, backup, NAME, QUIET["progress"])
    file_id = index_migration._file_id(db)
    collection_ids = index_migration._collection_ids(db, NAME)
    if change == "replace":
        replacement = live.parent / "replacement"
        _seed_chunked(str(replacement), items=("NEW",))
        shutil.copyfile(replacement / db.name, db)
    else:
        key = "NEW" if change == "add" else "AAA"
        ids = [f"{key}#0"]
        _write(_legacy_client(directory), ids, [_passage_meta(key, 0, 2) | {"changed": True}], _vectors(ids))
        assert index_migration._collection_ids(db, NAME) == collection_ids
    assert index_migration._file_id(db) == file_id

    def unexpected_open(*args, **kwargs):
        pytest.fail("ChromaDB was opened with a stale backup")

    monkeypatch.setattr(chroma_client, "create_chroma_client", unexpected_open)
    with pytest.raises(MigrationError, match="Invalid pre-migration backup") as caught:
        _migrate(config, **QUIET)
    assert "To restore it" not in str(caught.value)
    assert index_migration._ids_in(backup / "chroma.sqlite3", NAME, passages=True) == [
        "AAA#0", "AAA#1", "BBB#0", "BBB#1",
    ]


@pytest.mark.parametrize("options", [{"dry_run": True}, {"backup": False}])
def test_drive_root_does_not_need_sibling_backup(monkeypatch, options):
    root = PureWindowsPath("D:/")
    monkeypatch.setattr("zotero_mcp.config.resolve_chroma_dir", lambda _: root)
    report = object()

    def migrate(_config, persist_dir, _collection, **kwargs):
        assert persist_dir == root
        assert kwargs["prepare_backup"] is None
        return report

    monkeypatch.setattr(index_migration, "_migrate_index", migrate)
    assert migrate_index(**options) is report


@pytest.mark.skipif(sys.platform == "win32", reason="os._exit leaves the files open for this test's reopening")
def test_process_killed_right_after_the_rename_loses_nothing(index, tmp_path):
    """The rename is the one irreversible step, so test it against a real process death."""
    directory, config = index
    # Enough records for ChromaDB to save its vector files, as a real index would.
    count = 1500
    client = _legacy_client(directory)
    ids = [f"K{i:05d}#0" for i in range(count)]
    vectors = np.random.default_rng(5).normal(size=(count, 8)).astype(float)
    for start in range(0, count, 500):
        part = ids[start:start + 500]
        client.upsert_embeddings(
            documents=[f"text of {i}" for i in part],
            metadatas=[_passage_meta(i.split("#")[0], 0, 1) for i in part],
            ids=part,
            embeddings=vectors[start:start + 500].tolist(),
        )
    del client

    script = tmp_path / "killed.py"
    script.write_text(textwrap.dedent(f"""
        import os
        from zotero_mcp import index_migration

        def die(*args, **kwargs):
            os._exit(9)

        index_migration._after_rename = die
        index_migration.migrate_index({config!r}, progress=lambda _m: None)
    """))
    result = subprocess.run([sys.executable, str(script)], capture_output=True, timeout=120)
    assert result.returncode == 9, result.stderr.decode()[-500:]

    layout = read_index_layout(directory, NAME)
    assert layout["passage_records"] == count

    # A fresh process finishes it, and search still finds the same record.
    finish = tmp_path / "finish.py"
    finish.write_text(textwrap.dedent(f"""
        import json
        import numpy as np
        from zotero_mcp.chroma_client import ChromaClient
        from zotero_mcp.index_migration import migrate_index

        migrate_index({config!r}, progress=lambda _m: None)
        client = ChromaClient(collection_name={NAME!r}, persist_directory={directory!r})
        probe = {vectors[7].tolist()!r}
        hits = client._collection_for_level("passages").query(query_embeddings=[probe], n_results=1)
        print(json.dumps({{"hit": hits["ids"][0][0], "split": client.separate_passages()}}))
    """))
    result = subprocess.run([sys.executable, str(finish)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-500:]
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome == {"hit": "K00007#0", "split": True}
