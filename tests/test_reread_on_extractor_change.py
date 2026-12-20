"""An unchanged file is read again when the parser that made its text changes.

Each attachment record names what made its text (``extractor``): a fingerprint
of our parser, Zotero's text, text beside migrated passages, or nothing (a
record from before fingerprints). An explicit ``update-db --fulltext`` reads a
file again when its record names another parser or none; an automatic run
holds it and counts it. A re-read whose text is what the index has updates
metadata only. A failed re-read keeps the record. Real Chroma in a temp dir, a
recording embedder, a fake reader that names its parser.
"""

import dataclasses
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb needs pydantic v1 paths on 3.14+", allow_module_level=True)

from _scan_fakes import target  # noqa: E402
from test_item_keyed_local_scan import Item  # noqa: E402
from test_rekeyed_index_updates import ATT, ITEM, NAME, Reader, World  # noqa: E402

from zotero_mcp import fulltext_cache, semantic_search  # noqa: E402
from zotero_mcp.local_db import ExtractionTarget  # noqa: E402

DATE = "2024-01-01 00:00:00"
F1, F2, F3 = "pdf;parser=1", "pdf;parser=2", "pdf;parser=3"
TEXT = " ".join(f"Sentence {n} of the paper says something about soil and water." for n in range(30))
OTHER = " ".join(f"Sentence {n} of the paper, read better, says more about soil." for n in range(30))


class FingerprintReader(Reader):
    def __init__(self, *args, fp=F1, **kwargs):
        super().__init__(*args, **kwargs)
        self.fp = fp

    def extraction_fingerprint(self, path):
        # One parser for every file, or one per file name.
        return self.fp.get(Path(path).stem) if isinstance(self.fp, dict) else self.fp


@pytest.fixture()
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(semantic_search, "is_local_mode", lambda: True)
    world = World(monkeypatch, tmp_path)
    world.tmp = tmp_path
    return world


def _reader(fp=F1, text=(TEXT, "pdf"), found=None, cls=FingerprintReader):
    found = found or target(ATT, stamp="111:100")
    kwargs = {"fp": fp} if cls is FingerprintReader else {}
    return cls(
        [Item(ITEM, 1)],
        targets={1: [found]},
        dates={ATT: DATE},
        rows={1: [[ATT, "storage:a.pdf", "application/pdf"]]},
        texts={ATT: text},
        **kwargs,
    )


def _run(world, reader, **kwargs):
    world.embedded.clear()
    _search, stats = world.update(reader, **kwargs)
    return stats


def _record(world):
    return world.stored(NAME)[ATT]


def _vectors(world):
    return {k: v[1] for k, v in world.stored(NAME).items()}


def _failures(world):
    return fulltext_cache.known_failures(world.config)


def test_a_new_parser_with_the_same_text_updates_metadata_and_embeds_nothing(world):
    _run(world, _reader(F1))
    assert _record(world)[0]["extractor"] == F1
    before = _vectors(world)

    reader = _reader(F2)
    stats = _run(world, reader, automatic=True)
    assert world.embedded == [] and reader.extracted == [], "an automatic run holds it"
    assert stats["reread_files_held"] == {"changed": 1, "unknown": 0}
    assert _record(world)[0]["extractor"] == F1

    reader = _reader(F2)
    stats = _run(world, reader)
    assert reader.extracted == [ATT], "an explicit run reads it"
    assert world.embedded == [], "same text: nothing embedded"
    assert stats["reconciled_unchanged"] == 1
    assert _record(world)[0]["extractor"] == F2
    assert _vectors(world) == before

    reader = _reader(F2)
    _run(world, reader)
    assert reader.extracted == [] and world.embedded == [], "once only"


def test_a_new_parser_with_other_text_embeds_the_file_again(world):
    _run(world, _reader(F1))

    _run(world, _reader(F2, text=(OTHER, "pdf")))

    assert world.embedded and all("read better" in t for t in world.embedded)
    assert _record(world)[0]["extractor"] == F2


def test_a_record_from_before_fingerprints_is_held_as_unknown_then_reconciled(world):
    _run(world, _reader(cls=Reader))
    assert _record(world)[0].get("extractor") is None

    stats = _run(world, _reader(F1), automatic=True)
    assert stats["reread_files_held"] == {"changed": 0, "unknown": 1}

    reader = _reader(F1)
    _run(world, reader)
    assert reader.extracted == [ATT] and world.embedded == []
    assert _record(world)[0]["extractor"] == F1


def test_the_held_files_are_kept_for_db_status_until_an_explicit_run(world):
    _run(world, _reader(F1))

    search, _stats = world.update(_reader(F2), automatic=True)
    assert search.update_config["files_held"]["0"]["reread_changed"] == 1

    search, _stats = world.update(_reader(F2))
    assert "0" not in search.update_config["files_held"]


@pytest.mark.parametrize("result", [None, ("Zotero's own text of the file", "zotero-cache")])
def test_a_failed_re_read_keeps_the_record_until_the_parser_changes_again(world, result):
    _run(world, _reader(F1))
    before = world.stored(NAME)

    reader = _reader(F2, text=result)
    _run(world, reader)
    assert reader.extracted == [ATT]
    assert world.stored(NAME) == before, "the record still describes the file"
    assert _failures(world)[ATT] == f"111:100|{F2}"

    for automatic in (False, True):
        reader = _reader(F2, text=result)
        stats = _run(world, reader, automatic=automatic)
        assert reader.extracted == [] and world.embedded == []
        assert "reread_files_held" not in stats
        assert world.stored(NAME) == before

    reader = _reader(F3)
    _run(world, reader)
    assert reader.extracted == [ATT], "another parser tries again"
    assert _record(world)[0]["extractor"] == F3


def test_zoteros_cache_standing_in_for_a_new_file_claims_no_parser(world):
    reader = _reader(F1, text=("Zotero's own text of the file", "zotero-cache"))
    _run(world, reader)
    assert world.embedded
    assert _record(world)[0].get("extractor") is None
    assert _failures(world)[ATT] == f"111:100|{F1}|cache"

    for automatic in (False, True):
        reader = _reader(F1)
        stats = _run(world, reader, automatic=automatic)
        assert reader.extracted == [] and "reread_files_held" not in stats

    reader = _reader(F2)
    _run(world, reader)
    assert reader.extracted == [ATT]
    assert _record(world)[0]["extractor"] == F2


def test_a_failure_from_before_fingerprints_waits_for_an_explicit_run(world):
    fulltext_cache.record_failure(ATT, "111:100", config_path=world.config)

    reader = _reader(F1)
    stats = _run(world, reader, automatic=True)
    assert reader.extracted == [] and stats["reread_files_held"] == {"changed": 0, "unknown": 1}

    reader = _reader(F1)
    _run(world, reader)
    assert reader.extracted == [ATT]
    assert _record(world)[0]["extractor"] == F1


def test_zoteros_text_on_record_is_current_for_the_parser(world):
    """A record from plain ``update-db`` (Zotero's text) is not read again by ``--fulltext``."""
    _run(world, _reader(F1))
    search = world.search(_reader(F1))
    meta = dict(_record(world)[0], extractor=semantic_search.ZOTERO_TEXT)
    search.chroma_client.update_metadatas([ATT], [meta])

    for automatic in (True, False):
        reader = _reader(F2)
        stats = _run(world, reader, automatic=automatic)
        assert reader.extracted == [] and world.embedded == [] and "reread_files_held" not in stats


def _real(tmp_path, key, data=b"%PDF-1.4 the same bytes"):
    path = tmp_path / f"{key}.pdf"
    path.write_bytes(data)
    stat = path.stat()
    return ExtractionTarget(
        key=key,
        path=path,
        content_type="application/pdf",
        category="pdf",
        file_stamp=f"{stat.st_mtime_ns}:{stat.st_size}",
        size=stat.st_size,
    )


def test_a_file_with_the_same_bytes_copies_only_text_its_parser_made(world):
    first = _real(world.tmp, ATT)
    _run(world, _reader(F1, found=first))

    other = "ATTOTHER"
    reader = FingerprintReader(
        [Item(ITEM, 1), Item("ITEMTWO2", 2)],
        targets={1: [first], 2: [_real(world.tmp, other)]},
        dates={ATT: DATE, other: DATE},
        rows={1: [[ATT, "storage:a.pdf", "application/pdf"]], 2: [[other, "storage:b.pdf", "application/pdf"]]},
        texts={ATT: (TEXT, "pdf"), other: (OTHER, "pdf")},
        fp={ATT: F1, other: F2},
    )
    _run(world, reader)

    assert reader.extracted == [other], "the copy source was made by another parser"
    assert world.stored(NAME)[other][0]["extractor"] == F2


def test_a_touched_file_with_the_same_bytes_follows_the_re_read_rules(world):
    first = _real(world.tmp, ATT)
    _run(world, _reader(F1, found=first))
    touched = dataclasses.replace(first, file_stamp=f"999:{first.size}")  # a touch: the bytes are the same

    reader = _reader(F2, found=touched)
    stats = _run(world, reader, automatic=True)
    assert reader.extracted == [] and world.embedded == []
    assert stats["reread_files_held"] == {"changed": 1, "unknown": 0}

    reader = _reader(F2, found=touched)
    _run(world, reader)
    assert reader.extracted == [ATT] and world.embedded == []
    assert _record(world)[0]["extractor"] == F2


def test_a_failed_metadata_update_embeds_nothing_and_is_tried_again(world, monkeypatch):
    from zotero_mcp.chroma_client import ChromaClient

    _run(world, _reader(F1))
    real = ChromaClient.update_metadatas

    def failing(self, ids, metadatas):
        raise RuntimeError("disk full")

    monkeypatch.setattr(ChromaClient, "update_metadatas", failing)
    stats = _run(world, _reader(F2))
    assert world.embedded == [] and stats["reconciled_unchanged"] == 0
    assert _record(world)[0]["extractor"] == F1

    monkeypatch.setattr(ChromaClient, "update_metadatas", real)
    reader = _reader(F2)
    _run(world, reader)
    assert reader.extracted == [ATT] and world.embedded == []
    assert _record(world)[0]["extractor"] == F2


def test_a_touched_file_whose_re_read_failed_keeps_its_record_on_later_runs(world):
    first = _real(world.tmp, ATT)
    _run(world, _reader(F1, found=first))
    before = world.stored(NAME)
    touched = dataclasses.replace(first, file_stamp=f"999:{first.size}")

    reader = _reader(F2, found=touched, text=None)
    _run(world, reader)
    assert reader.extracted == [ATT]
    assert world.stored(NAME) == before

    for automatic in (False, True):
        reader = _reader(F2, found=touched, text=None)
        stats = _run(world, reader, automatic=automatic)
        assert reader.extracted == [] and world.embedded == []
        assert "reread_files_held" not in stats
        assert world.stored(NAME) == before, "the record (and its passages) still describe the file"


def test_a_touched_file_with_zoteros_text_on_record_only_moves_the_stamp(world):
    first = _real(world.tmp, ATT)
    _run(world, _reader(F1, found=first))
    search = world.search(_reader(F1, found=first))
    search.chroma_client.update_metadatas([ATT], [dict(_record(world)[0], extractor=semantic_search.ZOTERO_TEXT)])
    touched = dataclasses.replace(first, file_stamp=f"999:{first.size}")

    for automatic in (True, False):
        reader = _reader(F2, found=touched)
        stats = _run(world, reader, automatic=automatic)
        assert reader.extracted == [] and world.embedded == [] and "reread_files_held" not in stats
    assert _record(world)[0]["file_stamp"] == touched.file_stamp
    assert _record(world)[0]["extractor"] == semantic_search.ZOTERO_TEXT


def test_a_file_that_failed_under_one_parser_waits_for_an_explicit_run_under_another(world):
    _run(world, _reader(F1, text=None))
    assert _failures(world)[ATT] == f"111:100|{F1}"

    reader = _reader(F2)
    stats = _run(world, reader, automatic=True)
    assert reader.extracted == [] and stats["reread_files_held"] == {"changed": 1, "unknown": 0}

    reader = _reader(F2)
    _run(world, reader)
    assert reader.extracted == [ATT] and _record(world)[0]["extractor"] == F2


def _passage_ids(world):
    search = world.search(_reader(F1))
    found = search.chroma_client.read_copy_sources([ATT], passages=True, vectors=False, documents=False)
    return search, sorted(p["id"] for p in found.get(ATT, {}).get("passages") or [])


def test_zoteros_cache_never_fills_a_gap_of_a_current_record(world):
    _run(world, _reader(F1))
    search, passages = _passage_ids(world)
    assert passages
    search.chroma_client.delete_documents(passages)
    article = _record(world)

    reader = _reader(F1, text=("Zotero's own text of the file", "zotero-cache"))
    _run(world, reader)
    assert reader.extracted == [ATT]
    assert _record(world) == article
    assert _passage_ids(world)[1] == [], "the gap stays open"
    assert ATT not in _failures(world), "and the parser tries again next run"


def test_a_cache_stand_in_whose_write_failed_is_indexed_on_the_next_run(world, monkeypatch):
    from zotero_mcp.chroma_client import ChromaClient

    real = ChromaClient.upsert_documents

    def failing(self, *args, **kwargs):
        raise RuntimeError("embedding service down")

    monkeypatch.setattr(ChromaClient, "upsert_documents", failing)
    world.search(_reader(F1))  # the fixture's client
    try:
        world.update(_reader(F1, text=("Zotero's own text of the file", "zotero-cache")))
    except AssertionError:
        pass  # the run reports the failed write
    assert ATT not in world.stored(NAME)

    monkeypatch.setattr(ChromaClient, "upsert_documents", real)
    for automatic in (True, False):
        reader = _reader(F1, text=("Zotero's own text of the file", "zotero-cache"))
        _run(world, reader, automatic=automatic)
        if ATT in world.stored(NAME):
            break
    assert ATT in world.stored(NAME), "the marker does not stop the retry"


def test_a_marker_left_by_an_older_parser_does_not_hold_a_current_record(world):
    _run(world, _reader(F1, text=None))
    _run(world, _reader(F2))
    assert _record(world)[0]["extractor"] == F2
    search, passages = _passage_ids(world)
    search.chroma_client.delete_documents(passages)

    stats = _run(world, _reader(F2), automatic=True)
    assert "reread_files_held" not in stats, "the old parser's marker says nothing about this record"
