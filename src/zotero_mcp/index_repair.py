"""Rebuild an unreadable semantic index from the files it left on disk.

ChromaDB keeps a collection in two places: ``chroma.sqlite3`` holds the
documents and metadata, and one HNSW folder per vector segment holds the
vectors. An update that dies part way through can leave ``chroma.sqlite3`` in
a state ChromaDB refuses to read (#747) while the HNSW files, written at a
different time, are intact. Re-embedding a large full-text library costs hours
and API fees, so ``zotero-mcp repair-db`` reads both directly, keeps every item
whose chunks all check out, and writes them into a fresh index through
:func:`create_chroma_client`. Items that fail a check are left out and listed;
``update-db --fulltext`` embeds them again.

Nothing here writes to the damaged index. SQLite is read from a staged copy,
the new index is built in a sibling directory, and the old one is kept, renamed
to ``<dir>.broken-<timestamp>``, when the new one is swapped in.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import os
import pickle
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .chroma_client import record_key, rename_index_dir

logger = logging.getLogger(__name__)

# Rows read per query. A query that hits a damaged page is split in half until
# it reads, or until the window is this small and is skipped instead: the rows
# lost there only make their items fail validation, so they get re-embedded.
_SCAN_WINDOW = 20_000
_MIN_SCAN_WINDOW = 64

# Chunks written to the new index per call, grouped by whole items.
_ITEMS_PER_BATCH = 200

_REBUILD_HINT = (
    "Rebuild the index instead: zotero-mcp update-db --force-rebuild "
    "(this embeds the whole library again, which a paid embedding API bills)"
)

# Records read through ChromaDB per call when checking an index with no saved vector files.
_PROBE_PAGE = 1000

ARTICLES = "articles"
PASSAGES = "passages"


class RepairError(Exception):
    """The index cannot be repaired; the message says why and what to do."""


@dataclass
class RepairReport:
    """What a repair (or a dry run) found and did."""

    persist_directory: str
    dry_run: bool
    items_kept: int = 0
    chunks_kept: int = 0
    excluded: dict[str, str] = field(default_factory=dict)
    header_page_count_fixed: bool = False
    skipped_rows: int = 0
    broken_directory: str | None = None
    report_path: str | None = None
    # Collections with no saved vector files; update-db embeds their items again.
    collections_left_out: list[str] = field(default_factory=list)
    # The index has no saved vector files, and ChromaDB reads every record of
    # it with its vector: a small index, healthy, with nothing to repair.
    nothing_to_repair: bool = False
    records_readable: int = 0


# --- SQLite ------------------------------------------------------------------


def _clone_or_copy(src: Path, dst: Path) -> None:
    """Copy-on-write clone where the filesystem has it (APFS, Btrfs, XFS), else a copy.

    A clone of a 20 GB database is instant and takes no space until written.
    """
    flag = {"darwin": "-c"}.get(sys.platform, "--reflink=auto" if sys.platform.startswith("linux") else None)
    if flag:
        try:
            subprocess.run(["cp", flag, str(src), str(dst)], check=True, capture_output=True)
            return
        except (OSError, subprocess.CalledProcessError):
            dst.unlink(missing_ok=True)
    shutil.copyfile(src, dst)


def _fix_header_page_count(path: Path) -> bool:
    """Make the header's page count cover the whole file. True if it was short.

    SQLite trusts the page count in the header when the "version-valid-for"
    stamp matches the change counter, and treats any page past it as not part
    of the database. A write that grew the file and was then cut off can leave
    tables pointing at those pages, which SQLite reports as "database disk
    image is malformed". Counting them in again lets the rows be read; pages
    nothing points at are harmless.
    """
    with open(path, "r+b") as f:
        header = f.read(100)
        if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
            raise RepairError(f"{path} is not an SQLite database. {_REBUILD_HINT}")
        page_size = struct.unpack_from(">H", header, 16)[0]
        page_size = 65536 if page_size == 1 else page_size
        page_count = struct.unpack_from(">I", header, 28)[0]
        change_counter = struct.unpack_from(">I", header, 24)[0]
        valid_for = struct.unpack_from(">I", header, 92)[0]
        file_pages = os.path.getsize(path) // page_size
        if valid_for != change_counter or page_count >= file_pages:
            return False
        f.seek(28)
        f.write(struct.pack(">I", file_pages))
        return True


def _scan_rows(
    con: sqlite3.Connection, table: str, columns: str, on_skip: Callable[[int], None]
) -> Iterator[tuple]:
    """Yield every readable row of ``table`` by rowid ranges, never through an index.

    Indexes are what an interrupted write damages most, and the new index
    rebuilds them anyway. A range that fails to read is split until it reads
    or is too small to bother, then skipped; ``on_skip`` gets the rowid span.
    """
    try:
        top = con.execute(f"SELECT max(rowid) FROM {table}").fetchone()[0] or 0
    except sqlite3.DatabaseError as e:
        raise RepairError(f"cannot read the {table} table ({e}). {_REBUILD_HINT}") from e
    query = f"SELECT {columns} FROM {table} WHERE rowid BETWEEN ? AND ?"
    pending = [(lo, min(lo + _SCAN_WINDOW - 1, top)) for lo in range(1, top + 1, _SCAN_WINDOW)]
    pending.reverse()
    while pending:
        lo, hi = pending.pop()
        try:
            rows = con.execute(query, (lo, hi)).fetchall()
        except sqlite3.DatabaseError:
            if hi - lo + 1 <= _MIN_SCAN_WINDOW:
                on_skip(hi - lo + 1)
                continue
            mid = (lo + hi) // 2
            pending += [(mid + 1, hi), (lo, mid)]
            continue
        yield from rows


def _seq_id(value: Any) -> int:
    # Older ChromaDB stored sequence ids as big-endian blobs.
    return int.from_bytes(value, "big") if isinstance(value, bytes) else int(value)


# --- HNSW --------------------------------------------------------------------


class _DataOnlyUnpickler(pickle.Unpickler):
    """``index_metadata.pickle`` is a dict of dicts, strs and ints; refuse anything else."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


@dataclass
class _HnswVectors:
    rows: np.ndarray  # (elements, bytes per element), memory-mapped
    data_offset: int
    dim: int
    label_to_row: dict[int, int]
    id_to_label: dict[str, int]

    def get(self, row_numbers: list[int]) -> np.ndarray:
        order = np.argsort(row_numbers)
        picked = np.ascontiguousarray(
            self.rows[np.asarray(row_numbers)[order], self.data_offset:self.data_offset + self.dim * 4]
        )
        out = np.empty((len(row_numbers), self.dim), dtype=np.float32)
        out[order] = picked.view("<f4").reshape(len(row_numbers), self.dim)
        return out


def _open_hnsw(segment_dir: Path, dim: int) -> _HnswVectors:
    """Map the vectors of a persisted hnswlib index, after checking its layout.

    ``header.bin`` is a 4-byte format version followed by hnswlib's own
    header; ``data_level0.bin`` holds one fixed-size record per element: the
    level-0 neighbour list, the vector, then the 8-byte label.
    """
    unsupported = f"unsupported vector index format in {segment_dir}. {_REBUILD_HINT}"
    try:
        header = (segment_dir / "header.bin").read_bytes()
        (version,) = struct.unpack_from("<I", header, 0)
        (offset_level0, max_elements, count, size_per_element, label_offset, data_offset,
         *_rest) = struct.unpack_from("<QQQQQQiIQQQdQ", header, 4)
    except (OSError, struct.error) as e:
        raise RepairError(unsupported) from e
    data_path = segment_dir / "data_level0.bin"
    if (
        version != 1
        or offset_level0 != 0
        or count > max_elements
        or label_offset - data_offset != dim * 4
        or label_offset + 8 != size_per_element
        or not data_path.exists()
        or data_path.stat().st_size < count * size_per_element
    ):
        raise RepairError(unsupported)

    try:
        with open(segment_dir / "index_metadata.pickle", "rb") as f:
            meta = _DataOnlyUnpickler(io.BufferedReader(f)).load()
        id_to_label = meta["id_to_label"]
    except Exception as e:
        raise RepairError(f"cannot read {segment_dir / 'index_metadata.pickle'} ({e}). {_REBUILD_HINT}") from e

    rows = np.memmap(data_path, dtype=np.uint8, mode="r", shape=(count, size_per_element))
    labels = np.ascontiguousarray(rows[:, label_offset:label_offset + 8]).view("<u8").ravel()
    # hnswlib marks a deleted element in byte 2 of its level-0 list header.
    live = np.flatnonzero((rows[:, 2] & 1) == 0)
    label_to_row = {int(labels[i]): int(i) for i in live}
    return _HnswVectors(rows, data_offset, dim, label_to_row, id_to_label)


# --- validation ----------------------------------------------------------------


def _chunk_number(doc_id: str) -> int | None:
    if "#" not in doc_id:
        return None
    tail = doc_id.split("#", 1)[1]
    return int(tail) if tail.isdigit() else -1


def _metadata_value(string_value, int_value, float_value, bool_value):
    if bool_value is not None:
        return bool(bool_value)
    if int_value is not None:
        return int_value
    if float_value is not None:
        return float_value
    return string_value


def _check_item(
    item_key: str,
    doc_ids: list[str],
    metadata: dict[str, dict[str, Any]],
    vectors: _HnswVectors,
) -> tuple[list[str], list[int], list[str], list[dict]] | str:
    """Return (ids, vector rows, documents, metadatas), or why the item is left out.

    The checks are the invariants zotero-mcp writes: the id is ``KEY`` or
    ``KEY#n``, the metadata names the same item and chunk, the chunks run
    0..n_chunks-1 without gaps, and every chunk has a document and a vector.
    """
    # A bare record ``KEY`` may sit beside passages ``KEY#n`` when it is an
    # attachment's own record (``file_stamp``), or a current-shape record of a
    # rewritten item next to legacy passages not cleaned up yet. The record and
    # the passages are two units, each checked on its own below. A legacy
    # whole-document record beside passages is a half-written item.
    from .semantic_search import _is_legacy_record

    bare = [d for d in doc_ids if _chunk_number(d) is None]
    own = None
    if len(bare) == 1 and len(bare) < len(doc_ids):
        record = metadata.get(bare[0]) or {}
        if "file_stamp" in record or not _is_legacy_record(record):
            own = bare[0]
            doc_ids = [d for d in doc_ids if d != own]
    numbers = [_chunk_number(d) for d in doc_ids]
    chunked = numbers[0] is not None
    if any((n is not None) != chunked for n in numbers) or (not chunked and len(doc_ids) > 1):
        return "mixed chunked and unchunked ids"
    if chunked:
        order = sorted(range(len(doc_ids)), key=lambda i: numbers[i])
        doc_ids = [doc_ids[i] for i in order]
        if sorted(numbers) != list(range(len(doc_ids))):
            return "chunks missing"

    ids, rows, documents, metadatas = [], [], [], []
    for n, doc_id in enumerate(([own] if own else []) + doc_ids):
        if own:
            n -= 1  # the attachment record is not chunk 0
        meta = dict(metadata.get(doc_id) or {})
        document = meta.pop("chroma:document", None)
        meta = {k: v for k, v in meta.items() if not k.startswith("chroma:")}
        if not isinstance(document, str) or not document:
            return "chunk without document"
        if meta.get("item_key", item_key) != item_key:
            return "metadata names another item"
        if chunked and doc_id != own and meta.get("chunk_index", n) != n:
            return "metadata names another chunk"
        if chunked and doc_id != own and n == 0 and meta.get("n_chunks", len(doc_ids)) != len(doc_ids):
            return "chunks missing"
        row = vectors.label_to_row.get(vectors.id_to_label.get(doc_id, -1))
        if row is None:
            return "chunk without vector"
        ids.append(doc_id)
        rows.append(row)
        documents.append(document)
        metadatas.append(meta)
    return ids, rows, documents, metadatas


# --- repair --------------------------------------------------------------------


def _locate(con: sqlite3.Connection, collection_name: str) -> tuple[str, int, str, str]:
    """(collection id, dimension, metadata segment id, vector segment id)."""
    try:
        row = con.execute(
            "SELECT id, dimension FROM collections WHERE name = ?", (collection_name,)
        ).fetchone()
        if not row:
            raise RepairError(f"no collection named {collection_name!r} in the index. {_REBUILD_HINT}")
        collection_id, dim = row
        segments = dict(con.execute(
            "SELECT scope, id FROM segments WHERE collection = ?", (collection_id,)
        ).fetchall())
    except sqlite3.DatabaseError as e:
        raise RepairError(f"cannot read the index catalog ({e}). {_REBUILD_HINT}") from e
    if not dim or "METADATA" not in segments or "VECTOR" not in segments:
        raise RepairError(f"the index catalog is incomplete. {_REBUILD_HINT}")
    return collection_id, int(dim), segments["METADATA"], segments["VECTOR"]


def _pending_item_keys(
    con: sqlite3.Connection, collection_id: str, segment_ids: tuple[str, str], on_skip
) -> set[str]:
    """Items with writes in the queue that some segment has not applied yet.

    Their rows may be half old and half new, so they are left out.
    """
    try:
        applied = [
            _seq_id(v) for (sid, v) in con.execute("SELECT segment_id, seq_id FROM max_seq_id")
            if sid in segment_ids
        ]
    except sqlite3.DatabaseError:
        applied = []
    cutoff = min(applied) if len(applied) == len(segment_ids) else -1
    keys = set()
    for seq_id, topic, doc_id in _scan_rows(con, "embeddings_queue", "seq_id, topic, id", on_skip):
        if topic and topic.endswith(collection_id) and _seq_id(seq_id) > cutoff and doc_id:
            keys.add(record_key(doc_id))
    return keys


@dataclass
class _Source:
    """One collection of the index being repaired."""

    name: str
    level: str
    collection_id: str
    dim: int
    meta_segment: str
    vector_segment: str
    vectors: _HnswVectors
    pending: set[str] = field(default_factory=set)


def _locate_sources(
    con: sqlite3.Connection,
    persist_dir: Path,
    collection_name: str,
    report: RepairReport,
    progress: Callable[[str], None],
) -> tuple[list[_Source], list[str]]:
    """The collections there are vectors to recover from, and those without saved vector files.

    Small collections keep their vectors in ChromaDB's write log in
    ``chroma.sqlite3`` until 1000 documents, so a small one has no saved vector
    files even in a healthy index. Beside a collection that has them, that
    loses only the small collection's vectors, and update-db embeds them
    again, so it does not stop the repair of the other one. With no saved
    vector files at all the caller decides (see ``repair_index``).
    """
    from .chroma_client import passage_collection_name

    names = [(collection_name, ARTICLES)]
    passages = passage_collection_name(collection_name)
    try:
        if con.execute("SELECT 1 FROM collections WHERE name = ?", (passages,)).fetchone():
            names.append((passages, PASSAGES))
    except sqlite3.DatabaseError as e:
        raise RepairError(f"cannot read the index catalog ({e}). {_REBUILD_HINT}") from e

    sources: list[_Source] = []
    unsaved: list[str] = []
    for name, level in names:
        # No dimension means nothing was ever written, as in the new article
        # collection of a migrated index before its first update-db.
        row = con.execute("SELECT dimension FROM collections WHERE name = ?", (name,)).fetchone()
        if row is not None and not row[0] and len(names) > 1:
            report.collections_left_out.append(name)
            progress(f"{name} is empty; update-db will embed its items.")
            continue
        collection_id, dim, meta_segment, vector_segment = _locate(con, name)
        segment_dir = persist_dir / vector_segment
        # A small collection can have a header with no metadata beside it yet.
        if not all((segment_dir / f).exists() for f in ("header.bin", "index_metadata.pickle")):
            unsaved.append(name)
            continue
        sources.append(_Source(
            name, level, collection_id, dim, meta_segment, vector_segment, _open_hnsw(segment_dir, dim)
        ))
    if sources:
        for name in unsaved:
            report.collections_left_out.append(name)
            progress(f"{name} has no saved vector files; update-db will embed its items again.")
    return sources, unsaved


def _readable_through_chromadb(
    con: sqlite3.Connection, staged: Path, persist_dir: Path, names: list[str], work_dir: Path
) -> int | None:
    """How many records ChromaDB reads, each with its vector, from a copy of the index; None if it cannot.

    For an index with no saved vector files: a small one keeps its vectors in
    ChromaDB's write log, so it is healthy when ChromaDB reads every record the
    metadata segment holds. The copy (the staged database and the collections'
    vector folders) is opened, never the index itself, and read in pages.
    """
    import chromadb
    from chromadb.config import Settings

    from .chroma_client import release_chroma_clients

    probe = work_dir / "probe"
    probe.mkdir()
    expected: dict[str, tuple[int, int]] = {}
    try:
        for name in names:
            _collection_id, dim, meta_segment, vector_segment = _locate(con, name)
            count = con.execute(
                "SELECT count(*) FROM embeddings WHERE segment_id = ?", (meta_segment,)
            ).fetchone()[0]
            expected[name] = (dim, count)
            if (persist_dir / vector_segment).is_dir():
                shutil.copytree(persist_dir / vector_segment, probe / vector_segment)
        _clone_or_copy(staged, probe / "chroma.sqlite3")
    except (RepairError, sqlite3.DatabaseError, OSError) as e:
        logger.debug(f"cannot stage the index for a read check: {e}")
        return None

    client = None
    try:
        client = chromadb.PersistentClient(path=str(probe), settings=Settings(anonymized_telemetry=False))
        total = 0
        for name, (dim, count) in expected.items():
            collection = client.get_collection(name, embedding_function=None)
            if collection.count() != count:
                return None
            for offset in range(0, count, _PROBE_PAGE):
                got = collection.get(include=["embeddings"], limit=_PROBE_PAGE, offset=offset)
                vectors = got.get("embeddings")
                expect = min(_PROBE_PAGE, count - offset)
                if vectors is None or len(got["ids"]) != expect or len(vectors) != expect:
                    return None
                array = np.asarray(vectors, dtype=np.float32)
                if array.shape != (expect, dim) or not np.isfinite(array).all():
                    return None
            total += count
        return total
    except Exception as e:
        logger.debug(f"ChromaDB cannot read the index: {e}")
        return None
    finally:
        client = None
        release_chroma_clients()
        gc.collect()


def _copy_collection(
    source: _Source,
    work_db: sqlite3.Connection,
    target: Any,
    report: RepairReport,
    progress: Callable[[str], None],
) -> set[str]:
    """Check one collection's items and write the good ones; returns the keys kept."""
    row_ids: dict[str, int] = {}
    for rid, doc_id in work_db.execute("SELECT id, doc_id FROM emb WHERE segment = ?", (source.meta_segment,)):
        if doc_id in row_ids:  # a torn page can repeat a row; trust neither copy
            row_ids[doc_id] = -1
        else:
            row_ids[doc_id] = rid
    by_item: dict[str, list[str]] = defaultdict(list)
    for doc_id in row_ids:
        by_item[record_key(doc_id)].append(doc_id)
    progress(f"Found {len(row_ids)} chunks in {len(by_item)} items in {source.name}.")

    excluded: dict[str, str] = {}
    chunks_kept = 0
    keys = sorted(by_item)
    for start in range(0, len(keys), _ITEMS_PER_BATCH):
        batch_keys = keys[start:start + _ITEMS_PER_BATCH]
        metadata, conflicted = _load_metadata(
            work_db, [(d, row_ids[d]) for k in batch_keys for d in by_item[k] if row_ids[d] != -1]
        )
        ids, rows, documents, metadatas = [], [], [], []
        for key in batch_keys:
            if key in source.pending:
                excluded[key] = "write still queued"
                continue
            if any(row_ids[d] == -1 or d in conflicted for d in by_item[key]):
                excluded[key] = "duplicate or conflicting rows"
                continue
            checked = _check_item(key, by_item[key], metadata, source.vectors)
            if isinstance(checked, str):
                excluded[key] = checked
                continue
            for acc, part in zip((ids, rows, documents, metadatas), checked):
                acc += part
        if not ids:
            continue
        embeddings = source.vectors.get(rows)
        norms = np.linalg.norm(embeddings, axis=1)
        bad = {record_key(ids[i]) for i in np.flatnonzero(~np.isfinite(norms) | (norms == 0))}
        if bad:
            for key in bad:
                excluded[key] = "invalid vector"
            keep = [i for i, d in enumerate(ids) if record_key(d) not in bad]
            ids = [ids[i] for i in keep]
            documents = [documents[i] for i in keep]
            metadatas = [metadatas[i] for i in keep]
            embeddings = embeddings[keep]
        chunks_kept += len(ids)
        if target is not None and ids:
            target.upsert_embeddings(documents, metadatas, ids, embeddings)
        done = min(start + _ITEMS_PER_BATCH, len(keys))
        if done % (_ITEMS_PER_BATCH * 25) == 0 or done == len(keys):
            progress(f"  {done}/{len(keys)} items checked, {chunks_kept} chunks kept")

    report.chunks_kept += chunks_kept
    suffix = " (passages)" if source.level == PASSAGES else ""
    report.excluded.update({key: reason + suffix for key, reason in excluded.items()})
    return set(by_item) - set(excluded)


def repair_index(
    config_path: str | None = None,
    *,
    dry_run: bool = False,
    progress: Callable[[str], None] = print,
) -> RepairReport:
    """Rebuild the configured semantic index from its own files.

    ``dry_run`` checks everything and reports what would be kept, writing
    nothing but a temporary working copy that is removed afterwards.
    """
    from .chroma_client import create_chroma_client, read_index_layout, release_chroma_clients
    from .config import resolve_chroma_dir

    collection_name = "zotero_library"
    configured_dir = None
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            section = json.load(f).get("semantic_search", {})
        collection_name = section.get("collection_name", collection_name)
        configured_dir = section.get("persist_directory")
    persist_dir = resolve_chroma_dir(configured_dir)
    source_db = persist_dir / "chroma.sqlite3"
    if not source_db.exists():
        raise RepairError(f"no index at {persist_dir}; nothing to repair. Run: zotero-mcp update-db")

    report = RepairReport(persist_directory=str(persist_dir), dry_run=dry_run)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    new_dir = persist_dir.with_name(f"{persist_dir.name}.repair-{stamp}")

    def skipped(n: int) -> None:
        report.skipped_rows += n

    with tempfile.TemporaryDirectory(prefix=".repair-work-", dir=persist_dir.parent) as work:
        work_dir = Path(work)
        staged = work_dir / "source.sqlite3"
        progress(f"Staging a copy of {source_db} ...")
        _clone_or_copy(source_db, staged)
        report.header_page_count_fixed = _fix_header_page_count(staged)
        if report.header_page_count_fixed:
            progress("The database header undercounted its pages (an interrupted write); corrected in the copy.")

        src = sqlite3.connect(f"file:{staged}?mode=ro", uri=True)
        sources, unsaved = _locate_sources(src, persist_dir, collection_name, report, progress)
        if not sources:
            # A corrected header means the database was damaged, whatever
            # ChromaDB makes of the corrected copy.
            readable = None if report.header_page_count_fixed else _readable_through_chromadb(
                src, staged, persist_dir, unsaved, work_dir
            )
            src.close()
            if readable is None:
                raise RepairError(
                    "the index has no saved vector files (small indexes keep their vectors in "
                    f"chroma.sqlite3 until 1000 documents), and ChromaDB cannot read it. {_REBUILD_HINT}"
                )
            report.nothing_to_repair = True
            report.records_readable = readable
            return report
        for source in sources:
            progress(f"Vector index {source.name}: {len(source.vectors.label_to_row)} live vectors "
                     f"of dimension {source.dim}.")

        need = int(source_db.stat().st_size * 1.3) + sum(source.vectors.rows.nbytes for source in sources)
        free = shutil.disk_usage(persist_dir.parent).free
        if not dry_run and free < need:
            raise RepairError(
                f"not enough free disk space: the rebuild needs about {need / 2**30:.1f} GB "
                f"and {free / 2**30:.1f} GB is free on {persist_dir.parent}."
            )

        # Copy what is needed into a clean working database, by full scans.
        work_db = sqlite3.connect(work_dir / "work.sqlite3")
        work_db.execute("CREATE TABLE emb (id INTEGER, doc_id TEXT, segment TEXT)")
        work_db.execute("CREATE TABLE meta (id INTEGER, key TEXT, s, i, f, b)")
        progress("Reading documents and metadata ...")
        wanted_segments = {source.meta_segment for source in sources}
        for batch in _batched(_scan_rows(src, "embeddings", "id, segment_id, embedding_id", skipped)):
            work_db.executemany(
                "INSERT INTO emb VALUES (?, ?, ?)",
                [(rid, doc_id, seg) for rid, seg, doc_id in batch if seg in wanted_segments and isinstance(doc_id, str)],
            )
        for batch in _batched(_scan_rows(
            src, "embedding_metadata", "id, key, string_value, int_value, float_value, bool_value", skipped
        )):
            work_db.executemany("INSERT INTO meta VALUES (?, ?, ?, ?, ?, ?)", batch)
        work_db.execute("CREATE INDEX meta_id ON meta(id)")
        for source in sources:
            source.pending = _pending_item_keys(
                src, source.collection_id, (source.meta_segment, source.vector_segment), skipped
            )
        src.close()

        target = None
        if not dry_run:
            target = create_chroma_client(config_path, persist_directory=str(new_dir))
            # Keep the index's shape. An index with its passages in the article
            # collection is rebuilt that way; migrating it is a separate step.
            target.route_passages = any(source.level == PASSAGES for source in sources)

        kept_items: set[str] = set()
        for source in sources:
            kept_items |= _copy_collection(source, work_db, target, report, progress)
        work_db.close()
        report.items_kept = len(kept_items)

    if target is not None:
        layout = read_index_layout(str(new_dir), collection_name)
        written = layout["article_records"] + layout["passage_records"]
        if written != report.chunks_kept:
            raise RepairError(
                f"the rebuilt index at {new_dir} holds {written} chunks, expected "
                f"{report.chunks_kept}; the old index was left in place."
            )
        del target
        release_chroma_clients()
        # The old index's vector files are memory-mapped by `sources` (see _open_hnsw).
        # Windows cannot rename a directory that holds a mapped file, so let go of them first.
        sources = source = None
        gc.collect()
        broken_dir = persist_dir.with_name(f"{persist_dir.name}.broken-{stamp}")
        try:
            rename_index_dir(persist_dir, broken_dir)
        except PermissionError as e:  # Windows: something still has the index files open
            raise RepairError(
                f"the rebuilt index is ready at {new_dir}, but {persist_dir} could not be renamed ({e}). "
                f"Stop every Zotero MCP server and client using it, then rename {persist_dir} out of the way "
                f"and {new_dir} to {persist_dir.name}."
            ) from e
        rename_index_dir(new_dir, persist_dir)
        report.broken_directory = str(broken_dir)

    report_path = persist_dir.with_name(f"{persist_dir.name}.repair-{stamp}.json")
    report_path.write_text(json.dumps({
        "dry_run": dry_run,
        "items_kept": report.items_kept,
        "chunks_kept": report.chunks_kept,
        "header_page_count_fixed": report.header_page_count_fixed,
        "skipped_rows": report.skipped_rows,
        "broken_directory": report.broken_directory,
        "excluded": report.excluded,
        "collections_left_out": report.collections_left_out,
    }, indent=1))
    report.report_path = str(report_path)
    return report


def _batched(rows: Iterator[tuple], size: int = 50_000) -> Iterator[list[tuple]]:
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _load_metadata(
    work_db: sqlite3.Connection, docs: list[tuple[str, int]]
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Metadata keyed by document id, and the ids whose metadata contradicts itself.

    A torn page can repeat a row with a different value; neither copy can be
    trusted, so the chunk is reported rather than one value picked.
    """
    by_row: dict[int, dict[str, Any]] = defaultdict(dict)
    conflicted_rows: set[int] = set()
    wanted = [rid for _doc_id, rid in docs]
    for i in range(0, len(wanted), 900):
        part = wanted[i:i + 900]
        query = f"SELECT id, key, s, i, f, b FROM meta WHERE id IN ({','.join('?' * len(part))})"
        for rid, key, s, iv, fv, bv in work_db.execute(query, part):
            value = _metadata_value(s, iv, fv, bv)
            if by_row[rid].setdefault(key, value) != value:
                conflicted_rows.add(rid)
    metadata = {doc_id: by_row[rid] for doc_id, rid in docs if rid in by_row}
    return metadata, {doc_id for doc_id, rid in docs if rid in conflicted_rows}
