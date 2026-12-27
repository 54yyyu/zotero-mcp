"""Move a chunked index from one collection to two, without re-embedding (#769).

A chunked index built before the split holds its passages in the article
collection. ``zotero-mcp migrate-index`` renames that collection to the passage
collection and creates a new, empty article collection. The rename is one SQLite
transaction, keeps every vector where it is on disk, and needs no extra space,
however many passages there are.

Renaming also matters for memory. Deleting the passages from the article
collection would not shrink its vector index, which ChromaDB loads in full,
deleted records included, so article searches would stay as expensive as before.

Mixed indexes need a little more: records with a bare ``KEY`` id were article
vectors, so they move to the new article collection using their stored vectors.
Each batch is written to its destination before it is deleted from its source,
so a rerun carries on where it left off if ChromaDB can still read the index.

This does not embed anything. Article vectors are missing after a migration, and
the next ``update-db`` finds and embeds them through its normal gap fill.

The second step re-keys the passages (#826). Before the item-keyed index a
passage ``KEY#n`` belonged to its parent item and carried the item's whole
metadata; now it belongs to its attachment, ``ATT#n``, and carries only its
own. Passages that carry ``title`` are the old ones. Each item's passages are
written under the attachment's key with the same vectors, offsets shifted past
the metadata text the old chunk 0 began with, then the old ids are deleted.
An item whose attachment cannot be told with certainty loses its passages
instead, and the next ``update-db`` embeds them again: a wrong guess would
leave text searchable under the wrong file.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .extract import select_attachment_rows

logger = logging.getLogger(__name__)

_MOVE_BATCH = 500
# Items re-keyed per round: a handful of ChromaDB calls for the whole round.
_REKEY_BATCH = 200


class MigrationError(Exception):
    """The index cannot be migrated; the message says why and what to do."""


class _BackupVolumeError(MigrationError):
    """The backup destination cannot enforce private permissions."""


@dataclass
class MigrationReport:
    """What a migration (or a dry run) found and did."""

    persist_directory: str
    dry_run: bool
    needed: bool = False
    renamed: bool = False
    passage_records: int = 0
    moved_articles: int = 0
    moved_passages: int = 0
    items_needing_articles: int = 0
    # Re-keying legacy passages. ``legacy_*`` is what the index held when the
    # run began; the rest is what was done (what would be done, in a dry run).
    legacy_passages: int = 0
    legacy_items: int = 0
    rekeyed_items: int = 0
    rekeyed_passages: int = 0
    dropped_items: int = 0
    dropped_passages: int = 0
    # Left as they are because the source attachment could not be identified.
    skipped_items: int = 0
    skipped_passages: int = 0
    # Left as they are because the run may not drop (an update); ``migrate-index`` would.
    held_items: int = 0
    held_passages: int = 0
    # Items whose re-key failed part way (their old passages are still there; a rerun carries on).
    failed_items: int = 0
    # Attachments whose record or passages had no ``parent_hint`` when the run
    # began, and the records given one (0 in a dry run).
    parent_hints_missing: int = 0
    parent_hints_set: int = 0
    # Article records in the 0.17 layout: nothing to migrate, they keep working.
    legacy_records: int = 0


_note_committed_write: Callable[[], None] | None = None


def _after_rename() -> None:
    """Runs right after the rename, so a test can kill the process at that point."""
    if _note_committed_write is not None:
        _note_committed_write()


def _after_rekey_upsert() -> None:
    """Runs after an item's passages are written under the attachment's key, before the old ones go."""
    if _note_committed_write is not None:
        _note_committed_write()


def _delete_moved(collection: Any, ids: list[str]) -> None:
    collection.delete(ids=ids)
    if _note_committed_write is not None:
        _note_committed_write()


def _ids_in(db: Path, collection_name: str, *, passages: bool) -> list[str]:
    """Record ids of one level in one collection, from SQLite, without loading vectors."""
    condition = "LIKE '%#%'" if passages else "NOT LIKE '%#%'"
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute(
            f"""
            SELECT e.embedding_id
            FROM embeddings e
            JOIN segments s ON e.segment_id = s.id
            JOIN collections c ON s.collection = c.id
            WHERE c.name = ? AND s.scope = 'METADATA' AND e.embedding_id {condition}
            """,
            (collection_name,),
        ).fetchall()
    finally:
        con.close()
    return sorted(row[0] for row in rows)


def _move(
    source: Any,
    destination: Any,
    ids: list[str],
    progress: Callable[[str], None],
    *,
    keep_existing: bool = False,
) -> int:
    """Write ``ids`` to ``destination`` with their stored vectors, then delete them from ``source``.

    With ``keep_existing``, a record already in the destination wins and the
    source's copy is only deleted. Returns how many records were handled.
    """
    moved = 0
    for start in range(0, len(ids), _MOVE_BATCH):
        part = ids[start:start + _MOVE_BATCH]
        got = source.get(ids=part, include=["embeddings", "documents", "metadatas"])
        found = got["ids"]
        positions = list(range(len(found)))
        if keep_existing and found:
            existing = set(destination.get(ids=found, include=[])["ids"])
            positions = [i for i in positions if found[i] not in existing]
        if positions:
            destination.upsert(
                ids=[found[i] for i in positions],
                documents=[got["documents"][i] for i in positions],
                metadatas=[got["metadatas"][i] for i in positions],
                embeddings=[got["embeddings"][i] for i in positions],
            )
            if _note_committed_write is not None:
                _note_committed_write()
        if found:
            _delete_moved(source, found)
        moved += len(found)
        progress(f"  moved {moved}/{len(ids)} records")
    return moved


# What the old chunk 0 tells about its item: where its text came from, and the
# text itself (the metadata prefix and, after it, the file's).
_FIRST_PASSAGE_FIELDS = (
    "fulltext_source", "attachment_keys", "attachment_priority", "group_id",
    "title", "creators", "publication", "tags", "chroma:document",
)


class _Unknown:
    """Zotero could not be asked which attachment an item's passages came from."""

    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = _Unknown()


@dataclass
class LegacyItem:
    """One regular item's legacy passages, as stored."""

    key: str
    passages: list[tuple[str, str]]  # (id, collection name), in chunk order
    first: dict[str, Any]  # stored fields of the first surviving passage (chunk 0 unless it is gone)


def legacy_items(persist_dir: str, collection_name: str) -> list[LegacyItem]:
    """Every item with legacy passages, read-only from SQLite (nothing is opened through ChromaDB)."""
    from .chroma_client import read_legacy_passage_ids, read_stored_fields

    found = read_legacy_passage_ids(persist_dir, collection_name)
    # Every passage carries the item's metadata, so whichever survives says as much as chunk 0.
    firsts = [passages[0] for passages in found.values()]
    stored = read_stored_fields(persist_dir, firsts, _FIRST_PASSAGE_FIELDS)
    return [LegacyItem(key, passages, stored.get(passages[0], {})) for key, passages in sorted(found.items())]


class LocalSources:
    """Tells which attachment a legacy item's passages were cut from.

    ``reader`` is a ``LocalZoteroReader`` (None when there is no local Zotero:
    only web-API indexes can then be re-keyed). The answer is the attachment
    key, or None when it cannot be told for certain.
    """

    def __init__(self, reader: Any = None, config_path: str | None = None) -> None:
        self.reader = reader
        self.config_path = config_path
        self._targets: dict[str, Any] = {}
        self._prefixes: dict[str, str] = {}
        self._looked_up: dict[str, Any] = {}

    def prefetch(self, items: list[LegacyItem]) -> None:
        """Look the items up in Zotero together: one keyed query per library, not one scan per item.

        Without it (or when the reader cannot, or the query fails) each item
        is looked up on its own in ``attachment_for``.
        """
        by_many = getattr(self.reader, "get_text_items_by_keys", None)
        if by_many is None:
            return
        libraries: dict[int | None, list[str]] = {}
        for item in items:
            group = item.first.get("group_id")
            libraries.setdefault(None if group is None else int(group), []).append(item.key)
        try:
            for group, keys in libraries.items():
                found = by_many(keys, group)
                if not isinstance(found, dict):
                    return
                for key in keys:
                    self._looked_up[key] = found.get(key)
        except Exception as e:
            logger.warning(f"Could not look the items up in Zotero together ({e}); one by one instead")
            self._looked_up.clear()

    def attachment_for(self, item: LegacyItem) -> str | None | _Unknown:
        """The attachment ``item``'s passages came from, if it can be told for certain.

        A web-API index recorded it (``fulltext_source`` is
        ``web-api:attachment:<key>``). A local index recorded a fingerprint
        of the item's attachments (records of the oldest versions did not) and
        the priority they were chosen under, so the choice is made again and
        trusted only when a recorded fingerprint and priority are unchanged;
        with several files the largest of the first category is the source,
        as it was chosen before #826. When 0.17 read Zotero's text cache
        (``fulltext_source`` is ``zotero-cache``) the source is the
        attachment whose cache it read, if that is one of the files.

        None is a positive finding (the item is gone from Zotero, has no file
        of the chosen kind, or its attachments or priority have changed): its
        passages cannot be kept. ``UNKNOWN`` means the answer cannot be had
        (Zotero could not be asked, there are several files and no recorded
        fingerprint, or the text cache 0.17 read cannot be found again), which says nothing about the item: its passages must be left as they are.
        """
        from .semantic_search import _WEB_ATTACHMENT_SOURCE

        source = str(item.first.get("fulltext_source") or "")
        if source.startswith(_WEB_ATTACHMENT_SOURCE):
            return source[len(_WEB_ATTACHMENT_SOURCE):] or None
        if self.reader is None or not item.first:
            return UNKNOWN
        try:
            local = (
                self._looked_up.pop(item.key)
                if item.key in self._looked_up
                else self.reader.get_item_by_key(item.key)
            )
            if local is None:
                return None
            rows = self.reader.get_fulltext_meta_for_item(local.item_id)
            fingerprint = ",".join(sorted(row[0] for row in rows))
            stored = item.first.get("attachment_keys")
            if stored is not None and stored != fingerprint:
                return None
            priority = item.first.get("attachment_priority")
            if priority is not None and priority != ",".join(self.reader.attachment_priority):
                return None
            if not rows:
                return None
            targets = self.reader._resolve_extraction_targets(local.item_id)
            # What the database selects, not what happens to be on disk: a file
            # on an unmounted drive, kept on demand, or in a format only
            # Zotero's text cache covers says nothing about where the passages
            # came from, and must not cost the user them.
            selected = select_attachment_rows(rows, self.reader.attachment_priority)
        except Exception as e:
            logger.warning(f"Could not look up {item.key} in Zotero ({e}); its passages are left as they are")
            return UNKNOWN
        if sorted(t.key for t in targets) != selected:
            return UNKNOWN
        if len(targets) > 1 and stored is None:
            # Several files and nothing recorded to say the attachments are
            # the ones the passages were cut from: the update path keeps such
            # an item as it is, so this cannot tell either.
            return UNKNOWN
        if source == "zotero-cache":
            # 0.17 could not parse the chosen file and read the first
            # attachment's ``.zotero-ft-cache``, in the order the reader lists
            # them, which need not be the largest file. Where that cache is of
            # a file the scan does not index, or is gone, filing the passages
            # under the largest file would misfile them: left as they are.
            cached = self._cache_attachment(rows)
            chosen = next((t for t in targets if t.key == cached), None)
            if chosen is None:
                return UNKNOWN
        elif len(targets) == 1:
            chosen = targets[0]
        elif len(targets) > 1:
            # Several files, the attachments unchanged since the passages were
            # written: the choice then was the first category's largest file.
            # A file known only by its text cache has no size to compare.
            if any(t.ft_cache for t in targets):
                return UNKNOWN
            chosen = max(targets, key=lambda t: t.size)
        else:
            return None
        self._targets[chosen.key] = chosen
        self._prefixes[item.key] = _live_prefix(local)
        return chosen.key

    def _cache_attachment(self, rows: list[Any]) -> str | None:
        """The attachment whose ``.zotero-ft-cache`` 0.17.1 read: the first, in listing order, that has text."""
        for row in rows:
            try:
                if self.reader._read_zotero_ft_cache(row[0]):
                    return str(row[0])
            except Exception:
                return None
        return None

    def attachment_parents(self, keys: list[str]) -> dict[str, str | None]:
        """``{attachment key: parent key or None}`` for the ``keys`` Zotero lists; {} when it cannot be asked."""
        if self.reader is None:
            return {}
        try:
            known = self.reader.get_attachment_parents(group_id=None)
        except Exception as e:
            logger.warning(f"Could not read the attachments' parents from Zotero ({e}); no parent hints set")
            return {}
        return {key: known[key] for key in keys if key in known}

    def live_prefix(self, key: str) -> str | None:
        """The metadata text Zotero's current record of ``key`` gives, or None if it was not looked up."""
        return self._prefixes.get(key)

    def remember_stamp(self, attachment_key: str) -> None:
        """Keep the live file's stamp, where a later update finds it to tell a file changed since the re-key.

        The file is not read: hashing every re-keyed file would read gigabytes
        on a large library and download files kept on demand in a cloud drive.
        The first update that needs a hash (to write the attachment record or
        look for a file to reuse) takes it then. The hash cache is no record of
        the re-key either: it is written whenever a file is hashed, so only this
        stamp says what the passages were cut from.
        """
        from . import fulltext_cache

        target = self._targets.get(attachment_key)
        if target is not None:
            fulltext_cache.remember_rekeyed_stamp(target.key, target.file_stamp, config_path=self.config_path)


def _live_prefix(item: Any) -> str:
    """The metadata text a local ``--fulltext`` run put before the file's text.

    That recipe is what the legacy records were written with. It lives here
    as it was, not as ``_create_document_text`` is today, so a later change to
    the current recipe cannot misplace the offsets of records already written.
    """
    from .semantic_search import ZoteroSemanticSearch
    from .utils import format_creators

    # Neither method reads the instance.
    creators = ZoteroSemanticSearch._parse_creators_string(None, item.creators or "")  # type: ignore[arg-type]
    return " ".join(filter(None, [item.title or "", format_creators(creators), item.abstract or ""]))


@contextmanager
def open_sources(config_path: str | None, db_path: str | None = None) -> Iterator[LocalSources]:
    """Sources over this install's Zotero database (``db_path`` beats the configured one), or over nothing when there is no local Zotero."""
    from .utils import is_local_mode

    reader = None
    if is_local_mode():
        section: dict[str, Any] = {}
        if config_path and os.path.exists(config_path):
            with open(config_path) as f:
                section = json.load(f).get("semantic_search", {})
        try:
            from .local_db import LocalZoteroReader

            reader = LocalZoteroReader(
                db_path=db_path or section.get("zotero_db_path"),
                attachment_priority=(section.get("extraction") or {}).get("attachment_priority"),
                config_path=config_path,
            )
        except Exception as e:
            logger.warning(f"Could not open the Zotero database ({e}); only web-API passages can be kept")
    try:
        yield LocalSources(reader, config_path)
    finally:
        close = getattr(reader, "close", None)
        if close:
            close()


def file_text_offset(first_document: str, first: dict[str, Any], live_prefix: str | None) -> int:
    """Where the file's text starts in a legacy item's text (its metadata text, then the file's).

    The legacy chunk 0 begins with that metadata text and a blank line, and the
    passages' offsets count from there. In order of certainty:

    1. the metadata text Zotero gives now, when chunk 0 begins with it;
    2. rebuilt from what chunk 0's metadata stored (title, creators,
       publication, tags): the abstract in between is the unknown, so the text
       ends at the first blank line after the tags, or after the creators when
       there are none;
    3. 0, when nothing identifies a prefix.

    The offsets only place a quote in the file's text, so a miss by an abstract
    paragraph is harmless.
    """
    if live_prefix is not None:
        if not live_prefix.strip():
            return 0
        if first_document.startswith(live_prefix + "\n\n"):
            return len(live_prefix) + 2
    head = " ".join(filter(None, [first.get("title") or "", first.get("creators") or ""]))
    if not head or not first_document.startswith(head):
        return 0
    tail = " ".join(filter(None, [first.get("publication") or "", first.get("tags") or ""]))
    end = first_document.find(f"{tail}\n\n" if tail else "\n\n", len(head))
    return end + len(tail) + 2 if end >= 0 else 0


def _rekeyed(item: LegacyItem, attachment: str, records: list[dict[str, Any]], offset: int) -> list[dict[str, Any]]:
    """The item's passages as ``ATT#n`` records: same vectors, only the passage's own metadata.

    The legacy key is the attachment's parent, so it is the ``parent_hint``.
    """
    from .semantic_search import _LEGACY_METADATA_KEYS

    out = []
    for record in records:
        old = record["metadata"]
        number = int(record["id"].rsplit("#", 1)[1])
        meta: dict[str, Any] = {"item_key": attachment}
        if old.get("group_id") is not None:
            meta["group_id"] = int(old["group_id"])
        meta["chunk_index"] = number
        meta["n_chunks"] = old.get("n_chunks")
        for field_name in ("char_start", "char_end"):
            if old.get(field_name) is not None:
                meta[field_name] = max(0, int(old[field_name]) - offset)
        # ChromaDB's upsert merges into a stored record's metadata: None clears
        # what an earlier run left under this id (and is not stored otherwise).
        meta["page"] = old.get("page")
        meta["section"] = old.get("section")
        meta.update(dict.fromkeys((*_LEGACY_METADATA_KEYS, "date_modified")))
        meta["parent_hint"] = item.key
        out.append({"id": f"{attachment}#{number}", "document": record["document"],
                    "embedding": record["embedding"], "metadata": meta})
    return out


def rekey_legacy_passages(
    persist_dir: str,
    collection_name: str,
    client: Any,
    sources: LocalSources,
    report: MigrationReport,
    progress: Callable[[str], None],
    *,
    config_path: str | None = None,
    drop: bool = True,
) -> None:
    """Re-key the legacy passages of every item to their attachment; fills the report.

    An item whose attachment is known not to be there (``attachment_for`` says
    None) loses its passages, which the next update embeds again: that is
    irreversible and costs embeddings, so only an explicit ``migrate-index``
    (``drop=True``, after its dry run) does it. Without ``drop`` such items
    are left as they are and counted in ``held_items``.

    ``client`` is None for a dry run, which only decides what would happen.
    Items go in rounds of 200, a few ChromaDB calls per round. In each round
    the passages are written under the attachment keys, the article records
    (if any) marked ``rekeyed_to`` and read back, and only then are the old
    ids deleted. If ChromaDB can still read the index after an interruption,
    a rerun carries on from the records already written. Nothing is embedded.
    """
    from . import file_hash

    items = legacy_items(persist_dir, collection_name)
    report.legacy_items = len(items)
    report.legacy_passages = sum(len(item.passages) for item in items)
    with file_hash.batched(config_path):
        for start in range(0, len(items), _REKEY_BATCH):
            batch = items[start:start + _REKEY_BATCH]
            sources.prefetch(batch)
            to_rekey: list[tuple[LegacyItem, str, list[str]]] = []
            to_drop: list[str] = []
            for item in batch:
                attachment = sources.attachment_for(item)
                ids = [doc_id for doc_id, _name in item.passages]
                if attachment is UNKNOWN:
                    report.skipped_items += 1
                    report.skipped_passages += len(ids)
                elif attachment is None and not drop:
                    report.held_items += 1
                    report.held_passages += len(ids)
                elif attachment is None:
                    report.dropped_items += 1
                    report.dropped_passages += len(ids)
                    to_drop.extend(ids)
                else:
                    report.rekeyed_items += 1
                    report.rekeyed_passages += len(ids)
                    to_rekey.append((item, str(attachment), ids))
            if client is not None:
                if to_drop:
                    client.delete_records(to_drop)
                    if _note_committed_write is not None:
                        _note_committed_write()
                for item, ids in _rekey_batch(client, sources, to_rekey):
                    # Its old passages are still there, so nothing is lost and
                    # a rerun carries on from this item; the others go on.
                    report.rekeyed_items -= 1
                    report.rekeyed_passages -= len(ids)
                    report.failed_items += 1
            progress(f"  re-keyed {min(start + _REKEY_BATCH, len(items))}/{len(items)} items")


def _rekey_batch(
    client: Any, sources: LocalSources, batch: list[tuple[LegacyItem, str, list[str]]]
) -> list[tuple[LegacyItem, list[str]]]:
    """Re-key ``batch`` together; the items that failed (their old passages are untouched), with their old ids.

    One read and one write of the passages, one read, update and read back of
    the marks, one delete. Where the batch as a whole fails, its items are
    tried one at a time, so one bad item does not hold the others back.
    """
    if not batch:
        return []
    try:
        return _rekey_together(client, sources, batch)
    except Exception as e:
        # A broken HNSW segment fails the single-item retries below too, and
        # those re-raise it. Some readers only fail for the batch (Windows can
        # report "Nothing found on disk" before the first flush).
        logger.warning(f"Could not re-key {len(batch)} items together ({e}); one at a time instead")
    failed = []
    for item, attachment, ids in batch:
        try:
            _rekey_item(client, sources, item, attachment, ids)
        except Exception as e:
            if "hnsw" in str(e).lower():
                raise
            logger.error(f"Could not re-key the passages of {item.key} ({e}); they stay as they are")
            failed.append((item, ids))
    return failed


def _rekey_together(
    client: Any, sources: LocalSources, batch: list[tuple[LegacyItem, str, list[str]]]
) -> list[tuple[LegacyItem, list[str]]]:
    # An attachment record exists only when an update has already written the
    # file in the new shape: its passages are the current ones.
    present = client.get_metadatas([attachment for _item, attachment, _ids in batch])
    writing = [entry for entry in batch if entry[1] not in present]
    if writing:
        records = {r["id"]: r for r in client.read_records([i for _item, _att, ids in writing for i in ids])}
        written: list[dict[str, Any]] = []
        for item, attachment, ids in writing:
            mine = [records[i] for i in ids if i in records]
            first = next((r for r in mine if r["id"].endswith("#0")), None)
            offset = (
                file_text_offset(first["document"], item.first, sources.live_prefix(item.key)) if first else 0
            )
            written.extend(_rekeyed(item, attachment, mine, offset))
        client.upsert_embeddings(
            documents=[r["document"] for r in written],
            metadatas=[r["metadata"] for r in written],
            ids=[r["id"] for r in written],
            embeddings=[r["embedding"] for r in written],
        )
        _after_rekey_upsert()
        for _item, attachment, _ids in writing:
            sources.remember_stamp(attachment)
    # The article records say their passages moved, so they are not "missing".
    # The whole metadata goes back: not every ChromaDB version merges.
    # The old passages go only once the marks are read back: without one the
    # item would have none and be embedded again by the next update.
    stored = client.get_metadatas([item.key for item, _att, _ids in batch])
    marks = {
        item.key: {**stored[item.key], "rekeyed_to": attachment}
        for item, attachment, _ids in batch
        if item.key in stored and stored[item.key].get("rekeyed_to") != attachment
    }
    if marks:
        client.update_metadatas(list(marks), list(marks.values()))
        if _note_committed_write is not None:
            _note_committed_write()
        landed = client.get_metadatas(list(marks))
    else:
        landed = {}
    failed = []
    deletable: list[str] = []
    for item, attachment, ids in batch:
        if item.key in marks and landed.get(item.key, {}).get("rekeyed_to") != attachment:
            logger.error(f"The mark that {item.key}'s passages moved to {attachment} did not land; they stay as they are")
            failed.append((item, ids))
        else:
            deletable.extend(ids)
    client.delete_records(deletable)
    if _note_committed_write is not None:
        _note_committed_write()
    return failed


def _rekey_item(client: Any, sources: LocalSources, item: LegacyItem, attachment: str, ids: list[str]) -> None:
    # An attachment record exists only when an update has already written the
    # file in the new shape: its passages are the current ones.
    if attachment not in client.get_metadatas([attachment]):
        records = client.read_records(ids)
        first = next((r for r in records if r["id"].endswith("#0")), None)
        offset = (
            file_text_offset(first["document"], item.first, sources.live_prefix(item.key)) if first else 0
        )
        written = _rekeyed(item, attachment, records, offset)
        client.upsert_embeddings(
            documents=[r["document"] for r in written],
            metadatas=[r["metadata"] for r in written],
            ids=[r["id"] for r in written],
            embeddings=[r["embedding"] for r in written],
        )
        _after_rekey_upsert()
        sources.remember_stamp(attachment)
    # The article record says its passages moved, so they are not "missing".
    # The whole metadata goes back: not every ChromaDB version merges.
    # The old passages go only once the mark is read back: without it the
    # item would have none and be embedded again by the next update.
    stored = client.get_metadatas([item.key]).get(item.key)
    if stored is not None and stored.get("rekeyed_to") != attachment:
        client.update_metadatas([item.key], [{**stored, "rekeyed_to": attachment}])
        if _note_committed_write is not None:
            _note_committed_write()
        landed = client.get_metadatas([item.key]).get(item.key)
        if landed is None or landed.get("rekeyed_to") != attachment:
            raise MigrationError(f"the mark that {item.key}'s passages moved to {attachment} did not land")
    client.delete_records(ids)
    if _note_committed_write is not None:
        _note_committed_write()


def _split(
    client: Any,
    report: MigrationReport,
    layout: dict[str, Any],
    unmigrated: bool,
    stray_articles: list[str],
    stray_passages: list[str],
    progress: Callable[[str], None],
) -> None:
    """The split proper: rename an unmigrated index's collection, then move what is in the wrong one."""
    from .chroma_client import passage_collection_name, release_chroma_clients

    collection_name = client.collection_name
    passages_name = passage_collection_name(collection_name)
    if unmigrated:
        if layout["passage_collection_exists"]:
            # Empty, or the index would not count as unmigrated.
            client.client.delete_collection(name=passages_name)
            if _note_committed_write is not None:
                _note_committed_write()
        progress(f"Renaming {collection_name} to {passages_name} ...")
        client.collection.modify(name=passages_name)
        report.renamed = True
        _after_rename()
        progress(f"Creating a new {collection_name} for article vectors ...")
        # The rename left this client's handles pointing at the old state; on
        # Windows the re-key then reads "nothing found on disk". Release
        # ChromaDB's cached client and reopen, which creates the new collection.
        release_chroma_clients()
        client._open()
        client._unmigrated = False

    if stray_articles:
        progress(f"Moving {len(stray_articles)} article records to {collection_name} ...")
        report.moved_articles = _move(client._passages(), client.collection, stray_articles, progress)
    if stray_passages:
        progress(f"Moving {len(stray_passages)} passages to {passages_name} ...")
        report.moved_passages = _move(
            client.collection, client._passages(), stray_passages, progress, keep_existing=True
        )


def split_index(client: Any, progress: Callable[[str], None] = lambda _message: None) -> MigrationReport | None:
    """Split ``client``'s index into an article and a passage collection if it needs it, else None.

    What ``migrate-index`` does first, on a client that is already open (an
    explicit ``update-db`` runs this before re-keying, in the plan's order).
    Moves vectors; embeds nothing.
    """
    from .chroma_client import passage_collection_name, read_index_layout

    layout = read_index_layout(client.persist_directory, client.collection_name)
    unmigrated = layout["unmigrated_passages"] > 0
    db = Path(client.persist_directory) / "chroma.sqlite3"
    stray_passages = [] if unmigrated or not layout["passages_in_article_collection"] else _ids_in(
        db, client.collection_name, passages=True
    )
    if not unmigrated and not stray_passages:
        return None
    report = MigrationReport(persist_directory=client.persist_directory, dry_run=False, needed=True)
    report.passage_records = layout["passage_records"]
    _split(client, report, layout, unmigrated, [], stray_passages, progress)
    if unmigrated:
        # Bare records beside the passages were article vectors: they move to the new collection.
        bare = _ids_in(db, passage_collection_name(client.collection_name), passages=False)
        if bare:
            progress(f"Moving {len(bare)} article records to {client.collection_name} ...")
            report.moved_articles = _move(client._passages(), client.collection, bare, progress)
    return report


def migrate_index(
    config_path: str | None = None,
    *,
    dry_run: bool = False,
    backup: bool = True,
    progress: Callable[[str], None] = print,
    sources: LocalSources | None = None,
    parents_of: Callable[[list[str]], dict[str, str | None]] | None = None,
) -> MigrationReport:
    """Split the configured index into an article and a passage collection, then re-key its passages.

    The split comes first, and only an unmigrated or half-moved index needs it;
    the re-key moves every legacy passage ``KEY#n`` to its attachment's key
    (see the module docstring). A rerun finishes the remaining work if ChromaDB
    can still read the index. Before a writable open, keep a sibling copy
    unless ``backup`` is false. Stop all index users before copying or restoring
    the index. ``sources`` answers which attachment a passage came from and
    defaults to reading the local Zotero database. Attachment records and
    passages written before ``parent_hint`` get one from the same database or
    from ``parents_of`` (the Zotero web API, supplied by the command) when there
    is no local database. Nothing is embedded.
    """
    from .config import resolve_chroma_dir

    collection_name = "zotero_library"
    configured_dir = None
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            section = json.load(f).get("semantic_search", {})
        collection_name = section.get("collection_name", collection_name)
        configured_dir = section.get("persist_directory")
    persist_dir = resolve_chroma_dir(configured_dir)
    backup_dir = None
    origin: dict[str, Any] | None = None

    def prepare_backup() -> None:
        nonlocal origin
        if backup_dir is None:
            raise MigrationError("Cannot back up a filesystem root. Make a separate backup and rerun with --no-backup.")
        origin = _backup_index(persist_dir, backup_dir, collection_name, progress)

    global _note_committed_write

    def note_committed_write() -> None:
        if backup_dir is not None and origin is not None:
            _record_retry_sequence(persist_dir, backup_dir, origin)

    previous_note = _note_committed_write
    _note_committed_write = note_committed_write
    try:
        if backup and not dry_run:
            persist_dir = persist_dir.resolve()
            if persist_dir.name:
                backup_dir = persist_dir.with_name(f"{persist_dir.name}.pre-migrate")
        report = _migrate_index(
            config_path, persist_dir, collection_name,
            dry_run=dry_run, prepare_backup=prepare_backup if backup and not dry_run else None,
            progress=progress, sources=sources, parents_of=parents_of,
        )
        note_committed_write()
        return report
    except _BackupVolumeError:
        raise
    except Exception as e:
        backup_exists = backup_dir is not None and backup_dir.exists()
        invalid_backup = "Invalid pre-migration backup" in str(e)
        if backup_dir is not None and not invalid_backup and (origin is not None or backup_exists):
            if origin is not None:
                _record_retry_sequence(persist_dir, backup_dir, origin)
            recovery = (
                f"Pre-migration backup: {backup_dir}\n"
                f"To restore it, stop all index users, move {persist_dir} aside, "
                "and copy the backup back to that path."
            )
        else:
            recovery = "If the index is unreadable, try zotero-mcp repair-db --dry-run with the same configuration."
        raise MigrationError(f"Migration failed for {persist_dir}: {e}\n{recovery}") from e
    except BaseException:
        # Ctrl-C or a stop signal: record the writes made so far so the next
        # run can reuse this backup.
        note_committed_write()
        raise
    finally:
        _note_committed_write = previous_note


_BACKUP_ORIGIN = ".zotero-mcp-backup-origin.json"


def _file_id(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _collection_ids(db: Path, collection_name: str) -> set[str]:
    from .chroma_client import passage_collection_name

    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)) as con:
        return {
            row[0] for row in con.execute(
                "SELECT id FROM collections WHERE name IN (?, ?)",
                (collection_name, passage_collection_name(collection_name)),
            )
        }


def _write_sequence(db: Path) -> int:
    """Latest Chroma record write. Compaction keeps the last entry in the queue."""
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)) as con:
        return con.execute("SELECT coalesce(max(seq_id), 0) FROM embeddings_queue").fetchone()[0]


def _record_retry_sequence(persist_dir: Path, backup_dir: Path, origin: dict[str, Any]) -> None:
    """Permit retrying this attempt's writes while detecting later index updates."""
    from .utils import write_json_atomic

    try:
        sequence = _write_sequence(persist_dir / "chroma.sqlite3")
        if sequence != origin["write_sequence"]:
            write_json_atomic(backup_dir / _BACKUP_ORIGIN, {**origin, "write_sequence": sequence})
    except (OSError, sqlite3.Error):
        logger.debug("Could not record the failed migration's write sequence", exc_info=True)


def _matching_backup(persist_dir: Path, path: Path, collection_name: str) -> dict[str, Any] | None:
    """Return the backup origin when the index matches the last migration attempt."""
    copied_db = path / "chroma.sqlite3"
    manifest = path / _BACKUP_ORIGIN
    live_db = persist_dir / copied_db.name
    try:
        if path.is_symlink() or copied_db.is_symlink() or not copied_db.is_file():
            return None
        if manifest.is_symlink() or not manifest.is_file():
            return None
        origin = json.loads(manifest.read_text(encoding="utf-8"))
        if origin["file_id"] != _file_id(live_db) or origin["collection_name"] != collection_name:
            return None
        if not set(origin["collection_ids"]) & _collection_ids(live_db, collection_name):
            return None
        if origin["write_sequence"] == _write_sequence(live_db):
            return origin
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        pass
    return None


def _windows_volume_supports_acls(path: Path) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_volume_path = kernel.GetVolumePathNameW
    get_volume_path.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    get_volume_info = kernel.GetVolumeInformationW
    get_volume_info.argtypes = (
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD,
    )
    volume = ctypes.create_unicode_buffer(32768)
    flags = wintypes.DWORD()
    if not get_volume_path(str(path), volume, len(volume)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not get_volume_info(volume, None, 0, None, None, ctypes.byref(flags), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(flags.value & 0x00000008)  # FILE_PERSISTENT_ACLS


def _restrict_windows_backup(path: Path) -> None:
    """Give an empty directory a protected, inheritable owner-only NTFS DACL."""
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL("advapi32", use_last_error=True)
    convert = security.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
    set_security = security.SetFileSecurityW
    set_security.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p)
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes = (ctypes.c_void_p,)
    free.restype = ctypes.c_void_p

    descriptor = ctypes.c_void_p()
    if not convert("D:P(A;OICI;FA;;;OW)", 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        protected_dacl = 0x80000004  # PROTECTED_DACL_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
        if not set_security(str(path), protected_dacl, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        free(descriptor)


def _backup_index(
    persist_dir: Path, backup_dir: Path, collection_name: str, progress: Callable[[str], None]
) -> dict[str, Any]:
    origin = _matching_backup(persist_dir, backup_dir, collection_name)
    if origin is not None:
        progress(f"Using existing pre-migration backup at {backup_dir}")
        return origin
    if backup_dir.exists() or backup_dir.is_symlink():
        raise MigrationError(f"Invalid pre-migration backup at {backup_dir}. Move it aside before retrying.")

    if os.name == "nt" and not _windows_volume_supports_acls(backup_dir.parent):
        raise _BackupVolumeError(
            f"The backup volume for {backup_dir} does not support Windows access control lists. "
            f"Stop all index users, copy the entire index directory {persist_dir} to an owner-only "
            "location on another volume that supports ACLs (such as NTFS), then rerun with --no-backup."
        )

    progress(f"Backing up the index to {backup_dir} ...")
    db = persist_dir / "chroma.sqlite3"
    origin = {
        "file_id": _file_id(db),
        "collection_name": collection_name,
        "collection_ids": sorted(_collection_ids(db, collection_name)),
        "write_sequence": _write_sequence(db),
    }
    with tempfile.TemporaryDirectory(prefix=f".{backup_dir.name}-", dir=backup_dir.parent) as temporary:
        staging = Path(temporary) / backup_dir.name
        if os.name == "nt":
            staging.mkdir()
            _restrict_windows_backup(staging)
        # Copy the SQLite sidecars and HNSW files together before publishing.
        # On POSIX copytree copies the source mode onto the destination, so
        # keep it inside the private temporary directory until it is restricted.
        shutil.copytree(persist_dir, staging, dirs_exist_ok=True)
        if os.name == "posix":
            staging.chmod(0o700)
        (staging / _BACKUP_ORIGIN).unlink(missing_ok=True)
        (staging / _BACKUP_ORIGIN).write_text(json.dumps(origin), encoding="utf-8")
        staging.rename(backup_dir)
    progress(f"Pre-migration backup saved at {backup_dir}")
    return origin


def _migrate_index(
    config_path: str | None,
    persist_dir: Path,
    collection_name: str,
    *,
    dry_run: bool,
    prepare_backup: Callable[[], None] | None,
    progress: Callable[[str], None],
    sources: LocalSources | None,
    parents_of: Callable[[list[str]], dict[str, str | None]] | None,
) -> MigrationReport:
    from .chroma_client import (
        create_chroma_client,
        passage_collection_name,
        read_index_layout,
        read_item_keys_by_level,
        read_unhinted_attachment_keys,
    )

    db = persist_dir / "chroma.sqlite3"
    if not db.exists():
        raise MigrationError(f"no index at {persist_dir}; nothing to migrate. Run: zotero-mcp update-db")

    passages_name = passage_collection_name(collection_name)
    report = MigrationReport(persist_directory=str(persist_dir), dry_run=dry_run)
    layout = read_index_layout(str(persist_dir), collection_name)
    report.passage_records = layout["passage_records"]

    unmigrated = layout["unmigrated_passages"] > 0
    stray_passages = [] if unmigrated else _ids_in(db, collection_name, passages=True)
    # Bare records beside the passages: in the collection about to be renamed,
    # or left in the passage collection by a run that did not finish.
    stray_articles = _ids_in(db, collection_name if unmigrated else passages_name, passages=False)
    report.legacy_passages = layout["legacy_passages"]
    report.legacy_items = layout["legacy_passage_items"]
    report.legacy_records = layout.get("legacy_records", 0)
    report.needed = unmigrated or bool(stray_passages or stray_articles) or report.legacy_passages > 0

    articles, passages = read_item_keys_by_level(str(persist_dir), collection_name)
    if unmigrated:
        passages = {doc_id.split("#", 1)[0] for doc_id in _ids_in(db, collection_name, passages=True)}
        articles = set(stray_articles)
    elif stray_articles:
        articles |= set(stray_articles)
    report.items_needing_articles = len(passages - articles)
    report.parent_hints_missing = len(read_unhinted_attachment_keys(str(persist_dir), collection_name))

    if dry_run:
        report.moved_articles = len(stray_articles)
        report.moved_passages = len(stray_passages)
        if report.legacy_passages:
            with _sources_or(sources, config_path) as src:
                rekey_legacy_passages(str(persist_dir), collection_name, None, src, report, progress)
        return report
    if not report.needed and not report.parent_hints_missing:
        return report

    if prepare_backup is not None:
        prepare_backup()
    client = create_chroma_client(config_path, persist_directory=str(persist_dir))
    if report.needed:
        _split(client, report, layout, unmigrated, stray_articles, stray_passages, progress)

    if report.legacy_passages:
        progress(f"Re-keying the passages of {report.legacy_items} items to their attachments ...")
        with _sources_or(sources, config_path) as src:
            rekey_legacy_passages(
                str(persist_dir), collection_name, client, src, report, progress, config_path=config_path
            )
    if report.parent_hints_missing:
        with _sources_or(sources, config_path) as src:
            backfill_parent_hints(client, src, report, progress, parents_of)
    return report


def backfill_parent_hints(
    client: Any,
    sources: LocalSources,
    report: MigrationReport,
    progress: Callable[[str], None],
    parents_of: Callable[[list[str]], dict[str, str | None]] | None = None,
) -> None:
    """Set ``parent_hint`` on the attachment records and passages that lack it; fills the report.

    Metadata only, nothing is embedded. The parents come from the local
    Zotero database; without one, from ``parents_of``. What Zotero cannot
    place stays as it is, for the next run.
    """
    keys = client.unhinted_attachment_keys()
    if not keys:
        return
    progress(f"Setting the parent hint of {len(keys)} attachments ...")
    parents = sources.attachment_parents(keys)
    if not parents and sources.reader is None and parents_of is not None:
        try:
            parents = parents_of(keys)
        except Exception as e:
            logger.warning(f"Could not ask Zotero for the attachments' parents ({e}); run zotero-mcp update-db")
    if parents:
        report.parent_hints_set = client.set_parent_hints(parents)


@contextmanager
def _sources_or(sources: LocalSources | None, config_path: str | None) -> Iterator[LocalSources]:
    if sources is not None:
        yield sources
    else:
        with open_sources(config_path) as opened:
            yield opened


def held_note(held_items: int, held_passages: int) -> str:
    """What an update says about legacy passages it left as they are because only ``migrate-index`` drops."""
    return (
        f"{held_passages:,} passages of {held_items:,} items could not be kept under an attachment "
        "(the item or its file is gone, or the files changed since they were embedded). They are left "
        "as they are; zotero-mcp migrate-index --dry-run shows them, and zotero-mcp migrate-index drops "
        "them so the next update-db embeds them again."
    )


def rekey_note(legacy_items: int, legacy_passages: int) -> list[str]:
    """What status says about passages still keyed by their parent item: what they are and what to run.

    ``legacy_items`` and ``legacy_passages`` are ``legacy_passage_items`` and
    ``legacy_passages`` of ``chroma_client.read_index_layout``. Empty when
    there are none.
    """
    if not legacy_passages:
        return []
    return [
        f"{legacy_passages:,} passages of {legacy_items:,} items are still stored the way earlier versions "
        "did, under their item's key with the item's metadata. Search keeps working with them.",
        "zotero-mcp migrate-index re-keys them to their attachments without embedding anything "
        "(add --dry-run to see what would change); so does a manual zotero-mcp update-db, "
        "which runs it first. Items whose attachment is known not to be there are left as they "
        "are by update-db: only migrate-index drops their passages, so that the next update-db "
        "embeds them again.",
    ]


def legacy_records_note(legacy_records: int, unindexed: dict[str, Any] | None = None) -> list[str]:
    """What status says about article records in the 0.17 layout, and the files of theirs no update indexes.

    ``unindexed`` is the update state's ``legacy_files_unindexed``:
    ``{library key: {"items": n, "files": m}}``, set by the last full update.
    Empty when there are no such records.
    """
    if not legacy_records:
        return []
    lines = [
        f"{legacy_records:,} article records are in the layout of 0.17 and earlier, one per item. They keep working, and an "
        "item's record is rewritten in the new layout when the item changes. "
        "zotero-mcp update-db --force-rebuild rewrites them all, embedding the whole library again, "
        "which a paid embedding API bills."
    ]
    for library, found in sorted((unindexed or {}).items()):
        files, items = int((found or {}).get("files", 0)), int((found or {}).get("items", 0))
        if files:
            where = "" if library == "0" else f" (group library {library})"
            lines.append(
                f"{files:,} more file(s) of {items:,} items with several are not indexed{where}: earlier versions "
                "indexed one file per item, and update-db leaves an unchanged item's old record as it is. "
                "Only update-db --force-rebuild indexes them."
            )
    return lines


def status_note(migration: dict[str, Any], update_command: str, *, local_mode: bool) -> list[str]:
    """What status says about an unmigrated chunked index: what is wrong and what to run.

    ``migration`` is the ``migration`` entry of the collection status (see
    ``chroma_client.read_migration_estimate``); ``update_command`` is how the
    caller's users run update-db. In local mode step 4 adds ``--fulltext``
    unless no waiting item was indexed with full text, as migrate-index's own
    report does: without it the update leaves those items waiting for their
    text. ``--fulltext`` fails outside local mode, where the plain update
    fetches the text Zotero has already extracted, so it is left out there.

    Says nothing about whether the run is billed: the settings can't tell a
    paid service from a free one.
    """
    items = migration.get("items_needing_articles")
    tokens = migration.get("estimated_tokens")
    web_fulltext = not local_mode and migration.get("fulltext") is not False
    update = update_command if migration.get("fulltext") is False or not local_mode else f"{update_command} --fulltext"
    those = f"{items:,} items have" if items is not None else "some items have"
    lines = [
        "This index was built by an earlier version: its passages are in the article-level "
        f"ChromaDB collection, and {those} passages but no article record.",
        "Search keeps working as it does now until you migrate. Migrating gives articles their own "
        "ChromaDB collection, so article searches stop loading every passage.",
        "To migrate:",
        "  1. Stop all processes using the index, and upgrade every other copy of zotero-mcp that "
        "uses this index; an older version would put passages back in the article-level collection.",
        "  2. zotero-mcp migrate-index --dry-run   (shows what would change)",
        "  3. zotero-mcp migrate-index             (backs up the index and moves the existing vectors without embedding)",
        f"  4. {update}   (embeds an article record for each of those items; "
        "add the options you usually use)",
    ]
    if web_fulltext:
        lines.append(
            "     It uses the text Zotero has already extracted; --fulltext needs local mode, "
            "so leave it out here."
        )
    billed = "With a paid embedding API that is billed."
    if tokens is not None and items is not None:
        cap = migration.get("max_tokens")
        limit = f", and at most {cap:,} tokens an item" if cap else ""
        lines.append(
            f"Only step 4 embeds anything: about {tokens:,} tokens for {items:,} items. That is an "
            f"estimate, from the length of each item's indexed text at about "
            f"{migration['chars_per_token']:g} characters a token{limit}. {billed}"
        )
    else:
        lines.append(f"Only step 4 embeds anything; how many tokens could not be estimated. {billed}")
    return lines
