"""
ChromaDB client for semantic search functionality.

This module provides persistent vector database storage for semantic search
over Zotero libraries.

The embedding functions themselves now live in :mod:`zotero_mcp.embeddings`.
They are re-exported below because ``zotero_mcp.chroma_client`` is where every
caller — and every existing test — imports them from, and because ChromaDB's
registry maps a persisted collection's embedding-function name to a specific
class object, so the re-exported name has to *be* the registered class.
"""

import json
import logging
import math
import os
import sqlite3
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from zotero_mcp.config import resolve_chroma_dir

# Re-exported for backward compatibility; see the module docstring.
from zotero_mcp.embeddings.providers import (  # noqa: F401
    CUSTOM_EMBEDDING_FUNCTIONS,
    GeminiEmbeddingFunction,
    HuggingFaceEmbeddingFunction,
    OllamaEmbeddingFunction,
    OpenAIEmbeddingFunction,
    ensure_embedding_functions_registered,
)
from zotero_mcp.embeddings.registry import create_embedding_function, merge_env_config
from zotero_mcp.utils import ensure_private_dir, install_hint, suppress_stdout

try:
    import chromadb
    from chromadb import EmbeddingFunction
    from chromadb.config import Settings
except ImportError as e:
    raise ImportError(
        f"chromadb is required for semantic search. {install_hint('semantic')}"
    ) from e

logger = logging.getLogger(__name__)

ARTICLES = "articles"
PASSAGES = "passages"


def passage_collection_name(collection_name: str) -> str:
    """The collection holding the passages of the article collection ``collection_name``."""
    return f"{collection_name}_passages"


def record_key(doc_id: str) -> str:
    """The item key a record belongs to: ``KEY`` for ``KEY`` and ``KEY#n``.

    Every record is keyed by its own item (#826): an attachment's passages
    carry the attachment's key, not the parent's. Legacy passages ``KEY#n``
    were keyed by their parent, which is then the record key too.
    """
    return doc_id.split("#", 1)[0]


#: Ids sent to ChromaDB in one read or delete.
_ID_BATCH = 5000


def _passages_of(item_key: str) -> dict[str, Any]:
    """Where-filter for every passage whose own ``item_key`` is ``item_key``.

    ``chunk_index`` exists only on passages, so a bare record with the same
    ``item_key`` (the article or bibliographic record) never matches.
    """
    return {"$and": [{"item_key": item_key}, {"chunk_index": {"$gte": 0}}]}


class ChromaClient:
    """ChromaDB client for Zotero semantic search.

    An index holds up to two collections, using the same embedding model:
    ``collection_name`` for articles (one record per item, id ``KEY``) and
    :func:`passage_collection_name` for passages (id ``KEY#n``). Keeping them
    apart means an article search never loads passage vectors: ChromaDB loads a
    collection's whole vector index on first use, deleted records included.

    The passage collection is opened on first use and not before, so an index
    that never had passages never gets an empty collection.

    A chunked index built before the split holds its passages in the article
    collection. It keeps working that way until it is migrated:
    :meth:`separate_passages` is False for it and every id stays there.
    """

    #: Whether writes go to the collection their id belongs to. repair-db turns
    #: this off to rebuild an unmigrated index in the shape it found it.
    route_passages = True
    _passage_collection = None
    _unmigrated: bool | None = None

    def __init__(self,
                 collection_name: str = "zotero_library",
                 persist_directory: str | None = None,
                 embedding_model: str = "default",
                 embedding_config: dict[str, Any] | None = None):
        """
        Initialize ChromaDB client.

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
            embedding_model: Model to use for embeddings ('default', 'openai', 'gemini', 'ollama', 'qwen', 'embeddinggemma', or HuggingFace model name)
            embedding_config: Configuration for the embedding model
        """
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_config = embedding_config or {}

        # Set up persistent directory
        if not persist_directory:
            # Use user's config directory by default
            ensure_private_dir(Path.home() / ".config" / "zotero-mcp")

        self.persist_directory = str(resolve_chroma_dir(persist_directory))
        if sys.platform == "win32" and not os.path.abspath(self.persist_directory).isascii():
            # Below hnsw:sync_threshold (1000) the index lives in SQLite and
            # works; past it the HNSW files go to a garbled path and every
            # later read fails (#617).
            logger.warning(
                "ChromaDB cannot reliably store its index under a non-ASCII path "
                "on Windows (%s). Set semantic_search.persist_directory in "
                "~/.config/zotero-mcp/config.json to an ASCII-only directory.",
                self.persist_directory,
            )

        # Make sure our classes — not ChromaDB's same-named built-ins — answer
        # the registry lookup used when a persisted collection config is
        # rebuilt below (issue #382).
        ensure_embedding_functions_registered()
        self._open()

    @property
    def passage_collection_name(self) -> str:
        return passage_collection_name(self.collection_name)

    def _open(self) -> None:
        """Open the persistent client and the collection in ``persist_directory``."""
        with suppress_stdout():
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )

            # Set up embedding function
            self.embedding_function = self._create_embedding_function()

            self.collection = self._open_collection(self.collection_name)
            self._passage_collection = None
            self._unmigrated: bool | None = None

    def _open_collection(self, name: str):
        """Get or create collection ``name`` with the configured embedding function.

        If the user switched embedding models, the persisted collection will
        have stale config. Detect the mismatch and drop/recreate.
        """
        try:
            collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self.embedding_function
            )

            # ChromaDB may silently persist the old embedding function config.
            # Check if the stored config matches what we want; if not, recreate.
            stored_config = getattr(collection, 'metadata', {}) or {}
            if not stored_config:
                # Try reading config from the collection's config_json_str
                try:
                    import json as _json
                    rows = self.client._sysdb.get_collections(name=name)
                    if rows:
                        raw = getattr(rows[0], 'config_json_str', None) or '{}'
                        cfg = _json.loads(raw)
                        ef_cfg = cfg.get('embedding_function', {}).get('config', {})
                        stored_model = ef_cfg.get('model_name', '')
                        # Compare stored model with configured model
                        configured_model = getattr(self.embedding_function, 'model_name', None)
                        if stored_model and configured_model and stored_model != configured_model:
                            logger.warning(
                                f"Stored embedding model '{stored_model}' differs from "
                                f"configured '{configured_model}'. Resetting collection."
                            )
                            self.client.delete_collection(name=name)
                            collection = self.client.create_collection(
                                name=name,
                                embedding_function=self.embedding_function
                            )
                except Exception:
                    pass  # Best-effort check; proceed with existing collection

        except Exception as e:
            if "embedding function conflict" not in str(e).lower():
                raise
            logger.warning(
                f"Embedding model changed to '{self.embedding_model}'. "
                "Resetting collection for rebuild."
            )
            self.client.delete_collection(name=name)
            collection = self.client.create_collection(
                name=name,
                embedding_function=self.embedding_function
            )
        return collection

    def index_layout(self) -> dict[str, Any]:
        """Record counts per level, read from SQLite without loading a vector index.

        Also picks up a change made by another process: a long-running client
        (the server's worker) drops handles to a collection that was renamed
        or recreated, and re-decides where passages belong.
        """
        layout = read_index_layout(self.persist_directory, self.collection_name)
        article_id = layout.get("article_collection_id")
        if article_id and article_id != str(getattr(self.collection, "id", article_id)):
            with suppress_stdout():
                self.collection = self._open_collection(self.collection_name)
        passage_id = layout.get("passage_collection_id")
        if self._passage_collection is not None and passage_id != str(self._passage_collection.id):
            self._passage_collection = None
        self._unmigrated = layout["unmigrated_passages"] > 0
        return layout

    def separate_passages(self) -> bool:
        """Whether passages live in their own collection in this index.

        False for an index with passages still in the article collection,
        which goes on working that way until it is migrated.
        """
        if not self.route_passages:
            return False
        if self._unmigrated is None:
            self.index_layout()
        return not self._unmigrated

    def _passages(self):
        """The passage collection, created if this is the first use."""
        if self._passage_collection is None:
            with suppress_stdout():
                self._passage_collection = self._open_collection(self.passage_collection_name)
        return self._passage_collection

    def _existing_passages(self):
        """The passage collection if it exists, without creating it."""
        if not self.separate_passages():
            return None
        if self._passage_collection is None and not self._passage_collection_exists():
            return None
        return self._passages()

    def _passage_collection_exists(self) -> bool:
        db = Path(self.persist_directory) / "chroma.sqlite3"
        if not db.exists():
            return False
        con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute(
                "SELECT 1 FROM collections WHERE name = ?", (self.passage_collection_name,)
            ).fetchone()
        finally:
            con.close()
        return row is not None

    def collections(self) -> list[Any]:
        """Every collection of this index that exists: articles, then passages."""
        passages = self._existing_passages()
        return [self.collection] if passages is None else [self.collection, passages]

    def _group_existing(self, ids: list[str]) -> list[tuple[Any, list[str]]]:
        """``(collection, ids)`` for reads and deletes, which must not create a collection."""
        passages = self._existing_passages()
        if not self.separate_passages():
            return [(self.collection, ids)] if ids else []
        groups = []
        articles = [doc_id for doc_id in ids if "#" not in doc_id]
        if articles:
            groups.append((self.collection, articles))
        chunks = [doc_id for doc_id in ids if "#" in doc_id]
        if chunks and passages is not None:
            groups.append((passages, chunks))
        return groups

    def item_keys_by_level(self) -> tuple[set[str], set[str]]:
        """Item keys with an article record, and item keys with passages, from SQLite."""
        return read_item_keys_by_level(self.persist_directory, self.collection_name)

    def passage_bearing_keys(self) -> set[str]:
        """Article-level records whose text is chunked: attachment and legacy records."""
        return read_passage_bearing_keys(self.persist_directory, self.collection_name)

    def unhinted_attachment_keys(self) -> list[str]:
        """Attachments whose record or passages carry no ``parent_hint`` yet, from SQLite."""
        return sorted(read_unhinted_attachment_keys(self.persist_directory, self.collection_name))

    def set_parent_hints(self, hints: dict[str, str | None]) -> int:
        """Set ``parent_hint`` on these attachments' records and passages, without embedding; returns records changed.

        ``hints`` maps an attachment key to its parent's key, or to None or
        "" for a standalone file (stored as "", so that "no hint yet" stays
        distinguishable). Only the hint changes; each record's whole stored
        metadata goes back with it, as ``update_metadatas`` asks.
        """
        changed = 0
        keys = sorted(hints)
        for start in range(0, len(keys), 500):
            part = keys[start:start + 500]
            ids: list[str] = []
            metadatas: list[dict[str, Any]] = []
            for collection in self.collections():
                found = collection.get(where={"item_key": {"$in": part}}, include=["metadatas"])
                for doc_id, meta in zip(found.get("ids") or [], found.get("metadatas") or []):
                    meta = meta or {}
                    if "title" in meta:
                        continue  # a legacy record is keyed by its parent already
                    hint = hints.get(record_key(doc_id)) or ""
                    if meta.get("parent_hint") != hint:
                        ids.append(doc_id)
                        metadatas.append({**meta, "parent_hint": hint})
            if ids:
                self.update_metadatas(ids, metadatas)
                changed += len(ids)
        return changed

    def _collection_for_level(self, level: str):
        return self._passages() if level == PASSAGES and self.separate_passages() else self.collection

    def _group_by_collection(self, ids: list[str]) -> list[tuple[Any, list[int]]]:
        """``(collection, positions in ids)`` for each collection that ``ids`` touch."""
        if not self.separate_passages():
            return [(self.collection, list(range(len(ids))))] if ids else []
        articles = [i for i, doc_id in enumerate(ids) if "#" not in doc_id]
        passages = [i for i, doc_id in enumerate(ids) if "#" in doc_id]
        groups = []
        if articles:
            groups.append((self.collection, articles))
        if passages:
            groups.append((self._passages(), passages))
        return groups

    def _create_embedding_function(self) -> EmbeddingFunction:
        """Create the appropriate embedding function based on configuration.

        The provider registry owns the model-string -> embedding-function
        mapping; see :func:`zotero_mcp.embeddings.registry.resolve_provider`
        for the resolution rules.
        """
        return create_embedding_function(self.embedding_model, self.embedding_config)

    @property
    def embedding_max_tokens(self) -> int:
        """Maximum input tokens supported by the configured embedding model."""
        return getattr(self.embedding_function, "max_input_tokens", 8000)

    def truncate_text(self, text: str, max_tokens: int | None = None) -> str:
        """Truncate text using the embedding function's model-aware tokenizer.

        Falls back to tiktoken cl100k_base or character estimation if the
        embedding function does not provide a truncate method.
        """
        if max_tokens is None:
            max_tokens = self.embedding_max_tokens
        if hasattr(self.embedding_function, 'truncate'):
            return self.embedding_function.truncate(text, max_tokens)
        # Fallback for default ChromaDB embedding function
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            tokens = enc.encode(text, disallowed_special=())
            if len(tokens) > max_tokens:
                tokens = tokens[:max_tokens]
                text = enc.decode(tokens)
        except Exception:
            max_chars = max_tokens * 2
            if len(text) > max_chars:
                text = text[:max_chars]
        return text

    def _max_batch_size(self) -> int:
        """Most records one ChromaDB write may carry.

        ChromaDB rejects batches larger than its max_batch_size (~5461). With
        passage-chunking enabled a batch of 25 books easily exceeds that, so
        writes are split instead of failing (#369).
        """
        try:
            max_batch = int(self.client.get_max_batch_size())
        except Exception:
            return 5000
        return max_batch if max_batch >= 1 else 5000

    def upsert_documents(self,
                        documents: list[str],
                        metadatas: list[dict[str, Any]],
                        ids: list[str]) -> None:
        """
        Upsert (update or insert) documents to the collection.

        Args:
            documents: List of document texts to embed
            metadatas: List of metadata dictionaries for each document
            ids: List of unique IDs for each document
        """
        try:
            max_batch = self._max_batch_size()
            for collection, positions in self._group_by_collection(ids):
                for start in range(0, len(positions), max_batch):
                    part = positions[start:start + max_batch]
                    collection.upsert(
                        documents=[documents[i] for i in part],
                        metadatas=[metadatas[i] for i in part],
                        ids=[ids[i] for i in part],
                    )
            logger.info(f"Upserted {len(documents)} documents to ChromaDB collection")
        except Exception as e:
            logger.error(f"Error upserting documents to ChromaDB: {e}")
            raise

    def upsert_embeddings(self,
                         documents: list[str],
                         metadatas: list[dict[str, Any]],
                         ids: list[str],
                         embeddings: list[list[float]]) -> None:
        """
        Upsert documents with precomputed embeddings.

        Used by OpenAI Batch API imports so ChromaDB stores the vectors
        returned asynchronously without calling the realtime embeddings API.
        """
        try:
            max_batch = self._max_batch_size()
            for collection, positions in self._group_by_collection(ids):
                for start in range(0, len(positions), max_batch):
                    part = positions[start:start + max_batch]
                    collection.upsert(
                        documents=[documents[i] for i in part],
                        metadatas=[metadatas[i] for i in part],
                        ids=[ids[i] for i in part],
                        embeddings=[embeddings[i] for i in part],
                    )
            logger.info(f"Upserted {len(documents)} precomputed embeddings to ChromaDB collection")
        except Exception as e:
            logger.error(f"Error upserting precomputed embeddings to ChromaDB: {e}")
            raise

    def search(self,
               query_texts: list[str],
               n_results: int = 10,
               where: dict[str, Any] | None = None,
               where_document: dict[str, Any] | None = None,
               level: str = ARTICLES,
               query_embeddings: list[list[float]] | None = None) -> dict[str, Any]:
        """
        Search for similar documents.

        Args:
            query_texts: List of query texts
            n_results: Number of results to return
            where: Metadata filter conditions
            where_document: Document content filter conditions
            level: Collection to search, ``ARTICLES`` or ``PASSAGES``. Only
                the collection searched has its vector index loaded.
            query_embeddings: Vectors of ``query_texts`` from an earlier call
                (its result's ``query_embeddings``), so asking again for more
                results does not embed, and bill, the query again.

        Returns:
            Search results from ChromaDB. When this call embedded the queries
            itself, they come back as ``query_embeddings``.
        """
        try:
            query_kwargs = {
                "n_results": n_results,
                "where": where,
                "where_document": where_document,
            }

            # Embed queries ourselves through embed_query_text, so our custom
            # embedding functions apply their query-time tuning (e.g. Gemini's
            # retrieval_query task type). Only our own classes have that
            # method; anything else — ChromaDB's DefaultEmbeddingFunction
            # included — is handed query_texts and left to embed them itself.
            _is_custom_ef = isinstance(self.embedding_function, CUSTOM_EMBEDDING_FUNCTIONS)
            embedding_started = time.perf_counter()
            if query_embeddings:
                query_kwargs["query_embeddings"] = query_embeddings
                query_embeddings = None  # not embedded here, so not handed back
            elif _is_custom_ef and query_texts:
                query_embeddings = []
                for qt in query_texts:
                    emb = self.embedding_function.embed_query_text(qt)
                    # Ensure plain Python floats (some providers return numpy)
                    if hasattr(emb, 'tolist'):
                        emb = emb.tolist()
                    query_embeddings.append(emb)
                query_kwargs["query_embeddings"] = query_embeddings
            else:
                query_kwargs["query_texts"] = query_texts  # embedded inside query(), not timed apart
            embedding_seconds = time.perf_counter() - embedding_started

            collection = self._collection_for_level(level)
            results = collection.query(**query_kwargs)
            # What the distances mean, so they can be reported as a similarity.
            results["space"] = self._distance_space(collection)
            # How long the query took to embed, so a slow first search can be
            # told apart from a slow index load (see chroma_worker).
            results["embedding_seconds"] = embedding_seconds
            if query_embeddings:
                results["query_embeddings"] = query_embeddings
            logger.info(f"Semantic search returned {len(results.get('ids', [[]])[0])} results")
            return results
        except Exception as e:
            logger.error(f"Error performing semantic search: {e}")
            raise

    @staticmethod
    def _distance_space(collection) -> str:
        """The distance a collection ranks by: ``l2`` (squared), ``cosine`` or ``ip``.

        ChromaDB's default is ``l2``, and a collection keeps the space it was
        created with, so nearly every index here is ``l2``.
        """
        try:
            config = collection.configuration_json or {}
            for index in ("hnsw", "spann"):
                space = (config.get(index) or {}).get("space")
                if space:
                    return str(space)
        except Exception:
            pass
        try:
            return str((collection.metadata or {}).get("hnsw:space") or "l2")
        except Exception:
            return "l2"

    def delete_documents(self, ids: list[str]) -> None:
        """
        Delete documents from the collection.

        Args:
            ids: List of document IDs to delete
        """
        try:
            for collection, part in self._group_existing(ids):
                collection.delete(ids=part)
            logger.info(f"Deleted {len(ids)} documents from ChromaDB collection")
        except Exception as e:
            logger.error(f"Error deleting documents from ChromaDB: {e}")
            raise

    def passage_documents(self, item_key: str) -> list[tuple[str, str]]:
        """``(id, text)`` of every passage of one item, in any collection.

        Raises on a ChromaDB error: a caller deleting what it finds must know
        it found nothing.
        """
        found: list[tuple[str, str]] = []
        for collection in self.collections():
            ids = self._passage_ids(collection, {item_key: 0})
            if ids is None:
                got = collection.get(where=_passages_of(item_key), include=["documents"])
                found.extend(zip(got["ids"], got["documents"] or []))
                continue
            for start in range(0, len(ids), _ID_BATCH):
                got = collection.get(ids=ids[start:start + _ID_BATCH], include=["documents"])
                found.extend(zip(got["ids"], got["documents"] or []))
        return found

    def _passage_ids(self, collection: Any, keep: dict[str, int], group_id: int | None = None) -> list[str] | None:
        """Ids of the passages of ``keep``'s items from ``chunk_index >= keep[key]`` onward in ``collection``.

        The records a filter on ``item_key`` and ``chunk_index`` selects,
        found by their ids instead: ChromaDB answers such a filter by going
        through the metadata of every passage of the collection, which takes
        about a minute at 1.5 million of them. None when ChromaDB's tables
        cannot be read, so the caller can use the filter.
        """
        try:
            return read_passage_ids(self.persist_directory, str(collection.id), keep, group_id=group_id)
        except sqlite3.Error as e:
            logger.debug(f"Could not look the passages up by id, filtering instead: {e}")
            return None

    @staticmethod
    def _delete_ids(collection: Any, ids: list[str]) -> None:
        for start in range(0, len(ids), _ID_BATCH):
            collection.delete(ids=ids[start:start + _ID_BATCH])

    def delete_item_chunks(self, item_key: str, group_id: int | None = None) -> None:
        """Delete every passage ``<item_key>#<n>`` of one record key.

        Selects on the passage's own ``item_key``: an attachment's passages
        for an attachment key, and legacy passages (keyed by their parent)
        for a regular item's key. Bare records are never touched.

        Args:
            item_key: Record key whose passages to delete.
            group_id: When given, restrict the delete to chunks attributed to
                that library — the deletion pass passes its run scope so a
                mixed-attribution chunk set (partial rewrite, key collision)
                never loses another library's chunks.
        """
        where: dict[str, Any] = _passages_of(item_key)
        if group_id is not None:
            where = {"$and": [*where["$and"], {"group_id": int(group_id)}]}
        try:
            for collection in self.collections():
                ids = self._passage_ids(collection, {item_key: 0}, group_id)
                if ids is None:
                    collection.delete(where=where)
                else:
                    self._delete_ids(collection, ids)
        except Exception as e:
            logger.warning(f"delete_item_chunks({item_key}) failed: {e}")

    def prune_item_chunks(self, item_key: str, keep: int) -> None:
        """Delete an item's passages from ``chunk_index >= keep`` onward.

        Called after an item's new passages ``<item_key>#0..keep-1`` have been
        upserted, so a document that shrank leaves no orphaned tail, while a
        failed re-embed leaves the old passages searchable instead of none.
        The bare ``<item_key>`` record is never touched: in every layout it is
        the record's current article-level vector (#826).
        """
        where = {"$and": [{"item_key": item_key}, {"chunk_index": {"$gte": int(keep)}}]}
        try:
            for collection in self.collections():
                ids = self._passage_ids(collection, {item_key: int(keep)})
                if ids is None:
                    collection.delete(where=where)
                else:
                    self._delete_ids(collection, ids)
        except Exception as e:
            logger.warning(f"prune_item_chunks({item_key}) failed: {e}")

    def prune_items_chunks(self, keep: dict[str, int]) -> None:
        """:meth:`prune_item_chunks` for many items: ``{item_key: passages to keep}``.

        The passages past an item's count are looked up by id and deleted by
        id. Nearly every item written has nothing to prune: all of a first
        build, and any item that did not shrink. When the lookup fails, one
        filtered read per 500 items finds them.
        """
        if not keep:
            return
        keys = list(keep)
        try:
            for collection in self.collections():
                ids = self._passage_ids(collection, keep)
                if ids is not None:
                    self._delete_ids(collection, ids)
                    continue
                for start in range(0, len(keys), 500):
                    got = collection.get(
                        where={"$and": [
                            {"item_key": {"$in": keys[start:start + 500]}},
                            {"chunk_index": {"$gte": 0}},
                        ]},
                        include=["metadatas"],
                    )
                    stale = []
                    for doc_id, meta in zip(got.get("ids") or [], got.get("metadatas") or []):
                        index = (meta or {}).get("chunk_index")
                        limit = keep.get((meta or {}).get("item_key"))
                        if limit is None or isinstance(index, bool) or not isinstance(index, (int, float)):
                            continue
                        if index >= int(limit):
                            stale.append(doc_id)
                    if stale:
                        collection.delete(ids=stale)
        except Exception as e:
            logger.warning(f"prune_items_chunks({len(keys)} items) failed: {e}")

    def get_collection_info(self) -> dict[str, Any]:
        """Get information about the collection."""
        try:
            # Counted in SQLite: count() would load each collection's whole
            # vector index just to report a number. Reading the collection
            # afterwards still reports a damaged index (#747).
            self.collection.get(limit=1, include=[])
            layout = self.index_layout()
            return {
                "name": self.collection_name,
                "count": layout["article_records"] + layout["passage_records"],
                "article_records": layout["article_records"],
                "passage_records": layout["passage_records"],
                "unmigrated_passages": layout["unmigrated_passages"],
                **level_item_counts(
                    layout, self.persist_directory, self.collection_name,
                    self.embedding_model, self.embedding_config,
                ),
                "embedding_model": self.embedding_model,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {
                "name": self.collection_name,
                "count": 0,
                "embedding_model": self.embedding_model,
                "persist_directory": self.persist_directory,
                "error": str(e),
                **unreadable_index_facts(self.persist_directory),
            }

    def read_error(self) -> str | None:
        """Why the collection cannot be read, or None when it can.

        Counting reads the metadata segment, which is the part an interrupted
        write leaves unreadable (#747).
        """
        try:
            for collection in self.collections():
                collection.count()
            return None
        except Exception as e:
            return str(e)

    def move_aside(self) -> str:
        """Rename the index directory to ``<dir>.broken-<timestamp>`` and start an empty one.

        For an index ChromaDB cannot read: deleting it through ChromaDB would
        run into the same error, and a rename keeps the data for ``repair-db``
        or a manual look. Returns the new name of the old directory.
        """
        from datetime import datetime

        self.collection = None
        self.client = None
        release_chroma_clients()
        current = Path(self.persist_directory)
        moved = current.with_name(f"{current.name}.broken-{datetime.now():%Y%m%d-%H%M%S}")
        try:
            os.rename(current, moved)
        except PermissionError as e:  # Windows: ChromaDB or another process still has the files open
            raise RuntimeError(
                f"Could not move the unreadable index at {current} aside ({e}). Stop every Zotero MCP "
                f"server using it and run `zotero-mcp repair-db`, or delete the folder and run update-db."
            ) from e
        self._open()
        return str(moved)

    def reset_collection(self) -> None:
        """Clear the index: the article collection, and the passage collection if any."""
        try:
            if self._passage_collection_exists():
                self.client.delete_collection(name=self.passage_collection_name)
            self._passage_collection = None
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function
            )
            self._unmigrated = False
            logger.info(f"Reset ChromaDB collection '{self.collection_name}'")
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            raise

    def get_document_metadata(self, doc_id: str) -> dict[str, Any] | None:
        """
        Get metadata for an item if it is indexed.

        An item may be stored only under its chunk ids (``<key>#<n>``), so an
        exact-id lookup on the key alone would miss it. Chunk 0 carries the
        same item-level metadata (``date_modified``, ``has_fulltext``) that
        callers need, so fall back to it, in whichever collection it is.

        Args:
            doc_id: Item key (or full document id) to look up

        Returns:
            Metadata dictionary if the item is indexed, None otherwise
        """
        try:
            found: dict[str, dict[str, Any]] = {}
            for collection, part in self._group_existing([doc_id, f"{doc_id}#0"]):
                result = collection.get(ids=part, include=["metadatas"])
                for found_id, meta in zip(result["ids"] or [], result["metadatas"] or []):
                    found[found_id] = meta
            # The record itself, never the passage that happens to come back
            # first: it is stored in insertion order, and the two differ in
            # shape when a rewrite left old passages beside a new record (#826).
            if doc_id in found:
                return found[doc_id]
            return next(iter(found.values()), None)
        except Exception:
            return None

    def get_documents_metadata(self, item_keys: list[str]) -> dict[str, dict[str, Any]]:
        """:meth:`get_document_metadata` for many items, a few requests for all of them.

        Items that are not indexed are left out, and so is everything that
        could not be read, as the single lookup answers None for both.
        """
        found: dict[str, dict[str, Any]] = {}
        keys = list(dict.fromkeys(item_keys))
        try:
            # The item's own record first; its first passage only where there
            # is none, so an index with both levels reads the small one.
            for suffix in ("", "#0"):
                ids = [f"{key}{suffix}" for key in keys if key not in found]
                for collection, part in self._group_existing(ids):
                    for start in range(0, len(part), 5000):
                        result = collection.get(ids=part[start:start + 5000], include=["metadatas"])
                        for doc_id, meta in zip(result.get("ids") or [], result.get("metadatas") or []):
                            found.setdefault(doc_id.split("#", 1)[0], meta)
        except Exception as e:
            logger.debug(f"Error reading document metadata: {e}")
        return found

    #: Owners per ``get`` of ``owners_with_text``: each is named twice (key and hint) in one ``$or``.
    _OWNER_TEXT_CHUNK = 1000

    def owners_with_text(self, owner_keys: Iterable[str]) -> set[str]:
        """The owners among ``owner_keys`` whose index holds text from a file (#826).

        One metadata-only ``get`` per collection (per ``_OWNER_TEXT_CHUNK``
        owners) for the records that name an owner by their own key or by
        ``parent_hint``. A record is file text when it is an attachment's
        article record (``file_stamp``), a passage (``chunk_index``) or a
        legacy record built with full text (``has_fulltext`` true); a
        bibliographic record alone is not. An attachment record's owner is its
        ``parent_hint``, or itself when the hint is empty (a standalone file);
        a legacy record's owner is its ``item_key``.
        """
        wanted = sorted(set(owner_keys))
        found: set[str] = set()
        for collection in self.collections():
            for start in range(0, len(wanted), self._OWNER_TEXT_CHUNK):
                part = wanted[start:start + self._OWNER_TEXT_CHUNK]
                result = collection.get(
                    where={"$or": [{"item_key": {"$in": part}}, {"parent_hint": {"$in": part}}]},
                    include=["metadatas"],
                )
                names = set(part)
                for meta in result.get("metadatas") or []:
                    meta = meta or {}
                    if (
                        meta.get("has_fulltext") is True
                        or meta.get("file_stamp") is not None
                        or meta.get("chunk_index") is not None
                    ):
                        found.update(names & {meta.get("item_key"), meta.get("parent_hint")})
        return found

    def get_existing_ids(self, ids: list[str]) -> set[str]:
        """Return the subset of ids that already exist in the collection."""
        if not ids:
            return set()
        try:
            found: set[str] = set()
            for collection, part in self._group_existing(ids):
                # Bounded, for the "too many SQL variables" failure (#368):
                # a run can ask about every passage of a large library.
                for start in range(0, len(part), 5000):
                    result = collection.get(ids=part[start:start + 5000], include=[])
                    found.update(result.get("ids", []))
            return found
        except Exception:
            return set()

    def get_metadatas(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """Stored metadata of every id in ``ids`` that exists, in as few reads as possible.

        One bounded ``get`` per collection and 5000 ids (#368), for a scan
        that needs many records' state. Raises on a ChromaDB error: reading
        "nothing stored" from a failure would re-embed everything.
        """
        found: dict[str, dict[str, Any]] = {}
        for collection, part in self._group_existing(ids):
            for start in range(0, len(part), 5000):
                result = collection.get(ids=part[start:start + 5000], include=["metadatas"])
                for doc_id, meta in zip(result.get("ids", []), result.get("metadatas") or []):
                    found[doc_id] = meta or {}
        return found

    def read_records(self, ids: list[str]) -> list[dict[str, Any]]:
        """``{"id", "document", "embedding", "metadata"}`` of each of ``ids`` that exists, in any collection.

        Looks in every collection, not where the id belongs: a passage
        stranded in the article collection is still found. Raises on a
        ChromaDB error.
        """
        found: dict[str, dict[str, Any]] = {}
        for collection in self.collections():
            for start in range(0, len(ids), 500):
                result = collection.get(
                    ids=ids[start:start + 500], include=["documents", "metadatas", "embeddings"]
                )
                embeddings = result.get("embeddings")
                for i, doc_id in enumerate(result.get("ids", [])):
                    found[doc_id] = {
                        "id": doc_id,
                        "document": (result.get("documents") or [""] * (i + 1))[i],
                        "embedding": [float(x) for x in embeddings[i]],
                        "metadata": (result.get("metadatas") or [{}] * (i + 1))[i] or {},
                    }
        return [found[doc_id] for doc_id in ids if doc_id in found]

    def delete_records(self, ids: list[str]) -> None:
        """Delete ``ids`` from every collection, wherever they are. Raises on a ChromaDB error."""
        for collection in self.collections():
            for start in range(0, len(ids), 500):
                collection.delete(ids=ids[start:start + 500])

    def legacy_passage_keys(self) -> set[str]:
        """Item keys that still have legacy passages; see :func:`read_index_layout`."""
        return set(read_legacy_passage_ids(self.persist_directory, self.collection_name))

    def rekeyed_targets(self) -> set[str]:
        """Attachment keys the migration moved legacy passages to; see :func:`read_rekeyed_targets`."""
        return read_rekeyed_targets(self.persist_directory, self.collection_name)

    def find_by_file_hash(self, hashes: list[str]) -> dict[str, list[str]]:
        """``{file_hash: [attachment keys]}`` of the attachment records that carry these hashes.

        Only attachment records have a ``file_hash`` (legacy records never do),
        and they live in the article collection. Keys are sorted, so the
        source a caller picks is the same on every run.
        """
        found: dict[str, list[str]] = {}
        for start in range(0, len(hashes), 5000):
            part = hashes[start:start + 5000]
            result = self.collection.get(where={"file_hash": {"$in": part}}, include=["metadatas"])
            for doc_id, meta in zip(result.get("ids", []), result.get("metadatas") or []):
                value = (meta or {}).get("file_hash")
                if value:
                    found.setdefault(value, []).append(doc_id)
        return {value: sorted(keys) for value, keys in found.items()}

    def read_copy_sources(
        self, keys: list[str], passages: bool, vectors: bool = True, documents: bool = True
    ) -> dict[str, dict[str, Any]]:
        """What copying attachment records needs, per key that has an article record.

        ``{key: {"article": {"document", "embedding", "metadata"},
        "passages": [{"id", "document", "embedding", "metadata"}, ...]}}``
        (``passages`` only when asked for). ``vectors=False`` leaves the
        embeddings out, and ``documents=False`` the text (``None``), for a check
        that only needs to know what is there.
        """
        include = (["documents"] if documents else []) + ["metadatas"] + (["embeddings"] if vectors else [])

        def rows(result: dict[str, Any]):
            embeddings = result.get("embeddings")
            for i, doc_id in enumerate(result.get("ids", [])):
                embedding = None
                if vectors and embeddings is not None and len(embeddings) > i:
                    embedding = [float(x) for x in embeddings[i]]
                yield {
                    "id": doc_id,
                    "document": (result.get("documents") or [None] * (i + 1))[i] if documents else None,
                    "embedding": embedding,
                    "metadata": (result.get("metadatas") or [{}] * (i + 1))[i] or {},
                }

        found: dict[str, dict[str, Any]] = {}
        for collection, part in self._group_existing(list(keys)):
            for start in range(0, len(part), 500):
                result = collection.get(ids=part[start:start + 500], include=include)
                for row in rows(result):
                    found[row["id"]] = {"article": row}
        if passages:
            wanted = sorted(found)
            for collection in self.collections():
                for start in range(0, len(wanted), 100):
                    where = {"$and": [
                        {"item_key": {"$in": wanted[start:start + 100]}},
                        {"chunk_index": {"$gte": 0}},
                    ]}
                    for row in rows(collection.get(where=where, include=include)):
                        owner = found.get(row["metadata"].get("item_key"))
                        if owner is not None:
                            owner.setdefault("passages", []).append(row)
        return found

    def item_group_ids(self, item_keys: list[str]) -> dict[str, int]:
        """The library (``group_id``) of each indexed item in ``item_keys`` that has one.

        Read from the item's article record, or its first passage. Items
        without a recorded library are left out, and so is everything on a
        read failure: callers treat a missing entry as "don't know".
        """
        groups: dict[str, int] = {}
        try:
            ids = [doc_id for key in item_keys for doc_id in (key, f"{key}#0")]
            for collection, part in self._group_existing(ids):
                for start in range(0, len(part), 5000):
                    result = collection.get(ids=part[start:start + 5000], include=["metadatas"])
                    for doc_id, meta in zip(result.get("ids", []), result.get("metadatas") or []):
                        group_id = (meta or {}).get("group_id")
                        if group_id is not None:
                            groups.setdefault(record_key(doc_id), int(group_id))
            return groups
        except Exception as e:
            logger.debug(f"Error reading item libraries: {e}")
            return {}

    def ids_in_group(self, ids: list[str], group_id: int) -> set[str]:
        """Those of ``ids`` whose record is attributed to the library ``group_id``.

        Read by id, which costs a seek per record asked about. Listing a
        library's ids with ``get_all_ids(where={"group_id": ...})`` instead
        reads a metadata row of every record in the index. A record without
        a ``group_id`` is never returned. Raises on a ChromaDB error: the
        deletion pass must not take a failed read for an answer.
        """
        wanted = int(group_id)
        found: set[str] = set()
        for collection, part in self._group_existing(list(ids)):
            for start in range(0, len(part), 5000):
                result = collection.get(ids=part[start:start + 5000], include=["metadatas"])
                for doc_id, meta in zip(result.get("ids") or [], result.get("metadatas") or []):
                    stored = (meta or {}).get("group_id")
                    if stored is not None and not isinstance(stored, bool) and stored == wanted:
                        found.add(doc_id)
        return found

    def get_all_ids(self, where: dict[str, Any] | None = None) -> set[str]:
        """Return every id currently stored in the collection.

        Used by incremental sync to compute deletions: items in the local
        collection but no longer present in the Zotero library.

        Args:
            where: Optional ChromaDB metadata filter (e.g.
                ``{"group_id": 0}``) applied DB-side. Documents missing a
                filtered key never match, so callers scoping by ``group_id``
                structurally exclude unattributed documents.

        Errors return an empty set, which every caller treats as "nothing
        eligible" — deletion passes fail toward deleting nothing.
        """
        try:
            found: set[str] = set()
            for collection in self.collections():
                found.update(collection.get(where=where, include=[]).get("ids", []))
            return found
        except Exception as e:
            logger.error(f"Error listing collection ids: {e}")
            return set()

    def iter_metadatas(self, batch_size: int = 500) -> Iterator[tuple[list[str], list[dict[str, Any]]]]:
        """Stream ``(ids, metadatas)`` over the whole collection in batches.

        Snapshots the id set first, then pages metadata with
        ``collection.get(ids=chunk)`` — deliberately not ``limit``/``offset``,
        whose ordering across pages is an undocumented implementation detail,
        and never one unbounded ids list (the "too many SQL variables"
        failure, #368). Callers may update already-yielded documents between
        batches (the group_id backfill does); a snapshot makes that safe by
        construction. Documents deleted mid-iteration are simply absent from
        their page.

        Backend failures RAISE — deliberately not routed through
        ``get_all_ids``, whose swallow-into-empty-set contract is safe for
        deletion ("nothing eligible") but inverts here: the backfill's
        one-time schema gate closes permanently on "success", so an error
        masquerading as an empty collection would silently disable the
        migration with zero documents tagged.
        """
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        # Cap at the same order as the backend batch limit so a caller cannot
        # accidentally defeat the bounded-ids protection this method exists
        # to provide.
        batch_size = min(batch_size, 5000)
        for collection in self.collections():
            all_ids = sorted(collection.get(include=[]).get("ids") or [])
            for start in range(0, len(all_ids), batch_size):
                chunk = all_ids[start:start + batch_size]
                result = collection.get(ids=chunk, include=["metadatas"])
                ids = result.get("ids") or []
                if not ids:
                    continue
                metadatas = result.get("metadatas") or [{} for _ in ids]
                yield ids, metadatas

    def update_metadatas(self, ids: list[str], metadatas: list[dict[str, Any]]) -> None:
        """Metadata-only update for existing documents; never re-embeds.

        Callers must pass complete metadata dicts: chromadb 1.5.x merges
        the given keys into existing metadata, while other versions have
        replaced the whole dict — full dicts behave identically under both.
        Split under the backend's max batch size like ``upsert_documents``
        (#369).
        """
        if not ids:
            return
        try:
            max_batch = self._max_batch_size()
            by_id = dict(zip(ids, metadatas))
            for collection, part in self._group_existing(ids):
                for start in range(0, len(part), max_batch):
                    window = part[start:start + max_batch]
                    collection.update(ids=window, metadatas=[by_id[doc_id] for doc_id in window])
            logger.info(f"Updated metadata for {len(ids)} documents")
        except Exception as e:
            logger.error(f"Error updating document metadata: {e}")
            raise


def create_chroma_client(
    config_path: str | None = None,
    *,
    persist_directory: str | None = None,
) -> ChromaClient:
    """
    Create a ChromaClient instance from configuration.

    Args:
        config_path: Path to configuration file
        persist_directory: Build the client on this directory instead of the
            configured one (``repair-db`` writes its rebuilt index here)

    Returns:
        Configured ChromaClient instance
    """
    # Default configuration
    config = {
        "collection_name": "zotero_library",
        "embedding_model": "default",
        "embedding_config": {}
    }

    # Load configuration from file if it exists
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path) as f:
                file_config = json.load(f)
                config.update(file_config.get("semantic_search", {}))
        except Exception as e:
            logger.warning(f"Error loading config from {config_path}: {e}")

    # In the MCP server, ChromaDB runs in a worker process that exits when
    # idle, because the index it loads is never released in-process.
    if persist_directory is None:
        from zotero_mcp import chroma_worker

        idle = config.get("idle_unload_minutes", chroma_worker.DEFAULT_IDLE_UNLOAD_MINUTES)
        worker = chroma_worker.shared_client(config_path, idle)
        if worker is not None:
            return worker

    # Pick the embedding model. config.json is the richer, authoritative source
    # (it also carries the matching api_key / base_url / model_name), so it wins
    # over the ZOTERO_EMBEDDING_MODEL env var whenever it names a concrete model.
    # The env var only fills the gap when config.json is absent or left at the
    # "default" placeholder — which is the normal Claude Desktop case.
    #
    # This deliberately guards against a stale env value silently downgrading an
    # explicitly configured provider: Claude Desktop passes its server `env`
    # block on every launch and can rewrite that file on its own, so a leftover
    # ZOTERO_EMBEDDING_MODEL=default there would otherwise override a Gemini/
    # OpenAI config.json and break search with an opaque embedding-dimension
    # mismatch against the persisted collection.
    env_embedding_model = os.getenv("ZOTERO_EMBEDDING_MODEL")
    if env_embedding_model and config.get("embedding_model", "default") in (None, "default"):
        config["embedding_model"] = env_embedding_model

    # Merge embedding config from environment (config.json wins, env fills gaps).
    # Precedence: explicit config.json value > env var > hardcoded default.
    # Previous code unconditionally REPLACED config["embedding_config"] with env
    # values, silently dropping model_name from config.json whenever any
    # provider env var (e.g. GOOGLE_API_KEY leaked from another tool) was set.
    # Which variables each provider reads, and whether the merged result is
    # kept, is declared by its EnvSpec in the provider registry.
    config["embedding_config"] = merge_env_config(
        config["embedding_model"], config.get("embedding_config")
    )

    return ChromaClient(
        collection_name=config["collection_name"],
        persist_directory=persist_directory or config.get("persist_directory"),
        embedding_model=config["embedding_model"],
        embedding_config=config["embedding_config"]
    )


def release_chroma_clients() -> None:
    """Drop ChromaDB's per-path client cache, closing the files it holds open.

    Needed before an index directory is renamed: a later client for the same
    path would otherwise reuse the cached one, still bound to the old files.
    """
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception as e:  # pragma: no cover - best effort
        logger.debug(f"could not clear the ChromaDB client cache: {e}")


def unreadable_index_facts(persist_directory: str) -> dict[str, Any]:
    """Size and last write of an index ChromaDB failed to read, if one is on disk.

    Empty when there is no ``chroma.sqlite3``: then the failure is not a
    damaged index, and the caller's plain error is the right message.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    try:
        if db.stat().st_size == 0:
            return {}
        size = sum(f.stat().st_size for f in Path(persist_directory).rglob("*") if f.is_file())
        return {"unreadable": True, "size_bytes": size, "last_written": db.stat().st_mtime}
    except OSError:
        return {}


def unreadable_index_message(info: dict[str, Any], last_update: str | None) -> str:
    """What to tell the user about an index that exists but cannot be read (#747).

    The last write against the last successful update tells an interrupted
    update (written later) from damage of some other kind.
    """
    from datetime import datetime, timedelta

    written = datetime.fromtimestamp(info["last_written"])
    try:
        last = datetime.fromisoformat(last_update) if last_update else None
    except ValueError:
        last = None
    late = last is not None and written - last > timedelta(minutes=5)
    lines = [
        f"The semantic index exists ({info['size_bytes'] / 2**30:.1f} GB) but ChromaDB cannot read it:",
        f"  {info.get('error', 'unknown error')}",
        f"Last successful update: {last:%Y-%m-%d %H:%M}" if last else "Last successful update: never recorded",
        f"Index last written:     {written:%Y-%m-%d %H:%M}"
        + (" (after the last successful update; an interrupted update is the usual cause)" if late else ""),
        f"Index location:         {info.get('persist_directory', '')}",
        "To recover it without re-embedding: zotero-mcp repair-db",
        "To re-embed everything instead:      zotero-mcp update-db --force-rebuild",
    ]
    return "\n".join(lines)


def _level_counts(con: sqlite3.Connection, collection_name: str) -> tuple[str | None, int, int]:
    """(collection id, records with a bare id, records with a ``KEY#n`` id)."""
    row = con.execute("SELECT id FROM collections WHERE name = ?", (collection_name,)).fetchone()
    if row is None:
        return None, 0, 0
    total, chunks = con.execute(
        """
        SELECT count(*), coalesce(sum(e.embedding_id LIKE '%#%'), 0)
        FROM embeddings e JOIN segments s ON e.segment_id = s.id
        WHERE s.collection = ? AND s.scope = 'METADATA'
        """,
        (row[0],),
    ).fetchone()
    return row[0], total - chunks, chunks


def _passage_counts(con: sqlite3.Connection, collection_name: str) -> tuple[str | None, int, int | None]:
    """(collection id, records, items) of the passage collection, cheaply.

    Runs on every search, so it counts items without scanning a million ids.
    Passage ids are ``KEY#n`` and sorted in ChromaDB's (segment, id) index, so
    an item's passages sit together: each step seeks past ``KEY#`` to the next
    item. That makes one index seek per item, and counts an item whose first
    passage failed to write, which counting ``chunk_index = 0`` would miss.
    The item count is None when it could not be read.
    """
    row = con.execute("SELECT id FROM collections WHERE name = ?", (collection_name,)).fetchone()
    if row is None:
        return None, 0, 0
    segment = con.execute(
        "SELECT id FROM segments WHERE collection = ? AND scope = 'METADATA'", (row[0],)
    ).fetchone()
    if segment is None:
        return row[0], 0, 0
    records = con.execute("SELECT count(*) FROM embeddings WHERE segment_id = ?", (segment[0],)).fetchone()[0]
    return row[0], records, _passage_item_count(con, segment[0])


# '$' is the character after '#', so "KEY$" sorts after every "KEY#n".
_PASSAGE_ITEMS_SQL = """
WITH RECURSIVE item(id) AS (
    SELECT (SELECT embedding_id FROM embeddings WHERE segment_id = :segment
            ORDER BY embedding_id LIMIT 1)
    UNION ALL
    SELECT (SELECT embedding_id FROM embeddings
            WHERE segment_id = :segment AND embedding_id > CASE
                WHEN instr(item.id, '#') THEN substr(item.id, 1, instr(item.id, '#') - 1)
                ELSE item.id END || '$'
            ORDER BY embedding_id LIMIT 1)
    FROM item WHERE item.id IS NOT NULL
)
SELECT count(id) FROM item
"""

# The count used before: it misses an item whose first passage is missing.
_FIRST_PASSAGES_SQL = """
SELECT count(*)
FROM embedding_metadata m JOIN embeddings e ON e.id = m.id
WHERE e.segment_id = :segment AND m.key = 'chunk_index' AND m.int_value = 0
"""

_passage_count_failure_logged = False


def _passage_item_count(con: sqlite3.Connection, segment: str) -> int | None:
    """Items in a passage segment, or None when ChromaDB's tables can't be read.

    Both queries read ChromaDB's internal tables, which a ChromaDB upgrade may
    change. This runs on every search, so a failure falls back to the older
    count, then to none, and is logged once instead of breaking the search.
    """
    global _passage_count_failure_logged
    for sql in (_PASSAGE_ITEMS_SQL, _FIRST_PASSAGES_SQL):
        try:
            return con.execute(sql, {"segment": segment}).fetchone()[0]
        except sqlite3.Error as e:
            if not _passage_count_failure_logged:
                _passage_count_failure_logged = True
                logger.warning(
                    f"Could not count the items with passages from ChromaDB's tables ({e}). "
                    "Search goes on; its note gives a less exact count, or none."
                )
    return None


# Passages written before #826 are the only passages that carry ``title``. The
# partial index on (key, string_value) makes this a walk over titled records
# alone, not over every passage. Both collections: an unmigrated index keeps
# its passages in the article collection.
_LEGACY_PASSAGES_FROM = """
FROM embedding_metadata m
JOIN embeddings e ON e.id = m.id
JOIN segments s ON e.segment_id = s.id
JOIN collections c ON s.collection = c.id
WHERE m.key = 'title' AND m.string_value IS NOT NULL
  AND s.scope = 'METADATA' AND c.name IN (?, ?) AND instr(e.embedding_id, '#') > 0
"""


def _legacy_passage_counts(con: sqlite3.Connection, collection_name: str) -> tuple[int, int]:
    """``(legacy passages, items they belong to)``, in either collection."""
    names = (collection_name, passage_collection_name(collection_name))
    return con.execute(
        "SELECT count(*), count(DISTINCT substr(e.embedding_id, 1, instr(e.embedding_id, '#') - 1)) "
        + _LEGACY_PASSAGES_FROM,
        names,
    ).fetchone()


# Bare records only: a legacy passage carries ``title`` too, hence the id test.
_BARE_KEY_FROM = """
FROM embedding_metadata m
JOIN embeddings e ON e.id = m.id
JOIN segments s ON e.segment_id = s.id
JOIN collections c ON s.collection = c.id
WHERE m.key = ? AND m.string_value IS NOT NULL
  AND s.scope = 'METADATA' AND c.name = ? AND instr(e.embedding_id, '#') = 0
"""

_BARE_KEY_COUNT = "SELECT count(*)" + _BARE_KEY_FROM

# Kinds are exclusive: a record with ``file_stamp`` is an attachment record
# even if it still carries a ``title``; the rest with a ``title`` are legacy.
_NO_FILE_STAMP = """
  AND NOT EXISTS (SELECT 1 FROM embedding_metadata f WHERE f.id = e.id AND f.key = 'file_stamp')
"""

_LEGACY_RECORDS = _BARE_KEY_COUNT + _NO_FILE_STAMP

_LEGACY_TEXT_RECORDS = _LEGACY_RECORDS + """
  AND EXISTS (SELECT 1 FROM embedding_metadata h
              WHERE h.id = e.id AND h.key = 'has_fulltext' AND h.bool_value = 1)
"""


def _record_kind_counts(con: sqlite3.Connection, collection_name: str) -> tuple[int, int, int]:
    """``(attachment records, legacy records, legacy records with text)`` among the article collection's bare ids.

    An attachment record carries ``file_stamp``; a legacy record carries
    ``title`` (#826). Both keys have a partial index on their string value,
    so each count walks only the records that carry the key. A legacy record
    has text when it was built with full text.
    """
    attachments = con.execute(_BARE_KEY_COUNT, ("file_stamp", collection_name)).fetchone()[0]
    legacy = con.execute(_LEGACY_RECORDS, ("title", collection_name)).fetchone()[0]
    legacy_text = con.execute(_LEGACY_TEXT_RECORDS, ("title", collection_name)).fetchone()[0]
    return attachments, legacy, legacy_text


# An attachment record or passage has a ``parent_hint`` once it is written (""
# for a standalone file): the hint is a key of its own, so one that is absent
# was written before hints existed, or not yet backfilled (#826).
_NO_PARENT_HINT = """
  AND NOT EXISTS (SELECT 1 FROM embedding_metadata p WHERE p.id = e.id AND p.key = 'parent_hint')
"""

_ATTACHMENTS_WITHOUT_HINT = _BARE_KEY_COUNT + _NO_PARENT_HINT

_ATTACHMENTS_WITHOUT_LIBRARY = _BARE_KEY_COUNT + """
  AND NOT EXISTS (SELECT 1 FROM embedding_metadata g WHERE g.id = e.id AND g.key = 'group_id')
"""

# Passages of the item-keyed index: a legacy passage carries ``title`` and is
# keyed by its parent, so it needs no hint.
_PASSAGE_ROWS_WITHOUT_HINT = """
FROM embeddings e
JOIN segments s ON e.segment_id = s.id
JOIN collections c ON s.collection = c.id
WHERE s.scope = 'METADATA' AND c.name IN (?, ?) AND instr(e.embedding_id, '#') > 0
  AND NOT EXISTS (SELECT 1 FROM embedding_metadata t WHERE t.id = e.id AND t.key = 'title')
""" + _NO_PARENT_HINT

# The bare records of the article collection that carry one metadata key. The
# CROSS JOINs fix the order: SQLite has no statistics for ChromaDB's tables and
# would start at the metadata rows, of which each passage has several. With
# 1.5 million passages that took a minute per query; the article records are
# few, and each needs one lookup.
_ARTICLE_FIELD_FROM = """
FROM collections c
CROSS JOIN segments s ON s.collection = c.id AND s.scope = 'METADATA'
CROSS JOIN embeddings e ON e.segment_id = s.id
CROSS JOIN embedding_metadata m ON m.id = e.id
WHERE c.name = ? AND instr(e.embedding_id, '#') = 0
"""

_LIBRARY_IDS = "SELECT DISTINCT m.int_value" + _ARTICLE_FIELD_FROM + """
  AND m.key = 'group_id' AND m.int_value IS NOT NULL
"""

_TRUNCATED_RECORDS = "SELECT count(*)" + _ARTICLE_FIELD_FROM + """
  AND m.key = 'text_truncated' AND m.bool_value = 1
"""

_HINTED_ARTICLES = "SELECT count(*)" + _ARTICLE_FIELD_FROM + """
  AND m.key = 'parent_hint' AND m.string_value IS NOT NULL
"""


def _passages_without_hint(con: sqlite3.Connection, collection_name: str, article_id: str | None,
                           passage_id: str | None, passages: int) -> int:
    """How many of the index's ``passages`` lack a ``parent_hint``.

    Looking at every passage takes over ten seconds at 1.5 million, and in an
    index written since hints exist each has one. So the hints are counted
    first, from their own index: a record holds at most one, so when those not
    on an article record are as many as the passages, no passage lacks one.
    Only a database that holds nothing but this index can be judged that way.
    """
    if not passages:
        return 0
    others = con.execute(
        "SELECT count(*) FROM collections WHERE id IS NOT ? AND id IS NOT ?", (article_id, passage_id)
    ).fetchone()[0]
    if not others:
        hints = con.execute(
            "SELECT count(*) FROM embedding_metadata WHERE key = 'parent_hint' AND string_value IS NOT NULL"
        ).fetchone()[0]
        if hints - con.execute(_HINTED_ARTICLES, (collection_name,)).fetchone()[0] == passages:
            return 0
    return con.execute(
        "SELECT count(*) " + _PASSAGE_ROWS_WITHOUT_HINT, (collection_name, passage_collection_name(collection_name))
    ).fetchone()[0]


# '#' and '$' are neighbours, so the range holds every "KEY#n" and nothing else.
_PASSAGE_IDS_OF_KEY = """
SELECT e.embedding_id
FROM segments s
CROSS JOIN embeddings e ON e.segment_id = s.id
CROSS JOIN embedding_metadata k ON k.id = e.id AND k.key = 'item_key'
CROSS JOIN embedding_metadata n ON n.id = e.id AND n.key = 'chunk_index'
WHERE s.collection = :collection AND s.scope = 'METADATA'
  AND e.embedding_id > :key || '#' AND e.embedding_id < :key || '$'
  AND k.string_value = :key AND coalesce(n.int_value, n.float_value) >= :keep
"""

_IN_LIBRARY = """
  AND EXISTS (SELECT 1 FROM embedding_metadata g
              WHERE g.id = e.id AND g.key = 'group_id' AND g.int_value = :group_id)
"""


def read_passage_ids(
    persist_directory: str, collection_id: str, keep: dict[str, int], *, group_id: int | None = None
) -> list[str]:
    """Ids of each key's passages with ``chunk_index >= keep[key]`` in one collection, read-only from SQLite.

    ``group_id`` limits them to the passages of that library. Raises
    ``sqlite3.Error`` when ChromaDB's tables cannot be read.
    """
    sql = _PASSAGE_IDS_OF_KEY + (_IN_LIBRARY if group_id is not None else "")
    db = Path(persist_directory) / "chroma.sqlite3"
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        return [
            row[0]
            for key, first in keep.items()
            for row in con.execute(sql, {
                "collection": collection_id, "key": key, "keep": int(first),
                **({"group_id": int(group_id)} if group_id is not None else {}),
            })
        ]
    finally:
        con.close()


def read_legacy_passage_ids(persist_directory: str, collection_name: str) -> dict[str, list[tuple[str, str]]]:
    """``{item key: [(passage id, collection name)]}`` of the legacy passages, read-only from SQLite.

    Passages are in chunk order. See :func:`read_index_layout` for what makes
    a passage legacy.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return {}
    names = (collection_name, passage_collection_name(collection_name))
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute("SELECT e.embedding_id, c.name " + _LEGACY_PASSAGES_FROM, names).fetchall()
    finally:
        con.close()
    found: dict[str, list[tuple[str, str]]] = {}
    for doc_id, name in rows:
        found.setdefault(record_key(doc_id), []).append((doc_id, name))

    def chunk_number(passage: tuple[str, str]) -> int:
        tail = passage[0].rsplit("#", 1)[1]
        return int(tail) if tail.isdigit() else -1

    for passages in found.values():
        passages.sort(key=chunk_number)
    return found


def read_stored_fields(
    persist_directory: str, records: list[tuple[str, str]], keys: tuple[str, ...]
) -> dict[tuple[str, str], dict[str, Any]]:
    """The stored ``keys`` of records given as ``(id, collection name)``, read-only from SQLite.

    The document is ``"chroma:document"``. A key a record lacks is absent.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    found: dict[tuple[str, str], dict[str, Any]] = {}
    if not db.exists() or not records:
        return found
    by_collection: dict[str, list[str]] = {}
    for doc_id, name in records:
        by_collection.setdefault(name, []).append(doc_id)
    key_marks = ",".join("?" * len(keys))
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        for name, ids in by_collection.items():
            for start in range(0, len(ids), 400):
                part = ids[start:start + 400]
                marks = ",".join("?" * len(part))
                rows = con.execute(
                    f"""
                    SELECT e.embedding_id, m.key,
                           coalesce(m.string_value, m.int_value, m.float_value, m.bool_value)
                    FROM embeddings e
                    JOIN segments s ON e.segment_id = s.id
                    JOIN collections c ON s.collection = c.id
                    JOIN embedding_metadata m ON m.id = e.id
                    WHERE c.name = ? AND s.scope = 'METADATA'
                      AND e.embedding_id IN ({marks}) AND m.key IN ({key_marks})
                    """,
                    (name, *part, *keys),
                ).fetchall()
                for doc_id, key, value in rows:
                    found.setdefault((doc_id, name), {})[key] = value
    finally:
        con.close()
    return found


def read_rekeyed_targets(persist_directory: str, collection_name: str) -> set[str]:
    """Attachment keys that legacy records say their passages were moved to, read-only from SQLite.

    A legacy item's article record is marked ``rekeyed_to`` when its passages
    are written under its attachment's key (a fill of the passages it lacked;
    the migration does the same when it moves them). Those attachments have
    passages and, by design (#826, decision 1), no attachment record of their
    own: that is not a gap to fill.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return set()
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        return {
            row[0]
            for row in con.execute(
                """
                SELECT DISTINCT m.string_value
                FROM embedding_metadata m
                JOIN embeddings e ON e.id = m.id
                JOIN segments s ON e.segment_id = s.id
                JOIN collections c ON s.collection = c.id
                WHERE m.key = 'rekeyed_to' AND m.string_value IS NOT NULL
                  AND c.name = ? AND s.scope = 'METADATA'
                """,
                (collection_name,),
            )
        }
    finally:
        con.close()


def read_index_layout(persist_directory: str, collection_name: str) -> dict[str, Any]:
    """Count an index's records per level from SQLite, read-only.

    Never asks ChromaDB: counting through it loads the whole vector index of
    the collection counted, which an article search must not do to passages.

    ``passage_records`` covers both places a passage can be, and
    ``unmigrated_passages`` is how many of them are still in the article
    collection. Those are only "unmigrated" while the passage collection is
    empty; once it holds records the index has been split, so any left behind
    are reported but no longer decide where passages go. ``passage_items`` is
    None when ChromaDB's tables could not be read for it.

    ``legacy_passages`` counts the passages written before the item-keyed
    index (#826), keyed by their parent item: they carry ``title``, which no
    record written since does. ``legacy_passage_items`` is how many items
    they belong to.
    """
    layout: dict[str, Any] = {
        "article_records": 0,
        "passage_records": 0,
        "passage_items": 0,
        "unmigrated_passages": 0,
        "passages_in_article_collection": 0,
        "legacy_passages": 0,
        "legacy_passage_items": 0,
        "attachment_records": 0,
        "legacy_records": 0,
        "truncated_text_records": 0,
        "attachments_without_parent_hint": 0,
        "passages_without_parent_hint": 0,
        "attachments_without_library": 0,
        "library_ids": [],
        "bibliographic_records": 0,
        "article_text_items": 0,
        "article_level_items": 0,
        "passage_collection_exists": False,
        "article_collection_id": None,
        "passage_collection_id": None,
    }
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return layout
    # Every search reads this, and the counts scan every id of a collection:
    # a second or more on a large index. Reuse them until the file changes.
    stamp = _file_stamp(db)
    cache_key = (str(db), collection_name)
    cached = _layout_cache.get(cache_key)
    if stamp is not None and cached is not None and cached[0] == stamp:
        return dict(cached[1])
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        article_id, bare, in_articles = _level_counts(con, collection_name)
        passage_id, in_passages, passage_items = _passage_counts(con, passage_collection_name(collection_name))
        legacy_passages, legacy_items = _legacy_passage_counts(con, collection_name)
        attachments, legacy_records, legacy_text = _record_kind_counts(con, collection_name)
        truncated = con.execute(_TRUNCATED_RECORDS, (collection_name,)).fetchone()[0]
        unhinted = con.execute(_ATTACHMENTS_WITHOUT_HINT, ("file_stamp", collection_name)).fetchone()[0]
        unhinted_passages = _passages_without_hint(
            con, collection_name, article_id, passage_id, in_articles + in_passages
        )
        unplaced = con.execute(_ATTACHMENTS_WITHOUT_LIBRARY, ("file_stamp", collection_name)).fetchone()[0]
        library_ids = sorted(row[0] for row in con.execute(_LIBRARY_IDS, (collection_name,)))
    finally:
        con.close()
    layout.update(
        attachments_without_parent_hint=unhinted,
        passages_without_parent_hint=unhinted_passages,
        attachments_without_library=unplaced,
        library_ids=library_ids,
        attachment_records=attachments,
        legacy_records=legacy_records,
        bibliographic_records=bare - attachments - legacy_records,
        # Every attachment record and every legacy record is an item's article
        # record, whether or not it has text; this is what status shows.
        article_level_items=attachments + legacy_records,
        # Records that stand for a file's text at article level, to compare
        # with the keys that have passages: an attachment record, or a legacy
        # record built with full text (#826).
        article_text_items=attachments + legacy_text,
        legacy_passages=legacy_passages,
        legacy_passage_items=legacy_items,
        truncated_text_records=truncated,
        article_records=bare,
        passage_records=in_articles + in_passages,
        passage_items=passage_items,
        unmigrated_passages=0 if in_passages else in_articles,
        passages_in_article_collection=in_articles,
        passage_collection_exists=passage_id is not None,
        article_collection_id=article_id,
        passage_collection_id=passage_id,
    )
    if stamp is not None and stamp == _file_stamp(db):  # not written to while counting
        _layout_cache[cache_key] = (stamp, dict(layout))
    return layout


# (chroma.sqlite3 path, collection name) -> (file stamp, layout).
_layout_cache: dict[tuple[str, str], tuple[tuple, dict[str, Any]]] = {}


def _file_stamp(db: Path) -> tuple | None:
    """Changes whenever SQLite commits to the database, or None if unreadable.

    The header's file change counter goes up on every commit in rollback mode
    (ChromaDB's), whatever the file system's timestamp resolution; the WAL
    file's size and time cover WAL mode, which does not update it.
    """
    try:
        with open(db, "rb") as f:
            counter = f.read(28)[24:28]
        st = db.stat()
        stamp = [counter, st.st_mtime_ns, st.st_size, st.st_ino]
        wal = Path(f"{db}-wal")
        if wal.exists():
            st = wal.stat()
            stamp += [st.st_mtime_ns, st.st_size]
        return tuple(stamp)
    except OSError:
        return None


def article_token_budget(
    embedding_model: str, embedding_config: dict[str, Any] | None = None
) -> tuple[float, int | None]:
    """(characters per token, tokens an article record is cut to, or None if unknown).

    Read from the settings, without building the embedding function: the
    figures each provider's function uses (``chars_per_token`` and
    ``max_input_tokens`` in ``embeddings/providers``). Gemini counts 3.5
    characters a token here, as its Batch API estimate does, though its
    truncation assumes 4. A sentence-transformers model's limit is its own
    ``max_seq_length``, unknown without loading it. Only for estimates.
    """
    config = embedding_config or {}
    model_name = str(config.get("model_name") or "")
    if embedding_model == "openai":
        budget: tuple[float, int | None] = (3.0, 8000)
    elif embedding_model == "gemini":
        budget = (3.5, 7980 if "gemini-embedding-2" in model_name else 2000)
    elif embedding_model == "ollama":
        budget = (4.0, 8000)
    elif embedding_model == "default":
        budget = (4.0, 256)
    else:
        budget = (4.0, None)
    if embedding_model in ("openai", "ollama") and config.get("max_input_tokens"):
        budget = (budget[0], int(config["max_input_tokens"]))
    return budget


# For each item's first passage in a segment: does the item have an article
# record there, how long is its text, and was it full text? The last passage
# ends where the text ends (or where max_chunks_per_item stopped, past which an
# article record is cut anyway). Index seeks only: chunk_index has an index,
# ids are unique, and metadata is keyed by (id, key).
_UNMIGRATED_ITEMS_SQL = """
SELECT
    EXISTS (SELECT 1 FROM embeddings b WHERE b.segment_id = :segment AND b.embedding_id = f.key),
    (SELECT c.int_value FROM embeddings l
     JOIN embedding_metadata c ON c.id = l.id AND c.key = 'char_end'
     WHERE l.segment_id = :segment AND l.embedding_id = f.key || '#' || (f.n_chunks - 1)),
    f.fulltext
FROM (
    SELECT substr(e.embedding_id, 1, instr(e.embedding_id, '#') - 1) AS key,
           (SELECT n.int_value FROM embedding_metadata n WHERE n.id = e.id AND n.key = 'n_chunks') AS n_chunks,
           (SELECT coalesce(h.bool_value, h.int_value) FROM embedding_metadata h
            WHERE h.id = e.id AND h.key = 'has_fulltext') AS fulltext
    FROM embedding_metadata m JOIN embeddings e ON e.id = m.id
    WHERE m.key = 'chunk_index' AND m.int_value = 0 AND e.segment_id = :segment
      AND instr(e.embedding_id, '#') > 0
) f
"""


def _unmigrated_items(con: sqlite3.Connection, segment: str) -> list[tuple[int, int | None, int | None]]:
    """``(has an article record, text length or None, full text flag)`` per item with a first passage."""
    return con.execute(_UNMIGRATED_ITEMS_SQL, {"segment": segment}).fetchall()


def read_migration_estimate(
    persist_directory: str,
    collection_name: str,
    article_records: int,
    embedding_model: str,
    embedding_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What ``update-db`` would embed after ``migrate-index`` on an unmigrated index.

    ``migrate-index`` embeds nothing; the next update embeds an article record
    for each item that has passages but no article record. The token total is
    an estimate: each item's text length, from its last passage's ``char_end``,
    over the provider's characters per token (as ``batch_common.estimate_tokens``
    counts), cut to the tokens an article record is truncated to. An item
    whose first or last passage is missing counts at the average of the others.
    ``fulltext`` says whether any of those items was indexed with full text, so
    the update needs ``--fulltext``: without it the gap fill leaves them waiting.

    Reads SQLite only, by index seeks: about one per item. Never raises: what
    could not be read is None, so status goes on without it.
    """
    result: dict[str, Any] = {
        "chars_per_token": None,
        "max_tokens": None,
        "fulltext": None,
        "items_needing_articles": None,
        "items_with_passages": None,
        "estimated_tokens": None,
    }
    try:
        chars_per_token, max_tokens = article_token_budget(embedding_model, embedding_config)
        result.update(chars_per_token=chars_per_token, max_tokens=max_tokens)
        db = Path(persist_directory) / "chroma.sqlite3"
        con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            segment = con.execute(
                """
                SELECT s.id FROM segments s JOIN collections c ON s.collection = c.id
                WHERE c.name = ? AND s.scope = 'METADATA'
                """,
                (collection_name,),
            ).fetchone()
            if segment is None:
                return result
            rows = _unmigrated_items(con, segment[0])
            # Every item in the collection, by bare or passage ids, one seek
            # each; counts an item whose first passage is missing, as
            # migrate-index does.
            try:
                all_items = con.execute(_PASSAGE_ITEMS_SQL, {"segment": segment[0]}).fetchone()[0]
            except sqlite3.Error:
                all_items = None
        finally:
            con.close()

        waiting = [(length, fulltext) for has_article, length, fulltext in rows if not has_article]
        lengths = [length for length, _fulltext in waiting if length is not None]
        if all_items is None:
            needing = len(waiting)
        else:
            needing = max(0, all_items - article_records)
        cap = max_tokens if max_tokens is not None else float("inf")
        tokens = [min(max(1, math.ceil(length / chars_per_token)), cap) for length in lengths]
        average = sum(tokens) / len(tokens) if tokens else (max_tokens or 0)
        result.update(
            fulltext=any(fulltext == 1 for _length, fulltext in waiting),
            items_needing_articles=needing,
            items_with_passages=needing + len(rows) - len(waiting),
            estimated_tokens=int(sum(tokens) + round(average * max(0, needing - len(tokens)))),
        )
    except Exception as e:
        logger.warning(f"Could not estimate what update-db embeds after migrate-index: {e}")
    return result


def level_item_counts(
    layout: dict[str, Any],
    persist_directory: str,
    collection_name: str,
    embedding_model: str,
    embedding_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Items per level for status, and on an unmigrated index what migrating costs.

    ``article_items`` is the attachments (or legacy items) that have an
    article record, ``passage_items`` the keys that have passages. Bibliographic
    records are in neither. (The level note compares ``article_text_items``,
    which leaves out legacy records built without full text.) ``migration`` is there only while passages are still in the
    article collection, and is what the status note about ``migrate-index``
    reads.
    """
    counts: dict[str, Any] = {
        "article_items": layout["article_level_items"],
        "passage_items": layout.get("passage_items"),
        "attachment_records": layout["attachment_records"],
        "bibliographic_records": layout["bibliographic_records"],
        "legacy_records": layout["legacy_records"],
        "legacy_passages": layout["legacy_passages"],
        "legacy_passage_items": layout["legacy_passage_items"],
        "truncated_text_records": layout["truncated_text_records"],
    }
    if layout["unmigrated_passages"]:
        migration = read_migration_estimate(
            persist_directory, collection_name, layout["article_records"], embedding_model, embedding_config
        )
        counts["passage_items"] = migration["items_with_passages"]
        counts["migration"] = migration
    return counts


def level_status_rows(info: dict[str, Any]) -> list[tuple[str, str]]:
    """``(label, value)`` rows for the per-level counts in a status report.

    Shared by the three status displays. Counts the status did not read are
    left out, and an unreadable passage count shows as ``unknown``. Record
    kinds with none are left out; the two text counts always show. They say
    "Attachments" unless legacy records are present, whose items are not
    attachments; then they say "Items".
    """
    rows: list[tuple[str, str]] = []
    mixed = bool(info.get("legacy_records") or info.get("legacy_passages"))
    noun = "Items" if mixed else "Attachments"
    for label, key in (
        ("Bibliographic records", "bibliographic_records"),
        ("Attachment records", "attachment_records"),
        ("Legacy records", "legacy_records"),
        (f"{noun} with article records", "article_items"),
        (f"{noun} with passages", "passage_items"),
        ("Legacy passages", "legacy_passages"),
    ):
        if key in info and (info[key] is None or info[key] or key in ("article_items", "passage_items")):
            rows.append((label, "unknown" if info[key] is None else str(info[key])))
    if truncated := info.get("truncated_text_records"):
        # Made from Zotero's text cache, which Zotero indexed only in part.
        rows.append((
            "Records from a cut-short text cache",
            f"{truncated} (`update-db` with the files present indexes their full text)",
        ))
    return rows


def legacy_status_note(info: dict[str, Any], update_config: dict[str, Any] | None = None) -> list[str]:
    """What status says about records and passages still in an earlier layout; empty when there are none.

    ``update_config`` is the update state, for the files of 0.17-layout items
    that no update indexes.
    """
    from .index_migration import legacy_records_note, rekey_note

    return legacy_records_note(
        info.get("legacy_records") or 0, (update_config or {}).get("legacy_files_unindexed")
    ) + rekey_note(info.get("legacy_passage_items") or 0, info.get("legacy_passages") or 0)


def read_item_keys_by_level(persist_directory: str, collection_name: str) -> tuple[set[str], set[str]]:
    """Item keys with an article record and with all their passages, read-only from SQLite.

    An item with only some of its passages does not count: a failure part way
    through writing them would otherwise stay hidden for as long as the item
    does not change. Records carry ``n_chunks``, so missing ones can be counted.
    Listing ids through ChromaDB would load both vector indexes for this.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return set(), set()
    # Every update reads this before it knows whether anything changed, and on
    # a large index it takes seconds. Reuse it until the file changes.
    stamp = _file_stamp(db)
    cache_key = (str(db), collection_name)
    cached = _level_keys_cache.get(cache_key)
    if stamp is not None and cached is not None and cached[0] == stamp:
        return set(cached[1]), set(cached[2])
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        articles = {
            row[0]
            for row in con.execute(
                """
                SELECT e.embedding_id
                FROM embeddings e
                JOIN segments s ON e.segment_id = s.id
                JOIN collections c ON s.collection = c.id
                WHERE c.name = ? AND s.scope = 'METADATA' AND e.embedding_id NOT LIKE '%#%'
                """,
                (collection_name,),
            )
        }
        found: dict[str, int] = {}
        # One record per item says how many passages it should have: its
        # first passage, or whichever is there. Reading n_chunks of every
        # passage is a metadata row per record, most of this function's time.
        counted_on: dict[str, tuple[bool, int]] = {}
        for row_id, doc_id in con.execute(
            """
            SELECT e.id, e.embedding_id
            FROM embeddings e
            JOIN segments s ON e.segment_id = s.id
            JOIN collections c ON s.collection = c.id
            WHERE c.name = ? AND s.scope = 'METADATA' AND e.embedding_id LIKE '%#%'
            """,
            (passage_collection_name(collection_name),),
        ):
            key, _, index = doc_id.partition("#")
            found[key] = found.get(key, 0) + 1
            if index == "0" or key not in counted_on:
                counted_on[key] = (index == "0", row_id)
        key_of_row = {row_id: key for key, (_first, row_id) in counted_on.items()}
        expected: dict[str, int] = {}
        row_ids = sorted(key_of_row)
        for start in range(0, len(row_ids), 500):
            part = row_ids[start:start + 500]
            marks = ",".join("?" * len(part))
            for row_id, n_chunks in con.execute(
                f"SELECT id, int_value FROM embedding_metadata WHERE key = 'n_chunks' AND id IN ({marks})",
                part,
            ):
                if n_chunks is not None:
                    expected[key_of_row[row_id]] = n_chunks
    finally:
        con.close()
    passages = {key for key, count in found.items() if count >= expected.get(key, 1)}
    if stamp is not None and stamp == _file_stamp(db):  # not written to while reading
        _level_keys_cache[cache_key] = (stamp, set(articles), set(passages))
    return articles, passages


# (chroma.sqlite3 path, collection name) -> (file stamp, article keys, passage keys).
_level_keys_cache: dict[tuple[str, str], tuple[tuple, set[str], set[str]]] = {}


def read_unhinted_attachment_keys(persist_directory: str, collection_name: str) -> dict[str, int | None]:
    """Attachment keys whose record or passages lack a ``parent_hint``, with their library; read-only from SQLite.

    ``{attachment key: group_id or None}``. Records written before the hint
    existed are the ones missing it (#826); a standalone file's record has it
    as an empty string, so it is not listed.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return {}
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        keys = {
            row[0]
            for row in con.execute(
                "SELECT e.embedding_id" + _BARE_KEY_FROM + _NO_PARENT_HINT,
                ("file_stamp", collection_name),
            )
        }
        keys |= {
            record_key(row[0])
            for row in con.execute(
                "SELECT e.embedding_id " + _PASSAGE_ROWS_WITHOUT_HINT,
                (collection_name, passage_collection_name(collection_name)),
            )
        }
    finally:
        con.close()
    return dict.fromkeys(sorted(keys))


def read_passage_bearing_keys(persist_directory: str, collection_name: str) -> set[str]:
    """Article-level records that can have passages, read-only from SQLite.

    Passages are cut from a file's text (#826): an attachment record (it has
    ``file_stamp``) has them, and so does a legacy record built with full
    text (``has_fulltext`` true). A bibliographic record never has any, so it
    is never missing them. A legacy record whose passages the migration moved
    to its attachment's key (``rekeyed_to``) has none under its own key and
    is not missing them either.
    """
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return set()
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        return {
            row[0]
            for row in con.execute(
                """
                SELECT DISTINCT e.embedding_id
                """
                + _ARTICLE_FIELD_FROM
                + """
                  AND (m.key = 'file_stamp' OR (m.key = 'has_fulltext' AND m.bool_value = 1))
                  AND NOT EXISTS (
                      SELECT 1 FROM embedding_metadata r WHERE r.id = e.id AND r.key = 'rekeyed_to'
                  )
                """,
                (collection_name,),
            )
        }
    finally:
        con.close()


def read_collection_status(
    config_path: str | None = None,
    *,
    persist_directory: str | None = None,
) -> dict[str, Any]:
    """Read ChromaDB collection stats WITHOUT loading an embedding model.

    The full :class:`ChromaClient` constructor builds the embedding function,
    which for the default backend downloads the ONNX MiniLM model on first use —
    turning a read-only status check into a multi-minute (or network-blocked,
    indefinite) hang. Reporting readiness only needs the row count and the
    configured model name, neither of which requires the model itself. This
    opens the persisted database directly and reads the count, mirroring the
    shape returned by :meth:`ChromaClient.get_collection_info`.

    ``persist_directory`` defaults to the configured location, as
    ``create_chroma_client`` resolves it; it is parameterised for testing.
    """
    collection_name = "zotero_library"
    embedding_model = "default"
    embedding_config: dict[str, Any] = {}
    configured_dir = None

    if config_path and os.path.exists(config_path):
        try:
            with open(config_path) as f:
                semantic_cfg = json.load(f).get("semantic_search", {})
            collection_name = semantic_cfg.get("collection_name", collection_name)
            embedding_model = semantic_cfg.get("embedding_model", embedding_model)
            embedding_config = semantic_cfg.get("embedding_config") or {}
            configured_dir = semantic_cfg.get("persist_directory")
        except Exception as e:
            logger.warning(f"Error loading config from {config_path}: {e}")

    # Mirror create_chroma_client's precedence: config.json wins; the env var
    # only fills in when the file left the model at the "default" placeholder.
    env_model = os.getenv("ZOTERO_EMBEDDING_MODEL")
    if env_model and embedding_model in (None, "default"):
        embedding_model = env_model
    # As create_chroma_client does, so the CLI's client and this agree.
    try:
        embedding_config = merge_env_config(embedding_model, embedding_config) or {}
    except Exception as e:
        logger.warning(f"Could not read embedding settings from the environment: {e}")

    if persist_directory is None:
        persist_directory = str(resolve_chroma_dir(configured_dir))
    base = {
        "name": collection_name,
        "embedding_model": embedding_model,
        "persist_directory": persist_directory,
    }

    # Read the counts from chroma.sqlite3 directly, read-only. Asking ChromaDB
    # for count() loads the collection's whole vector index into this process
    # and keeps it there (gigabytes for a large full-text index), and on a
    # damaged index it writes while retrying its pending log (#747).
    db = Path(persist_directory) / "chroma.sqlite3"
    if not db.exists():
        return {**base, "count": 0, "initialized": False}
    try:
        if problem := sqlite_page_count_problem(db):
            raise sqlite3.DatabaseError(problem)
        con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            names = (collection_name, passage_collection_name(collection_name))
            rows = [con.execute("SELECT id FROM collections WHERE name = ?", (n,)).fetchone() for n in names]
            if rows[0] is None:
                return {**base, "count": 0, "initialized": False}
            pending = sum(
                con.execute(
                    """
                    SELECT count(*) FROM embeddings_queue
                    WHERE topic LIKE '%' || :c AND seq_id > coalesce(
                        (SELECT min(m.seq_id) FROM max_seq_id m JOIN segments s ON m.segment_id = s.id
                         WHERE s.collection = :c), 0)
                    """,
                    {"c": row[0]},
                ).fetchone()[0]
                for row in rows
                if row is not None
            )
        finally:
            con.close()
        layout = read_index_layout(persist_directory, collection_name)
        result = {
            **base,
            "count": layout["article_records"] + layout["passage_records"],
            "article_records": layout["article_records"],
            "passage_records": layout["passage_records"],
            "unmigrated_passages": layout["unmigrated_passages"],
            **level_item_counts(layout, persist_directory, collection_name, embedding_model, embedding_config),
            "initialized": True,
        }
        if pending:
            # Writes ChromaDB has logged but not applied yet; it applies them
            # the next time the index is opened.
            result["pending_writes"] = pending
        return result
    except Exception as e:
        logger.error(f"Error reading collection status: {e}")
        return {**base, "count": 0, "error": str(e), **unreadable_index_facts(persist_directory)}


def sqlite_page_count_problem(db: Path) -> str | None:
    """Say so if an SQLite file is longer than its header's page count; None if not.

    SQLite never leaves a healthy rollback-journal database like that. It is
    what a write that grew the file and was cut off before the header was
    updated leaves behind, and SQLite then reports the tables that point past
    the counted pages as "malformed" (#747). The check reads 100 bytes, so it
    costs nothing on a 20 GB index. WAL databases are skipped: their file and
    header lag the log by design.
    """
    if Path(f"{db}-wal").exists():
        return None
    with open(db, "rb") as f:
        header = f.read(100)
    if len(header) < 100 or not header.startswith(b"SQLite format 3\x00"):
        return "not an SQLite database"
    page_size = int.from_bytes(header[16:18], "big")
    page_size = 65536 if page_size == 1 else page_size
    page_count = int.from_bytes(header[28:32], "big")
    trusted = header[24:28] == header[92:96]  # change counter == version-valid-for
    file_pages = db.stat().st_size // page_size
    if trusted and page_count < file_pages:
        return (
            f"the database file holds {file_pages} pages but its header counts {page_count}; "
            "a write was cut off before it finished"
        )
    return None
