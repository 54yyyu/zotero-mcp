"""Local note/annotation search must fold case and accents like item search.

Item search folds both sides through ``zsearch_norm``, but the note and
annotation queries used a bare ``LIKE``, which only folds ASCII case in
SQLite: a Cyrillic highlight "Привет мир" was not found by "привет", and a
Spanish note "Índice" was not found by "índice". The note post-filter also
compared with ``str.lower()`` only, so it dropped accent-folded matches.
"""

from __future__ import annotations

import sqlite3

import pytest

from _search_corpus import SCHEMA
from zotero_mcp.local_db import LocalZoteroReader

EXTRA_SCHEMA = """
ALTER TABLE itemNotes ADD COLUMN title TEXT;
CREATE TABLE itemAttachments (itemID INTEGER PRIMARY KEY, parentItemID INT,
    linkMode INT, contentType TEXT, path TEXT);
CREATE TABLE itemAnnotations (itemID INTEGER PRIMARY KEY, parentItemID INT,
    type INT, text TEXT, comment TEXT, color TEXT, pageLabel TEXT);
"""


@pytest.fixture
def reader(tmp_path):
    path = tmp_path / "zotero.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA + EXTRA_SCHEMA)
    conn.execute("INSERT INTO libraries VALUES (1, 'user', 1, 1)")
    conn.executemany(
        "INSERT INTO itemTypes VALUES (?, ?)",
        [(1, "journalArticle"), (2, "attachment"), (3, "note"), (4, "annotation")],
    )
    conn.executemany(
        "INSERT INTO items VALUES (?, ?, ?, 1, '2024-01-01', '2024-01-01')",
        [(1, "PAPER001", 1), (2, "NOTEIDX1", 3), (3, "ATTACH01", 2),
         (4, "ANNOCYR1", 4), (5, "ANNOGRK1", 4)],
    )
    conn.execute(
        "INSERT INTO itemNotes (itemID, parentItemID, note) VALUES "
        "(2, 1, '<p>Índice de contenidos</p>')"
    )
    conn.execute("INSERT INTO itemAttachments VALUES (3, 1, 2, 'application/pdf', NULL)")
    conn.executemany(
        "INSERT INTO itemAnnotations VALUES (?, 3, 1, ?, '', '#ffd400', '3')",
        [(4, "Привет мир"), (5, "Ελληνικά ΚΕΙΜΕΝΑ")],
    )
    conn.commit()
    conn.close()
    with LocalZoteroReader(db_path=str(path)) as r:
        yield r


@pytest.mark.parametrize(
    "query, key",
    [("привет", "ANNOCYR1"), ("κειμενα", "ANNOGRK1")],
)
def test_annotation_search_folds_non_ascii_case(reader, query, key):
    keys = {r["key"] for r in reader.search_annotations_local(query, 20)}
    assert keys == {key}


@pytest.mark.parametrize("query", ["índice", "indice", "ÍNDICE"])
def test_note_search_folds_case_and_accents(reader, query):
    keys = {r["key"] for r in reader.search_notes_local(query, 20)}
    assert keys == {"NOTEIDX1"}


def test_query_that_folds_to_nothing_matches_nothing(reader):
    # unidecode drops an emoji entirely; '%%' must not match every row
    assert reader.search_notes_local("\U0001F600", 20) == []
    assert reader.search_annotations_local("\U0001F600", 20) == []
