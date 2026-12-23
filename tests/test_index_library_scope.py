"""``semantic_search.library_ids`` limits which libraries are indexed, and the
preprint filter compares items within one library.

``update-db --fulltext`` reads every library of the local database. Without a
limit the text of all group libraries goes to the embedding API.
"""

# ruff: noqa: F811  (the env fixture is imported)
import importlib.util
import json
import sys

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb is not usable on Python 3.14+ here", allow_module_level=True)
if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb not installed", allow_module_level=True)

from _scan_fakes import target  # noqa: E402
from test_item_keyed_local_scan import DATE, Item, LibReader, _all_ids, env  # noqa: E402, F401

from zotero_mcp.semantic_summary import semantic_config_rows  # noqa: E402

GROUP = 42
LOCAL_IDS = {0: [1], GROUP: [2]}  # group id -> libraryID in the local database


class TwoLibraries(LibReader):
    """Items and standalone files of the personal library and of one group."""

    def __init__(self, personal, group, **kwargs):
        super().__init__([*personal, *group], **kwargs)
        self.library_of = {it.key: 0 for it in personal} | {it.key: GROUP for it in group}
        for item in self.items:
            for file in self.targets.get(item.item_id, []):
                self.library_of[file.key] = self.library_of[item.key]
        for key, _path, _ctype, _date, library in self.standalone:
            self.library_of[key] = {1: 0, 2: GROUP}[library]

    def get_key_group_map(self):
        return dict(self.library_of), set()

    def _resolve_scope_library_ids(self, group_id):
        return LOCAL_IDS.get(group_id)

    def get_items_with_text(self, limit=None, include_fulltext=False, collection_keys=None, library_ids=None):
        if not library_ids:  # as the real query: an empty list is no limit
            return list(self.items)
        return [it for it in self.items if LOCAL_IDS[self.library_of[it.key]][0] in library_ids]

    def _iter_standalone_attachments(self, library_ids=None):
        return iter([row for row in self.standalone if library_ids is None or row[4] in library_ids])


def two_libraries():
    return TwoLibraries(
        [Item("MINE0001", 1)],
        [Item("GROUP001", 2, title="Another paper")],
        targets={1: [target("MINEPDF1")], 2: [target("GROUPPDF")]},
        standalone=[
            ("MINELONE", "storage:m.pdf", "application/pdf", DATE, 1),
            ("GROUPLON", "storage:g.pdf", "application/pdf", DATE, 2),
        ],
        standalone_targets={"MINELONE": target("MINELONE"), "GROUPLON": target("GROUPLON")},
    )


def set_library_ids(tmp_path, value):
    config = tmp_path / "config.json"
    data = json.loads(config.read_text())
    data["semantic_search"]["library_ids"] = value
    config.write_text(json.dumps(data))


def records(search):
    return {i for i in _all_ids(search) if "#" not in i}


MINE = {"MINE0001", "MINEPDF1", "MINELONE"}
GROUPS = {"GROUP001", "GROUPPDF", "GROUPLON"}


def test_without_a_limit_every_library_is_indexed(env):
    search, _ = env(two_libraries())
    assert records(search) == MINE | GROUPS


@pytest.mark.parametrize("value", [[0], ["0"], 0])
def test_only_the_listed_library_is_read_and_embedded(env, tmp_path, value):
    set_library_ids(tmp_path, value)
    reader = two_libraries()

    search, _ = env(reader)

    assert records(search) == MINE
    assert set(reader.extracted) == {"MINEPDF1", "MINELONE"}


def test_several_libraries_can_be_listed(env, tmp_path):
    set_library_ids(tmp_path, [0, GROUP])
    search, _ = env(two_libraries())
    assert records(search) == MINE | GROUPS


def test_a_limit_set_later_deletes_nothing(env, tmp_path):
    env(two_libraries())
    set_library_ids(tmp_path, [0])
    search, _ = env(two_libraries())
    assert records(search) == MINE | GROUPS


def test_an_update_of_an_unlisted_library_does_nothing(env, tmp_path):
    env(two_libraries())
    set_library_ids(tmp_path, [GROUP])  # the run's library is the personal one
    reader = two_libraries()

    search, stats = env(reader, force_full_rebuild=True, allow_mass_deletion=True)

    assert stats["skipped_reason"] == "library_not_indexed"
    assert reader.extracted == []
    assert records(search) == MINE | GROUPS, "the index was reset"


@pytest.mark.parametrize("value", [None, [], "mine", ["mine"], [None], True, [True], [-1], {"0": True}, [1.5]])
def test_a_value_that_names_no_library_stops_the_update(env, tmp_path, value):
    set_library_ids(tmp_path, value)
    reader = two_libraries()
    search, _ = env(reader, update=False)

    stats = search.update_database(extract_fulltext=True)

    assert "library_ids" in stats["error"]
    assert reader.extracted == []


def test_a_config_that_cannot_be_read_stops_the_update(env, tmp_path):
    reader = two_libraries()
    search, _ = env(reader, update=False)
    (tmp_path / "config.json").write_text('{"semantic_search": {"library_ids": [0]')

    stats = search.update_database(extract_fulltext=True)

    assert "library_ids" in stats["error"]
    assert reader.extracted == []


def test_a_config_edited_during_the_run_does_not_widen_it(env, tmp_path, monkeypatch):
    set_library_ids(tmp_path, [0])
    reader = two_libraries()
    real = reader.get_key_group_map

    def edited():  # called at the start of the scan
        set_library_ids(tmp_path, None)
        return real()

    monkeypatch.setattr(reader, "get_key_group_map", edited)
    search, _ = env(reader)
    assert records(search) == MINE


def typed(item, item_type):
    item.item_type = item_type
    return item


def test_a_journal_article_in_another_library_does_not_replace_a_preprint(env):
    reader = TwoLibraries(
        [typed(Item("PREPRINT", 1, title="Same work"), "preprint")],
        [Item("ARTICLE1", 2, title="Same work")],
        targets={1: [target("PREPDF01")]},
    )
    search, _ = env(reader)
    assert records(search) == {"PREPRINT", "PREPDF01", "ARTICLE1"}


def test_a_journal_article_in_the_same_library_still_does(env):
    reader = TwoLibraries(
        [typed(Item("PREPRINT", 1, title="Same work"), "preprint"), Item("ARTICLE1", 2, title="Same work")],
        [],
        targets={2: [target("ARTPDF01")]},
    )
    search, _ = env(reader)
    assert records(search) == {"ARTICLE1", "ARTPDF01"}


def test_the_status_names_the_libraries():
    assert ("Indexed libraries", "[0]") in semantic_config_rows({"library_ids": [0]})
    assert "Indexed libraries" not in dict(semantic_config_rows({}))
