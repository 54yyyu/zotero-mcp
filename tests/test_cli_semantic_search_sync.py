"""zotero-cli search --mode semantic starts no background index update (#999).

The update holds ``suppress_stdout`` while it reads the local database, so a
command that printed its results meanwhile lost them and still exited 0.
"""

import threading
from types import SimpleNamespace

import pytest

from zotero_mcp import _serverless, cli_standalone, semantic_search
from zotero_mcp import client as _client
from zotero_mcp.tools import search as search_module
from zotero_mcp.utils import suppress_stdout


class SyncingSearch:
    """An index that is due for an update, which holds stdout until released."""

    def __init__(self):
        self.zotero_client = SimpleNamespace(last_modified_version=lambda: 120)
        self.updating = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()

    def should_update_database(self):
        return True

    def update_database(self, **kwargs):
        try:
            with suppress_stdout():
                self.updating.set()
                self.release.wait(10)
        finally:
            self.finished.set()

    def _load_last_sync_version(self):
        return 100

    def search(self, query, limit=10, filters=None, group_id=None):
        self.updating.wait(0.5)
        return {"results": [{
            "item_key": "ITEM0001",
            "similarity_score": 0.5,
            "matched_passage": "a passage",
            "zotero_item": {"key": "ITEM0001", "data": {"title": "A Paper", "itemType": "journalArticle"}},
        }]}


@pytest.fixture
def index(monkeypatch, tmp_path):
    index = SyncingSearch()
    monkeypatch.setattr(search_module.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(search_module, "_last_presearch_sync_ts", float("-inf"))
    monkeypatch.setattr(search_module, "_library_versions", {})
    monkeypatch.setattr(_client, "get_active_group_id", lambda: 0)
    monkeypatch.setattr(semantic_search, "create_semantic_search", lambda *a, **kw: index)
    monkeypatch.setattr(cli_standalone, "setup_zotero_environment", lambda: None)
    yield index
    index.release.set()
    if index.updating.is_set():
        assert index.finished.wait(10)


def test_the_cli_prints_its_results_and_says_how_to_update(index, monkeypatch, capsys):
    monkeypatch.setattr(_serverless, "ENABLED", True)
    args = cli_standalone.build_parser().parse_args(["search", "--mode", "semantic", "q"])

    cli_standalone.cmd_search(args)

    out = capsys.readouterr().out
    assert "A Paper" in out
    assert "`zotero-cli db update` adds the changes." in out
    assert not index.updating.is_set()


def test_the_server_still_updates_in_the_background(index, monkeypatch):
    monkeypatch.setattr(_serverless, "ENABLED", False)

    assert search_module._maybe_fire_presearch_sync(index) is True
    assert index.updating.wait(10)
