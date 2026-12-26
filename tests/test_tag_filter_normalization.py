"""Regression tests for #237 — tag-filter argument normalization.

Clients produce several wire shapes for the `tag` argument depending on the
MCP runtime path: bare strings, JSON-string lists, lists of strings, lists
of dicts of the form {"tag": "X"} (the shape Zotero uses for stored tags,
which agents sometimes confuse with the filter shape). pyzotero's `tag=`
parameter wants list[str] — the normalizer collapses all inputs to that.
"""

import sys
import types
from pathlib import Path

import pytest

from zotero_mcp.tools._helpers import _normalize_tag_filter


class TestNormalizeTagFilter:
    def test_none_returns_empty_list(self):
        assert _normalize_tag_filter(None) == []

    def test_empty_string_returns_empty_list(self):
        assert _normalize_tag_filter("") == []
        assert _normalize_tag_filter("   ") == []

    def test_bare_string(self):
        assert _normalize_tag_filter("FIXME") == ["FIXME"]

    def test_list_of_strings(self):
        assert _normalize_tag_filter(["a", "b"]) == ["a", "b"]

    def test_list_of_dicts_with_tag_key(self):
        """The #237 primary case — LLM sends Zotero's stored-tag dict shape."""
        assert _normalize_tag_filter([{"tag": "FIXME"}]) == ["FIXME"]
        assert _normalize_tag_filter(
            [{"tag": "a"}, {"tag": "b"}]
        ) == ["a", "b"]

    def test_list_of_dicts_with_name_key(self):
        """Accept {'name': 'X'} as a fallback shape some clients emit."""
        assert _normalize_tag_filter([{"name": "FIXME"}]) == ["FIXME"]

    def test_json_string_list_of_strings(self):
        """Pydantic serialization stringifies arrays — this is the exact
        wire shape in the #237 bug report."""
        assert _normalize_tag_filter('["a", "b"]') == ["a", "b"]

    def test_json_string_list_of_dicts(self):
        """The #237 bug's literal failing input: list-of-dicts stringified."""
        assert _normalize_tag_filter('[{"tag": "FIXME"}]') == ["FIXME"]

    def test_json_string_single_dict(self):
        assert _normalize_tag_filter('{"tag": "FIXME"}') == ["FIXME"]

    def test_mixed_list(self):
        """Heterogeneous list: dicts and bare strings interleaved."""
        assert _normalize_tag_filter(
            [{"tag": "a"}, "b", {"name": "c"}]
        ) == ["a", "b", "c"]

    def test_empty_dict_ignored(self):
        assert _normalize_tag_filter([{}]) == []

    def test_dict_with_no_recognized_key_ignored(self):
        assert _normalize_tag_filter([{"foo": "bar"}]) == []

    def test_empty_string_inside_list_ignored(self):
        assert _normalize_tag_filter(["", "real", "   "]) == ["real"]

    def test_whitespace_trimmed(self):
        assert _normalize_tag_filter([" a ", {"tag": " b "}]) == ["a", "b"]

    def test_non_json_string_treated_as_single_tag(self):
        """A bare string that looks like a tag, not JSON."""
        assert _normalize_tag_filter("my-tag") == ["my-tag"]


class _SearchableFake:
    """Minimal pyzotero stub with the methods search_items needs."""

    def __init__(self):
        self.requests = []  # every add_parameters call, in order
        self._items_to_return = []

    def add_parameters(self, **kwargs):
        self.requests.append(kwargs)

    def items(self):
        return list(self._items_to_return)

    def collection(self, key):
        return {"key": key}

    def collection_items(self, *args, **kwargs):
        return list(self._items_to_return)


class TestSearchItemsIntegration:
    """End-to-end: search_items should accept the problematic shapes without
    raising a pydantic validation error AND actually pass the normalized
    list[str] through to pyzotero's ``tag=`` parameter."""

    @pytest.fixture(autouse=True)
    def fake_home(self, tmp_path, monkeypatch):
        """Point Path.home() at a scratch directory for every test in this class.

        The fake returns no items, so these calls walk the whole fallback
        cascade, whose last step reads ``Path.home()/.config/zotero-mcp/
        config.json`` and searches the index it names (#498).
        """
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        return home

    def _patch(self, monkeypatch, fake):
        monkeypatch.setattr(
            "zotero_mcp.tools.search._client.get_zotero_client",
            lambda: fake,
        )

    def test_search_items_accepts_dict_shape_tag(self, monkeypatch):
        """The exact failing call from the #237 bug report."""
        from conftest import DummyContext

        from zotero_mcp import server

        fake = _SearchableFake()
        self._patch(monkeypatch, fake)

        result = server.search_items(
            query="whatever",
            tag=[{"tag": "FIXME"}],
            ctx=DummyContext(),
        )
        # Normalized to list[str] before hitting pyzotero
        assert fake.requests[0].get("tag") == ["FIXME"]
        # No pydantic explosion; search ran to a clean "no results"
        assert "FIXME" in result

    def test_search_items_accepts_json_string_tag(self, monkeypatch):
        """The stringified form the MCP serialization layer produces."""
        from conftest import DummyContext

        from zotero_mcp import server

        fake = _SearchableFake()
        self._patch(monkeypatch, fake)

        result = server.search_items(
            query="whatever",
            tag='[{"tag": "FIXME"}]',
            ctx=DummyContext(),
        )
        assert fake.requests[0].get("tag") == ["FIXME"]
        assert "FIXME" in result

    def test_search_items_accepts_canonical_list_of_strings(self, monkeypatch):
        """Regression guard: canonical shape must still work."""
        from conftest import DummyContext

        from zotero_mcp import server

        fake = _SearchableFake()
        self._patch(monkeypatch, fake)

        result = server.search_items(
            query="whatever",
            tag=["a", "b"],
            ctx=DummyContext(),
        )
        assert fake.requests[0].get("tag") == ["a", "b"]
        assert "a, b" in result

    def test_search_items_no_tag(self, monkeypatch):
        """Regression guard: tag omitted entirely should not pass tag= to API."""
        from conftest import DummyContext

        from zotero_mcp import server

        fake = _SearchableFake()
        self._patch(monkeypatch, fake)

        server.search_items(query="whatever", ctx=DummyContext())
        assert not any(request.get("tag") for request in fake.requests)

    def test_semantic_fallback_reads_the_sandbox_config(self, monkeypatch, fake_home):
        """The cascade still reaches Strategy 4, but on the config this test wrote."""
        config_path = fake_home / ".config" / "zotero-mcp" / "config.json"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("{}")

        seen = []

        class _NoResults:
            def search(self, **_kwargs):
                return {"results": []}

        def _record(path):
            seen.append(path)
            return _NoResults()

        stub = types.ModuleType("zotero_mcp.semantic_search")
        stub.create_semantic_search = _record
        monkeypatch.setitem(sys.modules, "zotero_mcp.semantic_search", stub)

        from conftest import DummyContext

        from zotero_mcp import server

        self._patch(monkeypatch, _SearchableFake())
        server.search_items(query="whatever", ctx=DummyContext())

        assert seen == [str(config_path)]
