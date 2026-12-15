"""`zotero-cli copy`: copying between libraries, from the shell.

`zotero_copy_items_between_libraries` sits in an MCP toolset that is off by
default, to keep its schema out of every request. The CLI pays no such cost,
so `copy` exposes the same function. These pin that the command hands the
tool what the user typed, refuses contradictory input before doing any work,
and reports through the same envelope as every other command.
"""

import json
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from conftest import FakeZotero
from pyzotero.zotero_errors import TooManyRequestsError

from zotero_mcp import cli_standalone
from zotero_mcp import client as _client
from zotero_mcp.cli_standalone import _CMD_MAP, CLIContext, build_parser
from zotero_mcp.tools import _helpers
from zotero_mcp.tools import write as write_tools

REPORT = (
    "# zotero_copy_items_between_libraries\n\n"
    "### ✅ A paper\n- **Status:** Copied\n- **Source Key:** `SRC00001`\n- **Target Key:** `DST00001`\n"
)


def _run(argv, result=REPORT):
    """Parse *argv* and run the handler against a stand-in for the tool.

    The stand-in is specced from the real function, so a keyword the tool
    does not take fails here instead of passing as a MagicMock attribute.
    """
    tool = create_autospec(write_tools.copy_items_between_libraries, return_value=result)
    write_mod = MagicMock()
    write_mod.copy_items_between_libraries = tool
    args = build_parser().parse_args(argv)
    with patch("zotero_mcp.cli_standalone.setup_zotero_environment"), \
         patch("zotero_mcp.cli_standalone._import_tools",
               return_value=(MagicMock(), MagicMock(), MagicMock(), write_mod, MagicMock())):
        _CMD_MAP[args.command](args)
    return tool


class TestParsing:
    def test_copy_parses_and_is_routable(self):
        parsed = build_parser().parse_args(
            ["copy", "--item-keys", "K1,K2", "--target-library-id", "6069773"])
        assert parsed.command == "copy"
        assert "copy" in _CMD_MAP

    def test_unset_flags_leave_the_tools_defaults(self):
        parsed = build_parser().parse_args(["copy", "--item-keys", "K1"])
        assert parsed.if_exists == "skip"
        assert (parsed.no_notes, parsed.no_attachments, parsed.no_tags) == (False, False, False)
        assert parsed.target_library_id is None and parsed.target_library_type is None
        assert parsed.source_library_id is None and parsed.source_library_type is None

    def test_a_feed_can_be_copied_from_but_not_into(self, capsys):
        parser = build_parser()
        parsed = parser.parse_args(["copy", "--item-keys", "K1", "--source-library-type", "feed"])
        assert parsed.source_library_type == "feed"
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["copy", "--item-keys", "K1", "--target-library-type", "feed"])
        assert exc.value.code == 2
        assert "--target-library-type" in capsys.readouterr().err

    def test_json_is_accepted_on_either_side(self):
        parser = build_parser()
        argv = ["--item-keys", "K1", "--target-library-id", "6069773"]
        assert parser.parse_args(["--json", "copy", *argv]).json_out is True
        assert parser.parse_args(["copy", "--json", *argv]).json_out is True
        assert parser.parse_args(["copy", *argv, "--json"]).json_out is True


class TestArgumentMapping:
    """The tool receives what the user typed, under the names it takes."""

    def test_item_keys_to_a_target_library(self):
        tool = _run(["copy", "--item-keys", "K1, K2", "--target-library-id", "6069773"])
        kwargs = dict(tool.call_args.kwargs)
        assert isinstance(kwargs.pop("ctx"), CLIContext)
        assert tool.call_args.args == ()
        assert kwargs == {
            "item_keys": ["K1", "K2"],
            "target_library_id": "6069773", "target_library_type": None,
            "source_library_id": None, "source_library_type": None,
            "copy_notes": True, "copy_attachments": True, "copy_tags": True,
            "if_exists": "skip",
            "source_collection_key": None, "target_collection_key": None,
        }

    def test_a_collection_with_every_option(self):
        tool = _run([
            "copy", "--source-collection", "SRCCOLL1", "--target-collection", "DSTCOLL1",
            "--source-library-id", "0", "--source-library-type", "user",
            "--target-library-id", "6069773", "--target-library-type", "group",
            "--if-exists", "file", "--no-notes", "--no-attachments", "--no-tags",
        ])
        kwargs = dict(tool.call_args.kwargs)
        kwargs.pop("ctx")
        assert kwargs == {
            "item_keys": None,
            "target_library_id": "6069773", "target_library_type": "group",
            "source_library_id": "0", "source_library_type": "user",
            "copy_notes": False, "copy_attachments": False, "copy_tags": False,
            "if_exists": "file",
            "source_collection_key": "SRCCOLL1", "target_collection_key": "DSTCOLL1",
        }

    def test_item_keys_can_be_filed_in_a_target_collection(self):
        tool = _run(["copy", "--item-keys", "K1", "--target-library-id", "6069773",
                     "--target-collection", "DSTCOLL1", "--if-exists", "duplicate"])
        kwargs = tool.call_args.kwargs
        assert kwargs["item_keys"] == ["K1"]
        assert kwargs["source_collection_key"] is None
        assert kwargs["target_collection_key"] == "DSTCOLL1"
        assert kwargs["if_exists"] == "duplicate"

    def test_naming_only_the_source_copies_into_the_active_library(self):
        tool = _run(["copy", "--item-keys", "K1", "--source-library-id", "12",
                     "--source-library-type", "feed"])
        kwargs = tool.call_args.kwargs
        assert kwargs["target_library_id"] is None
        assert (kwargs["source_library_id"], kwargs["source_library_type"]) == ("12", "feed")


_TARGET = ["--target-library-id", "6069773"]

_USAGE_ERRORS = [
    # both inputs
    (["--item-keys", "K1", "--source-collection", "SRCCOLL1",
      "--target-collection", "DSTCOLL1", *_TARGET], "not both"),
    # An empty shell variable must not turn an item selection into a whole collection.
    (["--item-keys", "", "--source-collection", "SRCCOLL1",
      "--target-collection", "DSTCOLL1", *_TARGET], "not both"),
    (["--item-keys", " , ", "--source-collection", "SRCCOLL1",
      "--target-collection", "DSTCOLL1", *_TARGET], "not both"),
    (["--item-keys", "K1", "--source-collection", "", *_TARGET], "not both"),
    # neither input
    (_TARGET, "--item-keys"),
    # --item-keys that names no key is the same as none
    (["--item-keys", " , ", *_TARGET], "--item-keys"),
    # a collection is copied into a collection
    (["--source-collection", "SRCCOLL1", *_TARGET], "--target-collection"),
    # neither library named: both sides would be the active library
    (["--item-keys", "K1"], "--target-library-id"),
]


class TestUsageErrors:
    """Contradictory input is refused before the tools load or Zotero is read."""

    @staticmethod
    def _fails(argv, monkeypatch):
        def forbidden(*_a, **_k):
            raise AssertionError("the tools were loaded before the arguments were checked")

        monkeypatch.setattr(cli_standalone, "_import_tools", forbidden)
        monkeypatch.setattr(cli_standalone, "setup_zotero_environment", forbidden)
        args = build_parser().parse_args(argv)
        with pytest.raises(SystemExit) as exc:
            _CMD_MAP[args.command](args)
        return exc.value.code

    @pytest.mark.parametrize("argv,names", _USAGE_ERRORS)
    def test_it_is_a_json_error(self, argv, names, monkeypatch, capsys):
        assert self._fails(["--json", "copy", *argv], monkeypatch) == 1
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["ok"] is False and payload["command"] == "copy"
        assert payload["error"]["code"] == "bad_args"
        assert names in payload["error"]["message"]
        assert captured.err == ""

    @pytest.mark.parametrize("argv,names", _USAGE_ERRORS)
    def test_it_reads_the_same_without_json(self, argv, names, monkeypatch, capsys):
        assert self._fails(["copy", *argv], monkeypatch) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith("Error: ") and names in captured.err


class TestOutput:
    def test_markdown_mode_prints_the_tools_report(self, capsys):
        _run(["copy", "--item-keys", "K1", *_TARGET])
        captured = capsys.readouterr()
        assert captured.out == REPORT + "\n"
        assert captured.err == ""

    def test_json_mode_wraps_the_report(self, capsys):
        _run(["--json", "copy", "--item-keys", "K1", *_TARGET])
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True and payload["command"] == "copy"
        assert payload["data"] == {"text": REPORT}

    def test_a_refused_copy_is_a_json_error_and_exits_nonzero(self, capsys):
        refusal = "Error: Cannot copy items to an RSS feed library (feeds are read-only)."
        with pytest.raises(SystemExit) as exc:
            _run(["--json", "copy", "--item-keys", "K1", *_TARGET], result=refusal)
        assert exc.value.code == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False and payload["command"] == "copy"
        assert payload["error"] == {"message": refusal, "code": "tool_error"}

    def test_a_refused_copy_exits_nonzero_in_markdown_mode_too(self, capsys):
        refusal = "Error: Cannot copy items to an RSS feed library (feeds are read-only)."
        with pytest.raises(SystemExit) as exc:
            _run(["copy", "--item-keys", "K1", *_TARGET], result=refusal)
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == "" and refusal in captured.err


class TestThroughTheRealTool:
    """The command against the tool itself, with fake Zotero clients."""

    @pytest.fixture
    def libraries(self, monkeypatch):
        source_zot = FakeZotero()
        source_zot.library_id, source_zot.library_type = "0", "users"
        target_zot = FakeZotero()
        target_zot.library_id, target_zot.library_type = "6069773", "groups"

        def fake_get_client(library_id=None, library_type=None):
            if _client.get_active_library().get("library_id") == "6069773":
                return target_zot
            return source_zot

        monkeypatch.setattr(_client, "get_zotero_client", fake_get_client)
        monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (target_zot, target_zot))
        monkeypatch.setattr("zotero_mcp.utils.is_local_mode", lambda: False)
        monkeypatch.setattr(cli_standalone, "setup_zotero_environment", lambda: None)
        _client.clear_active_library()

        source_zot._items = [{
            "key": "SRC00001", "version": 1,
            "data": {
                "key": "SRC00001", "version": 1, "itemType": "journalArticle",
                "title": "Attention Is All You Need",
                "DOI": "10.5555/3295222.3295349",
                "tags": [{"tag": "to-read"}],
            },
        }]
        return source_zot, target_zot

    @staticmethod
    def _copy(*argv, keys="SRC00001"):
        args = build_parser().parse_args(
            ["copy", "--item-keys", keys, "--source-library-id", "0",
             "--target-library-id", "6069773", *argv])
        _CMD_MAP[args.command](args)

    def test_an_item_is_created_in_the_target_library(self, libraries, capsys):
        source_zot, target_zot = libraries
        self._copy()
        out = capsys.readouterr().out
        assert "**Source Key:** `SRC00001`" in out
        assert "- **Target library:** ID=6069773 (type=group)" in out
        assert [item["title"] for item in target_zot.created] == ["Attention Is All You Need"]
        assert target_zot.created[0]["tags"] == [{"tag": "to-read"}]
        assert source_zot.created == []

    def test_no_tags_reaches_the_item_written(self, libraries, capsys):
        _source_zot, target_zot = libraries
        self._copy("--no-tags", "--json")
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True and "SRC00001" in payload["data"]["text"]
        assert target_zot.created[0]["tags"] == []

    def test_the_tools_own_refusal_is_reported_as_a_failure(self, libraries, capsys):
        _source_zot, target_zot = libraries
        with pytest.raises(SystemExit) as exc:
            self._copy("--target-collection", "not-a-key")
        assert exc.value.code == 1
        assert "Invalid target_collection_key" in capsys.readouterr().err
        assert target_zot.created == []

    def test_all_missing_exits_nonzero_and_keeps_the_markdown_report(self, libraries, capsys):
        expected = write_tools.copy_items_between_libraries(
            item_keys=["MISSING1"], source_library_id="0", target_library_id="6069773", ctx=CLIContext(),
        )
        with pytest.raises(SystemExit) as exc:
            self._copy(keys="MISSING1")
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == expected + "\n"
        assert "MISSING1" in captured.err and "not found" in captured.err

    def test_partial_failure_keeps_the_created_key_in_the_json_error(self, libraries, capsys):
        _, target = libraries
        with pytest.raises(SystemExit) as exc:
            self._copy("--json", keys="SRC00001,MISSING1")
        assert exc.value.code == 1
        assert len(target.created) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False and payload["error"]["code"] == "tool_error"
        report = payload["error"]["message"]
        assert "**Target Key:** `KEY0000`" in report
        assert "MISSING1" in report and "not found" in report

    def test_a_child_failure_preserves_the_parent_result(self, libraries, capsys):
        source, target = libraries
        source._children = {"SRC00001": [{
            "key": "CHILD001", "data": {"itemType": "attachment", "linkMode": "linked_file",
                                         "title": "Local file", "parentItem": "SRC00001"},
        }]}
        with pytest.raises(SystemExit) as exc:
            self._copy("--json")
        assert exc.value.code == 1
        assert len(target.created) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False
        report = payload["error"]["message"]
        assert "**Target Key:** `KEY0000`" in report and "linked_file" in report

    def test_a_rate_limit_reports_the_unattempted_keys(self, libraries, monkeypatch, capsys):
        _, target = libraries

        def limited(items):
            raise TooManyRequestsError("slow down")

        monkeypatch.setattr(target, "create_items", limited)
        with pytest.raises(SystemExit) as exc:
            self._copy("--json", keys="SRC00001,NEXT0001")
        assert exc.value.code == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False
        report = payload["error"]["message"]
        assert "Stopped early" in report and "Not attempted:** `NEXT0001`" in report

    def test_skipping_a_match_is_success_even_with_error_text_in_the_title(
        self, libraries, monkeypatch, capsys
    ):
        source, target = libraries
        source._items[0]["data"]["title"] = "Error: Stopped early. **Not copied:** example"
        monkeypatch.setattr(_helpers, "find_existing_items", lambda *a, **kw: [{"key": "MATCH001"}])
        self._copy("--json")
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert "**Status:** Skipped" in payload["data"]["text"]
        assert "Error: Stopped early" in payload["data"]["text"]
        assert target.created == []
