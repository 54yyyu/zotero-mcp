"""Tests for zotero_attach_file (tools/write.attach_file) and its helpers."""

import hashlib
import mimetypes
import os

import pytest
from conftest import DummyContext, FakeLocalZotero, FakeZotero, skip_on_windows

from zotero_mcp import server
from zotero_mcp.tools import _helpers, write
from zotero_mcp.utils import EXPOSE_LOCAL_PATHS_ENV_VAR


@pytest.fixture
def dummy_ctx():
    return DummyContext()


# ---------------------------------------------------------------------------
# _helpers._attachment_filename_exists
# ---------------------------------------------------------------------------


class TestAttachmentFilenameExists:
    def test_true_when_child_has_same_filename(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [
            {"data": {"itemType": "attachment", "filename": "paper.pdf"}}
        ]
        assert _helpers._attachment_filename_exists(zot, "ITEM1", "paper.pdf")

    def test_false_when_no_children(self):
        zot = FakeZotero()
        assert not _helpers._attachment_filename_exists(zot, "ITEM1", "paper.pdf")

    def test_false_when_different_filename(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [{"data": {"filename": "other.pdf"}}]
        assert not _helpers._attachment_filename_exists(zot, "ITEM1", "paper.pdf")

    def test_false_when_children_call_raises(self):
        class Boom(FakeZotero):
            def children(self, item_key, **kwargs):
                raise RuntimeError("api down")

        assert not _helpers._attachment_filename_exists(Boom(), "ITEM1", "paper.pdf")

    def test_tolerates_none_data(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [{"data": None}]
        assert not _helpers._attachment_filename_exists(zot, "ITEM1", "paper.pdf")


class TestExtractAttachmentKey:
    def test_key_from_success_entry(self):
        result = {"success": [{"key": "ATCH0001"}], "failure": [], "unchanged": []}
        assert _helpers._extract_attachment_key(result) == "ATCH0001"

    def test_key_from_unchanged_entry(self):
        result = {"success": [], "failure": [], "unchanged": [{"key": "ATCH0002"}]}
        assert _helpers._extract_attachment_key(result) == "ATCH0002"

    def test_none_when_no_entries(self):
        result = {"success": [], "failure": [], "unchanged": []}
        assert _helpers._extract_attachment_key(result) is None

    def test_none_on_non_dict(self):
        assert _helpers._extract_attachment_key(None) is None


class TestFindChildAttachment:
    def test_matches_filename(self):
        zot = FakeZotero()
        child = {"key": "ATT1", "data": {"filename": "paper.pdf"}}
        zot._children["ITEM1"] = [child]
        assert (
            _helpers._find_child_attachment(zot, "ITEM1", filename="paper.pdf")
            is child
        )

    def test_matches_md5(self):
        zot = FakeZotero()
        child = {"key": "ATT1", "data": {"filename": "other.pdf", "md5": "abc123"}}
        zot._children["ITEM1"] = [child]
        assert (
            _helpers._find_child_attachment(
                zot, "ITEM1", filename="paper.pdf", file_md5="abc123"
            )
            is child
        )

    def test_no_match_returns_none(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [
            {"key": "ATT1", "data": {"filename": "other.pdf", "md5": "abc123"}}
        ]
        assert (
            _helpers._find_child_attachment(
                zot, "ITEM1", filename="paper.pdf", file_md5="def456"
            )
            is None
        )

    def test_none_md5_does_not_match_child_without_md5(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [{"key": "ATT1", "data": {"filename": "other.pdf"}}]
        assert (
            _helpers._find_child_attachment(
                zot, "ITEM1", filename="paper.pdf", file_md5=None
            )
            is None
        )

    def test_children_error_returns_none(self):
        class Boom(FakeZotero):
            def children(self, item_key, **kwargs):
                raise RuntimeError("api down")

        assert (
            _helpers._find_child_attachment(Boom(), "ITEM1", filename="paper.pdf")
            is None
        )

    def test_scans_past_first_api_page(self):
        """The Zotero API caps unpaginated requests (default 25 children) —
        the scan must page through, or a match past the first page is missed."""

        class PagedFake(FakeZotero):
            def children(self, item_key, start=0, limit=25, **kwargs):
                kids = self._children.get(item_key, [])
                return kids[start : start + limit]

        zot = PagedFake()
        match = {"key": "ATT_PG2", "data": {"filename": "paper.pdf"}}
        fillers = [{"key": f"NOTE{i:04d}", "data": {"itemType": "note"}} for i in range(150)]
        zot._children["ITEM1"] = fillers + [match]
        assert (
            _helpers._find_child_attachment(zot, "ITEM1", filename="paper.pdf")
            is match
        )

    def test_skips_trashed_children(self):
        """A child in Zotero's trash must not count as 'already attached'."""
        zot = FakeZotero()
        zot._children["ITEM1"] = [
            {"key": "ATT1", "data": {"filename": "paper.pdf", "deleted": 1}}
        ]
        assert (
            _helpers._find_child_attachment(zot, "ITEM1", filename="paper.pdf")
            is None
        )

    def test_matches_a_web_link_by_its_url(self):
        zot = FakeZotero()
        link = {"key": "LINK1", "data": {"linkMode": "linked_url", "url": "https://example.org/data"}}
        zot._children["ITEM1"] = [
            {"key": "ATT1", "data": {"linkMode": "imported_url", "url": "https://example.org/data",
                                     "filename": "data.pdf"}},
            {"key": "LINK0", "data": {"linkMode": "linked_url", "url": "https://example.org/other"}},
            link,
        ]
        assert (
            _helpers._find_child_attachment(zot, "ITEM1", link_url="https://example.org/data")
            is link
        )

    def test_a_trashed_web_link_does_not_match(self):
        zot = FakeZotero()
        zot._children["ITEM1"] = [
            {"key": "LINK1", "data": {"linkMode": "linked_url", "url": "https://example.org/data",
                                      "deleted": 1}}
        ]
        assert (
            _helpers._find_child_attachment(zot, "ITEM1", link_url="https://example.org/data")
            is None
        )


class FakeZoteroForAttach(FakeZotero):
    """FakeZotero extended with attachment_both recording."""

    def __init__(self):
        super().__init__()
        self.attachments = []

    def item_template(self, item_type, linkmode=None):
        template = super().item_template(item_type)
        if linkmode:  # the real /items/new?linkMode=... template carries it
            template["linkMode"] = linkmode
        return template

    def attachment_both(self, files, parentid=None, **kwargs):
        self.attachments.append({"files": files, "parentid": parentid})
        # Shape matches pyzotero Zupload.upload(): status → list of payload
        # dicts, each carrying the registered attachment key.
        return {
            "success": [{"key": "ATCH0001", "title": files[0][0]}],
            "failure": [],
            "unchanged": [],
        }


def _patch_write_client(monkeypatch, fake_zot):
    monkeypatch.setattr(
        "zotero_mcp.tools._helpers._get_write_client",
        lambda ctx: (fake_zot, fake_zot),
    )


def _patch_path_valid(monkeypatch):
    monkeypatch.setattr("os.path.isfile", lambda p: True)
    monkeypatch.setattr("os.path.islink", lambda p: False)
    monkeypatch.setattr("os.path.isabs", lambda p: p.startswith("/"))
    # The filename-override branch stages the file via shutil.copy2 into a
    # real TemporaryDirectory; the fake source paths above don't exist on
    # disk, so make the copy a no-op here. Target the patch at the module
    # attribute since write.py calls it as `shutil.copy2`.
    monkeypatch.setattr("shutil.copy2", lambda src, dst: None)


# ---------------------------------------------------------------------------
# attach_file: argument and item validation
# ---------------------------------------------------------------------------


class TestAttachFileValidation:
    def test_requires_exactly_one_source_neither(self, monkeypatch, dummy_ctx):
        _patch_write_client(monkeypatch, FakeZoteroForAttach())
        result = server.attach_file(item_key="ITEM1", ctx=dummy_ctx)
        assert "exactly one of file_path or url" in result

    def test_requires_exactly_one_source_both(self, monkeypatch, dummy_ctx):
        _patch_write_client(monkeypatch, FakeZoteroForAttach())
        result = server.attach_file(
            item_key="ITEM1",
            file_path="/tmp/a.pdf",
            url="https://example.org/a.pdf",
            ctx=dummy_ctx,
        )
        assert "exactly one of file_path or url" in result

    def test_local_file_input_is_disabled_when_paths_are_hidden(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        monkeypatch.setenv(EXPOSE_LOCAL_PATHS_ENV_VAR, "0")

        result = server.attach_file(
            item_key="ITEM1", file_path="/private/paper.pdf", ctx=dummy_ctx
        )

        assert "Local file attachments are disabled" in result
        assert "/private/paper.pdf" not in result
        assert fake.created == [] and fake.attachments == []

    def test_url_input_remains_available_when_paths_are_hidden(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        monkeypatch.setenv(EXPOSE_LOCAL_PATHS_ENV_VAR, "false")
        monkeypatch.setattr(
            "zotero_mcp.tools.write._attach_from_url",
            lambda write_zot, item_key, url, filename, ctx: "URL attachment reached",
        )

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/paper.pdf", ctx=dummy_ctx
        )

        assert result == "URL attachment reached"

    def test_linked_url_is_not_directed_to_disabled_file_input(self, monkeypatch, dummy_ctx):
        _patch_write_client(monkeypatch, FakeZoteroForAttach())
        monkeypatch.setenv(EXPOSE_LOCAL_PATHS_ENV_VAR, "0")

        result = server.attach_file(
            item_key="ITEM1",
            url="https://example.org/paper.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert "Local file attachments are disabled" in result
        assert "needs file_path" not in result

    def test_local_only_mode_message(self, monkeypatch, dummy_ctx):
        def raise_local(ctx):
            raise ValueError(
                "Cannot perform write operations in local-only mode. "
                "Add ZOTERO_API_KEY and ZOTERO_LIBRARY_ID to enable hybrid mode."
            )

        monkeypatch.setattr("zotero_mcp.tools._helpers._get_write_client", raise_local)
        result = server.attach_file(
            item_key="ITEM1", file_path="/tmp/a.pdf", ctx=dummy_ctx
        )
        assert "local-only mode" in result

    def test_item_not_found(self, monkeypatch, dummy_ctx):
        class NotFound(FakeZoteroForAttach):
            def item(self, item_key, **kwargs):
                raise RuntimeError("404")

        _patch_write_client(monkeypatch, NotFound())
        result = server.attach_file(
            item_key="NOPE", file_path="/tmp/a.pdf", ctx=dummy_ctx
        )
        assert "Error" in result and "not found" in result

    def test_rejects_attachment_key_with_parent_hint(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._items = [
            {
                "key": "ATT1",
                "data": {
                    "itemType": "attachment",
                    "parentItem": "PARENT99",
                    "filename": "x.pdf",
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)
        result = server.attach_file(
            item_key="ATT1", file_path="/tmp/a.pdf", ctx=dummy_ctx
        )
        assert "itemType 'attachment'" in result
        assert "PARENT99" in result

    def test_rejects_note_key(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._items = [{"key": "NOTE1", "data": {"itemType": "note"}}]
        _patch_write_client(monkeypatch, fake)
        result = server.attach_file(
            item_key="NOTE1", file_path="/tmp/a.pdf", ctx=dummy_ctx
        )
        assert "Error" in result


# ---------------------------------------------------------------------------
# attach_file: local-file branch
# ---------------------------------------------------------------------------


class TestAttachFileLocal:
    @skip_on_windows
    def test_happy_path_attaches_to_item(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            ctx=dummy_ctx,
        )

        assert len(fake.attachments) == 1
        att = fake.attachments[0]
        assert att["parentid"] == "ITEM1"
        assert att["files"][0] == ("smith-2020.pdf", "/Users/test/smith-2020.pdf")
        assert "File attached" in result
        assert "zotero_update_search_database" in result

    def test_filename_override(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/dl (3).pdf",
            filename="smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert fake.attachments[0]["files"][0][0] == "smith-2020.pdf"

    @skip_on_windows
    def test_filename_override_controls_stored_path(self, monkeypatch, dummy_ctx):
        """pyzotero's attachment_both() stores the file under the real file's
        basename, ignoring the title tuple element — so a filename override
        must stage the file under the override name, not just relabel it."""
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        copy_calls = []
        monkeypatch.setattr(
            "shutil.copy2",
            lambda src, dst: copy_calls.append((src, dst)),
        )

        server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/dl (3).pdf",
            filename="smith-2020.pdf",
            ctx=dummy_ctx,
        )

        assert len(fake.attachments) == 1
        stored_path = fake.attachments[0]["files"][0][1]
        assert stored_path.endswith("smith-2020.pdf")
        assert len(copy_calls) == 1
        assert copy_calls[0][0] == "/Users/test/dl (3).pdf"
        assert copy_calls[0][1].endswith("smith-2020.pdf")

    def test_skips_when_same_filename_present(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {"data": {"itemType": "attachment", "filename": "smith-2020.pdf"}}
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert len(fake.attachments) == 0
        assert "already present" in result
        assert "not re-uploaded" in result

    def test_result_includes_attachment_key(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert "ATCH0001" in result

    def test_already_present_reports_existing_key(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {"itemType": "attachment", "filename": "smith-2020.pdf"},
            }
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert len(fake.attachments) == 0
        assert "OLDATT01" in result

    def test_rejects_symlink(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        monkeypatch.setattr("os.path.islink", lambda p: True)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/a.pdf", ctx=dummy_ctx
        )
        assert "Symlinks are not allowed" in result

    def test_rejects_relative_path(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1", file_path="relative/a.pdf", ctx=dummy_ctx
        )
        assert "absolute path" in result

    @pytest.mark.parametrize(
        "name", ["notes.docx", "draft.odt", "memo.rtf", "scan.djvu", "book.epub",
                 "paper.md", "data.yaml", "data.yml"]
    )
    def test_accepts_supplementary_types(self, name, monkeypatch, dummy_ctx):
        """Not PDF-only: the supporting-document types are attachable too."""
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1", file_path=f"/Users/test/{name}", ctx=dummy_ctx
        )
        assert "Unsupported file type" not in result
        assert fake.attachments[0]["files"][0][0] == name

    @pytest.mark.parametrize(
        "ext,ctype", [(".md", "text/markdown"), (".yaml", "text/yaml"), (".yml", "text/yaml")]
    )
    def test_text_attachments_get_a_text_content_type(self, ext, ctype, monkeypatch, dummy_ctx):
        """pyzotero takes contentType from mimetypes inside attachment_both, and
        by then mimetypes may say anything: application/yaml on Python 3.14,
        the platform defaults after EbookLib's bare mimetypes.init(). Zotero
        doesn't full-text index application/yaml or application/octet-stream."""
        # Swapped in as the module functions so the real MIME database is left
        # alone. Built before _patch_path_valid: the first MimeTypes() runs
        # init(), which looks for system MIME files with os.path.isfile.
        db = mimetypes.MimeTypes()
        db.add_type("application/x-wrong", ext)
        monkeypatch.setattr(mimetypes, "add_type", db.add_type)
        monkeypatch.setattr(mimetypes, "guess_type", db.guess_type)
        fake = FakeZoteroForAttach()
        upload = fake.attachment_both
        sent = []

        def attachment_both(files, parentid=None, **kwargs):
            sent.append(mimetypes.guess_type(files[0][1])[0])
            return upload(files, parentid=parentid, **kwargs)

        fake.attachment_both = attachment_both
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        server.attach_file(item_key="ITEM1", file_path=f"/Users/test/data{ext}", ctx=dummy_ctx)

        assert sent == [ctype]
        assert _helpers._guess_content_type(f"data{ext}") == ctype

    def test_accepts_other_regular_file_extensions(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/a.exe", ctx=dummy_ctx
        )
        assert "File attached" in result

    def test_missing_file(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        monkeypatch.setattr("os.path.isfile", lambda p: False)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/a.pdf", ctx=dummy_ctx
        )
        assert "File not found" in result

    def test_upload_failure_reported_not_raised(self, monkeypatch, dummy_ctx):
        class BoomUpload(FakeZoteroForAttach):
            def attachment_both(self, files, parentid=None, **kwargs):
                raise RuntimeError("quota exceeded")

        _patch_write_client(monkeypatch, BoomUpload())
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/a.pdf", ctx=dummy_ctx
        )
        assert result.startswith("Error")
        assert "quota exceeded" in result

    def test_upload_failure_entries_not_reported_as_success(
        self, monkeypatch, dummy_ctx
    ):
        """Zupload can put the file on the failure list without raising —
        that must not read as 'File attached'."""

        class FailUpload(FakeZoteroForAttach):
            def attachment_both(self, files, parentid=None, **kwargs):
                return {
                    "success": [],
                    "failure": [{"title": files[0][0], "code": 400}],
                    "unchanged": [],
                }

        _patch_write_client(monkeypatch, FailUpload())
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/a.pdf", ctx=dummy_ctx
        )
        assert result.startswith("Error")
        assert "File attached" not in result

    def test_trashed_same_name_child_does_not_block_upload(
        self, monkeypatch, dummy_ctx
    ):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {
                    "itemType": "attachment",
                    "filename": "smith-2020.pdf",
                    "deleted": 1,
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert len(fake.attachments) == 1
        assert "File attached" in result

    def test_filename_override_inherits_source_extension(
        self, monkeypatch, dummy_ctx
    ):
        """A local-mode override without an extension must inherit the source
        file's, mirroring the URL branch's .pdf enforcement — otherwise the
        stored file loses its extension (and MIME-type guess)."""
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/dl (3).pdf",
            filename="smith-2020",
            ctx=dummy_ctx,
        )
        assert fake.attachments[0]["files"][0][0] == "smith-2020.pdf"


# ---------------------------------------------------------------------------
# attach_file: link_mode="linked" (records the path, uploads nothing)
# ---------------------------------------------------------------------------


class TestAttachFileLinked:
    def test_creates_linked_file_child_without_uploading(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert fake.attachments == []  # nothing uploaded
        (created,) = fake.created
        assert created["linkMode"] == "linked_file"
        assert created["path"] == os.path.realpath("/Users/test/smith-2020.pdf")  # D:\Users\... on Windows
        assert created["parentItem"] == "ITEM1"
        assert created["contentType"] == "application/pdf"
        assert "Linked file attached" in result
        assert "KEY0000" in result

    def test_rerun_does_not_link_twice(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {"key": "LINK0001", "data": {"itemType": "attachment", "filename": "smith-2020.pdf"}}
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            filename="Smith 2020.pdf",  # title override must not defeat the dedupe
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert fake.created == []
        assert "already present" in result and "LINK0001" in result

    def test_rerun_dedupes_against_a_linked_child_as_the_api_returns_it(
        self, monkeypatch, dummy_ctx
    ):
        # Zotero's JSON for a linked_file attachment carries `path` and no
        # `filename`/`md5`, so the dedupe has to recognise it by its path.
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "LINK0002",
                "data": {
                    "itemType": "attachment",
                    "linkMode": "linked_file",
                    "title": "Smith 2020.pdf",
                    "path": "/Users/test/pdfs/smith-2020.pdf",
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert fake.created == []
        assert "already present" in result and "LINK0002" in result

    def test_a_linked_child_with_another_name_does_not_block(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "LINK0003",
                "data": {
                    "itemType": "attachment",
                    "linkMode": "linked_file",
                    "path": "attachments:other\\jones-2019.pdf",
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)

        server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert len(fake.created) == 1

    def test_requires_file_path_not_url(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        result = server.attach_file(
            item_key="ITEM1",
            url="https://example.org/a.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )
        assert "needs file_path" in result
        assert fake.created == [] and fake.attachments == []

    def test_unknown_link_mode_is_rejected(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        result = server.attach_file(
            item_key="ITEM1", file_path="/tmp/a.pdf", link_mode="symlink", ctx=dummy_ctx
        )
        assert "link_mode must be" in result


# ---------------------------------------------------------------------------
# attach_link: a web link (records the address, fetches nothing). Reached from
# `zotero-cli attach --url URL --link`; zotero_attach_file does not offer it.
# ---------------------------------------------------------------------------


def _forbid_fetching(monkeypatch):
    """Fail the test if the URL is requested: a web link is only recorded."""

    def fetched(pdf_url, ctx):
        raise AssertionError(f"a web link must not be fetched: {pdf_url}")

    monkeypatch.setattr("zotero_mcp.tools._helpers._guarded_pdf_get", fetched)


class TestAttachWebLink:
    def test_creates_a_linked_url_child_and_returns_its_key(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _forbid_fetching(monkeypatch)

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert fake.attachments == []  # nothing uploaded
        (created,) = fake.created
        assert created["itemType"] == "attachment"
        assert created["linkMode"] == "linked_url"
        assert created["url"] == "https://example.org/dataset/42"
        assert created["title"] == "https://example.org/dataset/42"  # the default
        assert created["parentItem"] == "ITEM1"
        assert "Web link attached" in result
        assert "KEY0000" in result

    def test_title_is_used_as_given(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="ITEM1",
            url="https://example.org/dataset/42",
            title="  Code/data repository  ",  # a title, not a file name: the slash stays
            ctx=dummy_ctx,
        )

        (created,) = fake.created
        assert created["title"] == "Code/data repository"
        assert "Code/data repository" in result and "https://example.org/dataset/42" in result

    def test_template_is_the_web_link_one_not_the_pdf_helpers(self, monkeypatch, dummy_ctx):
        """The local API has no /items/new, so the template is the verbatim
        linked_url one. Nothing says PDF: the target can be any page."""
        fake = FakeLocalZotero()
        _patch_write_client(monkeypatch, fake)

        write.attach_link(item_key="ITEM1", url="https://example.org/video", ctx=dummy_ctx)

        (created,) = fake.created
        assert created["linkMode"] == "linked_url"
        assert created["contentType"] == ""
        assert created["title"] == "https://example.org/video"
        assert "path" not in created and "filename" not in created

    @pytest.mark.parametrize(
        "url",
        [
            "http://192.168.1.20/share/supplementary-video.mp4",  # a private network
            "http://localhost:8080/notebook",
            "https://example.org/login?next=/dataset",  # behind a sign-in, not a PDF
            # Zotero's rule: any scheme it does not name is a link.
            "zotero://select/library/items/ABCD2345",
            "ftp://example.org/data.zip",
            "onenote:https://example.org/notebooks/lab.one",
            "obsidian://open?vault=notes&file=smith-2020",
            "doi:10.1000/182",
        ],
    )
    def test_a_url_of_any_other_scheme_is_linked_without_a_request(self, url, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _forbid_fetching(monkeypatch)

        result = write.attach_link(item_key="ITEM1", url=url, ctx=dummy_ctx)

        assert not result.startswith("Error")
        assert [c["url"] for c in fake.created] == [url]

    def test_scheme_is_matched_in_any_case_and_stored_in_lower_case(self, monkeypatch, dummy_ctx):
        # Zotero's own check takes a lower-case scheme only; the rest is kept as typed.
        fake = FakeZoteroForAttach()
        fake._children["ITEM2"] = [
            {"key": "LINK0001", "data": {"linkMode": "linked_url", "url": "https://EXAMPLE.ORG/Data"}}
        ]
        _patch_write_client(monkeypatch, fake)

        write.attach_link(item_key="ITEM1", url="HTTPS://EXAMPLE.ORG/Data", ctx=dummy_ctx)
        again = write.attach_link(item_key="ITEM2", url="HTTPS://EXAMPLE.ORG/Data", ctx=dummy_ctx)

        assert [c["url"] for c in fake.created] == ["https://EXAMPLE.ORG/Data"]
        assert "already present" in again and "LINK0001" in again

    @pytest.mark.parametrize(
        "url",
        [
            "javascript:alert(1)",
            "JavaScript:alert(1)",
            "data:text/html,<p>hi</p>",
            "chrome://settings",
            "resource://gre/modules/",
            "mailto:someone@example.org",
        ],
    )
    def test_refuses_the_schemes_zotero_refuses(self, url, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(item_key="ITEM1", url=url, ctx=dummy_ctx)

        assert result.startswith("Error: ") and "cannot be attached as a web link" in result
        assert url.split(":")[0].lower() in result
        assert fake.created == []

    @pytest.mark.parametrize("url", ["file:///etc/passwd", "FILE:///C:/papers/smith-2020.pdf"])
    def test_a_file_url_is_sent_to_the_linked_file_mode(self, url, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(item_key="ITEM1", url=url, ctx=dummy_ctx)

        assert result.startswith("Error: ")
        assert "--file PATH --link" in result
        assert fake.created == []

    @pytest.mark.parametrize(
        "url,reason",
        [
            ("", "scheme"),
            ("   ", "scheme"),
            ("example.org/dataset", "scheme"),
            ("//example.org/dataset", "scheme"),
            ("C:\\papers\\smith-2020.pdf", "scheme"),  # one letter is a drive, as in Zotero
            ("1ttp://example.org", "scheme"),
            ("https://", "no host"),
            ("http:///dataset", "no host"),
            ("https://example.org/a b", "whitespace"),
            ("zotero://select/library/items/ABCD2345 extra", "whitespace"),
            ("https://example.org/a\nb", "whitespace"),
        ],
    )
    def test_refuses_what_is_not_a_url(self, url, reason, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(item_key="ITEM1", url=url, ctx=dummy_ctx)

        assert result.startswith("Error: ") and reason in result
        assert fake.created == []

    def test_repeat_does_not_add_a_second_link(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "LINK0001",
                "data": {
                    "itemType": "attachment",
                    "linkMode": "linked_url",
                    "title": "Dataset",
                    "url": "https://example.org/dataset/42",
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="ITEM1",
            url=" https://example.org/dataset/42 ",
            title="Another title",  # the same URL is the same link, whatever it is called
            ctx=dummy_ctx,
        )

        assert fake.created == []
        assert not result.startswith("Error")
        assert "already present" in result and "LINK0001" in result
        assert "Dataset" in result  # the title it keeps

    def test_failed_duplicate_check_does_not_create_a_link(self, monkeypatch, dummy_ctx):
        class Timeout(FakeZoteroForAttach):
            def children(self, item_key, **kwargs):
                raise TimeoutError("listing children timed out")

        fake = Timeout()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert fake.created == []
        assert result.startswith("Error")
        assert "listing children timed out" in result

    def test_another_url_or_a_stored_copy_does_not_block(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {"key": "LINK0001", "data": {"linkMode": "linked_url",
                                         "url": "https://example.org/dataset/41"}},
            # A PDF downloaded from the same address is a file, not a link to it.
            {"key": "ATCH0009", "data": {"linkMode": "imported_url", "filename": "42.pdf",
                                         "url": "https://example.org/dataset/42"}},
            {"key": "LINK0002", "data": {"linkMode": "linked_url", "deleted": 1,
                                         "url": "https://example.org/dataset/42"}},
        ]
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert len(fake.created) == 1
        assert "Web link attached" in result

    def test_available_when_local_paths_are_hidden(self, monkeypatch, dummy_ctx):
        # The setting hides local paths; a web link holds none.
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        monkeypatch.setenv(EXPOSE_LOCAL_PATHS_ENV_VAR, "false")

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert len(fake.created) == 1
        assert "Web link attached" in result

    def test_rejects_attachment_key_with_parent_hint(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._items = [
            {"key": "ATT1", "data": {"itemType": "attachment", "parentItem": "PARENT99"}}
        ]
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="ATT1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert "itemType 'attachment'" in result and "PARENT99" in result
        assert fake.created == []

    def test_item_not_found(self, monkeypatch, dummy_ctx):
        class NotFound(FakeZoteroForAttach):
            def item(self, item_key, **kwargs):
                raise RuntimeError("404")

        fake = NotFound()
        _patch_write_client(monkeypatch, fake)

        result = write.attach_link(
            item_key="NOPE", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert result.startswith("Error") and "not found" in result
        assert fake.created == []

    def test_a_refused_create_is_an_error_not_a_key(self, monkeypatch, dummy_ctx):
        class Refuses(FakeZoteroForAttach):
            def create_items(self, items, **kwargs):
                return {"success": {}, "successful": {}, "failed": {"0": {"code": 400}}}

        _patch_write_client(monkeypatch, Refuses())

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert result.startswith("Error")
        assert "Web link attached" not in result

    def test_local_only_mode_message(self, monkeypatch, dummy_ctx):
        def raise_local(ctx):
            raise ValueError("Cannot perform write operations in local-only mode.")

        monkeypatch.setattr("zotero_mcp.tools._helpers._get_write_client", raise_local)

        result = write.attach_link(
            item_key="ITEM1", url="https://example.org/dataset/42", ctx=dummy_ctx
        )

        assert "local-only mode" in result


# ---------------------------------------------------------------------------
# attach_file: content-hash (MD5) dedupe — uses real files on disk
# ---------------------------------------------------------------------------


class TestAttachFileMd5Dedupe:
    def test_same_content_different_filename_skipped(
        self, tmp_path, monkeypatch, dummy_ctx
    ):
        content = b"%PDF-1.4 same-bytes"
        pdf = tmp_path / "new-name.pdf"
        pdf.write_bytes(content)

        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {
                    "itemType": "attachment",
                    "filename": "old-name.pdf",
                    "md5": hashlib.md5(content).hexdigest(),
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx
        )
        assert len(fake.attachments) == 0
        assert "old-name.pdf" in result
        assert "OLDATT01" in result
        assert "not re-uploaded" in result

    def test_different_content_still_uploads(self, tmp_path, monkeypatch, dummy_ctx):
        pdf = tmp_path / "new-name.pdf"
        pdf.write_bytes(b"%PDF-1.4 new-bytes")

        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {
                    "itemType": "attachment",
                    "filename": "old-name.pdf",
                    "md5": hashlib.md5(b"%PDF-1.4 other-bytes").hexdigest(),
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx
        )
        assert len(fake.attachments) == 1
        assert "File attached" in result

    def test_same_name_different_content_notes_mismatch(
        self, tmp_path, monkeypatch, dummy_ctx
    ):
        """A filename match with different bytes is a replace attempt — the
        skip message must say the stored content differs, not look like a
        no-op re-run."""
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF-1.4 corrected-bytes")

        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {
                    "itemType": "attachment",
                    "filename": "smith-2020.pdf",
                    "md5": hashlib.md5(b"%PDF-1.4 old-bytes").hexdigest(),
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx
        )
        assert len(fake.attachments) == 0
        assert "content differs" in result
        assert "delete the existing attachment" in result

    def test_child_without_md5_still_uploads(self, tmp_path, monkeypatch, dummy_ctx):
        pdf = tmp_path / "new-name.pdf"
        pdf.write_bytes(b"%PDF-1.4 new-bytes")

        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {"key": "OLDATT01", "data": {"itemType": "attachment", "filename": "old-name.pdf"}}
        ]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx
        )
        assert len(fake.attachments) == 1
        assert "File attached" in result

    def test_md5_dedupe_applies_to_url_branch(self, monkeypatch, dummy_ctx):
        content = b"%PDF-1.4 " + b"x" * 2000  # FakeResponse default payload

        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {
                "key": "OLDATT01",
                "data": {
                    "itemType": "attachment",
                    "filename": "old-name.pdf",
                    "md5": hashlib.md5(content).hexdigest(),
                },
            }
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse(content=content))

        result = server.attach_file(
            item_key="ITEM1",
            url="https://example.org/papers/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert len(fake.attachments) == 0
        assert "old-name.pdf" in result
        assert "not re-uploaded" in result


# ---------------------------------------------------------------------------
# attach_file: URL branch
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(
        self,
        content=b"%PDF-1.4 " + b"x" * 2000,
        content_type="application/pdf",
        status=200,
    ):
        self._content = content
        self.headers = {"Content-Type": content_type}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]


def _patch_guarded_get(monkeypatch, response):
    monkeypatch.setattr(
        "zotero_mcp.tools._helpers._guarded_pdf_get",
        lambda pdf_url, ctx: response,
    )


class TestAttachFileUrl:
    def test_happy_path_downloads_and_attaches(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse())

        result = server.attach_file(
            item_key="ITEM1",
            url="https://example.org/papers/smith-2020.pdf",
            ctx=dummy_ctx,
        )

        assert len(fake.attachments) == 1
        att = fake.attachments[0]
        assert att["parentid"] == "ITEM1"
        assert att["files"][0][0] == "smith-2020.pdf"
        assert "File attached" in result

    def test_filename_from_url_falls_back_to_item_key(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse())

        server.attach_file(
            item_key="ITEM1",
            url="https://example.org/download?id=42",
            ctx=dummy_ctx,
        )
        assert fake.attachments[0]["files"][0][0] == "ITEM1.pdf"

    def test_filename_override_gets_pdf_extension(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse())

        server.attach_file(
            item_key="ITEM1",
            url="https://example.org/download?id=42",
            filename="smith-2020",
            ctx=dummy_ctx,
        )
        assert fake.attachments[0]["files"][0][0] == "smith-2020.pdf"

    def test_rejects_non_http_url(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", url="file:///etc/passwd", ctx=dummy_ctx
        )
        assert "http(s)" in result
        assert len(fake.attachments) == 0

    def test_ssrf_rejection_surfaces_error(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, None)

        result = server.attach_file(
            item_key="ITEM1", url="https://internal.local/a.pdf", ctx=dummy_ctx
        )
        assert result.startswith("Error")
        assert len(fake.attachments) == 0

    def test_non_pdf_content_type_rejected(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse(content_type="text/html"))

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/a.pdf", ctx=dummy_ctx
        )
        assert "did not return a PDF" in result
        assert len(fake.attachments) == 0

    def test_tiny_download_rejected(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse(content=b"tiny"))

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/a.pdf", ctx=dummy_ctx
        )
        assert "1 KB" in result or "too small" in result
        assert len(fake.attachments) == 0

    def test_http_error_surfaced(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse(status=403))

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/a.pdf", ctx=dummy_ctx
        )
        assert result.startswith("Error")
        assert len(fake.attachments) == 0

    def test_dedupe_applies_to_url_branch(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [
            {"data": {"itemType": "attachment", "filename": "smith-2020.pdf"}}
        ]
        _patch_write_client(monkeypatch, fake)
        _patch_guarded_get(monkeypatch, FakeResponse())

        result = server.attach_file(
            item_key="ITEM1",
            url="https://example.org/papers/smith-2020.pdf",
            ctx=dummy_ctx,
        )
        assert len(fake.attachments) == 0
        assert "already present" in result


# ---------------------------------------------------------------------------
# PDF download ceilings: size and wall-clock
# ---------------------------------------------------------------------------


class EndlessResponse(FakeResponse):
    """A body that never ends, like a huge file or a hostile server."""

    def __init__(self, content_length=None):
        super().__init__()
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.closed = False
        self.sent = 0

    def iter_content(self, chunk_size=8192):
        while not self.closed:
            self.sent += chunk_size
            yield b"%PDF" + b"0" * (chunk_size - 4)

    def close(self):
        self.closed = True


class TestPdfDownloadCeilings:
    def test_endless_body_stops_at_size_limit(self, monkeypatch, dummy_ctx):
        monkeypatch.setattr(_helpers, "_PDF_MAX_BYTES", 1024 * 1024)
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        resp = EndlessResponse()
        _patch_guarded_get(monkeypatch, resp)

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/huge.pdf", ctx=dummy_ctx
        )

        assert "1 MB limit" in result
        assert resp.closed
        assert resp.sent < 2 * 1024 * 1024
        assert fake.attachments == []

    def test_declared_oversize_is_refused_before_reading(self, monkeypatch, dummy_ctx):
        monkeypatch.setattr(_helpers, "_PDF_MAX_BYTES", 1024 * 1024)
        fake = FakeZoteroForAttach()
        _patch_write_client(monkeypatch, fake)
        resp = EndlessResponse(content_length=5 * 1024 * 1024)
        _patch_guarded_get(monkeypatch, resp)

        result = server.attach_file(
            item_key="ITEM1", url="https://example.org/huge.pdf", ctx=dummy_ctx
        )

        assert "over the 1 MB limit" in result
        assert resp.sent == 0
        assert fake.attachments == []

    def test_slow_body_stops_at_deadline(self, monkeypatch, tmp_path):
        clock = iter(range(0, 10_000, 50))
        monkeypatch.setattr(_helpers.time, "monotonic", lambda: next(clock))
        resp = EndlessResponse()

        with pytest.raises(_helpers.PdfDownloadError, match="longer than"):
            _helpers._stream_pdf_download(resp, str(tmp_path / "x.pdf"))
        assert resp.closed

    def test_normal_pdf_is_written_whole(self, tmp_path):
        body = b"%PDF-1.4 " + b"x" * 200_000
        path = tmp_path / "ok.pdf"
        _helpers._stream_pdf_download(FakeResponse(content=body), str(path))
        assert path.read_bytes() == body

    def test_limits_are_generous_fixed_values(self):
        # Scanned books run past 100 MB, and a slow connection needs minutes.
        assert _helpers._PDF_MAX_BYTES == 500 * 1024 * 1024
        assert _helpers._PDF_DOWNLOAD_DEADLINE == 300.0


# ---------------------------------------------------------------------------
# attach_file: WebDAV-first (web client with WebDAV configured)
# ---------------------------------------------------------------------------


class FakeZoteroForWebDAV(FakeZoteroForAttach):
    """Records the attachment shell create_items builds and delete_item cleanups."""

    def __init__(self):
        super().__init__()
        self.deleted = []
        self.update_fails = None

    def create_items(self, items, **kwargs):
        self.created.extend(items)
        return {"success": {"0": "ATCH0002"}, "successVersions": {"0": 7}, "failed": {}}

    def item(self, item_key):
        if item_key == "ATCH0002":  # the shell this fake creates, as the API returns it
            data = {
                "key": item_key,
                "version": 7,
                "itemType": "attachment",
                "linkMode": "imported_file",
                "md5": None,
                "mtime": None,
            }
            return {"key": item_key, "version": 7, "data": data}
        return super().item(item_key)

    def update_item(self, item, **kwargs):
        if self.update_fails:
            raise self.update_fails
        return super().update_item(item, **kwargs)

    def delete_item(self, payload, last_modified=None):
        self.deleted.append(payload)
        return [payload["key"]]


def _patch_webdav(monkeypatch, uploads, fail=None):
    from zotero_mcp import webdav

    monkeypatch.setattr(webdav, "is_webdav_configured", lambda: True)

    def _upload(attachment_key, file_path, **kwargs):
        if fail:
            raise fail
        uploads.append((attachment_key, str(file_path)))
        return ("d41d8cd98f00b204e9800998ecf8427e", 1700000000123)

    monkeypatch.setattr(webdav, "upload_attachment_to_webdav", _upload)


class TestAttachFileWebDAV:
    @skip_on_windows
    def test_webdav_configured_skips_zotero_storage(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        uploads = []
        _patch_webdav(monkeypatch, uploads)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert fake.attachments == []  # attachment_both (Zotero Storage) never called
        assert uploads == [("ATCH0002", "/Users/test/smith-2020.pdf")]
        shell = fake.created[0]
        assert shell["parentItem"] == "ITEM1"
        assert shell["filename"] == "smith-2020.pdf"
        assert shell["contentType"] == "application/pdf"
        assert "File attached to `ITEM1`: smith-2020.pdf (key `ATCH0002`)" in result
        assert "uploaded to WebDAV as ATCH0002.zip" in result
        assert "zotero_update_search_database" in result

    @skip_on_windows
    def test_webdav_put_failure_is_an_error_not_a_storage_fallback(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        _patch_webdav(monkeypatch, [], fail=RuntimeError("401 Unauthorized"))

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert result.startswith("Error: upload of 'smith-2020.pdf' to `ITEM1` failed:")
        assert "401 Unauthorized" in result
        assert fake.attachments == []
        assert [p["key"] for p in fake.deleted] == ["ATCH0002"]  # no empty shell left behind

    @skip_on_windows
    def test_without_webdav_the_default_upload_path_is_kept(self, monkeypatch, dummy_ctx):
        from zotero_mcp import webdav

        fake = FakeZoteroForWebDAV()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        monkeypatch.setattr(webdav, "is_webdav_configured", lambda: False)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert len(fake.attachments) == 1
        assert fake.created == []
        assert "File attached" in result

    @skip_on_windows
    def test_local_client_keeps_the_default_path(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        fake.local = True
        fake.local_api_key = "local-key"  # an authorised Zotero 10 client
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        _patch_webdav(monkeypatch, [])

        server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert len(fake.attachments) == 1  # a local Zotero syncs to WebDAV itself
        assert fake.created == []

    @skip_on_windows
    def test_the_shell_records_the_uploaded_files_md5_and_mtime(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        _patch_webdav(monkeypatch, [])

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert "uploaded to WebDAV as ATCH0002.zip" in result
        updates = [(u["key"], u["version"], u["data"]["md5"], u["data"]["mtime"]) for u in fake.updated]
        assert updates == [("ATCH0002", 7, "d41d8cd98f00b204e9800998ecf8427e", 1700000000123)]

    @skip_on_windows
    def test_a_failed_md5_record_keeps_the_upload(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        fake.update_fails = RuntimeError("503 Service Unavailable")
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        uploads = []
        _patch_webdav(monkeypatch, uploads)

        result = server.attach_file(
            item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx
        )

        assert uploads == [("ATCH0002", "/Users/test/smith-2020.pdf")]
        assert "uploaded to WebDAV as ATCH0002.zip" in result  # the file is there either way
        assert fake.deleted == []

    def test_linked_mode_sends_nothing_to_webdav(self, monkeypatch, dummy_ctx):
        fake = FakeZoteroForWebDAV()
        _patch_write_client(monkeypatch, fake)
        _patch_path_valid(monkeypatch)
        uploads = []
        _patch_webdav(monkeypatch, uploads)

        result = server.attach_file(
            item_key="ITEM1",
            file_path="/Users/test/smith-2020.pdf",
            link_mode="linked",
            ctx=dummy_ctx,
        )

        assert uploads == []  # a linked file stays where it is
        assert fake.attachments == []
        (created,) = fake.created
        assert created["linkMode"] == "linked_file"
        assert "Linked file attached" in result


def test_upload_matching_a_linked_child_names_it(monkeypatch, dummy_ctx):
    # A linked child carries `path`, not `filename`; the message must not say 'None'.
    fake = FakeZoteroForAttach()
    fake._children["ITEM1"] = [{"key": "LINK0004", "data": {
        "itemType": "attachment", "linkMode": "linked_file",
        "path": "/Users/test/pdfs/smith-2020.pdf"}}]
    _patch_write_client(monkeypatch, fake)
    _patch_path_valid(monkeypatch)
    result = server.attach_file(item_key="ITEM1", file_path="/Users/test/smith-2020.pdf", ctx=dummy_ctx)
    assert fake.created == [] and "None" not in result
    assert "already present" in result and "LINK0004" in result
