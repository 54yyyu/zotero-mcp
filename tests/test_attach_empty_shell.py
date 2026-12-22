"""An attachment whose file is missing must not count as "already attached".

Zotero can hold an attachment item with no file behind it: a sync that never
brought the file down leaves the item, its filename and an empty storage
folder. Matching on the filename alone made zotero_attach_file and
zotero_add_item skip the upload, so the item kept no readable file, and made
zotero_library_coverage count the item as having a PDF.
"""

import hashlib
import sys
import types

import pytest
from conftest import DummyContext, FakeZotero

from zotero_mcp import server
from zotero_mcp.tools import _helpers, discovery, write


@pytest.fixture
def dummy_ctx():
    return DummyContext()


@pytest.fixture
def remote(monkeypatch):
    """Web-API mode: no local storage folder to look in."""
    monkeypatch.setattr(_helpers, "_local_storage_dir", lambda: None)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Local mode with Zotero's storage folder at tmp_path/storage."""
    root = tmp_path / "storage"
    root.mkdir()
    monkeypatch.setattr(_helpers, "_local_storage_dir", lambda: root)
    return root


class FakeZoteroForAttach(FakeZotero):
    def __init__(self):
        super().__init__()
        self.attachments = []

    def item_template(self, item_type, linkmode=None):
        template = super().item_template(item_type)
        if linkmode:
            template["linkMode"] = linkmode
        return template

    def attachment_both(self, files, parentid=None, **kwargs):
        self.attachments.append({"files": files, "parentid": parentid})
        return {"success": [{"key": "ATCH0001"}], "failure": [], "unchanged": []}


def _patch_write_client(monkeypatch, fake):
    monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (fake, fake))


def _stored(key, filename, md5=None):
    data = {"itemType": "attachment", "linkMode": "imported_file",
            "contentType": "application/pdf", "filename": filename}
    if md5:
        data["md5"] = md5
    return {"key": key, "data": data}


def _linked(key, path):
    return {"key": key, "data": {"itemType": "attachment", "linkMode": "linked_file",
                                 "contentType": "application/pdf", "path": path}}


def _md5(content):
    return hashlib.md5(content).hexdigest()


# ---------------------------------------------------------------------------
# _attachment_has_file
# ---------------------------------------------------------------------------


class TestAttachmentHasFile:
    def test_remote_stored_child_without_md5_has_no_file(self, remote):
        assert _helpers._attachment_has_file(_stored("SHELL001", "a.pdf")) is False

    def test_remote_stored_child_with_md5_has_file(self, remote):
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf", md5="abc")) is True

    def test_local_file_on_disk_without_md5_has_file(self, storage):
        # A library that never syncs files has no md5 on any attachment.
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf")) is True

    def test_local_only_a_fulltext_cache_has_no_file(self, storage):
        (storage / "SHELL001").mkdir()
        (storage / "SHELL001" / ".zotero-ft-cache").write_text("text")
        assert _helpers._attachment_has_file(_stored("SHELL001", "a.pdf")) is False

    def test_local_md5_without_download_has_file(self, storage):
        # "Download files as needed": the server holds it, the disk not yet.
        assert _helpers._attachment_has_file(_stored("ATT00001", "a.pdf", md5="abc")) is True

    def test_local_linked_file_missing_target_has_no_file(self, storage, tmp_path):
        assert _helpers._attachment_has_file(_linked("LINK0001", str(tmp_path / "gone.pdf"))) is False

    def test_remote_linked_file_cannot_be_told(self, remote):
        assert _helpers._attachment_has_file(_linked("LINK0001", "/nowhere/a.pdf")) is None


# ---------------------------------------------------------------------------
# zotero_attach_file
# ---------------------------------------------------------------------------


class TestAttachFileOverEmptyShell:
    def test_uploads_when_same_name_attachment_has_no_file(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "Anderson 1991.pdf"
        pdf.write_bytes(b"%PDF-1.4 real")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "Anderson 1991.pdf")]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert len(fake.attachments) == 1
        assert "File attached" in result
        assert "SHELL001" in result and "no file" in result

    def test_skips_when_same_name_attachment_has_the_file(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "Anderson 1991.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "Anderson 1991.pdf", md5=_md5(content))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "already present" in result and "ATT00001" in result

    def test_same_name_other_content_skips_with_a_note(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        # Publishers stamp each download, so a re-fetched PDF rarely hashes
        # the same: uploading on a content mismatch would add a copy per run.
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF-1.4 corrected")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("OLDATT01", "smith-2020.pdf", md5=_md5(b"%PDF-1.4 old"))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "OLDATT01" in result and "content differs" in result

    def test_local_unsynced_file_on_disk_still_dedupes(
        self, tmp_path, storage, monkeypatch, dummy_ctx
    ):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(content)
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "a.pdf")]  # never synced: no md5
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "already present" in result

    def test_local_unsynced_file_with_other_content_skips(
        self, tmp_path, storage, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF-1.4 new")
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF-1.4 old")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "a.pdf")]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "ATT00001" in result and "already present" in result


class TestAttachLinkedFile:
    def test_link_to_another_file_with_the_same_name_is_created(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "new" / "smith-2020.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", str(tmp_path / "old" / "smith-2020.pdf"))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx
        )

        assert len(fake.created) == 1, result

    def test_link_to_the_same_file_is_not_repeated(self, tmp_path, remote, monkeypatch, dummy_ctx):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", str(pdf))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx
        )

        assert fake.created == []
        assert "already present" in result and "LINK0001" in result

    def test_a_stored_shell_does_not_block_a_link(self, tmp_path, remote, monkeypatch, dummy_ctx):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "smith-2020.pdf")]
        _patch_write_client(monkeypatch, fake)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1


# ---------------------------------------------------------------------------
# zotero_add_item (local file onto a reused item)
# ---------------------------------------------------------------------------


class _Reused(str):
    key = "ITEM1"
    status = "reused"


def _drive_add_from_file(monkeypatch, fake, pdf):
    _patch_write_client(monkeypatch, fake)
    import zotero_mcp.pdf_utils as pdf_utils

    monkeypatch.setattr(pdf_utils, "doi_from_pdf", lambda p: ("10.1/x", "one"))
    monkeypatch.setattr(write, "add_by_doi", lambda **kw: _Reused("Item reused: `ITEM1`"))
    return write.add_from_file(file_path=str(pdf), ctx=DummyContext())


class TestAddFromFileOntoReusedItem:
    def test_uploads_over_an_empty_shell(self, tmp_path, remote, monkeypatch):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 real")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "paper.pdf")]

        result = _drive_add_from_file(monkeypatch, fake, pdf)

        assert len(fake.attachments) == 1, result
        assert "SHELL001" in result

    def test_skips_when_the_file_is_there(self, tmp_path, remote, monkeypatch):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "paper.pdf", md5=_md5(content))]

        result = _drive_add_from_file(monkeypatch, fake, pdf)

        assert fake.attachments == []
        assert "already present" in result


# ---------------------------------------------------------------------------
# zotero_library_coverage
# ---------------------------------------------------------------------------


def _parent(key):
    return {"key": key, "data": {"key": key, "itemType": "journalArticle", "title": "T"}}


class TestCoverageIgnoresEmptyShells:
    def test_remote_shell_is_not_a_pdf(self, remote):
        children = {"PAR00001": [_stored("SHELL001", "a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is False

    def test_remote_stored_pdf_counts(self, remote):
        children = {"PAR00001": [_stored("ATT00001", "a.pdf", md5="abc")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_local_file_on_disk_counts_without_md5(self, storage):
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        children = {"PAR00001": [_stored("ATT00001", "a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_linked_pdf_that_cannot_be_checked_counts(self, remote):
        children = {"PAR00001": [_linked("LINK0001", "/elsewhere/a.pdf")]}
        assert discovery._item_has_pdf(children, _parent("PAR00001")) is True

    def test_standalone_shell_is_not_a_pdf(self, remote):
        item = _stored("SHELL001", "a.pdf")
        assert discovery._item_has_pdf({}, item) is False

    def test_coverage_report_lists_the_shell_item_as_missing(self, remote, monkeypatch):
        zot = FakeZotero()
        zot._items = [_parent("PAR00001")]
        zot._children = {"PAR00001": [_stored("SHELL001", "a.pdf")]}
        zot.items = types.MethodType(
            lambda self, start=None, limit=None, **kw: self._items[start or 0:(start or 0) + (limit or 100)], zot
        )
        monkeypatch.setattr("zotero_mcp.client.get_zotero_client", lambda: zot)
        out = discovery.library_coverage(ctx=DummyContext())
        assert "Missing PDF: 1" in out


# ---------------------------------------------------------------------------
# Linked paths, names and inputs from library data
# ---------------------------------------------------------------------------


class TestLinkedPathsAndNames:
    def test_basename_strips_zotero_path_prefixes(self):
        assert _helpers._path_basename("attachments:a.pdf") == "a.pdf"
        assert _helpers._path_basename("storage:a.pdf") == "a.pdf"
        assert _helpers._path_basename("attachments:sub/a.pdf") == "a.pdf"

    def test_relink_dedupes_against_an_attachments_relative_child(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", "attachments:smith-2020.pdf")]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(
            item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx
        )

        assert fake.created == [] and "LINK0001" in result

    def test_explicit_linked_child_with_a_filename_is_matched_by_path(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "new" / "smith-2020.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(b"%PDF")
        child = _linked("LINK0001", str(tmp_path / "old" / "smith-2020.pdf"))
        child["data"]["filename"] = "smith-2020.pdf"
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [child]
        _patch_write_client(monkeypatch, fake)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Windows resolves 'missing\\..\\name' without looking at the folder, so the link is not broken there",
    )
    def test_broken_link_that_normalises_to_the_new_path_does_not_block(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        broken = str(tmp_path / "missing" / ".." / "smith-2020.pdf")  # tmp/missing does not exist
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", broken)]
        _patch_write_client(monkeypatch, fake)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1

    def test_link_whose_target_cannot_be_opened_does_not_block(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        """The same case on every platform: the old path has the new path's text
        once normalised, but the file system says it leads nowhere."""
        pdf = tmp_path / "smith-2020.pdf"
        pdf.write_bytes(b"%PDF")
        old = str(tmp_path / "missing" / ".." / "smith-2020.pdf")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", old)]
        _patch_write_client(monkeypatch, fake)

        def samefile(a, b):
            raise FileNotFoundError(a)

        monkeypatch.setattr(_helpers.os.path, "samefile", samefile)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1

    def test_md5_match_wins_over_an_earlier_name_only_match(self, remote):
        zot = FakeZotero()
        linked = _linked("LINK0001", "/elsewhere/paper.pdf")  # unverifiable: a name-only match
        same = _stored("ATT00002", "copy.pdf", md5="def456")
        zot._children["ITEM1"] = [linked, same]
        scan = _helpers._scan_child_attachments(zot, "ITEM1", filename="paper.pdf", file_md5="def456")
        assert scan.match is same

    def test_stored_path_rejects_path_components(self, storage):
        (storage / "ATT00001").mkdir()
        (storage / "secret.pdf").write_bytes(b"x")
        assert _helpers._stored_file_path(_stored("ATT00001", "../secret.pdf"), storage) is None
        assert _helpers._stored_file_path(_stored("..", "secret.pdf"), storage) is None

    def test_add_from_file_names_the_attachment_matched_by_content(self, tmp_path, remote, monkeypatch):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("ATT00001", "Other name.pdf", md5=_md5(content))]

        result = _drive_add_from_file(monkeypatch, fake, pdf)

        assert fake.attachments == []
        assert "Other name.pdf" in result and "ATT00001" in result

    def test_coverage_ignores_a_trashed_pdf(self, remote):
        child = _stored("ATT00001", "a.pdf", md5="abc")
        child["data"]["deleted"] = 1
        assert discovery._item_has_pdf({"PAR00001": [child]}, _parent("PAR00001")) is False

    def test_storage_lookup_failure_is_logged(self, monkeypatch, caplog):
        def boom():
            raise RuntimeError("no db")

        monkeypatch.setattr(_helpers, "get_local_zotero_reader", boom)
        with caplog.at_level("WARNING"):
            assert _helpers._local_storage_dir() is None
        assert "storage" in caplog.text.lower()


# ---------------------------------------------------------------------------
# Convergence, row shapes and unsafe input
# ---------------------------------------------------------------------------


class TestConvergenceAndRowShapes:
    def test_rerun_after_bypassing_a_shell_converges(self, tmp_path, remote, monkeypatch, dummy_ctx):
        content = b"%PDF-1.4 real"
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(content)
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_stored("SHELL001", "a.pdf"), _stored("ATT00001", "a.pdf", md5=_md5(content))]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert fake.attachments == []
        assert "ATT00001" in result

    def test_storage_prefixed_path_without_filename_is_a_stored_file(self, storage):
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        child = {"key": "ATT00001", "data": {"itemType": "attachment", "path": "storage:a.pdf"}}
        assert _helpers._attachment_has_file(child) is True

    def test_upload_matching_a_linked_child_that_has_a_filename_names_it(
        self, tmp_path, remote, monkeypatch, dummy_ctx
    ):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF")
        child = _linked("LINK0001", "/elsewhere/a.pdf")
        child["data"]["filename"] = "Title.pdf"
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [child]
        _patch_write_client(monkeypatch, fake)

        result = server.attach_file(item_key="ITEM1", file_path=str(pdf), ctx=dummy_ctx)

        assert "Attachment already present" in result and "LINK0001" in result

    def test_local_linked_file_with_existing_target_has_file(self, storage, tmp_path):
        target = tmp_path / "a.pdf"
        target.write_bytes(b"%PDF")
        assert _helpers._attachment_has_file(_linked("LINK0001", str(target))) is True

    def test_relative_linked_file_cannot_be_told(self, storage):
        assert _helpers._attachment_has_file(_linked("LINK0001", "attachments:a.pdf")) is None

    def test_linked_url_cannot_be_told(self, storage):
        child = {"key": "URL00001", "data": {"itemType": "attachment", "linkMode": "linked_url",
                                             "contentType": "application/pdf"}}
        assert _helpers._attachment_has_file(child) is None

    def test_null_byte_in_a_linked_path_does_not_raise(self, tmp_path, remote, monkeypatch, dummy_ctx):
        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF")
        fake = FakeZoteroForAttach()
        fake._children["ITEM1"] = [_linked("LINK0001", str(tmp_path / "x\x00" / "a.pdf"))]
        _patch_write_client(monkeypatch, fake)

        server.attach_file(item_key="ITEM1", file_path=str(pdf), link_mode="linked", ctx=dummy_ctx)

        assert len(fake.created) == 1

    @pytest.mark.parametrize("name", ["a.pdf\x00", "C:secret.pdf", "..\\secret.pdf", ".", ""])
    def test_stored_path_rejects_unsafe_names(self, storage, name):
        assert _helpers._stored_file_path(_stored("ATT00001", name), storage) is None

    def test_notes_leave_out_a_missing_key(self):
        scan = _helpers._ChildAttachmentScan()
        scan.empty.append({"data": {"filename": "a.pdf"}})
        assert "None" not in scan.notes()

    def test_local_coverage_end_to_end(self, storage, monkeypatch, tmp_path):
        (storage / "ATT00001").mkdir()
        (storage / "ATT00001" / "a.pdf").write_bytes(b"%PDF")
        zot = FakeZotero()
        zot._items = [_parent("PAR00001"), _parent("PAR00002")]
        zot._children = {"PAR00001": [_stored("ATT00001", "a.pdf")], "PAR00002": [_stored("SHELL002", "b.pdf")]}
        zot.items = types.MethodType(
            lambda self, start=None, limit=None, **kw: self._items[start or 0:(start or 0) + (limit or 100)], zot
        )
        monkeypatch.setattr("zotero_mcp.client.get_zotero_client", lambda: zot)
        out = discovery.library_coverage(ctx=DummyContext())
        assert "With PDF: 1" in out and "Missing PDF: 1" in out


class TestSqliteRowsCarryMd5:
    """SQLite rows give a stored attachment the md5 Zotero synced, as the API does."""

    def _db(self, tmp_path, storage_hash):
        import sqlite3

        from test_strict_sqlite_read_tools import build_db

        data_dir = tmp_path / "Zotero"
        data_dir.mkdir()
        db = build_db(data_dir)
        conn = sqlite3.connect(db)
        conn.execute("UPDATE itemAttachments SET storageHash = ? WHERE itemID = 3", (storage_hash,))
        conn.commit()
        conn.close()
        return db

    def test_child_carries_the_storage_hash(self, tmp_path):
        from zotero_mcp.local_db import LocalZoteroReader

        reader = LocalZoteroReader(db_path=self._db(tmp_path, "abc123"))
        (child,) = [c for c in reader.get_children_of(["PAPER001"])["PAPER001"]
                    if c["data"]["itemType"] == "attachment"]
        assert child["data"]["md5"] == "abc123"

    def test_child_without_a_hash_has_none(self, tmp_path):
        from zotero_mcp.local_db import LocalZoteroReader

        reader = LocalZoteroReader(db_path=self._db(tmp_path, None))
        (child,) = [c for c in reader.get_children_of(["PAPER001"])["PAPER001"]
                    if c["data"]["itemType"] == "attachment"]
        assert child["data"].get("md5") is None
