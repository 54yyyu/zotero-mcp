"""A web upload is refused when Zotero looks for the library's files on WebDAV.

Reached only when WebDAV is not configured for zotero-mcp: _webdav_first_attach
takes the upload otherwise.
"""

import pytest
from conftest import DummyContext, FakeZotero

from zotero_mcp import local_db
from zotero_mcp.tools import _helpers


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    """Local mode, with one Zotero profile per protocol given (None: no such preference)."""
    monkeypatch.setenv("ZOTERO_LOCAL", "true")

    def make(*protocols):
        files = []
        for i, protocol in enumerate(protocols):
            prefs = tmp_path / f"prefs{i}.js"
            line = f'user_pref("extensions.zotero.sync.storage.protocol", "{protocol}");' if protocol else ""
            prefs.write_bytes(line.encode())
            files.append(prefs)
        monkeypatch.setattr(local_db, "_profile_prefs_files", lambda: files)

    return make


def test_refused_before_anything_is_sent(profiles, monkeypatch):
    profiles("webdav")
    monkeypatch.setattr(_helpers, "attach_files", lambda *a, **k: pytest.fail("uploaded"))
    with pytest.raises(ValueError, match="ZOTERO_WEBDAV_URL"):
        _helpers._attach_and_verify(FakeZotero(), "a.pdf", "/tmp/a.pdf", "PARENT01", DummyContext())


@pytest.mark.parametrize("protocols", [(), (None,), ("zotero",), ("webdav", None)])
def test_allowed_when_a_profile_may_use_zotero_storage(profiles, protocols):
    profiles(*protocols)
    _helpers._assert_upload_capable(FakeZotero())


def test_allowed_for_a_group_library(profiles):
    """Zotero keeps the files of group libraries in Zotero Storage only."""
    profiles("webdav")
    group = FakeZotero()
    group.library_type = "groups"
    _helpers._assert_upload_capable(group)


def test_not_checked_outside_local_mode(profiles, monkeypatch):
    profiles("webdav")
    monkeypatch.delenv("ZOTERO_LOCAL")
    _helpers._assert_upload_capable(FakeZotero())
