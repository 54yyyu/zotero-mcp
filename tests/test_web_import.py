"""Web translation imports use the same public add tool as ordinary URL adds."""

import json

import pytest
import requests
from conftest import DummyContext, FakeZotero

from zotero_mcp.tools import _helpers, write


@pytest.fixture
def library(monkeypatch):
    zot = FakeZotero()
    zot._collections = [{"key": "READ0001", "data": {"name": "Reading"}}]
    monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (zot, zot))
    monkeypatch.setattr(_helpers, "_url_resolves_to_public_host", lambda url: True)
    monkeypatch.setenv("ZOTERO_MCP_TRANSLATION_PORT", "1969")
    monkeypatch.delenv("ZOTERO_MCP_SINGLEFILE", raising=False)
    return zot


def translate(monkeypatch, records, status=200):
    def post(self, endpoint, **kwargs):
        assert endpoint == "http://127.0.0.1:1969/web"
        assert kwargs["allow_redirects"] is False
        assert not self.trust_env
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(records).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "post", post)


def add(source="https://example.org/paper", **kwargs):
    return write.add_item(source, source_type="web", ctx=DummyContext(), **kwargs)


def test_translated_preprint_and_comment(monkeypatch, library):
    translate(
        monkeypatch,
        [
            {
                "key": "TEMP1234",
                "version": 0,
                "itemType": "preprint",
                "title": "Paper",
                "repository": "arXiv",
                "archiveID": "arXiv:2401.00001",
                "DOI": "10.48550/arXiv.2401.00001",
                "accessDate": "2025-01-01T00:00:00Z",
                "extra": "arXiv:2401.00001 [cs.CL]",
                "creators": [{"creatorType": "author", "name": "A Lab"}],
                "tags": [{"tag": "Linguistics", "type": 1}],
                "collections": ["OTHER001"],
            },
            {"itemType": "note", "parentItem": "TEMP1234", "note": "Comment: 5 figures"},
        ],
    )
    result = add("https://arxiv.org/pdf/2401.00001", collections=["Reading"], tags=["Review"], attach_mode="none")
    assert len(library.created) == 2, result
    parent, note = library.created
    assert parent["archiveID"] == "arXiv:2401.00001"
    assert parent["DOI"] == "10.48550/arXiv.2401.00001"
    assert parent["accessDate"] == "2025-01-01T00:00:00Z"
    assert parent["creators"][0]["name"] == "A Lab"
    assert parent["collections"] == ["READ0001"]
    assert parent["tags"] == [{"tag": "Linguistics", "type": 1}, {"tag": "Review"}]
    assert not {"key", "version", "parentItem"} & parent.keys()
    assert note["parentItem"] == result.key == "KEY0000"
    assert "5 figures" in note["note"]


def test_arxiv_pdf_uses_landing_page_and_guarded_download(monkeypatch, library):
    translate(monkeypatch, [{"itemType": "preprint", "title": "Preprint"}])
    downloads = []

    def attach(zot, key, url, name, ctx):
        downloads.append((key, url))
        return ""

    monkeypatch.setattr(_helpers, "_download_and_attach_pdf", attach)
    result = add("https://arxiv.org/pdf/2401.00001v2.pdf")
    assert library.created[0]["url"] == "https://arxiv.org/abs/2401.00001v2"
    assert downloads == [(result.key, "https://arxiv.org/pdf/2401.00001v2")]
    assert "PDF attached" in result


def test_required_pdf_failure_retains_parent_key(monkeypatch, library):
    translate(monkeypatch, [{"itemType": "webpage", "title": "Dataset"}])
    result = add(attach_mode="required")
    assert result.startswith("Error:") and result.key in result
    assert len(library.created) == 1


def test_snapshot_is_an_imported_url_child(monkeypatch, library, tmp_path):
    from pathlib import Path

    translate(monkeypatch, [{"itemType": "webpage", "title": "Dataset"}])
    monkeypatch.setenv("ZOTERO_MCP_SINGLEFILE", str(tmp_path / "single-file"))
    url = "https://example.org/page?a=1&b=2#overview"
    html = b"<!DOCTYPE html><!-- Page saved with SingleFile --><title>Dataset</title>"

    def capture(args, **kwargs):
        assert args[:2] == [str(tmp_path / "single-file"), url]
        assert not kwargs.get("shell")
        assert "ZOTERO_API_KEY" not in kwargs["env"]
        assert kwargs["timeout"] > 0
        Path(args[2]).write_bytes(html)

    monkeypatch.setattr("subprocess.run", capture)
    monkeypatch.setattr(
        library,
        "item_template",
        lambda kind, linkmode: {
            "itemType": kind,
            "linkMode": linkmode,
        },
    )
    monkeypatch.setattr(library, "item", lambda key: {"data": {"key": key, "md5": "stored"}})

    def upload(items):
        assert Path(items[0]["filename"]).read_bytes() == html
        library.uploaded.extend(items)

    monkeypatch.setattr(library, "upload_attachments", upload)
    result = add(url)
    assert "Snapshot attached" in result
    assert len(library.uploaded) == 1
    snapshot = library.created[1]
    assert snapshot["parentItem"] == result.key
    assert snapshot["title"] == "Snapshot"
    assert snapshot["linkMode"] == "imported_url"
    assert snapshot["url"] == url and snapshot["contentType"] == "text/html"


def test_snapshot_failure_reports_partial_success(monkeypatch, library, tmp_path):
    translate(monkeypatch, [{"itemType": "webpage", "title": "Dataset"}])
    monkeypatch.setenv("ZOTERO_MCP_SINGLEFILE", str(tmp_path / "missing"))
    result = add()
    assert "Snapshot failed" in result
    assert result.status == "created" and result.key in result
    assert len(library.created) == 1


@pytest.mark.parametrize(
    "status, records",
    [
        (300, {"items": {"1": "First", "2": "Second"}}),
        (302, []),
        (200, [{"itemType": "book", "title": "A"}, {"itemType": "book", "title": "B"}]),
        (200, [{"itemType": "attachment", "title": "Attachment"}]),
        (
            200,
            [
                {"itemType": "webpage", "title": "A", "key": "TEMP1234"},
                {"itemType": "note", "note": "Wrong child", "parentItem": "OTHER001"},
            ],
        ),
        (200, [{"itemType": "webpage", "title": ""}]),
    ],
)
def test_no_writes_on_unusable_translation(monkeypatch, library, status, records):
    translate(monkeypatch, records, status)
    result = add()
    assert result.startswith("Error:")
    assert not library.created


def test_reuse_does_not_repeat_attachments(monkeypatch, library):
    translate(monkeypatch, [{"itemType": "preprint", "title": "Paper"}])
    library._items = [
        {
            "key": "KEEP0001",
            "data": {
                "itemType": "preprint",
                "title": "Paper",
                "archiveID": "arXiv:2401.00001",
            },
        }
    ]
    result = add("https://arxiv.org/pdf/2401.00001v2.pdf")
    assert result.key == "KEEP0001" and result.status == "reused"
    assert not library.created and not library.uploaded


def test_explicit_web_mode_needs_configuration(monkeypatch, library):
    monkeypatch.delenv("ZOTERO_MCP_TRANSLATION_PORT")
    assert "ZOTERO_MCP_TRANSLATION_PORT" in add()
    assert not library.created


def test_private_destination_rejected_before_translation(monkeypatch, library):
    monkeypatch.setattr(_helpers, "_url_resolves_to_public_host", lambda url: False)
    translate(monkeypatch, [{"itemType": "webpage", "title": "Blocked"}])
    assert "public HTTP" in add("http://127.0.0.1/")
    assert not library.created


def test_reuse_supplied_url_when_translation_drops_fragment(monkeypatch, library):
    url = "https://example.org/page#overview"
    translate(monkeypatch, [{"itemType": "webpage", "title": "Dataset", "url": "https://example.org/page"}])
    library._items = [{"key": "KEEP0001", "data": {"itemType": "webpage", "url": url, "title": "Dataset"}}]
    result = add(url, attach_mode="none")
    assert result.status == "reused" and result.key == "KEEP0001"
    assert not library.created


def test_caller_tags_follow_existing_add_syntax(monkeypatch, library):
    translate(monkeypatch, [{"itemType": "webpage", "title": "Dataset"}])
    add(tags="one,two", attach_mode="none")
    assert library.created[0]["tags"] == [{"tag": "one"}, {"tag": "two"}]


def test_snapshot_can_supply_a_pdf_without_a_doi(monkeypatch, library, tmp_path):
    from pathlib import Path

    translate(monkeypatch, [{"itemType": "journalArticle", "title": "Paper"}])
    monkeypatch.setenv("ZOTERO_MCP_SINGLEFILE", str(tmp_path / "single-file"))

    def capture(args, **kwargs):
        Path(args[2]).write_text(
            '<!-- Page saved with SingleFile --><meta name="citation_pdf_url" content="/files/paper.pdf">'
        )

    def download(zot, key, url, name, ctx):
        assert url == "https://example.org/files/paper.pdf"
        return ""

    monkeypatch.setattr("subprocess.run", capture)
    monkeypatch.setattr(_helpers, "_two_step_attach", lambda *a, **kw: ("SNAP0001", None))
    monkeypatch.setattr(_helpers, "_download_and_attach_pdf", download)
    result = add(attach_mode="required")
    assert result.status == "created" and "PDF attached" in result
