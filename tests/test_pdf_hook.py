"""ZOTERO_MCP_PDF_HOOK: a user command run on every downloaded PDF before it is attached."""

import os
import shlex
import subprocess
import sys

from zotero_mcp.tools import _helpers, write

ORIGINAL = b"%PDF-1.7 original " + b"x" * 2000
CHANGED = b"%PDF-1.7 changed by the hook " + b"y" * 2000


def _command(*parts):
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


def _rewrite_hook(tmp_path):
    """A hook that replaces the PDF's bytes, as a cover-page remover would."""
    script = tmp_path / "hook.py"
    script.write_text(f"import pathlib, sys\npathlib.Path(sys.argv[-1]).write_bytes({CHANGED!r})\n")
    return _command(sys.executable, str(script))


class _PdfResponse:
    headers = {"Content-Type": "application/pdf"}

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=65536):
        yield ORIGINAL

    def close(self):
        return None


def test_unset_hook_leaves_the_file(tmp_path, monkeypatch, dummy_ctx):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(ORIGINAL)
    monkeypatch.delenv("ZOTERO_MCP_PDF_HOOK", raising=False)
    _helpers.run_pdf_hook(str(pdf), dummy_ctx)
    assert pdf.read_bytes() == ORIGINAL


def test_hook_gets_the_path_even_with_a_space(tmp_path, monkeypatch, dummy_ctx):
    folder = tmp_path / "a folder"
    folder.mkdir()
    pdf = folder / "a.pdf"
    pdf.write_bytes(ORIGINAL)
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", _rewrite_hook(tmp_path))
    _helpers.run_pdf_hook(str(pdf), dummy_ctx)
    assert pdf.read_bytes() == CHANGED


def test_failing_or_missing_command_leaves_the_file(tmp_path, monkeypatch, dummy_ctx):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(ORIGINAL)
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", _command(sys.executable, "-c", "raise SystemExit(3)"))
    _helpers.run_pdf_hook(str(pdf), dummy_ctx)
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", "no-such-program-for-the-pdf-hook")
    _helpers.run_pdf_hook(str(pdf), dummy_ctx)
    assert pdf.read_bytes() == ORIGINAL


def test_non_pdf_files_are_not_passed_to_the_hook(tmp_path, monkeypatch, dummy_ctx):
    epub = tmp_path / "a.epub"
    epub.write_bytes(ORIGINAL)
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", _rewrite_hook(tmp_path))
    _helpers.run_pdf_hook(str(epub), dummy_ctx)
    assert epub.read_bytes() == ORIGINAL


def test_attach_from_url_uploads_the_file_the_hook_changed(tmp_path, monkeypatch, dummy_ctx):
    uploaded = []
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", _rewrite_hook(tmp_path))
    monkeypatch.setattr(_helpers, "_guarded_pdf_get", lambda url, ctx: _PdfResponse())
    monkeypatch.setattr(write, "_upload_attachment",
                        lambda zot, key, name, path, ctx: uploaded.append(open(path, "rb").read()) or "ok")
    result = write._attach_from_url(None, "ITEM1", "https://example.org/paper.pdf", None, dummy_ctx)
    assert result == "ok"
    assert uploaded == [CHANGED]


def test_open_access_download_attaches_the_file_the_hook_changed(tmp_path, monkeypatch, dummy_ctx):
    uploaded = []
    monkeypatch.setenv("ZOTERO_MCP_PDF_HOOK", _rewrite_hook(tmp_path))
    monkeypatch.setattr(_helpers, "_guarded_pdf_get", lambda url, ctx: _PdfResponse())

    def first_attach(zot, filename, filepath, item_key, ctx, content_type=None):
        uploaded.append(open(filepath, "rb").read())
        return ""

    monkeypatch.setattr(_helpers, "_webdav_first_attach", first_attach)
    suffix = _helpers._download_and_attach_pdf(None, "ITEM1", "https://example.org/oa.pdf",
                                               "10.1000/xyz", dummy_ctx)
    assert suffix == ""
    assert uploaded == [CHANGED]
