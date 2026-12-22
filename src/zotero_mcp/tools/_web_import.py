"""Opt-in imports through a local Zotero translation-server (/web)."""

import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

from zotero_mcp import schema
from zotero_mcp.client import zotero_api_lock
from zotero_mcp.html_metadata import extract_embedded_metadata
from zotero_mcp.identifiers import normalize_arxiv_id
from zotero_mcp.note_html import sanitize_note_html
from zotero_mcp.tools import _helpers


def _translate(url):
    port = os.getenv("ZOTERO_MCP_TRANSLATION_PORT", "")
    if not port.isascii() or not port.isdecimal() or not 0 < int(port) < 65536:
        raise ValueError("Set ZOTERO_MCP_TRANSLATION_PORT to the local Zotero translation-server port (normally 1969).")

    # Send only the URL to the configured loopback service. No proxy,
    # .netrc credentials or redirects, including the selection response.
    with requests.Session() as session:
        session.trust_env = False
        with session.post(
            f"http://127.0.0.1:{port}/web",
            data=url.encode(),
            headers={"Content-Type": "text/plain"},
            allow_redirects=False,
            timeout=(3, 40),
            stream=True,
        ) as response:
            if response.status_code == 300:
                raise ValueError("Multiple results. Supply the URL of one item.")
            if response.status_code != 200:
                raise ValueError(f"Translation server returned HTTP {response.status_code}.")
            body = bytearray()
            for chunk in response.iter_content(65536):
                body.extend(chunk)
                if len(body) > 2 * 1024 * 1024:
                    raise ValueError("Translation response exceeds 2 MiB.")
    return json.loads(body)


def translate_page(url):
    """Return the landing URL, a new regular item and its child note texts."""
    parsed = urlparse(url)
    if (
        parsed.username is not None
        or re.search(r"[\s\\\x00-\x1f]", url)
        or not _helpers._url_resolves_to_public_host(url)
    ):
        raise ValueError("Supply one public HTTP(S) URL without credentials.")
    # The arXiv web translator runs on the abstract page, not the PDF.
    if parsed.hostname in {"arxiv.org", "www.arxiv.org"} and parsed.path.startswith("/pdf/"):
        if arxiv_id := normalize_arxiv_id(url):
            url = f"https://arxiv.org/abs/{arxiv_id}"

    records = _translate(url)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Expected Zotero API JSON from the translation server.")
    parents = [r for r in records if r.get("itemType") != "note"]
    if len(parents) != 1:
        raise ValueError("Expected a single translated item. Supply the URL of one item.")
    parent = parents[0]
    kind = parent.get("itemType")
    if (
        not isinstance(kind, str)
        or kind in {"attachment", "annotation"}
        or not schema.valid_fields(kind)
        or "parentItem" in parent
    ):
        raise ValueError("Expected a regular bibliographic item.")

    # /web assigns temporary keys for relationships within this response.
    # Never forward a key, version, collection or relation to create_items.
    fields = schema.valid_fields(kind)
    item = {k: v for k, v in parent.items() if k in fields and isinstance(v, str)}
    if not item.get(schema.resolve_field(kind, "title"), "").strip():
        raise ValueError("The translated item has no title.")
    item["itemType"] = kind
    item["creators"] = parent.get("creators", [])
    item["tags"] = _helpers._normalize_item_tags(parent.get("tags"))
    canonical = urlparse(item.get("url", ""))
    if canonical.scheme not in ("http", "https") or not canonical.hostname or canonical.username is not None:
        item["url"] = url
    if not item.get("accessDate"):
        item["accessDate"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    notes = []
    for record in records:
        if record is parent:
            continue
        if not parent.get("key") or record.get("parentItem") != parent["key"]:
            raise ValueError("Translation returned an unrelated child note.")
        if text := sanitize_note_html(record["note"]):
            notes.append(text)
    return url, item, notes


def attach_pdf(zot, key, arxiv, doi, page_pdf, mode, ctx):
    """Translation-server omits attachments, including the translator's PDF."""
    if doi and not arxiv:
        return _helpers._try_attach_oa_pdf(
            zot,
            key,
            doi,
            ctx,
            attach_mode=mode,
            page_pdf_url=page_pdf,
        )
    pdf = f"https://arxiv.org/pdf/{arxiv}" if arxiv else page_pdf
    if pdf:
        if mode == "linked_url":
            if _helpers._attach_pdf_linked_url(zot, pdf, key, ctx):
                return "PDF linked"
        else:
            filename = f"arxiv_{arxiv}" if arxiv else "Full Text"
            suffix = _helpers._download_and_attach_pdf(zot, key, pdf, filename, ctx)
            if suffix is not None:
                return "PDF attached" + suffix
    if mode == "required":
        raise _helpers.OaPdfRequiredError("No PDF attached")
    return "No PDF attached"


def attach_snapshot(zot, key, page, ctx):
    """Capture in a fresh headless browser, outside the Zotero API lock."""
    executable = os.getenv("ZOTERO_MCP_SINGLEFILE")
    if not executable:
        return "Snapshot skipped (ZOTERO_MCP_SINGLEFILE unset).", None
    if not os.path.isabs(executable) or executable.lower().endswith((".cmd", ".bat")):
        raise ValueError("Expected an absolute SingleFile executable path.")

    parsed = urlparse(page)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    # No cookies/profile from the user's browser. Restrict redirects and
    # subresources to the supplied origin, not a translator-provided URL.
    block = rf"^(?!{re.escape(origin)}/|data:|blob:)"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snapshot.html"
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP", "TMPDIR") if k in os.environ}
        env["HOME"] = tmp
        subprocess.run(
            [
                executable,
                page,
                str(path),
                f"--blocked-url-pattern={block}",
                "--browser-wait-until=DOMContentLoaded",
                "--browser-load-max-time=20000",
                "--browser-capture-max-time=30000",
                "--max-resource-size=5",
            ],
            cwd=tmp,
            env=env,
            timeout=60,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Missing or oversized snapshot.")
        with path.open("rb") as file:
            head = file.read(256 * 1024)
            if b"Page saved with SingleFile" not in head[:4096]:
                raise ValueError("Expected a SingleFile snapshot.")
        # A publisher can advertise a PDF without registering a DOI.
        # Download through the guarded PDF path, never through the browser.
        page_pdf = None
        try:
            meta = extract_embedded_metadata(head.decode("utf-8", errors="replace"))
            if meta.pdf_url:
                page_pdf = urljoin(page, meta.pdf_url)
        except ValueError:
            pass  # Malformed metadata should not discard the snapshot.

        args = (zot, path.name, str(path), key, ctx)
        with zotero_api_lock():
            status = _helpers._webdav_first_attach(*args, content_type="text/html", snapshot_url=page)
            if status is not None:
                return "Snapshot:" + status, page_pdf
            attachment, reason = _helpers._two_step_attach(
                *args,
                content_type="text/html",
                snapshot_url=page,
            )
        if attachment is None:
            return f"Snapshot failed: {reason}", page_pdf
        return f"Snapshot attached: `{attachment}`", page_pdf
