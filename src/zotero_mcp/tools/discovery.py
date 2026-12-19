"""Discovery tools: find related papers via OpenAlex and assess library coverage."""

import re
from typing import Literal

import requests

from zotero_mcp import library as _library
from zotero_mcp import utils as _utils  # noqa: F401  (kept for module-level conventions)
from zotero_mcp._app import mcp
from zotero_mcp._context import Context
from zotero_mcp.client import with_zotero_api_lock, zotero_api_lock
from zotero_mcp.tools import _helpers

_OPENALEX_BASE = "https://api.openalex.org"
_MAILTO = "zotero-mcp@users.noreply.github.com"
_ITEM_KEY_RE = re.compile(r"^[A-Z0-9]{8}$")
_HTTP_TIMEOUT = 30


def _api_doi_in_library(backend, doi: str) -> bool:
    """Best-effort API fallback when the DOI field cannot be queried directly.

    Tolerates any backend error by returning False (treat as "not in library").
    """
    if not doi:
        return False
    try:
        results = backend.search_items(doi, qmode="everything", limit=5)
    except Exception:
        try:
            results = backend.search_items(doi, qmode="everything", limit=5)
        except Exception:
            return False
    norm = doi.strip().lower()
    for item in results or []:
        raw_doi = str(item.get("data", {}).get("DOI", ""))
        # Zotero often stores the DOI as a doi.org URL (that is what the connector
        # writes), while the OpenAlex side is already bare, so normalise both.
        item_doi = (_helpers._normalize_doi(raw_doi) or raw_doi).strip().lower()
        if item_doi and item_doi == norm:
            return True
    return False


def _flag_library_membership(backend, papers: list[dict], ctx: Context) -> str:
    """Mark both directions together and return the count for the summary."""
    # _work_summary already normalized each DOI, preserving its case.
    keys = {p["doi"].lower() for p in papers if p["doi"]}
    try:
        matches = backend.matching_dois(keys)
    except Exception as exc:
        # Keep the OpenAlex results, but a failed read says nothing about
        # which papers are missing.
        ctx.warning(f"Library DOI lookup failed: {exc}")
        return "library lookup failed"

    for p in papers:
        p["in_library"] = (
            _api_doi_in_library(backend, p["doi"]) if matches is None
            else p["doi"].lower() in matches
        )
    return f"{sum(p['in_library'] for p in papers)} already in library"


def _short_id(openalex_id: str) -> str:
    """Reduce a full OpenAlex URL/ID to its bare 'Wxxxx' form."""
    if not openalex_id:
        return ""
    return openalex_id.rstrip("/").rsplit("/", 1)[-1]


def _work_summary(work: dict) -> dict:
    """Extract a compact summary from an OpenAlex work object."""
    title = work.get("title") or work.get("display_name") or "Untitled"
    year = work.get("publication_year")
    doi = _helpers._normalize_doi(work.get("doi")) or ""
    cited_by = work.get("cited_by_count", 0) or 0

    authors = []
    for authorship in (work.get("authorships") or [])[:3]:
        author = authorship.get("author") or {}
        name = author.get("display_name")
        if name:
            authors.append(name)
    if len(work.get("authorships") or []) > 3:
        authors.append("et al.")

    return {
        "title": title,
        "year": year,
        "doi": doi,
        "cited_by": cited_by,
        "authors": authors,
    }


def _openalex_get(url: str, params: dict | None = None) -> dict | None:
    """GET an OpenAlex endpoint, returning parsed JSON or None on any failure."""
    p = {"mailto": _MAILTO}
    if params:
        p.update(params)
    try:
        resp = requests.get(url, params=p, timeout=_HTTP_TIMEOUT)
    except Exception:
        return None
    if getattr(resp, "status_code", None) != 200:
        return None
    try:
        return resp.json()
    except Exception:
        return None


def _resolve_doi(identifier: str, backend) -> str | None:
    """Resolve an identifier (Zotero item key or DOI/URL) to a normalized DOI."""
    ident = (identifier or "").strip()
    if not ident:
        return None
    if _ITEM_KEY_RE.match(ident):
        try:
            item = backend.get_item(ident)
        except Exception:
            return None
        raw_doi = (item or {}).get("data", {}).get("DOI")
        return _helpers._normalize_doi(raw_doi)
    return _helpers._normalize_doi(ident)


def _render_related(papers: list[dict], heading: str) -> list[str]:
    """Render a list of related-paper summaries as markdown lines."""
    lines = [f"## {heading} ({len(papers)})", ""]
    if not papers:
        lines.append("_None found._")
        lines.append("")
        return lines
    for i, p in enumerate(papers, 1):
        authors = ", ".join(p["authors"]) if p["authors"] else "Unknown authors"
        year = p["year"] if p["year"] else "n.d."
        marker = "library status unknown"
        if "in_library" in p:
            marker = "in library ✓" if p["in_library"] else "not in library"
        lines.append(f"{i}. **{p['title']}** ({year})")
        lines.append(f"   - Authors: {authors}")
        if p["doi"]:
            lines.append(f"   - DOI: {p['doi']}")
        lines.append(f"   - Cited by: {p['cited_by']}")
        lines.append(f"   - {marker}")
        lines.append("")
    return lines


@mcp.tool(
    name="zotero_find_related_papers",
    description=(
        "Discover papers related to a known work by following its citation "
        "graph via OpenAlex (a free scholarly index). Use this to expand a "
        "literature review: find what a paper CITES (its references) and what "
        "CITES it (newer follow-up work). Each related paper is flagged as "
        "already in your Zotero library or not, so you can quickly spot gaps "
        "to fetch (e.g. via zotero_add_item). "
        "identifier: either an 8-char Zotero item key (its DOI is looked up) "
        "or a DOI / DOI-URL directly (e.g. '10.1038/nature12373' or "
        "'https://doi.org/10.1038/nature12373'). "
        "direction: 'references' (works this paper cites), 'citations' (works "
        "citing this paper), or 'both' (default). "
        "limit: max related papers per direction (default 20, max 50). "
        "Citations are sorted by citation count (most-cited first); references "
        "keep their original order. Requires the work to have a resolvable "
        "DOI present in OpenAlex. "
        "Example: zotero_find_related_papers(identifier='10.1038/nature12373', "
        "direction='citations', limit=10)."
    ),
)
def find_related_papers(
    identifier: str,
    direction: Literal["references", "citations", "both"] = "both",
    limit: int | str | None = 20,
    *,
    ctx: Context,
) -> str:
    """Find references and/or citing works for a paper via OpenAlex.

    The Zotero API lock is held only while reading from the Zotero backend,
    never across an OpenAlex request (#431): each of those can take seconds,
    and every other tool would wait behind it.
    """
    try:
        if direction not in {"references", "citations", "both"}:
            return "Error: direction must be 'references', 'citations', or 'both'."

        limit = _helpers._normalize_limit(limit, default=20, max_val=50)
        ctx.info(f"Resolving identifier to DOI: {identifier}")
        with zotero_api_lock():
            backend = _library.get_library_backend()
            doi = _resolve_doi(identifier, backend)
        if not doi:
            return (
                f"Could not resolve a DOI for '{identifier}'. Provide a valid "
                "DOI / DOI-URL, or an 8-char Zotero item key whose item has a "
                "DOI in its metadata."
            )

        ctx.info(f"Querying OpenAlex for DOI {doi}")
        work = _openalex_get(f"{_OPENALEX_BASE}/works/https://doi.org/{doi}")
        if not work:
            return f"OpenAlex has no record for DOI '{doi}', or the lookup failed."

        want_refs = direction in {"references", "both"}
        want_cites = direction in {"citations", "both"}

        references: list[dict] = []
        citations: list[dict] = []
        # A failed lookup must not read as "none found" (#458).
        refs_incomplete = cites_failed = False

        if want_refs:
            ref_ids = [_short_id(r) for r in (work.get("referenced_works") or [])]
            ref_ids = [r for r in ref_ids if r]
            # A referenced work can be missing from OpenAlex; keep taking the
            # next ones until `limit` resolve, in referenced_works order.
            start = 0
            while start < len(ref_ids) and len(references) < limit:
                chunk = ref_ids[start:start + limit]
                start += len(chunk)
                data = _openalex_get(
                    f"{_OPENALEX_BASE}/works",
                    {"filter": "openalex_id:" + "|".join(chunk), "per-page": len(chunk)},
                )
                if data is None:
                    refs_incomplete = True
                    break
                by_id = {_short_id(w.get("id")): w for w in data.get("results") or []}
                references.extend(_work_summary(by_id[rid]) for rid in chunk if rid in by_id)
            references = references[:limit]

        if want_cites:
            cited_by_url = work.get("cited_by_api_url")
            # Sort server-side: sorting one unsorted page misses the most-cited works.
            cite_params: dict = {"per-page": min(limit, 50), "sort": "cited_by_count:desc"}
            if not cited_by_url:
                # OpenAlex no longer returns `cited_by_api_url` on work records, so the
                # citing works have to be queried through the `cites:` filter instead.
                work_id = _short_id(work.get("id"))
                if work_id:
                    cited_by_url = f"{_OPENALEX_BASE}/works"
                    cite_params["filter"] = f"cites:{work_id}"
            data = _openalex_get(cited_by_url, cite_params) if cited_by_url else None
            if data is None:
                cites_failed = True
            else:
                citations = [_work_summary(w) for w in data.get("results") or []]
                citations.sort(key=lambda p: p["cited_by"], reverse=True)
                citations = citations[:limit]

        # Quick search skips the SQLite DOI field and can rank mentions in
        # other papers ahead of the real match. Check both lists together.
        with zotero_api_lock():
            membership = _flag_library_membership(backend, references + citations, ctx)

        src_title = work.get("title") or work.get("display_name") or doi
        output = [
            f"# Related Papers for: {src_title}",
            "",
            f"Source DOI: {doi}",
        ]
        summary_bits = []
        if want_refs:
            summary_bits.append(f"{len(references)} references" + (
                " (INCOMPLETE: an OpenAlex lookup failed)" if refs_incomplete else ""))
        if want_cites:
            summary_bits.append("citations lookup FAILED (this is not a zero)"
                                if cites_failed else f"{len(citations)} citations")
        summary_bits.append(membership)
        output.append("Found " + ", ".join(summary_bits) + ".")
        output.append("")

        if want_refs:
            output.extend(_render_related(references, "References (works this paper cites)"))
        if want_cites:
            output.extend(_render_related(citations, "Citations (works citing this paper)"))

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error finding related papers: {e}")
        return f"Error finding related papers: {e}"


def _item_has_pdf(children_by_key: dict[str, list[dict]], item: dict) -> bool:
    """Return True if the item is/has a PDF attachment.

    A standalone PDF attachment counts directly; otherwise the item's
    children are inspected. Children arrive pre-fetched for the whole scan,
    so this makes no request of its own. A key whose lookup failed is absent
    from the mapping and reads as "no PDF", matching the previous
    error-tolerant behaviour.
    """
    data = item.get("data", {})
    if data.get("itemType") == "attachment" and data.get("contentType") == "application/pdf":
        return True
    key = item.get("key") or data.get("key")
    if not key:
        return False
    for child in children_by_key.get(key) or []:
        cdata = child.get("data", {})
        if cdata.get("itemType") == "attachment" and cdata.get("contentType") == "application/pdf":
            return True
    return False


@mcp.tool(
    name="zotero_library_coverage",
    description=(
        "Audit PDF coverage across your Zotero library (or one collection): "
        "which items have a downloaded PDF attachment and which are missing "
        "one. Use this to find papers you can still fetch full text for — the "
        "missing list includes each item's DOI so you can pass it to "
        "zotero_add_item's open-access download cascade. "
        "collection_key: optional 8-char key to scope the audit to one "
        "collection; omit to scan the whole library. "
        "limit: max top-level items to scan (default 200). "
        "Attachments, notes, and annotations are skipped as scan targets; an "
        "item counts as covered if it (or any child) is a PDF attachment. "
        "Reports total scanned, covered count, missing count, coverage "
        "percentage, and a capped list (first 50) of missing items with "
        "title, year, key, and DOI. "
        "Example: zotero_library_coverage(collection_key='ABCD1234', "
        "limit=100)."
    ),
)
@with_zotero_api_lock
def library_coverage(
    collection_key: str | None = None,
    limit: int | str | None = 200,
    *,
    ctx: Context,
) -> str:
    """Report PDF-attachment coverage across the library or a collection."""
    try:
        limit = _helpers._normalize_limit(limit, default=200, max_val=2000)
        backend = _library.get_library_backend()

        skip_types = {"attachment", "note", "annotation"}

        ctx.info("Scanning library for PDF coverage...")
        if collection_key:
            items = [
                item for item in (backend.collection_items(collection_key) or [])
                if item.get("data", {}).get("itemType") != "attachment"
            ][:limit]
        else:
            items = backend.list_items("-attachment", limit=limit)

        # One children lookup for the whole scan. This used to be a call per
        # item inside the loop below — up to 2000 round trips for a single
        # coverage report.
        scan_keys = [
            key for item in (items or [])
            if (key := item.get("key") or item.get("data", {}).get("key"))
        ]
        children_by_key = backend.get_children(scan_keys) if scan_keys else {}

        scanned = 0
        with_pdf = 0
        missing: list[dict] = []

        for item in items or []:
            data = item.get("data", {})
            item_type = data.get("itemType")
            # A standalone PDF attachment is a valid scan target even though
            # we excluded attachments at the API level (defensive).
            is_standalone_pdf = item_type == "attachment" and data.get("contentType") == "application/pdf"
            if item_type in skip_types and not is_standalone_pdf:
                continue

            scanned += 1
            if _item_has_pdf(children_by_key, item):
                with_pdf += 1
            else:
                title = data.get("title") or data.get("filename") or "Untitled"
                year = str(data.get("date", ""))[:4]
                missing.append(
                    {
                        "title": title,
                        "year": year,
                        "key": item.get("key", ""),
                        "doi": data.get("DOI", ""),
                    }
                )

        missing_count = len(missing)
        pct = (with_pdf / scanned * 100) if scanned else 0.0

        scope = f"collection {collection_key}" if collection_key else "entire library"
        output = [
            f"# PDF Coverage Report ({scope})",
            "",
            f"- Items scanned: {scanned}",
            f"- With PDF: {with_pdf}",
            f"- Missing PDF: {missing_count}",
            f"- Coverage: {pct:.1f}%",
            "",
        ]

        if missing:
            shown = missing[:50]
            output.append(f"## Items Missing a PDF (showing {len(shown)} of {missing_count})")
            output.append("")
            for i, m in enumerate(shown, 1):
                year = m["year"] if m["year"] else "n.d."
                line = f"{i}. **{m['title']}** ({year}) — key: {m['key']}"
                if m["doi"]:
                    line += f" — DOI: {m['doi']}"
                output.append(line)
            output.append("")
        else:
            output.append("All scanned items have a PDF attachment. ✓")

        return "\n".join(output)

    except Exception as e:
        ctx.error(f"Error computing library coverage: {e}")
        return f"Error computing library coverage: {e}"
