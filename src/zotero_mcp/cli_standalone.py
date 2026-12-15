"""
Standalone CLI for Zotero — direct tool access without an MCP server.

Usage:
    zotero-cli search "Einstein 1905"
    zotero-cli get metadata ITEM_KEY
    zotero-cli get collections
    zotero-cli add doi 10.1234/example -c "Reading List"
    zotero-cli add url https://arxiv.org/abs/2301.00001
    zotero-cli add isbn 9780262046305 -c "_project/books"
    zotero-cli add bibtex --file refs.bib -c topic
    zotero-cli add csl-json --json - -c topic   # reads stdin
    zotero-cli edit ITEM_KEY --title "New Title"
    zotero-cli notes list
    zotero-cli annotations list --item-key ITEM_KEY
    zotero-cli db status
"""

import argparse
import json
import re
import sys
from typing import NoReturn

from zotero_mcp import cli_json as _cli_json

# Reuse environment setup from the original CLI module
from zotero_mcp.cli import (
    _format_chunking_status,
    add_batch_import_arguments,
    add_batch_status_arguments,
    add_update_db_arguments,
    obfuscate_config_for_display,
    run_batch_import,
    run_batch_status,
    run_update_db,
    setup_zotero_environment,
    tolerate_console_encoding,
)

# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

class CLIContext:
    """Drop-in replacement for fastmcp.Context that writes to stderr.

    Errors are held until the command's result is printed (see
    :func:`_flush_errors`): a tool that fails typically logs the raw exception
    and then returns the same failure, explained, and printing both showed
    every failure twice, the unhelpful version first (#744). With --verbose
    they print as they happen.
    """

    def __init__(self, verbose: bool = False):
        self._verbose = verbose
        self._held_errors: list[str] = []

    def info(self, message: str) -> None:
        if self._verbose:
            print(f"[INFO] {message}", file=sys.stderr)

    def warning(self, message: str) -> None:
        print(f"[WARN] {message}", file=sys.stderr)

    def format_hint(self, hint: str, *, cli: str | None = None) -> str:
        return _cli_vocabulary(hint) if cli is None else cli

    def error(self, message: str) -> None:
        if self._verbose:
            print(f"[ERROR] {message}", file=sys.stderr)
        else:
            self._held_errors.append(str(message))

    def flush_errors(self, failure: str | None = None, shown: str | None = None) -> None:
        """Print held errors, leaving out those the output already reports.

        An error is left out when it opens with the same words, up to the
        first colon, as the first line of *failure* ("Error adding by
        BibTeX: [Errno 61] ..." against "Error adding by BibTeX: Zotero is
        not running ..."), or when the result *shown* contains it verbatim.
        """
        held, self._held_errors = self._held_errors, []
        reported = _error_head(failure) if failure else None
        for message in held:
            if reported is not None and _error_head(message) == reported:
                continue
            if shown and message in shown:
                continue
            print(f"[ERROR] {message}", file=sys.stderr)


def _error_head(text: str) -> str:
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first.split(":", 1)[0].strip(" #*>").lower()


# ---------------------------------------------------------------------------
# Lazy tool imports
# ---------------------------------------------------------------------------

def _import_tools():
    """Import tool modules lazily to avoid heavy startup cost."""
    from zotero_mcp import client as _client
    from zotero_mcp.tools import annotations, retrieval, search, write
    return search, retrieval, annotations, write, _client


def _ctx(args) -> CLIContext:
    """The command's context: one per command, so its held errors are
    printed once, by :func:`_flush_errors`."""
    ctx = getattr(args, "_cli_ctx", None)
    if not isinstance(ctx, CLIContext):
        ctx = CLIContext(verbose=getattr(args, "verbose", False))
        try:
            args._cli_ctx = ctx
        except Exception:
            pass
    return ctx


def _flush_errors(args, failure: str | None = None, shown: str | None = None) -> None:
    ctx = getattr(args, "_cli_ctx", None)
    if isinstance(ctx, CLIContext):
        ctx.flush_errors(failure, shown)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _json_mode(args) -> bool:
    return bool(getattr(args, "json_out", False))


def _out(args, command: str, *, data=None, text: str | None = None, failed: bool = False) -> None:
    """Emit one command's result in whichever shape the caller asked for.

    In markdown mode this is `print(text)` and nothing more. In JSON mode the
    command supplies `data` when it has real structure to offer, and only
    `text` when its answer genuinely is a status line -- a write that
    succeeded, a config dump. Wrapping prose as {"text": ...} rather than
    parsing it back into fields keeps the envelope honest: a caller can always
    branch on `ok`, and never has to guess whether a field was extracted
    reliably.
    """
    failed = failed or (data is None and text is not None and _reports_failure(text))
    _flush_errors(args, text if failed else None, text)
    if failed:
        # Most tools return their failures as prose rather than raising. Left
        # alone, that prose became an `ok: true` envelope with exit code 0, so
        # a caller that checked `ok` believed a failed write had worked.
        if _json_mode(args):
            _cli_json.emit_error(command, text.strip(), code="tool_error")
        else:
            print(text, file=sys.stderr)
        sys.exit(1)
    if _json_mode(args):
        _cli_json.emit(command, data if data is not None else {"text": text or ""})
    else:
        print(text if text is not None else "")


_FAILURE_RE = None


def _reports_failure(text: str) -> bool:
    """Whether a tool's prose result is a failure report.

    Tools that fail without raising lead with one of a few fixed phrasings
    ("Error: ...", "Error creating ...", "Failed to ...", "Could not ...",
    "Cannot ...", "Semantic search error: ...", "Collection not found: ...").
    Only the opening words count: a success message may quote
    an error further down, and must stay a success.
    """
    global _FAILURE_RE
    if _FAILURE_RE is None:
        _FAILURE_RE = re.compile(r"^[\s#*>]*(Error\b|Failed to\b|Could not\b|Cannot\b"
                                 r"|Semantic search error\b|Collection not found\b)")
    return bool(_FAILURE_RE.match(text))


# MCP tool names that tool output mentions in its advice, and the command that
# does the same thing here. Advice naming a tool the CLI user cannot call is a
# dead end.
_CLI_EQUIVALENTS = {
    "zotero_semantic_search": "`zotero-cli search --mode semantic`",
    "zotero_search_items": "`zotero-cli search`",
    "zotero_read_pdf_pages": "`zotero-cli read`",
    "zotero_get_pdf_outline": "`zotero-cli outline`",
    "zotero_get_page_layout": "`zotero-cli layout`",
    "zotero_get_item_children": "`zotero-cli get children`",
}


def _cli_vocabulary(text: str) -> str:
    """Translate tool names in an advice fragment written by a tool."""
    for tool_name, command in _CLI_EQUIVALENTS.items():
        if tool_name in text:
            text = text.replace(tool_name, command)
    return text


def _items_for_json(items, detail: str = "summary") -> dict:
    return {
        "count": len(items),
        "items": _cli_json.project_items(items, detail),
    }


_ITEM_KEY_RE = None


def _keys_from_markdown(markdown: str) -> list[str]:
    """Item keys, in order, from a tool's markdown result.

    Every item the codebase renders goes through `utils.format_item_result`
    or `client.format_item_metadata`, and both always write the key on its own
    `**Item Key:** KEY` line; `keys_only` listings write `` - `KEY` | ... ``.
    Reading the keys back out of that is what lets the JSON path reuse the
    tool's own selection logic verbatim -- the search cascade, the semantic
    ranking, the collection scoping -- instead of reimplementing it and
    drifting from what markdown mode returns. The two modes therefore always
    agree on *which* items matched; JSON only changes how they are rendered.
    A detailed children listing writes a third shape, `   - Key: KEY`, and a
    listing for several parents writes a fourth, `  - [KEY] Attachment: ...` (#505).
    """
    global _ITEM_KEY_RE
    if _ITEM_KEY_RE is None:
        import re
        _ITEM_KEY_RE = re.compile(
            r"^\*\*Item Key:\*\*\s*`?([A-Z0-9]{8})`?\s*$"
            r"|^- `([A-Z0-9]{8})`"
            r"|^\s*- Key:\s*([A-Z0-9]{8})\s*$"
            r"|^\s*- \[([A-Z0-9]{8})\] ",
            re.MULTILINE,
        )
    keys: list[str] = []
    seen: set[str] = set()
    for match in _ITEM_KEY_RE.finditer(markdown or ""):
        key = match.group(1) or match.group(2) or match.group(3) or match.group(4)
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _fetch_projected(backend, keys: list[str], detail: str = "summary",
                     *, with_library: bool = False) -> list[dict]:
    """Fetch *keys* and project them, preserving the order they were given in.

    Order carries meaning -- relevance for a search, recency for `get recent`
    -- so it is restored explicitly rather than left to whatever the backend
    returns. Keys the fetch does not return (deleted between the two calls,
    or not visible here) are dropped rather than faked. Batching is the
    backend's business now, so there is no chunk loop left here.

    ``with_library`` adds each record's source library as ``library``
    (``id``, ``type``, ``name``), for results that span libraries; the
    markdown output names it on a ``**Library:**`` line in the same case.
    """
    if not keys:
        return []
    try:
        found = backend.get_items(keys)
    except Exception:
        found = {}
    projected = []
    for key in keys:
        if key not in found:
            continue
        entry = _cli_json.project_item(found[key], detail)
        library = found[key].get("library")
        if with_library and isinstance(library, dict):
            entry["library"] = {
                field: library[field] for field in ("id", "type", "name") if field in library
            }
        projected.append(entry)
    return projected


def _read_backend():
    """The read backend, for the JSON paths that project raw records.

    Structured output reads the same records the markdown formatters read;
    it just skips the formatting. Nothing about *which* records to fetch is
    duplicated -- where a command's selection logic is non-trivial (search
    variants, the semantic cascade), the JSON path calls that same logic and
    projects its result.
    """
    from zotero_mcp import library as _library

    return _library.get_library_backend()


def _all_libraries_backend():
    """A read backend over every library, for `search --all-libraries`.

    The search itself runs across libraries, but `_read_backend` is scoped
    to the active one, so fetching the matched keys through it dropped every
    hit from another library and JSON reported fewer items than markdown.
    Global search needs the SQLite backend, so without a readable database
    this falls back to `_read_backend`, whose scope matches the error or
    empty result the search will already have returned.

    Item keys are unique only within a library, so two libraries holding the
    same key would collapse to one record here; `_keys_from_markdown` already
    collapses them the same way.
    """
    from zotero_mcp import library as _library

    reader = _library._sqlite_reader()
    if reader is None:
        return _read_backend()
    return _library.SqliteBackend(reader, None)


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def cmd_config(args):
    import os
    setup_zotero_environment()
    config = {
        k: v for k, v in os.environ.items()
        if k.startswith("ZOTERO_") or k in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
    }
    if not getattr(args, "show_secrets", False):
        config = obfuscate_config_for_display(config)
    if getattr(args, "json_out", False):
        _cli_json.emit("config", {"settings": dict(sorted(config.items()))})
        return
    print("=== Zotero Configuration ===")
    for k, v in sorted(config.items()):
        print(f"  {k}={v}")


def _json_flag(args, command: str, flag: str, raw):
    """A flag's JSON value, or a usage error naming the flag.

    Called before the tools are imported: a typo in the JSON should not cost
    the third of a second that takes, and it is the caller's mistake, so it
    is reported like every other usage error (:func:`_fail`).
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        _fail(args, command, f"invalid JSON in {flag}: {e}", "bad_json")


def cmd_search(args):
    conditions = filters = None
    if args.mode == "advanced":
        if not args.conditions:
            _fail(args, "search", "--mode advanced needs --conditions (a JSON list)", "bad_args")
        conditions = _json_flag(args, "search", "--conditions", args.conditions)
    elif args.mode == "semantic" and getattr(args, "filters", None):
        filters = _json_flag(args, "search", "--filters", args.filters)

    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    if args.mode == "tag":
        result = search_mod.search_by_tag(
            tag=_split_tags(args.query), limit=args.limit,
            collection_key=getattr(args, "collection", None), ctx=ctx,
        )
    elif args.mode == "citekey":
        result = search_mod.search_by_citation_key(citekey=args.query, ctx=ctx)
    elif args.mode == "advanced":
        result = search_mod.advanced_search(
            conditions=conditions, join_mode=args.join_mode,
            sort_by=args.sort_by, sort_direction=args.sort_direction,
            limit=args.limit,
            search_all_libraries=getattr(args, "all_libraries", False), ctx=ctx,
        )
    elif args.mode == "semantic":
        result = search_mod.semantic_search(
            query=args.query, limit=args.limit, filters=filters,
            search_all_libraries=getattr(args, "all_libraries", False),
            level=getattr(args, "level", None), ctx=ctx,
        )
    elif args.mode == "notes":
        result = annotations.search_notes(query=args.query, limit=args.limit, ctx=ctx)
    else:
        result = search_mod.search_items(
            query=args.query, qmode=args.qmode, limit=args.limit,
            collection_key=getattr(args, "collection", None),
            search_all_libraries=getattr(args, "all_libraries", False), ctx=ctx,
        )

    if _reports_failure(result):
        _out(args, "search", text=result)

    if _json_mode(args):
        keys = _keys_from_markdown(result)
        all_libraries = getattr(args, "all_libraries", False)
        backend = _all_libraries_backend() if all_libraries else _read_backend()
        items = _fetch_projected(backend, keys,
                                 getattr(args, "detail", "summary"),
                                 with_library=all_libraries)
        _out(args, "search", data={
            "query": args.query, "mode": args.mode,
            "count": len(items), "items": items,
        })
        return
    print(result)


def cmd_get(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)
    sub = args.subcommand

    json_mode = _json_mode(args)

    if sub == "metadata":
        # For a single item, use the metadata tool's structured Zotero record.
        fmt = "json" if (json_mode and args.output_format == "markdown") else args.output_format
        result = retrieval.get_item_metadata(
            item_key=args.item_key, include_abstract=not args.no_abstract,
            format=fmt, ctx=ctx,
        )
        if json_mode:
            try:
                _cli_json.emit("get metadata", json.loads(result))
            except ValueError:
                _out(args, "get metadata", text=result)
            return
        print(result)
    elif sub == "fulltext":
        result = retrieval.get_item_fulltext(item_key=args.item_key, ctx=ctx)
        # A failure leads with "Error"; a success leads with the item's
        # metadata heading ("# Error-correcting codes" is a fine title). Only
        # structured data skips _out's failure check, so a failure must not
        # be wrapped as data.
        failed = result.startswith("Error")
        data = None
        if json_mode and not failed:
            data = {"item_key": args.item_key, "text": result, "chars": len(result)}
            # The TRUNCATED heading is prose; scripts reading data.chars need it as fields.
            m = re.search(r"\(pages 1-(\d+) of (\d+) — TRUNCATED\)", result)
            data["truncated"] = bool(m)
            if m:
                data["pages_read"], data["page_count"] = int(m.group(1)), int(m.group(2))
        _out(args, "get fulltext", data=data, text=result)
    elif sub == "bibtex":
        result = retrieval.get_item_metadata(item_key=args.item_key, format="bibtex", ctx=ctx)
        _out(args, "get bibtex",
             data={"item_key": args.item_key, "bibtex": result} if json_mode else None,
             text=result)
    elif sub == "collections":
        if json_mode:
            cols = _read_backend().list_collections()[:args.limit]
            _cli_json.emit("get collections", {
                "count": len(cols),
                "collections": [_cli_json.project_collection(c) for c in cols],
            })
            return
        _out(args, "get collections", text=retrieval.get_collections(limit=args.limit, ctx=ctx))
    elif sub == "collection-items":
        result = retrieval.get_collection_items(
            collection_key=args.collection_key, detail=args.detail, limit=args.limit,
            offset=getattr(args, "offset", 0), ctx=ctx,
        )
        # A key that names no collection in the active library, or a failed
        # lookup, has to fail -- otherwise it reads as an empty collection
        # (#606).
        if _reports_failure(result) or result.startswith("Collection not found"):
            code = "not_found" if result.startswith("Collection not found") else "tool_error"
            if json_mode:
                _cli_json.emit_error("get collection-items", result.strip(), code=code)
            else:
                print(result, file=sys.stderr)
            sys.exit(1)
        if json_mode:
            keys = _keys_from_markdown(result)
            _cli_json.emit("get collection-items", {
                "collection_key": args.collection_key,
                "offset": getattr(args, "offset", 0),
                "count": len(keys),
                "items": _fetch_projected(_read_backend(), keys, args.detail),
            })
            return
        print(result)
    elif sub == "children":
        # One tool now handles both arities; --item-keys and --item-key are
        # kept as distinct CLI flags for backwards compatibility.
        keys = getattr(args, "item_keys", None) or args.item_key
        result = retrieval.get_item_children(item_key=keys, ctx=ctx)
        if json_mode:
            child_keys = _keys_from_markdown(result)
            _cli_json.emit("get children", {
                "item_key": keys,
                "count": len(child_keys),
                "items": _fetch_projected(_read_backend(), child_keys, "summary"),
            })
            return
        print(result)
    elif sub == "tags":
        if json_mode:
            tags = _read_backend().list_tags(limit=args.limit)
            _cli_json.emit("get tags", {
                "count": len(tags),
                "tags": [_cli_json.project_tag(t) for t in tags],
            })
            return
        _out(args, "get tags", text=retrieval.get_tags(limit=args.limit, ctx=ctx))
    elif sub == "recent":
        result = retrieval.get_recent(
            limit=args.limit, collection_key=getattr(args, "collection", None), ctx=ctx,
        )
        if json_mode:
            keys = _keys_from_markdown(result)
            _cli_json.emit("get recent", {
                "count": len(keys),
                "items": _fetch_projected(_read_backend(), keys, "summary"),
            })
            return
        print(result)
    elif sub == "libraries":
        _out(args, "get libraries", text=retrieval.list_libraries(ctx=ctx))
    elif sub == "feeds":
        _out(args, "get feeds", text=retrieval.list_feeds(ctx=ctx))
    elif sub == "feed-items":
        _out(args, "get feed-items",
             text=retrieval.get_feed_items(
                 library_id=args.library_id, limit=args.limit, ctx=ctx))
    else:
        if json_mode:
            _cli_json.emit_error("get", f"Unknown 'get' subcommand: {sub}",
                                 code="unknown_subcommand")
        else:
            print(f"Unknown 'get' subcommand: {sub}", file=sys.stderr)
        sys.exit(1)


def cmd_annotations(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    json_mode = _json_mode(args)

    if args.subcommand == "list":
        # The tool already speaks JSON here, so --json just selects it and
        # wraps the result in the envelope every other command uses.
        positions = getattr(args, "positions", False)
        fmt = "json" if ((json_mode or positions) and args.format == "markdown") else args.format
        result = annotations.list_annotations(
            item_key=getattr(args, "item_key", None),
            use_pdf_extraction=args.pdf_extraction,
            limit=args.limit, format=fmt, positions=positions, ctx=ctx,
        )
        if json_mode:
            try:
                _cli_json.emit("annotations list", json.loads(result))
            except ValueError:
                _out(args, "annotations list", text=result)
            return
        print(result)
    elif args.subcommand == "create":
        if str(getattr(args, "rect", None) or "").strip().lower() == "auto":
            _create_auto_box(args, annotations, ctx)
            return
        if getattr(args, "near", None):
            raise _cli_json.CliError("--near goes with --rect auto", code="bad_rect")
        text = annotations.create_annotation(
            attachment_key=args.attachment_key, page=args.page,
            text=getattr(args, "text", None),
            rect=_parse_rect(getattr(args, "rect", None)),
            note=_parse_rect(getattr(args, "note", None), size=2, flag="--note"),
            underline=getattr(args, "underline", False),
            comment=getattr(args, "comment", None),
            color=_resolve_color(args.color),
            tags=_split_tags(getattr(args, "tags", None)), ctx=ctx,
        )
        if getattr(args, "open", False) and not _reports_failure(text):
            import re
            match = re.search(r"\*\*Annotation Key:\*\* (\w+)", text)
            _launch_url(_reader_url(args.attachment_key, page=args.page,
                                    annotation_key=match and match.group(1)))
        _out(args, "annotations create", text=text)
    elif args.subcommand == "batch":
        _annotations_batch(args, annotations, ctx)
    elif args.subcommand == "update":
        _out(args, "annotations update", text=annotations.change_annotation(
            annotation_key=args.annotation_key, text=getattr(args, "text", None),
            comment=getattr(args, "comment", None),
            color=_resolve_color(getattr(args, "color", None)),
            add_tags=_split_tags(getattr(args, "add_tags", None)),
            remove_tags=_split_tags(getattr(args, "remove_tags", None)),
            rect=_parse_rect(getattr(args, "rect", None)),
            page=getattr(args, "page", None), ctx=ctx,
        ))
    elif args.subcommand == "preview":
        _annotations_preview(args, annotations, ctx)
    elif args.subcommand == "delete":
        _out(args, "annotations delete", text=annotations.delete_annotation(
            annotation_key=args.annotation_key, ctx=ctx,
        ))
    else:
        if json_mode:
            _cli_json.emit_error("annotations",
                                 f"Unknown 'annotations' subcommand: {args.subcommand}",
                                 code="unknown_subcommand")
        else:
            print(f"Unknown 'annotations' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


def _create_auto_box(args, annotations, ctx) -> None:
    """`annotations create --rect auto`: fit a box to the nearest figure or panel."""
    if getattr(args, "text", None) or getattr(args, "note", None):
        raise _cli_json.CliError("--rect auto cannot go with --text or --note", code="bad_rect")
    spec = {"page": args.page, "rect": "auto", "near": _parse_rect(getattr(args, "near", None), flag="--near"),
            "comment": getattr(args, "comment", None), "color": _resolve_color(args.color),
            "tags": _split_tags(getattr(args, "tags", None))}
    (result,) = annotations.create_annotations(args.attachment_key, [spec], ctx=ctx)
    if not result["ok"]:
        _out(args, "annotations create", text=result["error"])
        return
    auto = result["auto"]
    x, y, w, h = auto["rect"]
    text = "\n".join([
        "Successfully created area annotation", "",
        f"**Annotation Key:** {result['annotation_key']}",
        f"**Page:** {result['page_label']}",
        f"**Rect (normalized):** x={x:.4f}, y={y:.4f}, width={w:.4f}, height={h:.4f}",
        f"**Fitted to:** {auto['source']}, {auto['confidence']} confidence"
        + (f" ({auto['note']})" if auto["note"] else ""),
    ])
    if getattr(args, "open", False):
        _launch_url(_reader_url(args.attachment_key, page=args.page, annotation_key=result["annotation_key"]))
    _out(args, "annotations create", text=text)


def _annotations_preview(args, annotations, ctx) -> None:
    """`annotations preview`: stored annotations drawn on page images."""
    import os
    import tempfile

    if not 0.2 <= args.scale <= 6:
        raise _cli_json.CliError(f"--scale must be between 0.2 and 6, got {args.scale}", code="bad_scale")
    out_dir = args.out or tempfile.mkdtemp(prefix="zotero_preview_")
    images, error = annotations.preview_annotations(
        args.attachment_key, _parse_pages(args.pages), out_dir, args.scale, ctx=ctx)
    if error:
        _out(args, "annotations preview", text=error)
        return
    if _json_mode(args):
        _cli_json.emit("annotations preview", {
            "attachment_key": args.attachment_key, "out": os.path.abspath(out_dir),
            "images": [{k: v for k, v in image.items() if k != "boxes"} for image in images]})
        return
    for image in images:
        print(f"p{image['page']}: {image['path']} ({image['annotations']} annotation(s), "
              f"{image['width']}x{image['height']})")


def _read_annotation_specs(source: str) -> list[dict]:
    """Annotation specs from a file or stdin: JSON Lines, or one JSON array."""
    if source == "-":
        raw = sys.stdin.read()
    else:
        try:
            with open(source, encoding="utf-8") as handle:
                raw = handle.read()
        except OSError as exc:
            raise _cli_json.CliError(f"Cannot read {source}: {exc}", code="bad_file") from exc

    stripped = raw.strip()
    if not stripped:
        raise _cli_json.CliError("No annotations given", code="empty_batch")

    if stripped.startswith("["):
        try:
            specs = json.loads(stripped)
        except ValueError as exc:
            raise _cli_json.CliError(f"Invalid JSON array: {exc}", code="bad_json") from exc
    else:
        specs = []
        for line_no, line in enumerate(stripped.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                specs.append(json.loads(line))
            except ValueError as exc:
                raise _cli_json.CliError(f"Line {line_no} is not valid JSON: {exc}",
                                         code="bad_json") from exc

    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        raise _cli_json.CliError("Each annotation must be a JSON object", code="bad_json")
    return specs


def _auto_note(result: dict) -> str:
    """What `rect: auto` chose for one batch row, so a fallback to the hint is never silent."""
    auto = result.get("auto")
    if not auto:
        return ""
    x, y, w, h = auto["rect"]
    note = f"; {auto['note']}" if auto["note"] else ""
    return f" (auto: {auto['source']}, {auto['confidence']}: {x:.4f},{y:.4f},{w:.4f},{h:.4f}{note})"


def _annotations_batch(args, annotations, ctx) -> None:
    """`annotations batch`: create (or with --dry-run, locate) many annotations.

    Specs are grouped by attachment, and each group is one call: the PDF is
    fetched once and the annotations are written together. Every spec is
    attempted even when others fail, each outcome is listed so a caller can
    retry just the failures, and the exit code is 1 when any spec failed.
    """
    import time

    render_dir = getattr(args, "render", None)
    existing = getattr(args, "on_existing", None)
    if render_dir and not args.dry_run:
        raise _cli_json.CliError(
            "--render draws the planned annotations, so it needs --dry-run; "
            "to see what is already written, use `annotations preview`", code="bad_render")
    specs = _read_annotation_specs(args.file)
    started = time.monotonic()

    groups: dict[str, list[int]] = {}
    for position, spec in enumerate(specs):
        groups.setdefault(spec.get("attachment_key") or args.attachment_key, []).append(position)
        for key, size in (("rect", 4), ("note", 2), ("near", 4)):
            if spec.get(key) is not None:
                try:
                    spec[key] = _parse_rect(spec[key], size=size, flag=key)
                except _cli_json.CliError:
                    pass  # left as given; the tool reports the malformed value for this spec
        if spec.get("color"):
            spec["color"] = _resolve_color(spec["color"])

    results: list[dict] = [{}] * len(specs)
    for attachment_key, positions in groups.items():
        outcomes = annotations.create_annotations(
            attachment_key, [specs[p] for p in positions], ctx=ctx,
            dry_run=args.dry_run, allow_epub=True, render_dir=render_dir,
            **({"existing": existing} if existing else {}),
        )
        for position, outcome in zip(positions, outcomes):
            results[position] = {**outcome, "index": position + 1}
            if not outcome["ok"]:
                results[position]["error"] = outcome["error"].strip()

    failed = [r for r in results if not r["ok"]]
    skipped = [r for r in results if r.get("skipped")]
    seconds = round(time.monotonic() - started, 2)

    if _json_mode(args):
        _cli_json.emit("annotations batch", {
            "dry_run": bool(args.dry_run),
            "succeeded": len(results) - len(failed),
            "skipped": len(skipped),
            "failed": len(failed),
            "seconds": seconds,
            "results": results,
        })
    else:
        # One cause for every row (a PDF that cannot be fetched) is said once.
        causes = {r["error"] for r in failed}
        collapsed = len(failed) == len(results) > 1 and len(causes) == 1
        if collapsed:
            first = next(iter(causes)).strip().splitlines()[0]
            print(f"FAIL  all {len(results)} entries: {first}")
            if "client configured" in first or "Could not download" in first:
                print("      The PDF could not be fetched. Start Zotero (with 'Allow other applications "
                      "on this computer to communicate with Zotero' on), or set ZOTERO_LOCAL=true so "
                      "the file is read from disk.")
        # A broken text layer fails every highlight on its page the same way.
        unreadable: dict[str, list[str]] = {}
        for r in [] if collapsed else failed:
            if r.get("unreadable_text"):
                unreadable.setdefault(r["error"], []).append(f"#{r['index']}")
        for error, rows in unreadable.items():
            print(f"FAIL  {', '.join(rows)}: {error}")
        for r in [] if collapsed else results:
            where = f"#{r['index']} p{r['page']}"
            if r.get("unreadable_text"):
                continue
            if r.get("skipped"):
                print(f"skip  {where} already there as {r['annotation_key']}")
                continue
            if not r["ok"]:
                print(f"FAIL  {where}: {r['error']}")
                continue
            replaced = f" (replaces {', '.join(r['replaced'])})" if r.get("replaced") else ""
            if args.dry_run and r["type"] in ("highlight", "underline"):
                found = r.get("page_found") or r.get("chapter_found")
                moved = f" (found on p{found})" if found not in (None, r["page"]) else ""
                print(f"ok    {where}{moved}: {r.get('matched_text', '')[:120]}{replaced}")
            elif args.dry_run:
                print(f"ok    {where} area{_auto_note(r)}{replaced}")
            else:
                print(f"ok    {where} {r['type']} {r['annotation_key']}{_auto_note(r)}{replaced}")
            if r.get("warning"):
                print(f"WARN  {where}: {r['warning']}")
        verb = "Located" if args.dry_run else "Created"
        done = len(results) - len(failed) - len(skipped)
        warned = [r for r in results if r.get("warning")]
        print(f"\n{verb} {done}/{len(results)} in {seconds}s"
              + (f"; {len(skipped)} already there" if skipped else "")
              + (f"; {len(failed)} failed" if failed else "")
              + (f"; {len(warned)} old annotation(s) not deleted, see WARN" if warned else ""))
        for path in sorted({r["rendered"] for r in results if r.get("rendered")}):
            print(f"rendered: {path}")

    if failed:
        sys.exit(1)


def cmd_layout(args):
    """Figure and table boxes on one or more pages of a PDF attachment."""
    setup_zotero_environment()
    _s, _r, annotations, _w, _c = _import_tools()
    pages = _parse_pages(args.pages)
    layouts, filename, error = annotations.detect_layouts(
        args.attachment_key, pages, panels=getattr(args, "panels", False), ctx=_ctx(args))
    if error:
        _out(args, "layout", text=error)
        return

    if _json_mode(args):
        regions = []
        for layout in layouts:
            for region in layout["regions"]:
                x, y, w, h = region["bbox"]
                regions.append({
                    "page": layout["page"],
                    "bbox": region["bbox"],
                    "source": region["source"],
                    "caption_label": region["caption_label"],
                    "caption_text": region["caption_text"],
                    "confidence": region["confidence"],
                    "rect_arg": f"{x:.4f},{y:.4f},{w:.4f},{h:.4f}",
                })
        warnings = [f"p{layout['page']}: {w}" for layout in layouts for w in layout.get("warnings", [])]
        _cli_json.emit("layout", {"attachment_key": args.attachment_key, "filename": filename,
                                  "pages_scanned": [layout["page"] for layout in layouts],
                                  "regions": regions, "warnings": warnings})
        return

    with_regions = [layout for layout in layouts if layout["regions"]]
    if not with_regions:
        print(f"No figure/table regions detected on the {len(layouts)} page(s) scanned.")
        return
    for layout in with_regions:
        # One paste-ready example is enough; repeating it per page buries the tables.
        style = "cli" if layout is with_regions[-1] else "none"
        print(annotations._format_page_layout(layout, args.attachment_key, layout["page"],
                                              filename, hint_style=style))
        print()


def cmd_notes(args):
    new_note_text = None
    if args.subcommand == "create":
        new_note_text = sys.stdin.read() if args.text == "-" else (args.text or "")
        if not new_note_text:
            _fail(args, "notes create",
                  "provide note text via --text TEXT or --text - (reads stdin)", "bad_args")

    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    json_mode = _json_mode(args)

    if args.subcommand == "list":
        result = annotations.get_notes(
            item_key=getattr(args, "item_key", None), limit=args.limit,
            truncate=not args.full, raw_html=args.raw_html, ctx=ctx,
        )
        if json_mode:
            # get_notes writes each note's key as `**Key:** KEY`, not the
            # `**Item Key:**` line _keys_from_markdown reads, so that found
            # nothing and every `--json notes list` came back empty.
            import re
            keys = list(dict.fromkeys(
                re.findall(r"^\*\*Key:\*\*\s*`?([A-Z0-9]{8})`?\s*$", result, re.MULTILINE)
            ))
            fetched = _read_backend().get_items(keys)
            notes = []
            for key in keys:
                try:
                    notes.append(_cli_json.project_note(fetched[key]))
                except Exception:
                    continue
            _cli_json.emit("notes list", {"count": len(notes), "notes": notes})
            return
        print(result)
    elif args.subcommand == "create":
        tags = _split_tags(args.tags) or []
        _out(args, "notes create", text=annotations.create_note(
            item_key=args.item_key, note_title=args.title or "CLI Note",
            note_text=new_note_text, tags=tags, ctx=ctx,
        ))
    elif args.subcommand == "update":
        note_text = sys.stdin.read() if args.text == "-" else args.text
        _out(args, "notes update", text=annotations.update_note(item_key=args.item_key, note_text=note_text,
                                                                append=getattr(args, "append", False), ctx=ctx))
    elif args.subcommand == "delete":
        _out(args, "notes delete", text=annotations.delete_note(item_key=args.item_key, ctx=ctx))
    else:
        print(f"Unknown 'notes' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


def _collect_collection_specs(args) -> list | None:
    """Merge --collections (comma-split) with repeatable -c/--collection.

    Each -c value is ONE spec, never comma-split — so names containing
    commas work. Returns None when neither flag was given.
    """
    specs = []
    if getattr(args, "collections", None):
        specs.extend(s.strip() for s in args.collections.split(",") if s.strip())
    for spec in getattr(args, "collection", None) or []:
        if spec.strip():
            specs.append(spec.strip())
    return specs or None


_ADDED_KEY_RE = re.compile(r"Item key: `([^`]+)`")


def _attachable(path: str) -> str | None:
    """``path`` made absolute, or None when attach_file would refuse it.

    Checked before the item is added, so a predictable attach failure never
    leaves an item without its file.
    """
    import os

    path = os.path.abspath(os.path.expanduser(path))
    return None if os.path.islink(path) or not os.path.isfile(path) else path


def _attach_to_added(write_mod, added: str, path: str, if_exists: str, ctx) -> str:
    """Attach a local file to the item an `add` just reported, in the same call.

    Returns the add's text with the attach result under it. A failure comes
    back starting with "Error", so it is reported as one, even though the item
    itself was added. ``--if-exists skip`` leaves an existing item untouched,
    its attachments included.
    """
    match = _ADDED_KEY_RE.search(added)
    if not match:
        return added  # the add failed or named no item; its own message says why
    if if_exists == "skip" and added.startswith("Already in library"):
        return f"{added}\n\nFile not attached (--if-exists skip)."
    attached = write_mod.attach_file(item_key=match.group(1), file_path=path, ctx=ctx)
    if _reports_failure(attached):
        return f"Error: the item was added ({match.group(1)}) but its file was not attached.\n\n{attached}"
    return f"{added}\n\n{attached}"


def _add_folder(args, write_mod, collections, tags, if_exists, create_missing, ctx) -> None:
    """`add folder`: add and attach every PDF in a folder, by the DOI found in each."""
    import os

    from zotero_mcp.pdf_utils import doi_from_pdf

    folder = os.path.abspath(os.path.expanduser(args.folder))
    if not os.path.isdir(folder):
        raise _cli_json.CliError(f"Not a folder: {folder}", code="bad_folder")
    files = sorted(name for name in os.listdir(folder) if name.lower().endswith(".pdf"))
    if not files:
        raise _cli_json.CliError(f"No PDF files in {folder}", code="empty_folder")

    rows = []
    for name in files:
        path = _attachable(os.path.join(folder, name))
        row = {"file": name, "doi": None, "status": "", "item_key": None}
        rows.append(row)
        if path is None:
            row["status"] = "unresolved: not a regular file (symlinks are not followed)"
            continue
        try:
            row["doi"], found = doi_from_pdf(path)
        except Exception as exc:
            row["status"] = f"unresolved: could not read the PDF ({exc})"
            continue
        if not row["doi"]:
            row["status"] = f"unresolved: {found}"
        elif args.dry_run:
            row["status"] = f"would add ({found})"
        else:
            added = write_mod.add_by_doi(
                doi=row["doi"], collections=collections, tags=tags, attach_mode="none",
                if_exists=if_exists, create_missing_collections=create_missing,
                page_check="thin_only", ctx=ctx)
            match = _ADDED_KEY_RE.search(added)
            if not match:
                row["status"] = "failed: " + added.strip().splitlines()[0]
                continue
            row["item_key"] = match.group(1)
            if if_exists == "skip" and added.startswith("Already in library"):
                row["status"] = f"already in the library, left untouched ({found})"
                continue
            attached = write_mod.attach_file(item_key=row["item_key"], file_path=path, ctx=ctx)
            if _reports_failure(attached):
                row["status"] = "added, not attached: " + attached.strip().splitlines()[0]
            else:
                row["status"] = (
                    ("already in the library, " if added.startswith("Already in library") else "added, ")
                    + ("file already attached" if "already" in attached.lower() else "file attached")
                    + f" ({found})")

    unresolved = [r for r in rows if r["status"].startswith(("unresolved", "failed", "added, not"))]
    if _json_mode(args):
        _cli_json.emit("add folder", {"folder": folder, "dry_run": bool(args.dry_run), "files": rows,
                                      "unresolved": len(unresolved)})
    else:
        width = max(len(r["file"]) for r in rows)
        for r in rows:
            print(f"{r['file']:<{width}}  {(r['doi'] or '-'):<32}  {r['status']}")
        print(f"\n{len(rows) - len(unresolved)}/{len(rows)} resolved"
              + (f"; {len(unresolved)} need attention: add those by hand with "
                 "`zotero-cli add doi DOI --attach-file PATH`" if unresolved else ""))
    if unresolved:
        sys.exit(1)


def cmd_add(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)
    tags = _split_tags(args.tags)
    collections = _collect_collection_specs(args)
    if_exists = getattr(args, "if_exists", "file")
    create_missing = getattr(args, "create_collections", False)

    if args.subcommand == "doi":
        attach_file = getattr(args, "attach_file", None)
        if attach_file and _attachable(attach_file) is None:
            raise _cli_json.CliError(f"--attach-file: not a regular file (symlinks are not followed): "
                                     f"{attach_file}", code="bad_file")
        text = write_mod.add_by_doi(
            doi=args.doi, collections=collections, tags=tags,
            # A file in hand is the attachment; fetching an open-access copy too would make two.
            attach_mode=args.attach_mode or ("none" if attach_file else "auto"), if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        )
        if attach_file:
            text = _attach_to_added(write_mod, text, _attachable(attach_file), if_exists, ctx)
        _out(args, "add doi", text=text)
    elif args.subcommand == "folder":
        _add_folder(args, write_mod, collections, tags, if_exists, create_missing, ctx)
    elif args.subcommand == "url":
        _out(args, "add url", text=write_mod.add_by_url(
            url=args.url, collections=collections, tags=tags,
            attach_mode=args.attach_mode, if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        ))
    elif args.subcommand == "file":
        _out(args, "add file", text=write_mod.add_from_file(
            file_path=args.filepath, title=getattr(args, "title", None),
            item_type=getattr(args, "item_type", "document"),
            collections=collections, tags=tags, if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        ))
    elif args.subcommand == "isbn":
        _out(args, "add isbn", text=write_mod.add_by_isbn(
            isbn=args.isbn, collections=collections, tags=tags,
            if_exists=if_exists, create_missing_collections=create_missing,
            ctx=ctx,
        ))
    elif args.subcommand == "pmid":
        _out(args, "add pmid", text=write_mod.add_by_pmid(
            pmid=args.pmid, collections=collections, tags=tags,
            attach_mode=args.attach_mode, if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        ))
    elif args.subcommand == "bibtex":
        bibtex = sys.stdin.read() if args.bibtex == "-" else args.bibtex
        _out(args, "add bibtex", text=write_mod.add_by_bibtex(
            bibtex=bibtex, file_path=getattr(args, "file", None),
            collections=collections, tags=tags,
            attach_mode=args.attach_mode, if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        ))
    elif args.subcommand == "csl-json":
        csl_json = sys.stdin.read() if args.json == "-" else args.json
        _out(args, "add csl-json", text=write_mod.add_by_csl_json(
            csl_json=csl_json, file_path=getattr(args, "file", None),
            collections=collections, tags=tags,
            attach_mode=args.attach_mode, if_exists=if_exists,
            create_missing_collections=create_missing, ctx=ctx,
        ))
    else:
        print(f"Unknown 'add' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


def cmd_collections(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    if args.subcommand == "create":
        _out(args, "collections create", text=write_mod.create_collection(
            name=args.name, parent_collection=getattr(args, "parent", None), ctx=ctx,
        ))
    elif args.subcommand == "update":
        _out(args, "collections update", text=write_mod.update_collection(
            collection_key=args.collection_key, name=args.name,
            parent_collection=args.parent, to_top_level=args.top_level, ctx=ctx,
        ))
    elif args.subcommand == "search":
        _out(args, "collections search", text=write_mod.search_collections(query=args.query, ctx=ctx))
    elif args.subcommand == "manage":
        _out(args, "collections manage", text=write_mod.manage_collections(
            item_keys=args.item_keys.split(","),
            add_to=args.add_to.split(",") if args.add_to else None,
            remove_from=args.remove_from.split(",") if args.remove_from else None,
            ctx=ctx,
        ))
    else:
        print(f"Unknown 'collections' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


def _field_assignment(value: str) -> tuple[str, str]:
    """Parse one metadata assignment, preserving empty values and '=' in text."""
    name, separator, text = value.partition("=")
    if not separator or not name.strip():
        raise argparse.ArgumentTypeError("expected NAME=VALUE with a nonempty field name")
    return name.strip(), text


def cmd_edit(args):
    """Edit metadata fields of an existing Zotero item."""
    creators = _json_flag(args, "edit", "--creators", args.creators) if args.creators else None

    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    # Flat metadata flags all travel in one `fields` mapping now; only the
    # params with delta semantics stay top-level.
    flat_fields = {
        "title": args.title,
        "date": args.date,
        "publication_title": args.publication_title,
        "abstract": args.abstract,
        "doi": args.doi,
        "url": args.url,
        "extra": args.extra,
        "volume": args.volume,
        "issue": args.issue,
        "pages": args.pages,
        "publisher": args.publisher,
        "issn": args.issn,
        "language": args.language,
        "short_title": args.short_title,
        "edition": args.edition,
        "isbn": args.isbn,
        "book_title": args.book_title,
    }
    fields = {k: v for k, v in flat_fields.items() if v is not None}
    # Keep the writer's schema validation and base-field resolution in one
    # place. Explicit generic assignments take precedence over named flags.
    fields.update(getattr(args, "field", None) or [])

    _out(args, "edit", text=write_mod.update_item(
        item_key=args.item_key,
        fields=fields or None,
        creators=creators,
        tags=_split_tags(args.tags),
        add_tags=_split_tags(args.add_tags),
        remove_tags=_split_tags(args.remove_tags),
        collections=args.collections.split(",") if args.collections else None,
        collection_names=args.collection_names.split(",") if args.collection_names else None,
        ctx=ctx,
    ))


def cmd_duplicates(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    if args.subcommand == "find":
        _out(args, "duplicates find", text=write_mod.find_duplicates(
            method=args.method, collection_key=getattr(args, "collection", None),
            limit=args.limit, ctx=ctx,
        ))
    elif args.subcommand == "merge":
        _out(args, "duplicates merge", text=write_mod.merge_duplicates(
            keeper_key=args.keeper_key,
            duplicate_keys=args.duplicate_keys.split(","),
            confirm=not args.dry_run, ctx=ctx,
        ))
    else:
        print(f"Unknown 'duplicates' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


def cmd_db(args):
    """Manage the semantic search database."""
    # Shared with `zotero-mcp update-db` / `batch-status` / `batch-import`,
    # so the batch provider and every update flag behave the same here.
    runner = {
        "update": run_update_db,
        "batch-status": run_batch_status,
        "batch-import": run_batch_import,
    }.get(args.subcommand)
    if runner is not None:
        runner(args)
        return

    from pathlib import Path
    setup_zotero_environment()
    from zotero_mcp.semantic_search import create_semantic_search

    config_path_arg = getattr(args, "config_path", None)
    config_path = (
        Path(config_path_arg) if config_path_arg
        else Path.home() / ".config" / "zotero-mcp" / "config.json"
    )

    if args.subcommand == "status":
        search = create_semantic_search(str(config_path))
        status = search.get_database_status()
        ci = status.get("collection_info", {})
        uc = status.get("update_config", {})
        bc = status.get("openai_batch", {})
        print("=== Semantic Search Database Status ===")
        print(f"Collection: {ci.get('name', 'Unknown')}")
        print(f"Document count: {ci.get('count', 0)}")
        print(f"  Article-level records: {ci.get('article_records', 0)}")
        print(f"  Passage-level records: {ci.get('passage_records', 0)}")
        from zotero_mcp.chroma_client import legacy_status_note, level_status_rows

        for label, value in level_status_rows(ci):
            print(f"  {label}: {value}")
        print(f"Embedding model: {ci.get('embedding_model', 'Unknown')}")
        print(f"Database path: {ci.get('persist_directory', 'Unknown')}")
        if ci.get("migration"):
            from zotero_mcp.index_migration import status_note
            from zotero_mcp.utils import is_local_mode

            print("\nIndex migration:")
            for line in status_note(ci["migration"], "zotero-cli db update", local_mode=is_local_mode()):
                print(f"  {line}")
        if legacy_lines := legacy_status_note(ci, uc):
            print("\nLegacy records:")
            for line in legacy_lines:
                print(f"  {line}")
        print("\nUpdate configuration:")
        print(f"- Auto update: {uc.get('auto_update', False)}")
        print(f"- Frequency: {uc.get('update_frequency', 'manual')}")
        print(f"- Last update: {uc.get('last_update', 'Never')}")
        print(f"- Should update: {status.get('should_update', False)}")
        print(f"- OpenAI Batch API: {'active' if bc.get('active') else 'inactive'}")
        print(f"- Passage chunking: {_format_chunking_status(status)}")
        if ci.get("unreadable"):
            from zotero_mcp.chroma_client import unreadable_index_message

            print(f"\nError: {unreadable_index_message(ci, uc.get('last_update'))}")
            # The status above is still worth printing, but a script asking
            # "is the index usable" must not read exit 0.
            sys.exit(1)
        elif ci.get("error"):
            print(f"\nError: {ci['error']}")
            sys.exit(1)

    elif args.subcommand == "inspect":
        from zotero_mcp.index_inspect import inspect_index

        inspect_index(
            create_semantic_search(str(config_path)),
            stats=args.stats,
            limit=args.limit,
            filter_text=args.filter_text,
            show_documents=args.show_documents,
        )
    else:
        print(f"Unknown 'db' subcommand: {args.subcommand}", file=sys.stderr)
        sys.exit(1)


_SWITCH_IS_PER_PROCESS = (
    "This only lasts for this zotero-cli command: each command runs in a new "
    "process, so the next one is back on the default library. To target this "
    "library in later commands, set "
    "`ZOTERO_LIBRARY_ID={library_id} ZOTERO_LIBRARY_TYPE={library_type}`."
)


def cmd_library(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    ctx = _ctx(args)

    if args.action == "switch":
        text = retrieval.switch_library(
            library_id=args.library_id, library_type=args.library_type, ctx=ctx,
        )
        # The switch lives in this process only, and every zotero-cli command
        # is a new process: the tool's "All tools now operate on this library"
        # was true for the MCP server but not here (#606). Failure messages
        # do not contain it, so they pass through unchanged.
        text = text.replace(
            retrieval.SWITCH_SUCCESS_NOTE,
            _SWITCH_IS_PER_PROCESS.format(
                library_id=args.library_id, library_type=args.library_type,
            ),
        )
        _out(args, "library switch", text=text)
    elif args.action == "list":
        _out(args, "library list", text=retrieval.list_libraries(ctx=ctx))
    elif args.action == "reset":
        _client.clear_active_library()
        print("zotero-cli always starts on the default library "
              "(ZOTERO_LIBRARY_ID/TYPE); nothing to reset.")
    else:
        print(f"Unknown library action: {args.action}", file=sys.stderr)
        sys.exit(1)


def cmd_copy(args):
    """Copy items, or one collection's direct entries, to another library.

    The MCP server keeps this tool in a toolset that is off by default, to
    spare every request its schema. A command costs nothing until it is run,
    so the CLI always has it.
    """
    # Check presence before splitting. An empty key list must never select
    # the whole collection when both flags were supplied.
    if args.item_keys is not None and args.source_collection is not None:
        _fail(args, "copy", "pass --item-keys or --source-collection, not both", "bad_args")
    item_keys = _split_csv(args.item_keys)
    if not item_keys and not args.source_collection:
        _fail(args, "copy", "pass --item-keys KEY[,KEY...] or --source-collection KEY", "bad_args")
    if args.source_collection and not args.target_collection:
        _fail(args, "copy", "--source-collection needs --target-collection KEY, an existing "
                            "collection in the target library", "bad_args")
    if args.target_library_id is None and args.source_library_id is None:
        _fail(args, "copy", "pass --target-library-id or --source-library-id: with neither, "
                            "both sides are the active library", "bad_args")

    setup_zotero_environment()
    _s, _r, _a, write_mod, _c = _import_tools()
    report = write_mod.copy_items_between_libraries(
        item_keys=item_keys,
        target_library_id=args.target_library_id, target_library_type=args.target_library_type,
        source_library_id=args.source_library_id, source_library_type=args.source_library_type,
        copy_notes=not args.no_notes, copy_attachments=not args.no_attachments,
        copy_tags=not args.no_tags, if_exists=args.if_exists,
        source_collection_key=args.source_collection,
        target_collection_key=args.target_collection,
        ctx=_ctx(args),
    )
    # Early refusals are plain strings. A batch report carries its outcome.
    _out(args, "copy", text=report, failed=getattr(report, "failed", False))


def cmd_outline(args):
    setup_zotero_environment()
    search_mod, retrieval, annotations, write_mod, _client = _import_tools()
    _out(args, "outline", text=write_mod.get_pdf_outline(item_key=args.item_key, ctx=_ctx(args)))


def _split_csv(value):
    """Comma-separated flag value -> list, or None when the flag was absent."""
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


#: Help suffix for every flag that takes tag names.
TAG_LIST_HELP = "comma-separated, or a JSON array if a name has a comma"


def _split_tags(value):
    """Tag flag value -> list, or None when the flag was absent.

    Tag names may contain commas (Library of Congress headings such as
    "Barrel organ, Hydraulic"), which a comma split can never address. So a
    value is read the way the MCP tools read a tag list: a JSON array (or
    JSON string) is taken whole, anything else is comma-separated.
    """
    from zotero_mcp.tools._helpers import _normalize_str_list_input
    return _normalize_str_list_input(value, "tags") or None


#: The eight colors of Zotero's own annotation palette, by the names its
#: reader uses. Accepting names spares a caller from memorising hex codes and
#: keeps annotations on colors Zotero can filter by.
ZOTERO_COLORS = {
    "yellow": "#ffd400",
    "red": "#ff6666",
    "green": "#5fb236",
    "blue": "#2ea8e5",
    "purple": "#a28ae5",
    "magenta": "#e56eee",
    "orange": "#f19837",
    "gray": "#aaaaaa",
}


def _resolve_color(value):
    """A Zotero color name -> its hex; anything else passes through."""
    if value is None:
        return None
    return ZOTERO_COLORS.get(str(value).strip().lower(), value)


def _parse_rect(value, size=4, flag="--rect"):
    """`x,y,w,h` or `[x, y, w, h]` -> list of four floats (`x,y` -> two for --note).

    Raises CliError on anything else, so a typo is reported as a usage error
    before a PDF is fetched.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        # Empty fields are kept so `0,0,,0.5,0.5` fails instead of shifting (#917).
        parts = str(value).strip().strip("[]").replace(" ", "").split(",")
    try:
        rect = [float(p) for p in parts]
    except (TypeError, ValueError):
        rect = []
    if len(rect) != size:
        shape = "four numbers x,y,width,height" if size == 4 else "two numbers x,y"
        raise _cli_json.CliError(
            f"{flag} must be {shape} (normalized 0-1), got {value!r}",
            code="bad_rect",
        )
    return rect


def _parse_pages(value):
    """`all` -> None (every page); `3`, `3-6`, `1,4,6-9` -> sorted page list."""
    if value is None or str(value).strip().lower() == "all":
        return None
    pages = set()
    try:
        for part in str(value).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if hi < lo:  # an empty range would drop these pages from the list without a word
                    raise ValueError(part)
                pages.update(range(lo, hi + 1))
            else:
                pages.add(int(part))
    except ValueError:
        pages = set()
    if not pages or min(pages) < 1:
        raise _cli_json.CliError(
            f"--pages must be all, N, N-M, or a comma list of those, got {value!r}",
            code="bad_pages",
        )
    return sorted(pages)


def cmd_read(args):
    """Read a page range out of an item's PDF, as text or as page images."""
    rect = _parse_rect(getattr(args, "rect", None))
    as_image = getattr(args, "format", "text") == "image"
    find = getattr(args, "find", None)
    if rect is not None and not as_image:
        raise _cli_json.CliError("--rect needs --format image", code="bad_rect")
    if getattr(args, "grid", False) and not as_image:
        raise _cli_json.CliError("--grid needs --format image", code="bad_grid")
    if find is not None and as_image:
        raise _cli_json.CliError("--find searches text; it cannot go with --format image",
                                 code="bad_find")
    if find is None and args.start_page is None:
        _fail(args, "read", "--start-page is required (a page range with no start is a typo; "
                            "use --find to search instead)", "missing_start_page")
    setup_zotero_environment()
    from zotero_mcp.tools import read_pdf as read_pdf_mod

    if find is not None:
        result = read_pdf_mod.find_in_pdf(
            args.item_key, find, args.start_page, args.end_page,
            context=getattr(args, "context", 12), ctx=_ctx(args),
        )
        _out(args, "read", data=result, text=read_pdf_mod.format_find(result))
        return

    if as_image:
        import os
        import tempfile

        info = {}
        header, pages = read_pdf_mod.render_pdf_pages(
            args.item_key, args.start_page, args.end_page, rect=rect,
            grid=getattr(args, "grid", False), ctx=_ctx(args), info=info,
        )
        out_dir = getattr(args, "out", None) or tempfile.mkdtemp(prefix="zotero_pages_")
        os.makedirs(out_dir, exist_ok=True)
        images = []
        for page in pages:
            # The crop is in the name, so two crops of one page do not overwrite each other.
            region = "-region-" + "_".join(f"{v:g}" for v in rect) if rect is not None else ""
            suffix = region + ("-grid" if getattr(args, "grid", False) else "")
            path = os.path.join(out_dir, f"{args.item_key}-p{page['page']}{suffix}.png")
            with open(path, "wb") as handle:
                handle.write(page["png"])
            images.append({"page": page["page"], "path": path,
                           "width": page["width"], "height": page["height"]})
        if _json_mode(args):
            _cli_json.emit("read", {"item_key": args.item_key, "format": "image",
                                    "start_page": args.start_page, "end_page": args.end_page,
                                    **info, "images": images})
        else:
            print(header + "\n")
            for image in images:
                print(f"p{image['page']}: {image['path']} ({image['width']}x{image['height']})")
        return

    info = {}
    text = read_pdf_mod.read_pdf_text(
        args.item_key, args.start_page, args.end_page, ctx=_ctx(args), surface="cli", info=info,
    )
    # end_page stays as requested; pages_read and total_pages say what was read (#917).
    _out(args, "read",
         data={"item_key": args.item_key, "start_page": args.start_page,
               "end_page": args.end_page, **info, "text": text, "chars": len(text)},
         text=text)


def cmd_attach(args):
    setup_zotero_environment()
    _s, _r, _a, write_mod, _c = _import_tools()
    _out(args, "attach", text=write_mod.attach_file(
        item_key=args.item_key, file_path=args.file, url=args.url,
        filename=args.filename,
        link_mode="linked" if getattr(args, "link", False) else "import",
        ctx=_ctx(args),
    ))


def cmd_delete(args):
    setup_zotero_environment()
    _s, _r, _a, write_mod, _c = _import_tools()
    if args.subcommand == "item":
        _out(args, "delete item", text=write_mod.delete_item(
            item_key=args.item_key, allow_note=args.allow_note, ctx=_ctx(args),
        ))
    elif args.subcommand == "collection":
        _out(args, "delete collection", text=write_mod.delete_collection(
            collection_key=args.collection_key, ctx=_ctx(args),
        ))
    elif args.subcommand == "annotation":
        _s2, _r2, annotations, _w2, _c2 = _import_tools()
        _out(args, "delete annotation", text=annotations.delete_annotation(
            annotation_key=args.annotation_key, ctx=_ctx(args),
        ))
    else:
        _fail(args, "delete", f"Unknown 'delete' subcommand: {args.subcommand}",
              "unknown_subcommand")


def cmd_export(args):
    setup_zotero_environment()
    from zotero_mcp.tools import synthesis as synthesis_mod
    text = synthesis_mod.export_bibliography(
        item_keys=_split_csv(args.item_keys), collection_key=args.collection,
        style=args.style, export_format=args.format, ctx=_ctx(args),
    )
    _out(args, "export",
         data={"style": args.style, "format": args.format, "bibliography": text}
         if _json_mode(args) else None,
         text=text)


def cmd_related(args):
    setup_zotero_environment()
    from zotero_mcp.tools import discovery as discovery_mod
    _out(args, "related", text=discovery_mod.find_related_papers(
        identifier=args.identifier, direction=args.direction,
        limit=args.limit, ctx=_ctx(args),
    ))


def cmd_coverage(args):
    setup_zotero_environment()
    from zotero_mcp.tools import discovery as discovery_mod
    _out(args, "coverage", text=discovery_mod.library_coverage(
        collection_key=args.collection, limit=args.limit, ctx=_ctx(args),
    ))


def cmd_synthesize(args):
    setup_zotero_environment()
    from zotero_mcp.tools import synthesis as synthesis_mod
    json_mode = _json_mode(args)
    fmt = "json" if (json_mode and args.format == "markdown") else args.format
    result = synthesis_mod.synthesize_annotations(
        collection_key=args.collection, tag=_split_tags(args.tag),
        limit=args.limit, format=fmt, ctx=_ctx(args),
    )
    if json_mode:
        try:
            _cli_json.emit("synthesize", json.loads(result))
        except ValueError:
            _out(args, "synthesize", text=result)
        return
    print(result)


def cmd_path(args):
    """Where an item's attachment actually lives on disk."""
    setup_zotero_environment()
    _s, retrieval, _a, _w, _c = _import_tools()
    text = retrieval.get_attachment_path(item_key=args.item_key, ctx=_ctx(args))
    _out(args, "path",
         data={"item_key": args.item_key, "text": text} if _json_mode(args) else None,
         text=text)


def _reveal(path) -> None:
    """Show a file in the system file manager, so the install dialog's file picker is one drag away."""
    import os
    import subprocess
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(path)], check=False)
    elif sys.platform == "win32":
        subprocess.run(["explorer", f"/select,{path}"], check=False)
    else:
        subprocess.run(["xdg-open", os.path.dirname(str(path))], check=False)


def cmd_plugin(args):
    """Where the packaged Zotero Agent plugin is, and how to install it."""
    from pathlib import Path
    name = "zotero-agent.xpi"
    here = Path(__file__).resolve().parent
    # Wheels carry it in chat_plugin/; a source checkout has it after `npm run build`.
    xpi = next((p for p in (here / "chat_plugin" / name, here.parents[1] / "plugin" / "dist" / name)
                if p.is_file()), None)
    if xpi is None:
        _fail(args, "plugin",
              f"{name} is not built. Run `npm run build` in plugin/ of the zotero-mcp "
              "repo, or download it from https://github.com/54yyyu/zotero-mcp/releases/latest",
              "plugin_missing")
    if args.path:
        _out(args, "plugin", data={"path": str(xpi)}, text=str(xpi))
        return
    if args.reveal:
        _reveal(xpi)
    _out(args, "plugin", data={"path": str(xpi)}, text=(
        f"Zotero Agent plugin: {xpi}\n"
        "Install it in Zotero: Tools > Plugins, click the gear, Install Plugin From File, "
        "and choose that file.\n"
        "Setup and first run: https://github.com/54yyyu/zotero-mcp/blob/main/docs/chat-plugin.md"))


def _reader_url(attachment_key: str, *, page: int | None = None,
                annotation_key: str | None = None) -> str:
    """A zotero://open-pdf link that Zotero's own protocol handler resolves.

    page is 1-based and positional (Zotero subtracts one to get pageIndex),
    the same numbering `read` uses, not the printed page label.
    """
    from urllib.parse import urlencode

    from zotero_mcp import client as _client
    group_id = _client.get_active_group_id()
    library = f"groups/{group_id}" if group_id else "library"
    params = {}
    if annotation_key:
        params["annotation"] = annotation_key
    elif page:
        params["page"] = page
    query = f"?{urlencode(params)}" if params else ""
    return f"zotero://open-pdf/{library}/items/{attachment_key}{query}"


def _launch_url(url: str) -> None:
    import os
    import subprocess
    if sys.platform == "darwin":
        subprocess.run(["open", url], check=True)
    elif sys.platform == "win32":
        os.startfile(url)  # noqa: S606 -- a zotero:// link, not a path
    else:
        subprocess.run(["xdg-open", url], check=True)


def cmd_open(args):
    """Show an item's PDF in the Zotero reader, at a page or on an annotation."""
    if not args.item_key and not args.annotation:
        _fail(args, "open", "pass an item or attachment key, or --annotation KEY", "bad_args")
    setup_zotero_environment()
    from zotero_mcp import client as _client
    zot = _client.get_zotero_client()

    if args.annotation:
        # The reader needs the annotation's own attachment in the link, so
        # derive it rather than trusting a key the caller may have mixed up.
        ann = zot.item(args.annotation)
        attachment_key = ann.get("data", {}).get("parentItem")
        if ann.get("data", {}).get("itemType") != "annotation" or not attachment_key:
            _fail(args, "open", f"{args.annotation} is not an annotation", "not_annotation")
    else:
        item = zot.item(args.item_key)
        attachment = (_client.get_attachment_details(zot, item, priority=("pdf",))
                      or _client.get_attachment_details(zot, item))
        if attachment is None:
            _fail(args, "open", f"No attachment found for {args.item_key}", "no_attachment")
        attachment_key = attachment.key

    url = _reader_url(attachment_key, page=args.page, annotation_key=args.annotation)
    _launch_url(url)
    _out(args, "open",
         data={"attachment_key": attachment_key, "page": args.page,
               "annotation_key": args.annotation, "url": url}
         if _json_mode(args) else None,
         text=f"Opened in Zotero: {url}")


def cmd_batch(args):
    set_keys = _json_flag(args, "batch", "--set", args.set) if args.set else None
    setup_zotero_environment()
    _s, _r, _a, write_mod, _c = _import_tools()
    _out(args, "batch", text=write_mod.batch_update(
        item_keys=_split_csv(args.item_keys), query=args.query or "",
        tag=_split_tags(args.tag), add_tags=_split_tags(args.add_tags),
        remove_tags=_split_tags(args.remove_tags), set_keys=set_keys,
        remove_keys=_split_csv(args.remove_keys), limit=args.limit, ctx=_ctx(args),
    ))


def _fail(args, command: str, message: str, code: str = "error"):
    """Report a usage error in whichever shape the caller asked for, then exit."""
    _flush_errors(args, f"Error: {message}")
    if _json_mode(args):
        _cli_json.emit_error(command, message, code=code)
    else:
        print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

class _CliArgumentParser(argparse.ArgumentParser):
    _root: "_CliArgumentParser | None" = None
    _argv: list[str] | None = None

    def error(self, message: str) -> NoReturn:
        root = self._root or self
        if root._argv is not None:
            json_out, command = root._error_context(root._argv)
            if json_out:
                _cli_json.emit_error(command, message, code="argument_error")
                self.exit(2)
        super().error(message)

    def _error_context(self, argv: list[str]) -> tuple[bool, str]:
        """Find the output flag even if argparse stopped before reaching it."""
        parser: argparse.ArgumentParser = self
        command: list[str] = []
        json_out = False
        # Parsers with children have only flags that take no values before
        # their subcommand. The first positional selects that child parser.
        subcommands = self._subcommands(parser)
        for arg in argv:
            if arg == "--":
                break
            if arg.startswith("--"):
                option = arg.partition("=")[0]
                options = parser._option_string_actions
                action = options.get(option)
                if action is None and parser.allow_abbrev and "--json".startswith(option):
                    matches = [candidate for flag, candidate in options.items() if flag.startswith(option)]
                    if len(matches) == 1:
                        action = matches[0]
                if action is not None and action.dest == "json_out":
                    json_out = True
            elif subcommands and (not arg.startswith("-") or arg == "-"):
                child = subcommands.get(arg)
                subcommands = {}
                if child is not None:
                    command.append(arg)
                    parser = child
                    subcommands = self._subcommands(parser)
        return json_out, " ".join(command) or "zotero-cli"

    @staticmethod
    def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                return action.choices
        return {}


def build_parser(*, argv: list[str] | None = None) -> argparse.ArgumentParser:
    parser = _CliArgumentParser(
        description="Zotero CLI — standalone library access without an MCP server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  zotero-cli search "Smith 2020"\n'
            '  zotero-cli search --mode tag "important,research"\n'
            '  zotero-cli search --mode semantic "machine learning"\n'
            "  zotero-cli get metadata ITEM_KEY\n"
            "  zotero-cli get collections\n"
            "  zotero-cli get recent --limit 20\n"
            "  zotero-cli annotations list --item-key ITEM_KEY\n"
            "  zotero-cli notes create --item-key ITEM_KEY --text -\n"
            "  zotero-cli add doi 10.1234/example\n"
            "  zotero-cli edit ITEM_KEY --title \"New Title\" --add-tags reviewed\n"
            "  zotero-cli db status\n"
        ),
    )
    parser._argv = argv
    parser.add_argument("-v", "--verbose", action="store_true", help="Show verbose output")
    parser.add_argument(
        "--json", action="store_true", dest="json_out",
        help="Emit a JSON envelope on stdout instead of markdown "
             "(see `zotero-cli --json-schema` for the shape)",
    )
    parser.add_argument(
        "--json-schema", action="store_true", dest="json_schema",
        help="Print the --json envelope contract and exit",
    )

    # Every subcommand, nested ones included, accepts the global flags after
    # its own name too, so `zotero-cli --json get metadata K`, `get --json
    # metadata K` and `get metadata K --json` all work. SUPPRESS is
    # load-bearing: without it each subparser would write its own default
    # into the namespace and silently undo a flag given before its name.
    def with_global_flags(subparsers):
        plain_add_parser = subparsers.add_parser

        def add_parser(*args, **kwargs):
            # A command's own option wins the name: `add csl-json --json TEXT`
            # is the payload there, and the envelope flag goes before it.
            kwargs.setdefault("conflict_handler", "resolve")
            p = plain_add_parser(*args, **kwargs)
            p._root = parser
            p.add_argument("-v", "--verbose", action="store_true",
                           default=argparse.SUPPRESS, help=argparse.SUPPRESS)
            p.add_argument("--json", action="store_true", dest="json_out",
                           default=argparse.SUPPRESS,
                           help="Emit a JSON envelope instead of markdown")
            return p

        subparsers.add_parser = add_parser
        return subparsers

    sub = with_global_flags(parser.add_subparsers(dest="command", help="Command to run"))

    # config
    cfg_p = sub.add_parser("config", help="Show current Zotero configuration")
    cfg_p.add_argument("--show-secrets", action="store_true", help="Show full API keys")

    # search
    s_p = sub.add_parser("search", help="Search your Zotero library", aliases=["s"])
    s_p.add_argument("query", nargs="?", default="", help="Search query")
    s_p.add_argument("--mode", choices=["items", "tag", "citekey", "advanced", "semantic", "notes"],
                     default="items", help="Search mode (default: items)")
    s_p.add_argument("--qmode", choices=["titleCreatorYear", "everything"],
                     default="titleCreatorYear")
    s_p.add_argument("--level", choices=["articles", "passages"],
                     help="With --mode semantic: search articles or passages "
                          "(default: passages when chunking is on, articles when off)")
    s_p.add_argument("--collection", help="Scope to a collection key")
    s_p.add_argument("--limit", type=int, default=10)
    s_p.add_argument("--conditions", help='JSON conditions for advanced mode')
    s_p.add_argument("--join-mode", choices=["all", "any"], default="all")
    s_p.add_argument("--sort-by")
    s_p.add_argument("--sort-direction", choices=["asc", "desc"], default="asc")
    s_p.add_argument(
        "--filters",
        help=(
            'JSON filters for semantic mode, e.g. \'{"item_type": "book", "tags": "to-read"}\'. '
            "Changed in 0.18: tags means has-that-tag, several keys in one object are ANDed, and an "
            "unknown field is an error. See CHANGELOG.md, 'Upgrading: search filters change in 0.18'."
        ),
    )
    s_p.add_argument("--all-libraries", action="store_true",
                     help="Search every accessible library at once instead of "
                          "the active one, labelling each result with its "
                          "library (items, advanced and semantic modes). "
                          "Requires the SQLite backend (the default in local mode).")
    s_p.add_argument("--detail", choices=["keys_only", "summary", "full"],
                     default="summary",
                     help="How much of each item --json returns (no effect on "
                          "markdown output)")

    # get
    g_p = sub.add_parser("get", help="Get items, collections, tags, etc.", aliases=["g"])
    g_sub = with_global_flags(g_p.add_subparsers(dest="subcommand"))
    gm = g_sub.add_parser("metadata", help="Get item metadata")
    gm.add_argument("item_key")
    gm.add_argument("--no-abstract", action="store_true")
    gm.add_argument("--output-format", choices=["markdown", "bibtex"], default="markdown")
    gf = g_sub.add_parser("fulltext", help="Get full text of an item")
    gf.add_argument("item_key")
    gb = g_sub.add_parser("bibtex", help="Get BibTeX for an item")
    gb.add_argument("item_key")
    gc = g_sub.add_parser("collections", help="List all collections")
    gc.add_argument("--limit", type=int, default=500)
    gci = g_sub.add_parser("collection-items", help="Get items in a collection")
    gci.add_argument("collection_key")
    gci.add_argument("--detail", choices=["keys_only", "summary", "full"], default="summary")
    gci.add_argument("--limit", type=int, default=50)
    gci.add_argument("--offset", type=int, default=0,
                     help="Index of the first item to return, for paging a "
                          "collection larger than --limit")
    gch = g_sub.add_parser("children", help="Get child items (attachments, notes)")
    gch.add_argument("item_key", nargs="?")
    gch.add_argument("--item-keys", help="Comma-separated keys for batch mode")
    gt = g_sub.add_parser("tags", help="List all tags")
    gt.add_argument("--limit", type=int, default=500)
    gr = g_sub.add_parser("recent", help="Get recently added items")
    gr.add_argument("--limit", type=int, default=10)
    gr.add_argument("--collection")
    g_sub.add_parser("libraries", help="List accessible libraries")
    g_sub.add_parser("feeds", help="List RSS feeds")
    gfi = g_sub.add_parser("feed-items", help="Get items from an RSS feed")
    gfi.add_argument("library_id", type=int)
    gfi.add_argument("--limit", type=int, default=20)

    # annotations
    a_p = sub.add_parser("annotations", help="Manage annotations", aliases=["ann"])
    a_sub = with_global_flags(a_p.add_subparsers(dest="subcommand"))
    al = a_sub.add_parser("list", help="Get annotations")
    al.add_argument("--item-key")
    al.add_argument("--pdf-extraction", action="store_true")
    al.add_argument("--limit", type=int, default=100)
    al.add_argument("--format", choices=["markdown", "json"], default="markdown")
    al.add_argument("--positions", action="store_true",
                    help="Add each stored position to the JSON: page_index, rects (PDF points), "
                         "rect (x,y,w,h, as update --rect takes)")
    au = a_sub.add_parser("update", help="Update an existing annotation")
    au.add_argument("annotation_key")
    au.add_argument("--text")
    au.add_argument("--comment")
    au.add_argument("--color", help=f"Hex, or a Zotero color name: {', '.join(ZOTERO_COLORS)}")
    au.add_argument("--rect", help="Move or resize an area box: x,y,width,height, normalized 0-1")
    au.add_argument("--page", type=int, help="Move an area box to this page")
    au.add_argument("--add-tags", help=f"Tags to add ({TAG_LIST_HELP})")
    au.add_argument("--remove-tags", help=f"Tags to remove ({TAG_LIST_HELP})")
    ad = a_sub.add_parser("delete", help="Delete an annotation")
    ad.add_argument("annotation_key")
    ac = a_sub.add_parser("create", help="Create a highlight (--text; with --underline, an "
                                         "underline), an area box (--rect) or a sticky note (--note)")
    ac.add_argument("--attachment-key", required=True)
    ac.add_argument("--page", required=True, type=int)
    ac.add_argument("--text", help="Exact text to highlight")
    ac.add_argument("--underline", action="store_true",
                    help="Underline --text instead of highlighting it")
    ac.add_argument("--rect", help="Area box x,y,width,height, normalized 0-1; "
                                   "`zotero-cli layout` prints boxes for figures and tables; "
                                   "`auto` tightens --near to the figure or panel under it")
    ac.add_argument("--near", help="With --rect auto: x,y,width,height hint, kept if the fit moves an edge over 0.03")
    ac.add_argument("--note", help="Sticky note centered at x,y, normalized 0-1; "
                                   "its text is --comment")
    ac.add_argument("--comment")
    ac.add_argument("--color", default="#ffd400",
                    help=f"Hex, or a Zotero color name: {', '.join(ZOTERO_COLORS)}")
    ac.add_argument("--tags", help=f"Tags ({TAG_LIST_HELP})")
    ac.add_argument("--open", action="store_true",
                    help="Then show the new annotation in the Zotero reader")
    ab = a_sub.add_parser("batch", help="Create many annotations from JSON Lines in one run")
    ab.add_argument("--attachment-key", required=True,
                    help="Attachment for lines that do not name their own")
    ab.add_argument("--file", default="-",
                    help="JSON Lines (or a JSON array) of {page, text|rect|note, underline, comment, "
                         "color, tags}, rect may be auto; "
                         "- reads stdin")
    ab.add_argument("--dry-run", action="store_true",
                    help="Locate every highlight and underline and report what it would cover, "
                         "without writing")
    ab.add_argument("--render", metavar="DIR",
                    help="With --dry-run: draw the plan on page PNGs in DIR")
    ab.add_argument("--on-existing", choices=["skip", "replace"],
                    help="Skip, or replace, entries already there (same page and first 40 "
                         "characters of comment)")
    ap = a_sub.add_parser("preview", help="Draw an attachment's stored annotations on page images")
    ap.add_argument("--attachment-key", required=True)
    ap.add_argument("--pages", default="all", help="all (default), 3, 3-6, or 1,4,6-9")
    ap.add_argument("--out", metavar="DIR", help="Folder for the PNGs (default: a new temp folder)")
    ap.add_argument("--scale", type=float, default=1.5, help="Pixels per PDF point")

    # layout -- figure/table boxes to aim area annotations at
    ly_p = sub.add_parser("layout", help="Find figure and table boxes on PDF pages")
    ly_p.add_argument("attachment_key")
    ly_p.add_argument("--pages", default="all",
                      help="Pages to scan: all (default), 3, 3-6, or 1,4,6-9")
    ly_p.add_argument("--panels", action="store_true",
                      help="Also box each figure panel, from its panel letter (A, B, C ...)")

    # notes
    n_p = sub.add_parser("notes", help="Manage notes", aliases=["n"])
    n_sub = with_global_flags(n_p.add_subparsers(dest="subcommand"))
    nl = n_sub.add_parser("list", help="List notes")
    nl.add_argument("--item-key")
    nl.add_argument("--limit", type=int, default=20)
    nl.add_argument("--full", action="store_true")
    nl.add_argument("--raw-html", action="store_true")
    _note_text_help = ("Markdown ($math$, tables, zotero:// links, plus <u> <s> <sub> <sup> <mark> "
                       "<span style=\"color:red\">) or note HTML; - reads stdin")
    nc = n_sub.add_parser("create", help="Create a note (Markdown or HTML, converted to Zotero's note format)")
    nc.add_argument("--item-key", required=True)
    nc.add_argument("--title")
    nc.add_argument("--text", help=_note_text_help)
    nc.add_argument("--tags", help=f"Tags ({TAG_LIST_HELP})")
    nu = n_sub.add_parser("update", help="Replace (or --append to) a note's text")
    nu.add_argument("--item-key", required=True)
    nu.add_argument("--text", help=_note_text_help)
    nu.add_argument("--append", action="store_true", help="Add the text at the end instead of replacing the note")
    nd = n_sub.add_parser("delete", help="Delete a note")
    nd.add_argument("--item-key", required=True)

    # add
    add_p = sub.add_parser("add", help="Add items to your library")
    add_sub = with_global_flags(add_p.add_subparsers(dest="subcommand"))

    def _add_common_flags(p):
        """Collection/idempotency flags shared by every `add` subcommand."""
        p.add_argument("--collections",
                       help="Comma-separated collection keys, names, or paths")
        p.add_argument("-c", "--collection", action="append", metavar="SPEC",
                       help="Collection key, name, or parent/child path "
                            "(repeatable; not comma-split, so names with "
                            "commas work)")
        p.add_argument("--tags", help=f"Tags ({TAG_LIST_HELP})")
        p.add_argument("--if-exists", dest="if_exists",
                       choices=["file", "skip", "duplicate"], default="file",
                       help="When the item already exists: 'file' (default) "
                            "reuses it and adds missing collections/tags; "
                            "'skip' leaves it untouched; 'duplicate' creates "
                            "a new item anyway")
        p.add_argument("--create-collections", dest="create_collections",
                       action="store_true",
                       help="Create collections that don't exist yet "
                            "(including parent/child paths)")

    adoi = add_sub.add_parser("doi", help="Add item by DOI")
    adoi.add_argument("doi")
    _add_common_flags(adoi)
    adoi.add_argument("--attach-mode", choices=["auto", "linked_url", "import_file", "none", "required"],
                      help="default auto; none with --attach-file")
    adoi.add_argument("--attach-file", metavar="PATH", help="Attach this local PDF instead of fetching one")
    afol = add_sub.add_parser("folder", help="Add every PDF in a folder by its DOI, attaching the file")
    afol.add_argument("folder")
    afol.add_argument("-c", "--collection", action="append", metavar="SPEC", help="Collection (repeatable)")
    afol.add_argument("--tags", help=f"Tags ({TAG_LIST_HELP})")
    afol.add_argument("--if-exists", dest="if_exists", choices=["file", "skip", "duplicate"], default="file")
    afol.add_argument("--dry-run", action="store_true", help="Only show each PDF's DOI")
    aurl = add_sub.add_parser("url", help="Add item by URL")
    aurl.add_argument("url")
    _add_common_flags(aurl)
    aurl.add_argument("--attach-mode", choices=["auto", "linked_url", "import_file", "none", "required"], default="auto")
    afil = add_sub.add_parser("file", help="Add item from local file (.pdf/.epub)")
    afil.add_argument("--filepath", required=True)
    afil.add_argument("--title", help="Override title if metadata extraction misses")
    afil.add_argument("--item-type", default="document",
                      help="Zotero item type for the new item (default: document)")
    _add_common_flags(afil)
    aisbn = add_sub.add_parser("isbn", help="Add book by ISBN")
    aisbn.add_argument("isbn")
    _add_common_flags(aisbn)
    apmid = add_sub.add_parser("pmid", help="Add item(s) by PubMed ID, keeping the PMID")
    apmid.add_argument("pmid", help="One PMID, or several comma-separated")
    _add_common_flags(apmid)
    apmid.add_argument("--attach-mode", choices=["auto", "linked_url", "import_file", "none", "required"],
                       default="auto")
    abib = add_sub.add_parser("bibtex", help="Add items from BibTeX")
    abib.add_argument("--bibtex",
                      help="Inline BibTeX (use - to read from stdin)")
    abib.add_argument("--file", help="Path to a .bib/.bibtex file")
    _add_common_flags(abib)
    abib.add_argument("--attach-mode", choices=["auto", "linked_url", "import_file", "none", "required"],
                      default="auto")
    acsl = add_sub.add_parser("csl-json", help="Add items from CSL JSON")
    acsl.add_argument("--json", dest="json",
                      help="Inline CSL JSON (use - to read from stdin)")
    acsl.add_argument("--file", help="Path to a .json/.csljson file")
    _add_common_flags(acsl)
    acsl.add_argument("--attach-mode", choices=["auto", "linked_url", "import_file", "none", "required"],
                      default="auto")

    # collections
    col_p = sub.add_parser("collections", help="Manage collections", aliases=["coll"])
    col_sub = with_global_flags(col_p.add_subparsers(dest="subcommand"))
    ccs = col_sub.add_parser("create", help="Create a collection")
    ccs.add_argument("name")
    ccs.add_argument("--parent")
    cus = col_sub.add_parser("update", help="Rename a collection or move it under another parent")
    cus.add_argument("collection_key")
    cus.add_argument("--name", help="New name")
    cus.add_argument("--parent", help="Key or name of the new parent collection")
    cus.add_argument("--top-level", action="store_true", help="Move out of any parent collection")
    css = col_sub.add_parser("search", help="Search collections by name")
    css.add_argument("query")
    cmg = col_sub.add_parser("manage", help="Add/remove items from collections")
    cmg.add_argument("--item-keys", required=True)
    cmg.add_argument("--add-to")
    cmg.add_argument("--remove-from")

    # edit (item metadata)
    e_p = sub.add_parser("edit", help="Edit metadata fields of an existing item")
    e_p.add_argument("item_key")
    e_p.add_argument("--title")
    e_p.add_argument("--creators", help="JSON array of creators")
    e_p.add_argument("--date")
    e_p.add_argument("--publication-title")
    e_p.add_argument("--abstract")
    e_p.add_argument("--tags", help=f"Replace all tags ({TAG_LIST_HELP})")
    e_p.add_argument("--add-tags", help=f"Tags to add ({TAG_LIST_HELP})")
    e_p.add_argument("--remove-tags", help=f"Tags to remove ({TAG_LIST_HELP})")
    e_p.add_argument("--collections", help="Replace the item's collections (comma-separated keys); "
                     "use `collections manage --add-to` to add without removing")
    e_p.add_argument("--collection-names", help="Replace the item's collections (comma-separated names)")
    e_p.add_argument("--doi")
    e_p.add_argument("--url")
    e_p.add_argument("--extra")
    e_p.add_argument("--volume")
    e_p.add_argument("--issue")
    e_p.add_argument("--pages")
    e_p.add_argument("--publisher")
    e_p.add_argument("--issn")
    e_p.add_argument("--language")
    e_p.add_argument("--short-title")
    e_p.add_argument("--edition")
    e_p.add_argument("--isbn")
    e_p.add_argument("--book-title")
    e_p.add_argument(
        "--field",
        action="append",
        type=_field_assignment,
        metavar="NAME=VALUE",
        help="Set a Zotero metadata field (repeatable; overrides named flags; NAME= clears a field)",
    )

    # duplicates
    d_p = sub.add_parser("duplicates", help="Find or merge duplicate items")
    d_sub = with_global_flags(d_p.add_subparsers(dest="subcommand"))
    df = d_sub.add_parser("find")
    df.add_argument("--method", choices=["title", "doi", "both"], default="both")
    df.add_argument("--collection")
    df.add_argument("--limit", type=int, default=50)
    dm = d_sub.add_parser("merge")
    dm.add_argument("--keeper-key", required=True)
    dm.add_argument("--duplicate-keys", required=True)
    dm.add_argument("--dry-run", action="store_true")

    # db
    db_p = sub.add_parser("db", help="Manage the semantic search database")
    db_sub = with_global_flags(db_p.add_subparsers(dest="subcommand"))
    add_update_db_arguments(db_sub.add_parser("update"))
    add_batch_status_arguments(db_sub.add_parser("batch-status"))
    add_batch_import_arguments(db_sub.add_parser("batch-import"))
    dbs = db_sub.add_parser("status")
    dbs.add_argument("--config-path")
    dbi = db_sub.add_parser("inspect")
    dbi.add_argument("--limit", type=int, default=20)
    dbi.add_argument("--filter-text")
    dbi.add_argument("--show-documents", action="store_true")
    dbi.add_argument("--stats", action="store_true")
    dbi.add_argument("--config-path")

    # library
    lib_p = sub.add_parser("library", help="Switch or list libraries")
    lib_p.add_argument("action", choices=["switch", "list", "reset"], nargs="?", default="list")
    lib_p.add_argument("--library-id")
    lib_p.add_argument("--library-type", choices=["user", "group"], default="group")

    # copy -- items, or one collection's direct entries, to another library
    cp_p = sub.add_parser("copy", help="Copy items with their notes, tags and attachments "
                                       "to another library")
    cp_p.add_argument("--item-keys", help="Comma-separated keys of the items to copy")
    cp_p.add_argument("--source-collection", metavar="KEY",
                      help="Copy this collection's direct entries instead of --item-keys "
                           "(not its subcollections); needs --target-collection")
    cp_p.add_argument("--target-collection", metavar="KEY",
                      help="File the copies in this existing collection of the target library")
    cp_p.add_argument("--target-library-id", metavar="ID",
                      help="Library to copy into: 0 or user for the personal library, else a "
                           "group ID from `zotero-cli library list` (default: the active library)")
    cp_p.add_argument("--target-library-type", choices=["user", "group"],
                      help="Default: worked out from --target-library-id")
    cp_p.add_argument("--source-library-id", metavar="ID",
                      help="Library to copy from, named the same way, or with "
                           "--source-library-type feed a feed's library ID from "
                           "`zotero-cli get feeds` (default: the active library)")
    cp_p.add_argument("--source-library-type", choices=["user", "group", "feed"],
                      help="Default: worked out from --source-library-id")
    cp_p.add_argument("--if-exists", dest="if_exists",
                      choices=["skip", "file", "duplicate"], default="skip",
                      help="When the target already has the item (same DOI, ISBN or URL): "
                           "'skip' (default) leaves it untouched; 'file' adds its missing "
                           "tags and files it in --target-collection; 'duplicate' copies "
                           "it anyway")
    cp_p.add_argument("--no-notes", action="store_true", help="Leave out child notes")
    cp_p.add_argument("--no-attachments", action="store_true",
                      help="Leave out child attachments")
    cp_p.add_argument("--no-tags", action="store_true", help="Leave out tags")

    # outline
    out_p = sub.add_parser("outline", help="Get PDF outline/table of contents")
    out_p.add_argument("item_key")

    # read -- page ranges out of an item's PDF
    rd_p = sub.add_parser("read", help="Read a page range from an item's PDF, or a Markdown or text attachment by its key (local mode; pages = blocks of 50 lines)")
    rd_p.add_argument("item_key")
    rd_p.add_argument("--start-page", type=int, default=None,
                      help="First page (required unless --find is given)")
    rd_p.add_argument("--end-page", type=int, default=None,
                      help="Defaults to --start-page (a single page); with --find, the last page")
    rd_p.add_argument("--find", metavar="TEXT",
                      help="Locate TEXT instead of reading: ranked pages with short snippets "
                           "(ignores case, punctuation and hyphenation; also folds accents, "
                           "drops symbols, matches word prefixes, and joins the words of a phrase). "
                           "Snippets are cleaned, not quotable. --start-page/--end-page narrow the search")
    rd_p.add_argument("--context", type=int, default=12,
                      help="With --find: words of context on each side of a match (1-60, default 12)")
    rd_p.add_argument("--format", choices=["text", "image"], default="text",
                      help="image writes PNG page images (up to 10 pages) for math, figures and tables")
    rd_p.add_argument("--rect", help="With --format image: crop the start page to x,y,width,height "
                                     "(normalized 0-1), e.g. from `zotero-cli layout`")
    rd_p.add_argument("--grid", action="store_true",
                      help="With --format image: draw a labelled 0.05 grid in page coordinates")
    rd_p.add_argument("--out", help="With --format image: directory for the PNG files "
                                    "(default: a new temporary directory)")

    # attach
    at_p = sub.add_parser("attach", help="Attach a file or link a URL to an item")
    at_p.add_argument("item_key")
    at_p.add_argument("--file", help="Path to a local file to upload (or to link in place, with --link)")
    at_p.add_argument("--url", help="URL to attach as a link")
    at_p.add_argument("--filename", help="Override the stored filename")
    at_p.add_argument("--link", action="store_true",
                      help="With --file: link the file where it is instead of uploading a copy "
                           "(Zotero's 'Add Link to File'; uses no cloud storage)")

    # delete
    del_p = sub.add_parser("delete", help="Delete an item, collection or annotation")
    del_sub = with_global_flags(del_p.add_subparsers(dest="subcommand"))
    di = del_sub.add_parser("item")
    di.add_argument("item_key")
    di.add_argument("--allow-note", action="store_true",
                    help="Permit deleting a note (refused otherwise, since a "
                         "note is usually deleted by mistake)")
    dc = del_sub.add_parser("collection")
    dc.add_argument("collection_key")
    da = del_sub.add_parser("annotation")
    da.add_argument("annotation_key")

    # export
    ex_p = sub.add_parser("export", help="Export a bibliography")
    ex_p.add_argument("--item-keys", help="Comma-separated item keys")
    ex_p.add_argument("--collection", help="Export a whole collection instead")
    ex_p.add_argument("--style", default="apa", help="CSL style (default: apa)")
    ex_p.add_argument("--format", choices=["bib", "citation", "bibtex"], default="bib")

    # related
    rel_p = sub.add_parser("related", help="Find references/citations for a paper")
    rel_p.add_argument("identifier", help="DOI, arXiv ID, or Zotero item key")
    rel_p.add_argument("--direction", choices=["references", "citations", "both"],
                       default="both")
    rel_p.add_argument("--limit", type=int, default=20)

    # coverage
    cov_p = sub.add_parser("coverage", help="Summarise a library or collection")
    cov_p.add_argument("--collection", help="Scope to one collection")
    cov_p.add_argument("--limit", type=int, default=200)

    # synthesize
    syn_p = sub.add_parser("synthesize", help="Synthesise annotations across items")
    syn_p.add_argument("--collection")
    syn_p.add_argument("--tag", help=f"Tags to scope by ({TAG_LIST_HELP})")
    syn_p.add_argument("--limit", type=int, default=200)
    syn_p.add_argument("--format", choices=["markdown", "json"], default="markdown")

    # path
    pth_p = sub.add_parser("path", help="Show an attachment's path on disk")
    pth_p.add_argument("item_key")

    # plugin
    pl_p = sub.add_parser("plugin", help="Locate the Zotero Agent plugin (.xpi) and show how to install it")
    pl_p.add_argument("--path", action="store_true", help="Print only the path to the .xpi")
    pl_p.add_argument("--reveal", action="store_true", help="Also show the .xpi in the file manager")

    # open -- point the Zotero reader at a page or an annotation
    op_p = sub.add_parser("open", help="Open an item's PDF in the Zotero reader at a page or annotation")
    op_p.add_argument("item_key", nargs="?", help="Item or attachment key (not needed with --annotation)")
    op_p.add_argument("--page", type=int, help="1-based page position, as `read` counts pages")
    op_p.add_argument("--annotation", help="Annotation key to jump to and select")

    # batch
    b_p = sub.add_parser("batch", help="Update tags/Extra fields across many items")
    b_p.add_argument("--item-keys", help="Comma-separated item keys")
    b_p.add_argument("--query", help="Select items by search query instead")
    b_p.add_argument("--tag", help=f"Tags to select by ({TAG_LIST_HELP})")
    b_p.add_argument("--add-tags", help=f"Tags to add ({TAG_LIST_HELP})")
    b_p.add_argument("--remove-tags", help=f"Tags to remove ({TAG_LIST_HELP})")
    b_p.add_argument("--set", help="JSON object of Extra keys to set")
    b_p.add_argument("--remove-keys", help="Comma-separated Extra keys to remove")
    b_p.add_argument("--limit", type=int, default=50,
                     help="Most items to select by --query/--tag (at most 1000)")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_CMD_MAP = {
    "config": cmd_config,
    "search": cmd_search, "s": cmd_search,
    "get": cmd_get, "g": cmd_get,
    "annotations": cmd_annotations, "ann": cmd_annotations,
    "notes": cmd_notes, "n": cmd_notes,
    "add": cmd_add,
    "collections": cmd_collections, "coll": cmd_collections,
    "edit": cmd_edit,
    "duplicates": cmd_duplicates,
    "db": cmd_db,
    "library": cmd_library,
    "copy": cmd_copy,
    "outline": cmd_outline,
    "layout": cmd_layout,
    "read": cmd_read,
    "attach": cmd_attach,
    "delete": cmd_delete,
    "export": cmd_export,
    "related": cmd_related,
    "coverage": cmd_coverage,
    "synthesize": cmd_synthesize,
    "path": cmd_path,
    "plugin": cmd_plugin,
    "open": cmd_open,
    "batch": cmd_batch,
}


JSON_SCHEMA_DOC = """zotero-cli --json output contract
=====================================

Every --json invocation prints exactly one JSON object on stdout:

  success:  {"ok": true,  "command": "<name>", "schema": 1, "data": {...}}
  failure:  {"ok": false, "command": "<name>", "schema": 1,
             "error": {"message": "...", "code": "<code>"}}

Failures go to stdout too, so a caller reading one stream sees both
outcomes. Diagnostics ([INFO]/[WARN]/[ERROR]) stay on stderr. The exit
code is 0 on success and non-zero on failure, so `ok` and the exit code
never disagree.

Commands returning structured data
----------------------------------
  search                data.items[]  -- item projections, in rank order
  get metadata          the Zotero item record (signed attachment URLs omitted)
  get collection-items  data.items[], data.offset, data.count
  get children          data.items[]
  get recent            data.items[]
  get collections       data.collections[]
  get tags              data.tags[]
  get fulltext          data.text, data.chars, data.truncated (+ pages_read, page_count)
  read --find           data.mode, data.matches[] (page, hits, snippets[]),
                        data.more_pages[], data.hits, data.total_pages
  get bibtex            data.bibtex
  annotations list      the annotations payload
  notes list            data.notes[] -- with both .text and .html
  config                data.settings
  plugin                data.path

Every other command returns {"text": "<the markdown it would have
printed>"}. That is deliberate: those commands' answers really are status
lines, and inventing fields by parsing prose would be less reliable than
handing the prose over intact.

Item projection (--detail keys_only | summary | full)
-----------------------------------------------------
  keys_only  key, itemType, title, date  (+ deleted when trashed)
  summary    the above + creators[], doi, publication, url, tags[],
             collections[]
  full       the above + abstract, raw (Zotero data with signed attachment URLs omitted)

`title` resolves type-specific base fields (a statute's nameOfAct, a
note's first line), so it is never the literal "Untitled" for an item
that has a name somewhere.

Compatibility
-------------
`schema` is 1. New fields may be added to `data` at any time; existing
fields are not removed or retyped without bumping it. Parse defensively.
"""


def main():
    # Before any tool module is imported: this process never serves MCP,
    # so the tools skip loading FastMCP (about half a second per command).
    from zotero_mcp import _serverless

    _serverless.enable()
    tolerate_console_encoding()
    argv = sys.argv[1:]
    parser = build_parser(argv=argv)
    args = parser.parse_args(argv)

    if getattr(args, "json_schema", False):
        print(JSON_SCHEMA_DOC)
        sys.exit(0)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    handler = _CMD_MAP.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    try:
        handler(args)
    except KeyboardInterrupt:
        _flush_errors(args)
        if _json_mode(args):
            _cli_json.emit_error(args.command, "Interrupted", code="interrupted")
        else:
            print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        _flush_errors(args, f"Error: {e}")
        # In JSON mode the failure has to arrive in the same shape as a
        # success, or a caller has to parse stderr to find out what happened.
        if _json_mode(args):
            _cli_json.emit_error(
                args.command, str(e),
                code=getattr(e, "code", None) or type(e).__name__,
            )
        else:
            print(f"Error: {e}", file=sys.stderr)
        import os
        if os.environ.get("ZOTERO_CLI_DEBUG"):
            import traceback
            traceback.print_exc()
        sys.exit(1)
    finally:
        # Commands that exit or return without going through _out.
        _flush_errors(args)


if __name__ == "__main__":
    main()
