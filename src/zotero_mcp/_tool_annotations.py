"""MCP tool annotation hints for every registered Zotero MCP tool.

Kept as pure-stdlib dicts so importing this module adds zero third-party
import cost (in particular for ``zotero-cli`` serverless mode). FastMCP
converts these dicts into MCP ``ToolAnnotations`` objects when registering
tools on :class:`zotero_mcp._app._ZoteroMCP`.
"""

from __future__ import annotations

from collections.abc import Iterable

_READ_LOCAL: dict[str, bool] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_READ_EXTERNAL: dict[str, bool] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": True,
}

_WRITE_CREATE: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": False,
}

_WRITE_CREATE_EXTERNAL: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": True,
}

_WRITE_UPDATE: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_WRITE_DESTRUCTIVE_IDEMPOTENT: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": True,
    "openWorldHint": False,
}

_WRITE_DESTRUCTIVE_NON_IDEMPOTENT: dict[str, bool] = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": False,
    "openWorldHint": False,
}

#: Complete behavioral hints keyed by registered MCP tool name.
TOOL_ANNOTATIONS: dict[str, dict[str, bool]] = {
    # annotations.py
    "zotero_get_annotations": _READ_LOCAL,
    "zotero_get_notes": _READ_LOCAL,
    "zotero_get_page_layout": _READ_LOCAL,
    "zotero_create_annotation": _WRITE_CREATE,
    "zotero_update_annotation": _WRITE_UPDATE,
    "zotero_delete_annotation": _WRITE_DESTRUCTIVE_IDEMPOTENT,
    "zotero_manage_note": _WRITE_DESTRUCTIVE_NON_IDEMPOTENT,
    # connectors.py
    "search": _READ_LOCAL,
    "fetch": _READ_LOCAL,
    # discovery.py (OpenAlex API)
    "zotero_find_related_papers": _READ_EXTERNAL,
    "zotero_library_coverage": _READ_EXTERNAL,
    # item_parent.py
    "zotero_set_item_parent": _WRITE_UPDATE,
    # local_auth.py
    "zotero_write_capabilities": _READ_LOCAL,
    "zotero_authorize_local_writes": _WRITE_CREATE,
    # read_pdf.py
    "zotero_read_pdf_pages": _READ_LOCAL,
    # retrieval.py
    "zotero_get_item_metadata": _READ_LOCAL,
    "zotero_get_item_fulltext": _READ_LOCAL,
    "zotero_get_attachment_path": _READ_LOCAL,
    "zotero_get_collections": _READ_LOCAL,
    "zotero_get_collection_items": _READ_LOCAL,
    "zotero_get_item_children": _READ_LOCAL,
    "zotero_get_tags": _READ_LOCAL,
    "zotero_list_libraries": _READ_LOCAL,
    "zotero_switch_library": _WRITE_UPDATE,
    "zotero_list_feeds": _READ_LOCAL,
    "zotero_get_feed_items": _READ_LOCAL,
    "zotero_get_recent": _READ_LOCAL,
    "zotero_get_item_related": _READ_LOCAL,
    # scite.py (Scite.ai API)
    "scite_enrich_item": _READ_EXTERNAL,
    "scite_enrich_search": _READ_EXTERNAL,
    "scite_check_retractions": _READ_EXTERNAL,
    # search.py
    "zotero_search_items": _READ_LOCAL,
    "zotero_search_by_tag": _READ_LOCAL,
    "zotero_search_by_citation_key": _READ_LOCAL,
    "zotero_advanced_search": _READ_LOCAL,
    "zotero_semantic_search": _READ_LOCAL,
    "zotero_update_search_database": _WRITE_UPDATE,
    "zotero_get_search_database_status": _READ_LOCAL,
    # synthesis.py
    "zotero_synthesize_annotations": _READ_LOCAL,
    "zotero_export_bibliography": _READ_LOCAL,
    # write.py
    "zotero_batch_update": _WRITE_UPDATE,
    "zotero_manage_collection": _WRITE_DESTRUCTIVE_NON_IDEMPOTENT,
    "zotero_create_collection": _WRITE_CREATE,
    "zotero_delete_collection": _WRITE_DESTRUCTIVE_IDEMPOTENT,
    "zotero_update_collection": _WRITE_UPDATE,
    "zotero_search_collections": _READ_LOCAL,
    "zotero_set_item_collections": _WRITE_UPDATE,
    "zotero_update_item": _WRITE_UPDATE,
    "zotero_delete_item": _WRITE_DESTRUCTIVE_IDEMPOTENT,
    "zotero_find_duplicates": _READ_LOCAL,
    "zotero_merge_duplicates": _WRITE_DESTRUCTIVE_NON_IDEMPOTENT,
    "zotero_get_pdf_outline": _READ_LOCAL,
    "zotero_attach_file": _WRITE_CREATE,
    "zotero_add_item_relation": _WRITE_UPDATE,
    "zotero_remove_item_relation": _WRITE_UPDATE,
    "zotero_add_item": _WRITE_CREATE_EXTERNAL,
    "zotero_copy_items_between_libraries": _WRITE_CREATE,
}


def validate_annotations(registered: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return ``(missing, extra)`` tool names relative to :data:`TOOL_ANNOTATIONS`."""
    known = set(registered)
    annotated = set(TOOL_ANNOTATIONS)
    return sorted(known - annotated), sorted(annotated - known)
