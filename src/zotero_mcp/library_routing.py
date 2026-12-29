"""Run a tool call in the library its keys belong to.

Zotero addresses every item and collection as (library, key), but a tool call
carries only the key, and the library came from whatever was active. A key
from a group library, which ``zotero_search_items(search_all_libraries=True)``
or a Zotero link readily supplies, then answered "No item found" for an item
that is plainly there, unless the caller had thought to switch first.

In local mode ``zotero.sqlite`` knows which library holds a key, so
:func:`follow_keys` looks it up and scopes that one call to it. The active
library is left as it was, and the answer says which library it came from:
a group library is shared, and a write there is seen by its members.

A call is rerouted only when there is nothing to guess:

* keys that all exist in the active library keep the call there;
* otherwise exactly one other library must hold every key that was found.

Anything else, web mode included, runs exactly as before. When the keys turn
out to be in different libraries the answer also says which is where: filing
a personal item into a shared collection otherwise reads "Collection not
found", when the item has to be copied over first.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from typing import Any, NamedTuple

from zotero_mcp import client as _client
from zotero_mcp.utils import is_local_mode

logger = logging.getLogger(__name__)

#: Parameters that carry item, attachment, annotation or collection keys. The
#: collection ones also accept names and paths, which :data:`_KEY` filters out.
KEY_PARAMS = (
    "item_key", "item_keys", "attachment_key", "annotation_key",
    "parent_key", "related_item_key", "keeper_key", "duplicate_keys",
    "collection_key", "parent_collection", "collections", "add_to", "remove_from",
)

#: Parameters by which a tool names its libraries itself; such a call is left alone.
_EXPLICIT_LIBRARY_PARAMS = ("source_library_id", "target_library_id", "library_id")

#: Zotero's object keys: 8 characters, without the look-alikes 0, 1 and O.
_KEY = re.compile(r"[2-9A-NP-Z]{8}")


def _keys_in(value: Any) -> list[str]:
    """The Zotero keys in one argument: a key, a list, or either as JSON/CSV text."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return _keys_in(json.loads(text))
            except ValueError:
                return []
        parts = [part.strip() for part in text.split(",")]
    elif isinstance(value, (list, tuple)):
        parts = [part.strip() for part in value if isinstance(part, str)]
    else:
        return []
    return [part for part in parts if _KEY.fullmatch(part)]


class CallLibrary(NamedTuple):
    """Where a call's keys live, as far as it changes anything."""

    #: (group_id, name) of the library to run the call in; None for the active
    #: one. ``group_id`` is 0 for the personal library, as everywhere else.
    target: tuple[int, str] | None = None
    #: What to add to the answer when no one library holds all the keys.
    note: str = ""


def _describe(group_id: int, name: str) -> str:
    return f"group library \"{name}\" (groupID={group_id})" if group_id else "My Library"


def _split_note(homes: dict[str, dict[int, str]]) -> str:
    from zotero_mcp.toolsets import TOOLSETS_ENV_VAR, resolve_enabled

    where = "; ".join(
        f"{key} in {' and '.join(_describe(*home) for home in sorted(libraries.items()))}"
        for key, libraries in homes.items()
    )
    enable = (
        "" if "libraries-copy" in resolve_enabled()
        else f" (enable it with {TOOLSETS_ENV_VAR}=default,libraries-copy)"
    )
    return (
        f"**Note:** these keys are in different libraries: {where}. A collection "
        "holds only items of its own library; zotero_copy_items_between_libraries"
        f"{enable} copies items into another one."
    )


def library_of_call(arguments: dict[str, Any]) -> CallLibrary:
    """Work out which library a call's keys belong to."""
    if any(arguments.get(name) is not None for name in _EXPLICIT_LIBRARY_PARAMS):
        return CallLibrary()
    keys = [key for name in KEY_PARAMS for key in _keys_in(arguments.get(name))]
    if not keys or not is_local_mode():
        return CallLibrary()

    from zotero_mcp.local_db import get_local_zotero_reader

    reader = get_local_zotero_reader()
    if reader is None:
        return CallLibrary()
    try:
        homes = reader.find_key_libraries(keys)
    finally:
        reader.close()
    if not homes:
        return CallLibrary()

    shared = set.intersection(*(set(home) for home in homes.values()))
    if not shared:
        return CallLibrary(note=_split_note(homes))
    if _client.get_active_group_id() in shared or len(shared) > 1:
        return CallLibrary()
    group_id = shared.pop()
    return CallLibrary(target=(group_id, next(iter(homes.values()))[group_id]))


def _append(result: Any, line: str) -> Any:
    """Add a line to a text answer; leave JSON and anything else as it is."""
    if not line or not isinstance(result, str) or result.lstrip().startswith(("{", "[")):
        return result
    return f"{result}\n\n{line}"


def follow_keys(fn):
    """Wrap a tool so a call runs in the library that holds the keys it names."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            found = library_of_call(kwargs)
        except Exception as e:
            # Routing is a convenience: without it the call still runs, in
            # the active library, and reports its own errors.
            logger.debug("Could not look up the library of a call's keys: %s", e)
            found = CallLibrary()
        if found.target is None:
            return _append(fn(*args, **kwargs), found.note)
        group_id, name = found.target
        library = (str(group_id), "group") if group_id else ("0", "user")
        with _client.call_library(*library):
            return _append(fn(*args, **kwargs), f"**Library:** {_describe(group_id, name)}")

    return wrapper
