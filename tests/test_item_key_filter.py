"""An itemKey filter in which no key is valid must not page through the whole library."""

from zotero_mcp import utils


class _Library:
    """Answers like Zotero's local API: an itemKey filter without one valid key is dropped."""

    def __init__(self, n=250):
        alphabet = "23456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
        self.rows = [{"key": "KEY" + "".join(alphabet[i // 33 ** p % 33] for p in range(5))} for i in range(n)]
        self.calls = []

    def items(self, start=0, limit=100, itemKey=None, **_kw):
        self.calls.append(itemKey)
        wanted = set(utils._valid_item_keys(itemKey or ""))
        rows = [r for r in self.rows if r["key"] in wanted] if wanted else self.rows
        return rows[start:start + limit]


def test_valid_item_keys():
    assert utils._valid_item_keys("ABCD2345,abcd2345,ABCD1234,ABCDO234,ABC") == ["ABCD2345"]
    assert utils._valid_item_keys([" ABCD2345 ", None]) == ["ABCD2345"]


def test_only_invalid_keys_read_one_page_not_the_library():
    lib = _Library()
    assert len(utils._paginate(lib.items, itemKey="ABCD1234")) == 100
    assert lib.calls == ["ABCD1234"]


def test_a_valid_key_pages_as_before():
    lib = _Library()
    key = lib.rows[5]["key"]
    assert utils._paginate(lib.items, itemKey=f"{key},abcd2345") == [{"key": key}]
    assert lib.calls == [f"{key},abcd2345"]


def test_without_itemkey_paging_is_unchanged():
    lib = _Library()
    assert len(utils._paginate(lib.items)) == 250
