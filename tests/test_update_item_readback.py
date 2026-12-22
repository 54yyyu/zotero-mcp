"""The update tool reports stored metadata after a successful write (#958)."""

from copy import deepcopy
from unittest.mock import Mock

import pytest
from conftest import DummyContext, _FakeResponse

from zotero_mcp import server
from zotero_mcp.tools import _helpers


@pytest.fixture
def writer(monkeypatch):
    writer = Mock()
    reader = Mock()
    monkeypatch.setattr(_helpers, "_get_write_client", lambda ctx: (reader, writer))
    writer.update_item.return_value = _FakeResponse(204)
    return writer


def _item(**fields):
    data = {"itemType": "webpage", "title": "Before", "extra": "", **fields}
    return {"key": "WEBP1234", "data": data}


def _update(**kwargs):
    return server.update_item(item_key="WEBP1234", ctx=DummyContext(), **kwargs)


@pytest.mark.parametrize("field", ["access_date", "accessDate"])
def test_readback_reports_the_date_zotero_actually_stored(writer, field):
    writer.item.side_effect = [_item(accessDate=""), _item(accessDate="2026-12-01T00:00:00Z")]

    result = _update(fields={field: "2026-12"})

    assert writer.item.call_count == 2
    writer.update_item.assert_called_once()
    assert writer.update_item.call_args.args[0]["data"]["accessDate"] == "2026-12"
    assert "**access_date**: '' -> '2026-12-01T00:00:00Z' (requested '2026-12')" in result


def test_readback_reports_both_fields_when_zotero_moves_an_extra_line(writer):
    writer.item.side_effect = [
        _item(extra="accessed: 2026-12\nOther text", version=1, dateModified="old"),
        _item(title="After", extra="Other text", accessDate="2026-12-01T00:00:00Z", version=2, dateModified="new"),
    ]

    result = _update(fields={"title": "After"})

    assert "**title**: 'Before' -> 'After'" in result
    assert "**extra**" in result and "-> 'Other text'" in result
    assert "**access_date**: (none) -> '2026-12-01T00:00:00Z'" in result
    assert "dateModified" not in result and "**version**" not in result


def test_readback_reports_extra_that_is_moved_during_the_same_write(writer):
    writer.item.side_effect = [_item(), _item(accessDate="2026-12-01T00:00:00Z", extra="Other text")]

    result = _update(fields={"extra": "accessed: 2026-12\nOther text"})

    assert "**extra**: '' -> 'Other text' (requested 'accessed: 2026-12\nOther text')" in result
    assert "**access_date**: (none) -> '2026-12-01T00:00:00Z'" in result


def test_readback_uses_zotero_url_redaction_for_attachments(writer):
    signed = "https://example.test/paper.pdf?X-Amz-Signature=secret"
    writer.item.side_effect = [_item(itemType="attachment"), _item(itemType="attachment", url=signed)]

    result = _update(fields={"url": "https://example.test/paper.pdf"})

    assert "redacted signed attachment URL" in result
    assert signed not in result


def test_readback_reports_value_retained_when_zotero_ignores_requested_change(writer):
    item = _item()
    writer.item.side_effect = [deepcopy(item), deepcopy(item)]

    result = _update(fields={"title": "Rejected title"})

    assert "Successfully updated" not in result
    assert "**title**: remained 'Before' (requested 'Rejected title')" in result
    writer.update_item.assert_called_once()


def test_readback_reports_tag_list_when_zotero_stores_different_tags(writer):
    writer.item.side_effect = [_item(tags=[{"tag": "old"}]), _item(tags=[{"tag": "new"}])]

    result = _update(add_tags=["new", "missing"])

    assert "**tags**: ['old'] -> ['new']" in result
    assert "requested ['missing', 'new', 'old']" in result


@pytest.mark.parametrize("readback", [RuntimeError("temporary failure"), {}])
def test_failed_readback_distinguishes_accepted_write_from_unverified_values(writer, readback):
    writer.item.side_effect = [_item(), readback]

    result = _update(fields={"title": "Unverified title"})

    assert "accepted the update" in result
    assert "could not verify the stored values" in result
    assert "Unverified title" not in result
    writer.update_item.assert_called_once()


def test_same_value_and_failed_write_do_not_read_back(writer):
    writer.item.return_value = _item()

    assert _update(fields={"title": "Before"}) == "No changes to apply."
    writer.item.assert_called_once_with("WEBP1234")
    writer.update_item.assert_not_called()

    writer.item.reset_mock()
    writer.update_item.return_value = _FakeResponse(500)
    assert "Failed to update item" in _update(fields={"title": "After"})
    writer.item.assert_called_once_with("WEBP1234")
