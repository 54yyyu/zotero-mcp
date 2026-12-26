"""The write report asks the web API and the WebDAV server whether the credentials work."""

from types import SimpleNamespace

import pytest
import requests
from conftest import DummyContext

from zotero_mcp import cli, server
from zotero_mcp import client as _client

# Taken at import, before conftest pins it.
_REAL_CHECK = _client._check_web_key


def _response(status=200, access=None):
    return SimpleNamespace(ok=status < 400, status_code=status, json=lambda: {"access": access})


@pytest.fixture
def network(monkeypatch):
    """Web and WebDAV credentials, with both servers faked; returns what each answers and got."""
    for name, value in {
        "ZOTERO_LIBRARY_ID": "123",
        "ZOTERO_API_KEY": "secret-key",
        "ZOTERO_WEBDAV_URL": "https://dav.example/zotero",
        "ZOTERO_WEBDAV_USERNAME": "u",
        "ZOTERO_WEBDAV_PASSWORD": "secret-password",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("ZOTERO_API_URL", "ZOTERO_LIBRARY_TYPE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_client, "_check_web_key", _REAL_CHECK)
    net = SimpleNamespace(
        web=_response(access={"user": {"library": True, "write": True}}), dav=_response(207), calls=[]
    )

    def answer(which):
        def send(*args, **kwargs):
            net.calls.append((args, kwargs))
            reply = getattr(net, which)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return send

    monkeypatch.setattr(requests, "get", answer("web"))
    monkeypatch.setattr(requests, "request", answer("dav"))
    return net


def test_working_credentials(network):
    report = server.write_capabilities(ctx=DummyContext())
    assert "- Web API credentials: set, key accepted (read/write)" in report
    assert "- WebDAV login: accepted" in report
    assert "secret" not in report
    (web_args, web_kwargs), (dav_args, dav_kwargs) = network.calls
    assert web_args == ("https://api.zotero.org/keys/current",)
    assert web_kwargs["headers"] == {"Zotero-API-Key": "secret-key"}
    assert dav_args == ("PROPFIND", "https://dav.example/zotero/")
    assert dav_kwargs["headers"] == {"Depth": "0"}


@pytest.mark.parametrize("web, expected", [
    (_response(403), "rejects the key (HTTP 403)"),
    (_response(access={"user": {"library": True}}), "the key is read-only for this library"),
    (_response(access={"groups": {"all": {"library": True, "write": True}}}), "no access to this library"),
])
def test_a_key_that_cannot_write_is_reported(network, web, expected):
    network.web = web
    report = server.write_capabilities(ctx=DummyContext())
    assert expected in report
    assert "writes through the web API will fail" in report


@pytest.mark.parametrize("groups, expected", [
    ({"123": {"library": True, "write": True}}, "read/write"),
    ({"all": {"library": True, "write": False}}, "read-only"),
    ({"999": {"library": True, "write": True}}, "no access"),
])
def test_a_group_library_is_checked_against_the_group(network, monkeypatch, groups, expected):
    monkeypatch.setenv("ZOTERO_LIBRARY_TYPE", "group")
    network.web = _response(access={"user": {"library": True, "write": True}, "groups": groups})
    assert _client.get_write_capabilities()["web_key_check"] == (expected, "")


@pytest.mark.parametrize("answer, detail", [
    (requests.ConnectionError("no route to host"), "ConnectionError"),
    (_response(503), "HTTP 503"),
])
def test_no_answer_is_not_reported_as_a_bad_key(network, answer, detail):
    network.web = network.dav = answer
    report = server.write_capabilities(ctx=DummyContext())
    assert f"- Web API credentials: set, but the key could not be checked ({detail})" in report
    assert f"- WebDAV login: could not be checked ({detail})" in report


def test_a_rejected_webdav_login_is_reported_by_the_cli_too(network, capsys):
    network.dav = _response(401)
    cli._print_write_capabilities(_client.get_write_capabilities())
    out = capsys.readouterr().out
    assert "Web API credentials:   set, key accepted (read/write)" in out
    assert "WebDAV login:          rejected (HTTP 401)" in out


def test_a_self_hosted_api_is_asked_instead(network, monkeypatch):
    monkeypatch.setenv("ZOTERO_API_URL", "https://zotero.example/api/")
    _client.get_write_capabilities()
    assert network.calls[0][0] == ("https://zotero.example/api/keys/current",)


def test_no_request_without_the_probe(network):
    caps = _client.get_write_capabilities(probe=False)
    assert network.calls == []
    assert caps["web_key_check"] is None and caps["webdav_check"] is None
