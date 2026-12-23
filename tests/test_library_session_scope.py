"""zotero_switch_library on a shared HTTP server stays within the client
session that made it (#739).

The active library was one process-wide dict, so over streamable HTTP or
SSE one client's switch silently re-scoped every other client's reads and
writes. A switch made in an HTTP client session is now kept for that
session; stdio and in-memory clients keep the process-wide library, as before.
Over streamable HTTP, ``serve`` keeps clients on the protocol versions that have
a session, and a request without one cannot switch.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("fastmcp")
httpx = pytest.importorskip("httpx")

from fastmcp import Client  # noqa: E402
try:  # fastmcp 4 only; CI installs fastmcp<4
    from fastmcp.utilities.tests import asgi_server  # noqa: E402
except ImportError:
    asgi_server = None
needs_asgi_server = pytest.mark.skipif(asgi_server is None, reason="fastmcp.utilities.tests.asgi_server is fastmcp 4 only")

from zotero_mcp import client as _client  # noqa: E402
from zotero_mcp._app import _ZoteroMCP  # noqa: E402
from zotero_mcp._context import Context  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_library_state(monkeypatch):
    monkeypatch.setattr(_client, "_active_library_override", {})
    monkeypatch.setattr(_client, "_session_library_overrides", {}, raising=False)


def _server():
    # No application lifespan: nothing here may start a semantic update.
    server = _ZoteroMCP("library scope probe")

    @server.tool(name="switch")
    def switch(library_id: str, ctx: Context) -> str:
        _client.set_active_library(library_id, "group")
        return "ok"

    @server.tool(name="active")
    def active() -> str:
        return json.dumps({
            "library": _client.get_active_library(),
            "group": _client.get_active_group_id(),
        })

    return server


def _data(result):
    return json.loads(result.content[0].text)  # tools advertise no output schema: text only


@needs_asgi_server
def test_sse_clients_keep_their_own_library():
    async def run():
        async with asgi_server(_server(), transport="sse") as srv:
            async with srv.client() as a, srv.client() as b:
                await a.call_tool("switch", {"library_id": "111"})
                await b.call_tool("switch", {"library_id": "222"})
                return (
                    _data(await a.call_tool("active", {})),
                    _data(await b.call_tool("active", {})),
                )

    a, b = asyncio.run(run())

    assert a["group"] == 111
    assert b["group"] == 222
    assert _client._active_library_override == {}


@needs_asgi_server
def test_a_switch_in_one_session_leaves_another_on_the_default():
    async def run():
        async with asgi_server(_server(), transport="sse") as srv:
            async with srv.client() as a, srv.client() as b:
                await a.call_tool("switch", {"library_id": "111"})
                return _data(await b.call_tool("active", {}))

    assert asyncio.run(run()) == {"library": {}, "group": 0}


_ACCEPT = {"accept": "application/json, text/event-stream",
           "content-type": "application/json"}


async def _rpc(http, session, rpc_id, method, params):
    headers = dict(_ACCEPT, **({"mcp-session-id": session} if session else {}))
    body = {"jsonrpc": "2.0", "method": method, "params": params}
    if rpc_id is not None:
        body["id"] = rpc_id
    resp = await http.post("/mcp", json=body, headers=headers)
    resp.raise_for_status()
    if rpc_id is None:
        return resp, None
    text = resp.text
    if "data:" in text:
        text = next(ln[5:] for ln in text.splitlines() if ln.startswith("data:"))
    return resp, json.loads(text)["result"]


async def _handshake_session(http):
    resp, _ = await _rpc(http, None, 1, "initialize", {
        "protocolVersion": "2025-11-25", "capabilities": {},
        "clientInfo": {"name": "probe", "version": "1"},
    })
    session = resp.headers["mcp-session-id"]
    await _rpc(http, session, None, "notifications/initialized", {})
    return session


async def _call(http, session, name, args):
    _, result = await _rpc(http, session, 2, "tools/call", {"name": name, "arguments": args})
    return json.loads(result["content"][0]["text"]) if name == "active" else result


@needs_asgi_server
def test_streamable_http_sessions_keep_their_own_library():
    async def run():
        async with asgi_server(_server(), transport="streamable-http") as srv:
            transport = httpx.ASGITransport(app=srv.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
                a = await _handshake_session(http)
                b = await _handshake_session(http)
                await _call(http, a, "switch", {"library_id": "111"})
                return await _call(http, a, "active", {}), await _call(http, b, "active", {})

    a, b = asyncio.run(run())

    assert a["group"] == 111
    assert b["group"] == 0


def test_in_memory_and_stdio_keep_the_process_wide_library():
    async def run():
        server = _server()
        async with Client(server) as a:
            await a.call_tool("switch", {"library_id": "333"})
        async with Client(server) as b:
            return _data(await b.call_tool("active", {}))

    assert asyncio.run(run())["group"] == 333
    assert _client._active_library_override["library_id"] == "333"


@pytest.fixture
def switching_server(monkeypatch):
    """A server with the real zotero_switch_library, where every library exists."""
    from zotero_mcp.tools import retrieval

    monkeypatch.setattr(retrieval, "validate_library_switch", lambda *a: None)
    monkeypatch.setattr(retrieval._library, "get_library_backend", lambda: SimpleNamespace(name="sqlite"))
    server = _server()
    server.tool(name="zotero_switch_library")(getattr(retrieval.switch_library, "fn", retrieval.switch_library))
    return server


def _switch_in_one_of_two_clients(server, **serve):
    """The switch's answer, and the group each of two clients of one server works in afterwards."""

    async def run():
        async with asgi_server(server, transport="streamable-http", **serve) as srv:
            async with srv.client() as a, srv.client() as b:
                answer = await a.call_tool("zotero_switch_library", {"library_id": "111"})
                groups = [_data(await c.call_tool("active", {}))["group"] for c in (a, b)]
                return answer.content[0].text, groups

    return asyncio.run(run())


@needs_asgi_server
def test_as_served_a_default_client_gets_a_session_and_switches_alone(switching_server):
    from zotero_mcp._http_sessions import handshake_only_kwargs

    answer, groups = _switch_in_one_of_two_clients(switching_server, **handshake_only_kwargs(switching_server))

    assert answer.startswith("Successfully switched")
    assert groups == [111, 0]
    assert _client._active_library_override == {}


@needs_asgi_server
def test_a_switch_without_a_session_is_refused(switching_server):
    answer, groups = _switch_in_one_of_two_clients(switching_server)

    assert answer.startswith("Error: the library was not switched")
    assert groups == [0, 0]


@needs_asgi_server
@pytest.mark.parametrize(
    "body, request_id",
    [
        (b'{"jsonrpc": "2.0", "id": 7, "method": "server/discover"}', 7),
        (b'{"jsonrpc": "2.0", "method": "notifications/x"}', None),
        (b"[]", None),
        (b"not json", None),
    ],
)
def test_the_sessionless_protocol_is_answered_with_the_versions_served(body, request_id):
    from zotero_mcp._http_sessions import handshake_only_kwargs

    async def run():
        server = _server()
        async with asgi_server(server, transport="streamable-http", **handshake_only_kwargs(server)) as srv:
            transport = httpx.ASGITransport(app=srv.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
                return await http.post("/mcp", content=body, headers={**_ACCEPT, "mcp-protocol-version": "2026-07-28"})

    response = asyncio.run(run())

    assert response.status_code == 400
    answer = response.json()
    assert answer["id"] == request_id
    assert answer["error"]["code"] == -32022
    assert "2025-11-25" in answer["error"]["data"]["supported"]
    assert "2026-07-28" not in answer["error"]["data"]["supported"]


def test_serve_keeps_streamable_http_clients_on_the_handshake(monkeypatch):
    import sys

    from zotero_mcp import cli, server
    from zotero_mcp._http_sessions import HandshakeOnlyMiddleware, _handshake_versions

    ran = {}
    monkeypatch.setattr(cli, "setup_zotero_environment", lambda **kw: None)
    monkeypatch.setattr(cli, "_warmup_reranker_in_background", lambda: None)
    monkeypatch.setattr(cli, "_preimport_semantic_search_on_main_thread", lambda: None)
    monkeypatch.setattr("zotero_mcp.toolsets.apply_toolsets", lambda *a, **kw: None)
    monkeypatch.setattr(server.mcp, "run", lambda **kw: ran.update(kw))
    monkeypatch.setattr(sys, "argv", ["zotero-mcp", "serve", "--transport", "streamable-http"])
    cli.main()

    kept = [m for m in ran.get("middleware", []) if m.cls is HandshakeOnlyMiddleware]
    assert len(kept) == (1 if _handshake_versions() else 0)


def test_session_overrides_are_bounded(monkeypatch):
    monkeypatch.setattr(_client, "_MAX_SESSION_OVERRIDES", 2)
    for session in ("s1", "s2", "s3"):
        with _client.library_session(session):
            _client.set_active_library(session, "group")

    assert list(_client._session_library_overrides) == ["s2", "s3"]
    with _client.library_session("s3"):
        assert _client.get_active_library()["library_id"] == "s3"
        _client.clear_active_library()
        assert _client.get_active_library() == {}
    assert _client._active_library_override == {}
