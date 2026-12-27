"""GET /health on the HTTP transports answers without credentials (#960)."""

import inspect
import sys

import pytest
from fastmcp import FastMCP
from starlette.testclient import TestClient

from zotero_mcp._http_auth import HEALTH_PATH, configure_http_auth, register_health_route

TOKEN_ENV = "ZOTERO_MCP_AUTH_TOKEN"
TOKEN = "synthetic-test-secret_0123456789"
ACCEPT_HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def protected(monkeypatch):
    """A server that requires the shared secret, with the health route added."""
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    server = FastMCP("Health route fixture")

    @server.tool
    def private_fixture_tool() -> str:
        """Return a synthetic private value."""
        return "private-fixture-result"

    configure_http_auth(server, "0.0.0.0")
    register_health_route(server)
    return server


@pytest.mark.parametrize(("transport", "path"), [("streamable-http", "/mcp"), ("sse", "/sse/")])
def test_health_answers_without_a_token(protected, transport, path):
    app = protected.http_app(transport=transport, path=path)
    with TestClient(app) as client:
        response = client.get(HEALTH_PATH)
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert "private_fixture" not in response.text
    assert TOKEN not in response.text


def test_mcp_endpoint_still_requires_the_token(protected):
    app = protected.http_app(path="/mcp", stateless_http=False)
    with TestClient(app) as client:
        response = client.post(
            "/mcp", headers=ACCEPT_HEADERS,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert response.status_code == 401
    assert "private_fixture" not in response.text


def test_health_is_read_only(protected):
    app = protected.http_app(path="/mcp")
    with TestClient(app) as client:
        assert client.post(HEALTH_PATH).status_code == 405
        assert client.head(HEALTH_PATH).status_code == 200


def test_registering_twice_adds_one_route():
    server = FastMCP("Idempotence fixture")
    register_health_route(server)
    register_health_route(server)
    paths = [getattr(route, "path", None) for route in server._additional_http_routes]
    assert paths.count(HEALTH_PATH) == 1


def test_host_origin_guard_still_applies():
    server = FastMCP("Guard fixture")
    register_health_route(server)
    if "host_origin_protection" not in inspect.signature(server.http_app).parameters:
        pytest.skip("this FastMCP has no Host/Origin guard")
    app = server.http_app(host_origin_protection="auto")
    with TestClient(app, base_url="http://127.0.0.1:8799") as client:
        assert client.get(HEALTH_PATH).status_code == 200
        rebound = client.get(HEALTH_PATH, headers={"Host": "attacker.example"})
    assert rebound.status_code != 200


@pytest.mark.parametrize(("transport", "expected"), [("streamable-http", True), ("stdio", False)])
def test_serve_adds_the_route_only_for_http(monkeypatch, transport, expected):
    from zotero_mcp import cli
    from zotero_mcp import server as server_module

    fresh = FastMCP("CLI wiring fixture")
    monkeypatch.setattr(server_module, "mcp", fresh)
    monkeypatch.setattr(fresh, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "setup_zotero_environment", lambda **kwargs: None)
    monkeypatch.setattr(cli, "_preimport_semantic_search_on_main_thread", lambda: None)
    monkeypatch.setattr(cli, "_warmup_reranker_in_background", lambda: None)
    monkeypatch.setattr("zotero_mcp.toolsets.apply_toolsets", lambda *args, **kwargs: None)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["zotero-mcp", "serve", "--transport", transport, "--host", "127.0.0.1"])
    cli.main()
    paths = [getattr(route, "path", None) for route in fresh._additional_http_routes]
    assert (HEALTH_PATH in paths) is expected
