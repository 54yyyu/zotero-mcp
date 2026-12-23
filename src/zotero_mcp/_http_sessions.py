"""Keep streamable HTTP clients on the protocol versions that have a session.

``zotero_switch_library`` sets the library of every later call from the same
client, so the server must be able to tell its clients apart. Up to protocol
2025-11-25 a client starts with an ``initialize`` handshake and names its
session in each request. The 2026-07-28 protocol has neither: nothing in a
request says which client sent it. FastMCP 4 serves both and leaves the choice
to the client, and current clients choose the newer one.

So a request in the newer protocol is answered here as the protocol asks a
server to answer a version it does not speak, with the versions it does speak.
Clients then use the handshake.
"""

import inspect
import json
from typing import Any

#: A longer body is not read for the request's id; the error then carries none.
_MAX_BODY = 1_000_000


def _handshake_versions() -> tuple[str, ...]:
    """The protocol versions with a session; empty before FastMCP 4, which speaks no others."""
    try:
        from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS
    except ImportError:
        return ()
    return tuple(HANDSHAKE_PROTOCOL_VERSIONS)


class HandshakeOnlyMiddleware:
    """ASGI middleware that refuses requests in a protocol version without a session."""

    def __init__(self, app: Any, versions: tuple[str, ...]) -> None:
        self.app = app
        self.versions = versions

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        headers = dict(scope.get("headers") or []) if scope["type"] == "http" else {}
        # A client that shakes hands may leave the header out, so only a named version counts.
        version = headers.get(b"mcp-protocol-version", b"").decode("latin-1").strip()
        if not version or version in self.versions:
            await self.app(scope, receive, send)
            return

        from mcp_types import UNSUPPORTED_PROTOCOL_VERSION
        from starlette.responses import JSONResponse

        response = JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": await _request_id(receive),
                "error": {
                    "code": UNSUPPORTED_PROTOCOL_VERSION,
                    "message": "Unsupported protocol version",
                    "data": {"supported": list(self.versions), "requested": version},
                },
            },
            status_code=400,
        )
        await response(scope, receive, send)


async def _request_id(receive: Any) -> str | int | None:
    """The id of the JSON-RPC request being received, which its error must repeat."""
    body = b""
    while True:
        message = await receive()
        if message["type"] != "http.request":
            return None
        body += message.get("body", b"")
        if len(body) > _MAX_BODY:
            return None
        if not message.get("more_body"):
            break
    try:
        request_id = json.loads(body).get("id")
    except (ValueError, AttributeError):
        return None
    return request_id if isinstance(request_id, (str, int)) else None


def handshake_only_kwargs(server: Any) -> dict[str, Any]:
    """Keyword arguments for ``server.run`` that keep streamable HTTP clients on the handshake."""
    versions = _handshake_versions()
    if not versions or "middleware" not in inspect.signature(server.run_http_async).parameters:
        return {}
    from starlette.middleware import Middleware

    return {"middleware": [Middleware(HandshakeOnlyMiddleware, versions=versions)]}
