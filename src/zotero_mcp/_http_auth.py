"""Shared-secret authentication and bind safeguards for HTTP transports."""

import hashlib
import hmac
import ipaddress
import os
import re
import sys

from fastmcp.server.auth import AccessToken, TokenVerifier

_TOKEN_ENV = "ZOTERO_MCP_AUTH_TOKEN"

#: Liveness path served on the HTTP transports without credentials (#960).
HEALTH_PATH = "/health"


def validate_auth_token(value: object) -> str:
    """Reject malformed secrets without including their contents in errors."""
    # RFC 6750 bearer credentials. Do not trim or coerce configured secrets:
    # a JSON null/number or an accidental newline must not become a credential.
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value):
        raise ValueError(
            f"{_TOKEN_ENV} must be a non-empty bearer token string with no whitespace. "
            "Remove the setting to disable shared-secret authentication."
        )
    return value


class _SharedSecretVerifier(TokenVerifier):
    """Verify a single configured secret without retaining its plaintext."""

    def __init__(self, token: str):
        super().__init__(required_scopes=[])
        self._token_digest = hashlib.sha256(token.encode("utf-8")).digest()

    async def verify_token(self, token: str) -> AccessToken | None:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        if not hmac.compare_digest(digest, self._token_digest):
            return None
        return AccessToken(token=token, client_id="zotero-mcp", scopes=[])


def register_health_route(mcp) -> None:
    """Serve `GET /health` without credentials, for container health checks (#960).

    An orchestrator probing a container usually has no bearer token. FastMCP's
    auth guards the MCP endpoint only, so a custom route answers without one.
    The answer is a fixed `{"status": "ok"}`: no version, library, tool or
    configuration details, so a caller without the token learns only that the
    process is serving HTTP. The Host/Origin guard, when on, still applies.

    Calling it twice does not add a second route.
    """
    routes = getattr(mcp, "_additional_http_routes", [])
    if any(getattr(route, "path", None) == HEALTH_PATH for route in routes):
        return
    from starlette.responses import JSONResponse

    @mcp.custom_route(HEALTH_PATH, methods=["GET"], include_in_schema=False)
    async def _health(request):
        return JSONResponse({"status": "ok"})


def _is_loopback_host(host: str) -> bool:
    """Recognize explicit loopback addresses without trusting DNS aliases."""
    if host.lower().removesuffix(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.removeprefix("[").removesuffix("]")).is_loopback
    except ValueError:
        return False


def configure_http_auth(mcp, host: str, allow_unauthenticated: bool = False) -> None:
    """Configure authentication before FastMCP constructs either HTTP app."""
    token = os.environ.get(_TOKEN_ENV)
    if token is not None:
        mcp.auth = _SharedSecretVerifier(validate_auth_token(token))

    # Preserve an auth provider configured by FastMCP itself when no shared
    # secret is supplied. The escape hatch never disables configured auth.
    if mcp.auth is not None:
        return
    if not _is_loopback_host(host) and not allow_unauthenticated:
        raise ValueError(
            "Refusing to serve unauthenticated HTTP on a non-loopback host. "
            f"Set {_TOKEN_ENV} (generate one with: python -c "
            "'import secrets; print(secrets.token_urlsafe(32))'), "
            "use --host 127.0.0.1, or explicitly opt in with --allow-unauthenticated."
        )
    print(
        "Warning: HTTP authentication is disabled. Anyone who can reach this "
        "listener, including through a tunnel, can use its enabled tools. "
        f"Set {_TOKEN_ENV} to require a bearer token.",
        file=sys.stderr,
    )
