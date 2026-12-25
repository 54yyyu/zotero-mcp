"""FastMCP application instance and server lifecycle."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from zotero_mcp import _serverless
from zotero_mcp._context import sync_context
from zotero_mcp._version import __version__
from zotero_mcp.utils import is_local_mode

# Configure logging from environment variable
# Set ZOTERO_MCP_LOG_LEVEL=DEBUG in Claude Desktop config to enable debug logs
_log_level = os.environ.get("ZOTERO_MCP_LOG_LEVEL", "WARNING").upper()
logging.basicConfig(
    level=getattr(logging, _log_level, logging.WARNING),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stderr,
)


def _semantic_update_command() -> list[str] | None:
    """The ``update-db`` command line if a semantic auto-update is due, else None.

    Decided from the config file alone: ``config_light`` imports nothing
    third-party, so a server with no update due never loads ChromaDB (#485).
    The update itself runs in a child process (``_spawn_semantic_update``).
    """
    from zotero_mcp.config_light import should_update

    config_path = Path.home() / ".config" / "zotero-mcp" / "config.json"
    if not config_path.exists():
        return None

    try:
        with open(config_path) as f:
            cfg = json.load(f)
        update_cfg = cfg.get("semantic_search", {}).get("update_config", {})
    except Exception:
        # An unreadable config cannot say an update is due, and guessing "yes"
        # here is what would drag the heavy work back in on every startup.
        return None

    if not should_update(update_cfg):
        return None

    cmd = [sys.executable, "-m", "zotero_mcp.cli", "update-db", "--automatic"]
    if is_local_mode():
        cmd.append("--fulltext")
    return cmd


def _spawn_semantic_update(cmd: list[str]) -> subprocess.Popen:
    """Start the update in its own process, output piped back to us.

    Out of process because in a worker thread it shares this interpreter: a
    native call that holds the GIL (model and index loading, ChromaDB) or, on
    Windows, a DLL load stalls the event loop too, so the server could not
    answer ``initialize`` until the update finished and the client gave up
    (#706, #485).

    stdin is DEVNULL and stdout/stderr are a pipe to us, never the client's
    pipes: a child that outlived the server would otherwise hold them open
    and the client would never see the connection close (#431).

    On POSIX the child leads its own session, so ``_stop_semantic_update`` can
    signal it together with the processes it started (the extraction pool).
    """
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        start_new_session=os.name != "nt",
        # A console child of a windowless server would open a console window.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _signal_update_tree(proc: subprocess.Popen, force: bool) -> None:
    """Signal the update child and every process it started."""
    if os.name == "nt":
        # TerminateProcess reaches one process only; taskkill /T walks the tree.
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
        return
    import signal

    try:
        # The child is its session's leader, so its pid is the group's id.
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
    except ProcessLookupError:
        pass
    except Exception:
        if proc.poll() is None:
            proc.kill() if force else proc.terminate()


def _stop_semantic_update(proc: subprocess.Popen, grace: float = 3.0) -> None:
    """Stop an unfinished update together with its worker processes.

    Terminating the child alone orphaned its extraction pool: the workers
    lived on, and they held the write end of the output pipe, so whoever was
    reading it never saw it close and the server could not exit.

    Call it only for a child that is still running. Workers that outlast the
    child's own exit (one in the middle of a PDF, the resource tracker) are
    killed right after it.
    """
    _signal_update_tree(proc, force=False)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal_update_tree(proc, force=True)
    else:
        if os.name != "nt":
            _signal_update_tree(proc, force=True)


def _relay_update_output(proc: subprocess.Popen) -> None:
    """Copy the child's output to our stderr (the client's log) until it exits."""
    try:
        for line in proc.stdout:
            sys.stderr.write(line)
    except ValueError:
        return  # our stderr was closed under us at interpreter exit
    returncode = proc.wait()
    if returncode != 0:
        sys.stderr.write(f"Warning: semantic search auto-update exited with code {returncode}\n")


@asynccontextmanager
async def server_lifespan(server: "FastMCP"):
    """Manage server startup and shutdown lifecycle.

    The semantic auto-update runs as a child ``zotero-mcp update-db`` process
    (see ``_spawn_semantic_update``), with only the relay of its output on a
    daemon thread, so nothing it does can hold up the MCP handshake (#706) or,
    should something keep the pipe open, the server's exit.
    The update lock in ``update_database`` still keeps it from racing a
    manual ``update-db`` or another server.

    On shutdown an unfinished update is stopped, workers included
    (``_stop_semantic_update``): ChromaDB (SQLite WAL) is crash-safe, so it
    simply resumes on the next startup.
    """
    sys.stderr.write("Starting Zotero MCP server...\n")
    update_proc: subprocess.Popen | None = None
    # Semantic search runs ChromaDB in a worker that exits when idle, so a
    # server that searched once does not hold the index's memory for days.
    from zotero_mcp import chroma_worker

    chroma_worker.enable_worker_mode()

    async def _background_update():
        nonlocal update_proc
        try:
            cmd = _semantic_update_command()
            if cmd is None:
                return
            sys.stderr.write("Auto-updating semantic search database...\n")
            update_proc = _spawn_semantic_update(cmd)
            threading.Thread(
                target=_relay_update_output, args=(update_proc,),
                name="zotero-mcp-update-relay", daemon=True,
            ).start()
        except Exception as e:
            sys.stderr.write(f"Warning: Could not run semantic search auto-update: {e}\n")

    async def _refresh_schema():
        # TTL-gated conditional GET; degrades to the vendored floor on failure.
        try:
            from zotero_mcp import schema
            if await asyncio.to_thread(schema.refresh) == "offline":
                sys.stderr.write(
                    "Warning: could not refresh the Zotero schema; using the "
                    "cached or vendored copy.\n"
                )
        except Exception as e:
            sys.stderr.write(f"Warning: Zotero schema refresh task failed: {e}\n")

    asyncio.create_task(_background_update())
    asyncio.create_task(_refresh_schema())

    yield {}

    sys.stderr.write("Shutting down Zotero MCP server...\n")
    # Only while it is still running: once it has been reaped its pid, and
    # so its group id, can belong to something else. Not awaited, because
    # the lifespan may be unwinding under cancellation.
    if update_proc is not None and update_proc.poll() is None:
        _stop_semantic_update(update_proc)
    chroma_worker.stop_all()


if _serverless.ENABLED:
    # zotero-cli: the decorators leave the tools as plain functions.
    mcp = _serverless.App()
else:
    from fastmcp import FastMCP

    from zotero_mcp._tool_annotations import TOOL_ANNOTATIONS
    from zotero_mcp._tool_schema import advertise, drop_null_defaults

    class _ZoteroMCP(FastMCP):
        """FastMCP whose tools get a context they can log to synchronously.

        Tools return markdown strings, and FastMCP would advertise each one with
        an ``{"result": string}`` output schema and send the same text twice, as
        content and as structured content. The schema tells a client nothing the
        text does not, yet costs ~35 tokens per tool on every request, so it is
        off unless a tool asks for one.

        The registered copy of each tool also differs from the module function
        in what it advertises: when the tool has a ``description``, its docstring
        is hidden, because FastMCP would otherwise turn the docstring's Args into
        per-parameter descriptions that repeat the tool description; and its
        parameter schemas are compacted (see :mod:`zotero_mcp._tool_schema`).
        The module function, which the CLI and tests call, keeps its docstring.
        """

        def tool(self, name_or_fn=None, **kwargs):
            kwargs.setdefault("output_schema", None)
            tool_name = name_or_fn if isinstance(name_or_fn, str) else kwargs.get("name")
            if tool_name and "annotations" not in kwargs and tool_name in TOOL_ANNOTATIONS:
                kwargs["annotations"] = dict(TOOL_ANNOTATIONS[tool_name])

            def register(fn, decorator):
                registered = sync_context(fn)
                if kwargs.get("description"):
                    registered.__doc__ = None
                advertise(registered, fn)
                decorator(registered)
                return sync_context(fn)

            if callable(name_or_fn):
                return register(name_or_fn, lambda f: super(_ZoteroMCP, self).tool(f, **kwargs))
            decorator = super().tool(name_or_fn, **kwargs)
            return lambda fn: register(fn, decorator)

        async def list_tools(self, *args, **kwargs):
            # Every listing, the client's included, comes through here on
            # FastMCP 3 and 4. The tools are the registered objects, so after
            # the first listing there is nothing left to drop. Should a
            # release list them some other way, the schemas are merely as
            # FastMCP generated them.
            tools = await super().list_tools(*args, **kwargs)
            try:
                for tool in tools:
                    drop_null_defaults(getattr(tool, "parameters", None))
            except Exception:  # pragma: no cover - defensive
                pass
            return tools

        def resource(self, uri, **kwargs):
            # Resources read the active library too, which on HTTP is the
            # client session's (#739).
            register = super().resource(uri, **kwargs)
            return lambda fn: register(sync_context(fn))

    # Create an MCP server (fastmcp 2.14+ no longer accepts `dependencies`)
    mcp = _ZoteroMCP("Zotero", version=__version__, lifespan=server_lifespan)
