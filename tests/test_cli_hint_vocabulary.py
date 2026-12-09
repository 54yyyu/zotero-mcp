"""The CLI no longer rewrites tool names across its whole output (#918).

Advice that names an MCP tool must reach the CLI through
``_helpers._format_hint`` (or a surface-keyed branch), or ``zotero-cli`` users
are told to call a tool they do not have. This scans the tool modules for
string literals that name a tool the CLI has a command for and checks that
each one is on one of those paths.
"""

from __future__ import annotations

import ast
import pathlib
import re

from zotero_mcp import cli_standalone
from zotero_mcp.tools import _helpers

TOOLS_DIR = pathlib.Path(_helpers.__file__).parent
TOOL_NAME = re.compile("|".join(map(re.escape, cli_standalone._CLI_EQUIVALENTS)))


def _call_name(node: ast.Call) -> str:
    func = node.func
    return getattr(func, "attr", getattr(func, "id", ""))


def _safe_nodes(tree: ast.Module) -> tuple[set[int], set[str]]:
    """Ids of string nodes that never reach the CLI unworded, and the names
    of module constants passed to ``_format_hint``."""
    safe: set[int] = set()
    hint_constants: set[str] = set()

    def mark(node: ast.AST) -> None:
        safe.update(id(sub) for sub in ast.walk(node))

    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            mark(body[0])  # docstring
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:  # @mcp.tool descriptions
                mark(decorator)
        if isinstance(node, ast.Call) and _call_name(node) == "_format_hint":
            mark(node)
            hint_constants.update(
                arg.id for arg in node.args if isinstance(arg, ast.Name)
            )
        if isinstance(node, ast.Dict):  # {"mcp": ..., "cli": ...}
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "mcp":
                    mark(value)
        if isinstance(node, ast.IfExp) and ast.unparse(node.test) == "surface == 'cli'":
            mark(node.orelse)
    return safe, hint_constants


def test_tool_names_in_tool_output_are_worded_for_the_cli():
    leaks = []
    for path in sorted(TOOLS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        safe, hint_constants = _safe_nodes(tree)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in hint_constants for t in node.targets
            ):
                safe.update(id(sub) for sub in ast.walk(node.value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in safe
                and TOOL_NAME.search(node.value)
            ):
                leaks.append(f"{path.name}:{node.lineno}: {node.value[:60]!r}")
    assert not leaks, "tool names reach the CLI unworded:\n" + "\n".join(leaks)


def test_unworded_hints_only_name_tools_the_cli_translates():
    """A ``_format_hint`` call without ``cli=`` falls back to the name map,
    which only knows the tools in ``_CLI_EQUIVALENTS``."""
    known = set(cli_standalone._CLI_EQUIVALENTS)
    problems = []
    for path in sorted(TOOLS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {
            t.id: node.value
            for node in tree.body if isinstance(node, ast.Assign)
            for t in node.targets if isinstance(t, ast.Name)
        }
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _call_name(node) == "_format_hint"):
                continue
            if any(kw.arg == "cli" for kw in node.keywords) or len(node.args) < 2:
                continue
            hint = node.args[1]
            if isinstance(hint, ast.Name):
                hint = constants.get(hint.id, hint)
            text = ast.unparse(hint)
            unknown = set(re.findall(r"zotero_[a-z_]+", text)) - known
            if unknown:
                problems.append(f"{path.name}:{node.lineno}: {sorted(unknown)}")
    assert not problems, "hints name tools the CLI cannot translate:\n" + "\n".join(problems)
