"""ChromaDB keeps both collections in memory where a process may open few files.

It sizes its cache of vector indexes by the open-file limit. At the default of
Windows (512) or of a macOS service (256) the article and the passage
collection can share a cache slot, and then each search in one breaks the next
search in the other.
"""

import importlib.util
import sys

import pytest

if sys.version_info >= (3, 14):
    pytest.skip("chromadb is not compatible with Python 3.14+", allow_module_level=True)
if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb is not installed", allow_module_level=True)

from zotero_mcp import chroma_client

LOW = 512
#: ChromaDB spreads its cache over this many shards.
SHARDS = 64


def _limit() -> int:
    if sys.platform == "win32":
        import ctypes

        return ctypes.cdll.msvcrt._getmaxstdio()
    import resource

    return resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def _set_limit(files: int) -> None:
    if sys.platform == "win32":
        import ctypes

        assert ctypes.cdll.msvcrt._setmaxstdio(files) == files
        return
    import resource

    resource.setrlimit(resource.RLIMIT_NOFILE, (files, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))


@pytest.fixture
def few_open_files():
    before = _limit()
    if sys.platform != "win32":
        import resource

        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        if hard != resource.RLIM_INFINITY and hard < chroma_client._OPEN_FILES:
            pytest.skip("the hard limit is too low")
    _set_limit(LOW)
    yield
    _set_limit(before)


def test_an_opened_index_has_room_for_both_collections_in_every_shard(few_open_files, tmp_path):
    client = chroma_client.ChromaClient(persist_directory=str(tmp_path / "db")).client

    assert client._server.hnsw_cache_size >= 2 * SHARDS


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no hard limit to set")
@pytest.mark.parametrize(
    "soft, hard, new_soft",
    [(256, 800, 800), (256, -1, 1024), (4096, 8192, None), (-1, -1, None)],
)
def test_the_limit_is_never_lowered_nor_raised_past_the_hard_one(monkeypatch, soft, hard, new_soft):
    import resource

    calls = []
    monkeypatch.setattr(resource, "RLIM_INFINITY", -1)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append(limits))

    chroma_client._raise_open_file_limit()

    assert calls == ([] if new_soft is None else [(new_soft, hard)])
