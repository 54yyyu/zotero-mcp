"""Arctic Embed presets through the semantic search provider factory."""

import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

pytest.importorskip("chromadb")

import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402
from tokenizers.processors import TemplateProcessing  # noqa: E402

from zotero_mcp.embeddings.providers import huggingface  # noqa: E402
from zotero_mcp.embeddings.registry import create_embedding_function  # noqa: E402


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    vocab = dict(
        zip(("[UNK]", "[CLS]", "[SEP]", "[PAD]", "<pad>", "searching", "passages", "query", ":", "article"), range(10))
    )
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    model_file = tmp_path / "model_int8.onnx"
    download = Mock(
        side_effect=lambda repo, filename, **kwargs: str(tokenizer_file if filename == "tokenizer.json" else model_file)
    )
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name=name) for name in ("input_ids", "attention_mask", "token_type_ids")
    ]
    session.get_outputs.return_value = [SimpleNamespace(name="last_hidden_state")]
    session.run.side_effect = lambda outputs, feeds: [
        np.tile([[3.0, 4.0], [6.0, 0.0]], (len(feeds["input_ids"]), 1, 1)).astype(np.float32)
    ]
    inference = Mock(return_value=session)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=inference))
    monkeypatch.setattr(huggingface, "_MODEL_CACHE", {})
    return SimpleNamespace(download=download, inference=inference, session=session, model_file=model_file)


@pytest.mark.parametrize(
    ("size", "max_tokens"),
    [("xs", 512), ("s", 512), ("m", 512), ("m-long", 8192), ("l", 512), ("m-v2.0", 8192), ("l-v2.0", 8192)],
)
def test_presets_load_official_int8_weights_on_cpu(runtime, size, max_tokens):
    preset = f"snowflake-arctic-embed-{size}"
    ef = create_embedding_function(preset, None)

    assert ef.max_input_tokens == max_tokens
    revision = runtime.download.call_args_list[0].kwargs["revision"]
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert runtime.download.call_args_list == [
        call(f"Snowflake/{preset}", "tokenizer.json", revision=revision, token=False),
        call(f"Snowflake/{preset}", "onnx/model_int8.onnx", revision=revision, token=False),
    ]
    runtime.inference.assert_called_once_with(str(runtime.model_file), providers=["CPUExecutionProvider"])


@pytest.mark.parametrize(("size", "prompt_token"), [("xs", 5), ("l-v2.0", 7)])
def test_query_only_prompt_survives_reopening_and_vectors_use_normalized_cls(runtime, size, prompt_token):
    ef = create_embedding_function(f"snowflake-arctic-embed-{size}", None)
    reopened = type(ef).build_from_config(ef.get_config())
    assert reopened.model is ef.model
    assert runtime.inference.call_count == 1

    assert list(ef(["article"])[0]) == pytest.approx([0.6, 0.8])
    outputs, feeds = runtime.session.run.call_args.args
    assert outputs == ["last_hidden_state"]
    assert feeds["input_ids"].tolist() == [[1, 9, 2]]
    assert feeds["attention_mask"].tolist() == [[1, 1, 1]]

    assert reopened.embed_query_text("article") == pytest.approx([0.6, 0.8])
    assert prompt_token in runtime.session.run.call_args.args[1]["input_ids"][0]


def test_tokenizer_pads_batches_and_truncates_text(runtime):
    ef = create_embedding_function("snowflake-arctic-embed-xs", None)

    ef(["article", "article article"])
    feeds = runtime.session.run.call_args.args[1]
    assert feeds["input_ids"].tolist() == [[1, 9, 2, 3], [1, 9, 9, 2]]
    assert feeds["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert ef.truncate("article article article", 2) == "article article"

    ef(["article " * 600] * 17)
    assert [args.args[1]["input_ids"].shape for args in runtime.session.run.call_args_list[-2:]] == [
        (16, 512),
        (1, 512),
    ]


def test_graph_can_omit_token_type_ids(runtime):
    runtime.session.get_inputs.return_value = [SimpleNamespace(name=name) for name in ("input_ids", "attention_mask")]
    runtime.session.get_outputs.return_value = [SimpleNamespace(name="sentence_embedding")]
    runtime.session.run.side_effect = None
    runtime.session.run.return_value = [np.array([[3.0, 4.0]], dtype=np.float32)]
    ef = create_embedding_function("snowflake-arctic-embed-l-v2.0", None)

    assert list(ef(["article"])[0]) == pytest.approx([0.6, 0.8])

    outputs, feeds = runtime.session.run.call_args.args
    assert outputs == ["sentence_embedding"]
    assert set(feeds) == {"input_ids", "attention_mask"}
    assert ef.model.tokenizer.padding["pad_id"] == 4


def test_explicit_instruction_overrides_model_prompt(runtime):
    ef = create_embedding_function("snowflake-arctic-embed-xs", {"query_instruction": "query"})
    ef.embed_query_text("article")

    tokens = runtime.session.run.call_args.args[1]["input_ids"][0]
    assert 7 in tokens and 5 not in tokens


def test_full_model_id_preserves_legacy_backend_and_cache_identity(runtime, monkeypatch):
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    full_id = "Snowflake/snowflake-arctic-embed-xs"
    original = create_embedding_function(full_id, None)
    preset = create_embedding_function("snowflake-arctic-embed-xs", None)

    constructor.assert_called_once_with(full_id, trust_remote_code=True)
    assert original.get_config()["model_name"] != preset.get_config()["model_name"]
    assert original.model is not preset.model


def test_chroma_persists_the_preset_and_reopens_the_index(runtime, tmp_path):
    from zotero_mcp.chroma_client import ChromaClient

    args = {"persist_directory": str(tmp_path / "chroma"), "embedding_model": "snowflake-arctic-embed-xs"}
    first = ChromaClient(**args)
    first.upsert_documents(["article"], [{"title": "Paper"}], ["item1"])

    reopened = ChromaClient(**args)

    assert reopened.collection.id == first.collection.id
    assert reopened.search(["query"], n_results=1)["ids"] == [["item1"]]
    assert reopened.embedding_function.get_config()["model_name"] == args["embedding_model"]
    runtime.inference.assert_called_once()
