"""CPU inference for Snowflake's published Arctic Embed INT8 ONNX checkpoints."""

from collections.abc import Sequence

import numpy as np

# Pin the tokenizer and graph together so an existing index always uses the
# same embeddings. Token limits follow the published model configs.
ARCTIC_PRESETS = {
    "snowflake-arctic-embed-xs": ("d8c86521100d3556476a063fc2342036d45c106f", 512),
    "snowflake-arctic-embed-s": ("e596f507467533e48a2e17c007f0e1dacc837b33", 512),
    "snowflake-arctic-embed-m": ("fc74610d18462d218e312aa986ec5c8a75a98152", 512),
    "snowflake-arctic-embed-m-long": ("92d97331f1f4b6a366c1f161354b9f3390cc219f", 8192),
    "snowflake-arctic-embed-l": ("d8fb21ca8d905d2832ee8b96c894d3298964346b", 512),
    "snowflake-arctic-embed-m-v2.0": ("95c2741480856aa9666782eb4afe11959938017f", 8192),
    "snowflake-arctic-embed-l-v2.0": ("ac6544c8a46e00af67e330e85a9028c66b8cfd9a", 8192),
}

_TOKENIZER_INPUTS = {
    "input_ids": "ids",
    "attention_mask": "attention_mask",
    "token_type_ids": "type_ids",
}


class ArcticOnnxModel:
    """Load the official graph and tokenizer without executing model repository code."""

    def __init__(self, preset: str):
        try:
            from huggingface_hub import hf_hub_download
            from onnxruntime import InferenceSession
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError(
                'Arctic Embed requires the semantic extra. Install with: pip install "zotero-mcp-server[semantic]"'
            ) from exc

        revision, self.max_seq_length = ARCTIC_PRESETS[preset]
        is_v2 = preset.endswith("-v2.0")
        pad_token = "<pad>" if is_v2 else "[PAD]"
        self.query_prompt = "query: " if is_v2 else "Represent this sentence for searching relevant passages: "
        repository = f"Snowflake/{preset}"
        tokenizer_path = hf_hub_download(repository, "tokenizer.json", revision=revision, token=False)
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        pad_id = self.tokenizer.token_to_id(pad_token)
        if pad_id is None:
            raise ValueError(f"The tokenizer for {preset} has no {pad_token!r} token")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        self.tokenizer.enable_truncation(max_length=self.max_seq_length)

        model_path = hf_hub_download(repository, "onnx/model_int8.onnx", revision=revision, token=False)
        self.session = InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_fields = {node.name: _TOKENIZER_INPUTS[node.name] for node in self.session.get_inputs()}
        # The original graphs emit token states. The v2 graphs pool the CLS
        # token inside the graph and also publish the resulting sentence vector.
        self.output_name = (
            "sentence_embedding"
            if any(node.name == "sentence_embedding" for node in self.session.get_outputs())
            else "last_hidden_state"
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Produce unit vectors from each input's first (CLS) token."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # Bound padding and activations when the caller sends a large index batch.
        batch_size = 8192 // self.max_seq_length
        batches = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer.encode_batch(texts[start : start + batch_size])
            feeds = {
                name: np.asarray([getattr(token, field) for token in tokens], dtype=np.int64)
                for name, field in self.input_fields.items()
            }
            (output,) = self.session.run([self.output_name], feeds)
            cls_vectors = output if self.output_name == "sentence_embedding" else output[:, 0]
            norms = np.linalg.norm(cls_vectors, axis=1, keepdims=True)
            batches.append(cls_vectors / norms.clip(min=1e-12))
        return np.concatenate(batches)

    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text with the same tokenizer used for inference."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return self.tokenizer.decode(ids[:max_tokens]) if len(ids) > max_tokens else text
