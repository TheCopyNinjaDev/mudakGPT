"""Export the Mudak V1 NumPy checkpoint and byte BPE to LM Studio."""
import json
from pathlib import Path

import gguf
import numpy as np

from ..nn import FeedForward
from .weights import load_model


def add_tokenizer(writer, data):
    # GPT-2 represents bytes that cannot be printed with extra Unicode characters.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {b: chr(b) for b in visible}
    for i, b in enumerate(sorted(set(range(256)) - visible)):
        alphabet[b] = chr(256 + i)

    vocab = data["vocab"]
    eos = data["eos_token_id"]
    tokens = ["".join(alphabet[b] for b in vocab[str(i)]) for i in range(len(vocab))]
    tokens[eos] = "<|endoftext|>"
    merges = []
    for left, right, target in data["merges"]:
        if tokens[left] + tokens[right] != tokens[target]:
            raise ValueError(f"Invalid BPE merge for token {target}")
        merges.append(f"{tokens[left]} {tokens[right]}")

    writer.add_tokenizer_model("gpt2")
    # Mudak learns merges across word boundaries.
    writer.add_tokenizer_pre("superbpe")
    writer.add_token_list(tokens)
    writer.add_token_types([3 if i == eos else 1 for i in range(len(tokens))])
    writer.add_token_merges(merges)
    writer.add_eos_token_id(eos)
    writer.add_bos_token_id(eos)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)
    # V1 is a completion model with no system role.
    writer.add_chat_template(
        "{% for message in messages %}"
        "{% if message['role'] != 'system' %}"
        "{{ message['content'] }}{% if not loop.last %}{{ '\n' }}{% endif %}"
        "{% endif %}{% endfor %}"
    )


def export(folder: Path) -> None:
    tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    model = load_model(folder / "mudakV1.npz", len(tokenizer["vocab"]))
    config = model.config
    if config.tie_weights:
        raise ValueError("The GPT-2 GGUF exporter does not support tied weights. Use the NPZ with main.py.")
    if config.ffn_type != "gelu":
        raise ValueError("The GPT-2 GGUF exporter requires GELU. Use the SwiGLU NPZ with main.py.")
    if config.num_kv_heads not in (None, config.num_heads):
        raise ValueError("The GPT-2 GGUF exporter requires MHA. Use the GQA NPZ with main.py.")
    if config.norm_type != "layernorm":
        raise ValueError("The GPT-2 GGUF exporter requires LayerNorm. Use the RMSNorm NPZ with main.py.")
    backbone = model.backbone
    if backbone.position_embedding is None:
        raise ValueError("The GPT-2 GGUF exporter requires learned positions. Use the RoPE NPZ with main.py.")

    writer = gguf.GGUFWriter(folder / "mudakV1.gguf", "gpt2")
    writer.add_name("Mudak V1")
    writer.add_file_type(0)
    writer.add_context_length(config.max_seq_len)
    writer.add_embedding_length(config.embedding_dim)
    writer.add_block_count(config.num_layers)
    writer.add_head_count(config.num_heads)
    writer.add_feed_forward_length(config.hidden_dim)
    writer.add_layer_norm_eps(backbone.final_norm.eps)
    add_tokenizer(writer, tokenizer)

    def put(name, value):
        writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))

    def layer(name, module):
        for key, value, _ in module.local_parameters():
            put(f"{name}.{key}", value.T)

    put("token_embd.weight", backbone.token_embedding.weight)
    put("position_embd.weight", backbone.position_embedding.weight)
    for i, block in enumerate(backbone.blocks):
        prefix = f"blk.{i}."
        layer(prefix + "attn_norm", block.layer_norm1)
        # GGML packs all queries, then all keys, then all values.
        heads = block.attention.heads
        projections = [head.query for head in heads]
        projections.extend(head.key for head in heads)
        projections.extend(head.value for head in heads)
        put(prefix + "attn_qkv.weight", np.concatenate([p.weight.T for p in projections]))
        put(prefix + "attn_qkv.bias", np.concatenate([p.bias for p in projections]))
        layer(prefix + "attn_output", block.attention.output_linear)
        layer(prefix + "ffn_norm", block.layer_norm2)
        assert isinstance(block.mlp, FeedForward)
        layer(prefix + "ffn_up", block.mlp.expanding_layer)
        layer(prefix + "ffn_down", block.mlp.compression_layer)
    layer("output_norm", backbone.final_norm)
    layer("output", model.lm_head)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
