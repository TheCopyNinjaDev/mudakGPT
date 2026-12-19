"""Export the Mudak V1 NumPy checkpoint and byte BPE to LM Studio."""
import json
from pathlib import Path

import gguf
import numpy as np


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
    # V1 is a completion model with a 64-token window and no system role.
    writer.add_chat_template(
        "{% for message in messages %}"
        "{% if message['role'] != 'system' %}"
        "{{ message['content'] }}{% if not loop.last %}{{ '\n' }}{% endif %}"
        "{% endif %}{% endfor %}"
    )


def export(folder):
    tokenizer = json.loads((folder / "tokenizer.json").read_text())
    path = folder / "mudakV1.gguf"
    writer = gguf.GGUFWriter(path, "gpt2")
    writer.add_name("Mudak V1")
    writer.add_file_type(0)
    writer.add_context_length(64)
    writer.add_embedding_length(32)
    writer.add_block_count(2)
    writer.add_head_count(4)
    writer.add_feed_forward_length(128)
    writer.add_layer_norm_eps(1e-5)
    add_tokenizer(writer, tokenizer)

    with np.load(folder / "mudakV1.npz") as archive:
        params = iter(archive[f"param_{i}"] for i in range(len(archive)))

        def take(*shape):
            value = next(params)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Expected finite tensor {shape}, got {value.shape}")
            return value

        def put(name, value):
            writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))

        def layer(name, width, out=None):
            weight = take(width) if out is None else take(width, out).T
            put(name + ".weight", weight)
            put(name + ".bias", take(out or width))

        size = len(tokenizer["vocab"])
        put("token_embd.weight", take(size, 32))
        put("position_embd.weight", take(64, 32))
        for block in range(2):
            prefix = f"blk.{block}."
            layer(prefix + "attn_norm", 32)
            # Mudak stores Q,K,V per head. GGML expects all Q, then all K, then all V.
            heads = [[(take(32, 8).T, take(8)) for _ in range(3)] for _ in range(4)]
            for index, suffix in enumerate(("weight", "bias")):
                parts = [head[qkv][index] for qkv in range(3) for head in heads]
                put(prefix + "attn_qkv." + suffix, np.concatenate(parts))
            layer(prefix + "attn_output", 32, 32)
            layer(prefix + "ffn_norm", 32)
            layer(prefix + "ffn_up", 32, 128)
            layer(prefix + "ffn_down", 128, 32)
        layer("output_norm", 32)
        layer("output", 32, size)
        if next(params, None) is not None:
            raise ValueError("Unexpected extra checkpoint tensors")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    export(Path(__file__).resolve().parent)
