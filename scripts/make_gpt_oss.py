"""Write a small GPT-OSS checkpoint with random weights (plain matrices, as transformers saves a
model it built): sinks, alternating windows, YaRN, biases and the clamped activation at sizes
that run anywhere, for checking one backend against another. `make_mxfp4.py` packs its experts
as OpenAI's checkpoints do. Only numpy is needed.

usage: make_gpt_oss.py TOKENIZER_DIR OUT_DIR

The tokenizer files are copied from TOKENIZER_DIR, whose vocabulary sets the model's."""
import json, os, shutil, struct, sys
import numpy as np

tokenizer_dir, out = sys.argv[1:3]
vocab = json.load(open(os.path.join(tokenizer_dir, "config.json")))["vocab_size"]
dim, layers, heads, kv_heads, head_dim, hidden, experts = 96, 4, 8, 2, 16, 64, 8
config = {
    "model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"], "vocab_size": vocab,
    "hidden_size": dim, "num_hidden_layers": layers, "num_attention_heads": heads,
    "num_key_value_heads": kv_heads, "head_dim": head_dim, "intermediate_size": hidden,
    "num_local_experts": experts, "num_experts_per_tok": 4, "hidden_act": "silu",
    "sliding_window": 24, "layer_types": ["sliding_attention", "full_attention"] * (layers // 2),
    "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 150000,
    "rope_scaling": {"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0,
                     "original_max_position_embeddings": 4096, "truncate": False},
    "swiglu_limit": 7.0, "attention_bias": True, "tie_word_embeddings": False,
    "torch_dtype": "float32",
}
rng = np.random.default_rng(0)
normal = lambda *shape, scale=0.05: rng.standard_normal(shape, dtype=np.float32) * scale
tensors = {"model.embed_tokens.weight": normal(vocab, dim), "model.norm.weight": 1 + normal(dim),
           "lm_head.weight": normal(vocab, dim)}
for l in range(layers):
    p, q = f"model.layers.{l}", heads * head_dim
    kv = kv_heads * head_dim
    for name, rows, cols in [("q_proj", q, dim), ("k_proj", kv, dim), ("v_proj", kv, dim), ("o_proj", dim, q)]:
        tensors[f"{p}.self_attn.{name}.weight"] = normal(rows, cols, scale=0.1)
        tensors[f"{p}.self_attn.{name}.bias"] = normal(rows)
    tensors[f"{p}.self_attn.sinks"] = normal(heads, scale=1.0)
    tensors[f"{p}.input_layernorm.weight"] = 1 + normal(dim)
    tensors[f"{p}.post_attention_layernorm.weight"] = 1 + normal(dim)
    tensors[f"{p}.mlp.router.weight"] = normal(experts, dim, scale=0.3)
    tensors[f"{p}.mlp.router.bias"] = normal(experts, scale=0.3)
    # Wide enough for the activation's clamps to matter.
    tensors[f"{p}.mlp.experts.gate_up_proj"] = normal(experts, dim, 2 * hidden, scale=0.8)
    tensors[f"{p}.mlp.experts.gate_up_proj_bias"] = normal(experts, 2 * hidden, scale=0.5)
    tensors[f"{p}.mlp.experts.down_proj"] = normal(experts, hidden, dim, scale=0.1)
    tensors[f"{p}.mlp.experts.down_proj_bias"] = normal(experts, dim)

os.makedirs(out, exist_ok=True)
header, offset = {}, 0
for name, array in tensors.items():
    header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + array.nbytes]}
    offset += array.nbytes
text = json.dumps(header).encode()
text += b" " * (-len(text) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(text)))
    f.write(text)
    for array in tensors.values():
        f.write(array.tobytes())
json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
    if os.path.exists(os.path.join(tokenizer_dir, name)):
        shutil.copy(os.path.join(tokenizer_dir, name), out)
print(f"{out}: {offset / 4e6:.1f}M parameters")
