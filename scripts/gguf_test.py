"""Check GGUF reading against llama.cpp's own `gguf` Python package (`pip install gguf`), with
no file from anywhere else:

1. every quantized tensor type's blocks, filled with random bits, unpacked by tinyllm and by
   `gguf.quants.dequantize`;
2. MODEL_DIR (a Hugging Face checkpoint of a Llama-style model with a byte-level BPE tokenizer)
   written as GGUF files here with `gguf.GGUFWriter`, in each type the package can quantize to,
   as llama.cpp's converter lays them out; tinyllm on each file against tinyllm on the same
   weights unpacked by the package into a plain checkpoint (logits, greedy tokens), and the
   tokens of some texts against the original tokenizer's.

usage: gguf_test.py HARNESS MODEL_DIR WORKDIR     (GGUF_KEEP=1 leaves the last file in WORKDIR)"""
import json, os, shutil, struct, subprocess, sys, tempfile
import numpy as np
import gguf
from gguf import quants
from gguf import GGMLQuantizationType as T

tool, source, work = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(0)

# 1. Blocks of random bits. The 16-bit scales are set to ordinary numbers.
SCALES = {T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0], T.Q2_K: [80, 82],
          T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208]}
for kind, places in SCALES.items():
    values, size = gguf.GGML_QUANT_SIZES[kind]
    blocks = rng.integers(0, 256, (64, size), dtype=np.uint8)
    for place in places:
        blocks[:, place:place + 2] = rng.uniform(0.01, 2.0, 64).astype(np.float16).view(np.uint8).reshape(64, 2)
    want = quants.dequantize(blocks, kind).reshape(-1)
    raw, out = os.path.join(work, "blocks.bin"), os.path.join(work, "values.bin")
    blocks.tofile(raw)
    subprocess.run([tool, "gguf-values", str(int(kind)), raw, out], check=True)
    got = np.fromfile(out, dtype=np.float32)
    worst = np.abs(got - want).max() / np.abs(want).max()
    print(f"{kind.name:5s} {len(want):6d} values: largest difference {worst:.1e} of the largest value")
    assert got.shape == want.shape and worst < 1e-6, kind.name

# 2. The checkpoint as GGUF files.
config = json.load(open(os.path.join(source, "config.json")))
tokenizer = json.load(open(os.path.join(source, "tokenizer.json")))
with open(os.path.join(source, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    data = f.read()
header.pop("__metadata__", None)

def tensor(name):
    info = header[name]
    begin, end = info["data_offsets"]
    kind = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}[info["dtype"]]
    array = np.frombuffer(data[begin:end], dtype=kind).reshape(info["shape"])
    if info["dtype"] == "BF16":
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.astype(np.float32)

PARTS = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
         "self_attn.k_norm": "attn_k_norm", "input_layernorm": "attn_norm",
         "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
         "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}

def gguf_name(name):
    fixed = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    if name in fixed:
        return fixed[name]
    _, _, layer, rest = name.split(".", 3)
    part, kind = rest.rsplit(".", 1)
    return f"blk.{layer}.{PARTS[part]}.{kind}"

added = {t["id"]: t for t in tokenizer["added_tokens"]}
vocab = dict(tokenizer["model"]["vocab"])
vocab.update({t["content"]: t["id"] for t in tokenizer["added_tokens"]})
tokens = [None] * (max(vocab.values()) + 1)
for text, i in vocab.items():
    tokens[i] = text
types = [(3 if added[i]["special"] else 4) if i in added else 1 for i in range(len(tokens))]
# As llama.cpp's converter: unused rows of the embeddings get placeholder tokens (type 5).
for i in range(len(tokens), config["vocab_size"]):
    tokens.append(f"[PAD{i}]")
    types.append(5)
merges = [m if isinstance(m, str) else " ".join(m) for m in tokenizer["model"]["merges"]]
tokenizer_config = json.load(open(os.path.join(source, "tokenizer_config.json")))
arch = config["model_type"]

def write(path, kind):
    w = gguf.GGUFWriter(path, arch=arch)
    w.add_block_count(config["num_hidden_layers"])
    w.add_context_length(config["max_position_embeddings"])
    w.add_embedding_length(config["hidden_size"])
    w.add_feed_forward_length(config["intermediate_size"])
    w.add_head_count(config["num_attention_heads"])
    w.add_head_count_kv(config["num_key_value_heads"])
    w.add_layer_norm_rms_eps(config["rms_norm_eps"])
    w.add_rope_freq_base(config["rope_theta"])
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2" if arch.startswith("qwen") else "default")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(config["bos_token_id"])
    w.add_eos_token_id(config["eos_token_id"])
    w.add_add_bos_token(False)
    w.add_chat_template(tokenizer_config["chat_template"])
    plain = {}
    for name in header:
        array = tensor(name)
        # As llama.cpp's converter: vectors stay 32-bit, matrices take the file's type.
        if array.ndim == 1:
            w.add_tensor(gguf_name(name), array)
            plain[name] = array
        else:
            packed = quants.quantize(array, kind)
            if kind == T.BF16:
                packed = packed.view(np.uint8)  # the writer takes these as bytes
            w.add_tensor(gguf_name(name), packed, raw_dtype=kind)
            plain[name] = quants.dequantize(packed, kind).reshape(array.shape).astype(np.float32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return plain

def write_plain(directory, tensors):
    os.makedirs(directory, exist_ok=True)
    head, at = {}, 0
    for name, array in tensors.items():
        head[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [at, at + array.nbytes]}
        at += array.nbytes
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(os.path.join(directory, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for array in tensors.values():
            f.write(np.ascontiguousarray(array).tobytes())
    for name in os.listdir(source):
        if name.endswith(".json"):
            shutil.copy(os.path.join(source, name), directory)

texts = ["The capital of France is", "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
         "<|im_start|>user\nHello 1234567, naïve café — 你好！<|im_end|>\n<|im_start|>assistant\n",
         "Once upon a time, in a land far away, there lived a dragon who loved to read. " * 4]

def tokenize(model):
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(texts, f)
        f.flush()
        return json.loads(subprocess.run([tool, "tokenize", model, f.name], check=True,
                                         capture_output=True, text=True).stdout)["special"]

def run(model, ids):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "logits.bin")
        subprocess.run([tool, "logits", model, path, *map(str, ids)], check=True, capture_output=True)
        logits = np.fromfile(path, dtype=np.float32).reshape(len(ids), -1)
    greedy = json.loads(subprocess.run([tool, "greedy", model, "24", *map(str, ids)], check=True,
                                       capture_output=True, text=True).stdout)
    return logits, greedy

original = tokenize(source)
for kind in [T.F16, T.BF16, T.Q8_0, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1]:
    path = os.path.join(work, f"model-{kind.name.lower()}.gguf")
    shutil.rmtree(path + ".tinyllm", ignore_errors=True)
    plain_dir = os.path.join(work, "plain")
    shutil.rmtree(plain_dir, ignore_errors=True)
    write_plain(plain_dir, write(path, kind))
    unpacked = subprocess.run([tool, "gguf", path], check=True, capture_output=True, text=True).stdout.strip()
    assert tokenize(unpacked) == original, f"{kind.name}: the tokens differ from the original tokenizer's"
    worst = 0.0
    for ids in original[:2] + original[3:]:
        got, got_greedy = run(unpacked, ids)
        want, want_greedy = run(plain_dir, ids)
        worst = max(worst, float(np.abs(got - want).max()))
        assert got_greedy == want_greedy, kind.name
    print(f"{kind.name:5s} file ({os.path.getsize(path) >> 20} MB): tokens as the original's, logits within "
          f"{worst:.1e} of the same weights unpacked by gguf-py, greedy tokens identical")
    assert worst < 1e-3, worst
    if kind == T.Q5_1 and os.environ.get("GGUF_KEEP"):
        break  # left for a run through tinyllm itself: `tinyllm -m WORKDIR/model-q5_1.gguf`
    os.remove(path)
    shutil.rmtree(path + ".tinyllm")
shutil.rmtree(plain_dir)
print("GGUF files read as llama.cpp's package writes them")
