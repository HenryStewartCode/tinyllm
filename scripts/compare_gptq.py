"""Check a GPTQ checkpoint (4 or 8 bits) without any ML library: unpack its weights here with
numpy, independently of tinyllm (following GPTQ's own layout), write them as a plain 32-bit
checkpoint in WORKDIR, and compare tinyllm's logits and greedy tokens on the two. They should be
the same numbers; on a backend that keeps 4-bit weights packed, close.

usage: compare_gptq.py HARNESS GPTQ_DIR WORKDIR     (DEVICE picks the backend: cpu by default)"""
import json, os, shutil, struct, subprocess, sys, tempfile
import numpy as np

tool, source, work = sys.argv[1:4]
config = json.load(open(os.path.join(source, "config.json")))
quant = config.pop("quantization_config")
assert quant["quant_method"] == "gptq", quant
bits, group = quant.get("bits", 4), quant.get("group_size", 128)
offset = 0 if quant.get("checkpoint_format") == "gptq_v2" else 1

with open(os.path.join(source, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    data = f.read()
header.pop("__metadata__", None)

def raw(name):
    begin, end = header[name]["data_offsets"]
    return data[begin:end]

def fields(name):
    """Tensor `name`'s 32-bit words as their `bits`-bit values, lowest first: [..., n * 32 / bits]."""
    words = np.frombuffer(raw(name), dtype=np.uint32).reshape(header[name]["shape"])
    parts = [(words >> (bits * k)) & ((1 << bits) - 1) for k in range(32 // bits)]
    return np.stack(parts, axis=-1).reshape(*words.shape[:-1], -1)

def floats(name):
    kind = {"F32": np.float32, "F16": np.float16}[header[name]["dtype"]]
    return np.frombuffer(raw(name), dtype=kind).reshape(header[name]["shape"]).astype(np.float32)

out_header, blobs, at = {}, [], 0
def add(name, dtype, shape, blob):
    global at
    out_header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + len(blob)]}
    blobs.append(blob)
    at += len(blob)

for name, info in header.items():
    if name.endswith((".qzeros", ".scales", ".g_idx")):
        continue
    if not name.endswith(".qweight"):
        add(name, info["dtype"], info["shape"], raw(name))
        continue
    prefix = name[: -len(".qweight")]
    # qweight is [in / per word, out] with the inputs along the words; qzeros [groups, out / per word].
    words = np.frombuffer(raw(name), dtype=np.uint32).reshape(info["shape"])
    q = np.stack([(words >> (bits * k)) & ((1 << bits) - 1) for k in range(32 // bits)], axis=1)
    q = q.reshape(-1, words.shape[1])                                   # [in, out]
    zeros = fields(prefix + ".qzeros") + offset                         # [groups, out]
    scales = floats(prefix + ".scales")                                 # [groups, out]
    g_idx = np.arange(q.shape[0]) // (group if group > 0 else q.shape[0])
    if prefix + ".g_idx" in header:
        g_idx = np.frombuffer(raw(prefix + ".g_idx"), dtype=np.int32).astype(np.int64)
    weight = (q.astype(np.float32) - zeros[g_idx].astype(np.float32)) * scales[g_idx]
    weight = np.ascontiguousarray(weight.T)                             # [out, in]
    add(prefix + ".weight", "F32", weight.shape, weight.tobytes())

os.makedirs(work, exist_ok=True)
text = json.dumps(out_header).encode()
text += b" " * (-len(text) % 8)
with open(os.path.join(work, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(text)) + text)
    for blob in blobs:
        f.write(blob)
json.dump(config, open(os.path.join(work, "config.json"), "w"))
for name in os.listdir(source):
    if name.endswith(".json") and name != "config.json":
        shutil.copy(os.path.join(source, name), work)

texts = ["The capital of France is",
         "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n" * 3,
         "Once upon a time, in a land far away, there lived a dragon who loved to read. " * 6]
with tempfile.TemporaryDirectory() as tmp:
    strings = os.path.join(tmp, "strings.json")
    json.dump(texts, open(strings, "w"))
    tokens = json.loads(subprocess.run([tool, "tokenize", source, strings], check=True,
                                       capture_output=True, text=True).stdout)["special"]

def run(model, ids):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "logits.bin")
        subprocess.run([tool, "logits", model, path, *map(str, ids)], check=True, capture_output=True)
        logits = np.fromfile(path, dtype=np.float32).reshape(len(ids), -1)
    greedy = json.loads(subprocess.run([tool, "greedy", model, "32", *map(str, ids)], check=True,
                                       capture_output=True, text=True).stdout)
    return logits, greedy

worst = 0.0
for ids in tokens:
    got, got_greedy = run(source, ids)
    want, want_greedy = run(work, ids)
    same = next((j for j, (x, y) in enumerate(zip(got_greedy, want_greedy)) if x != y), len(want_greedy))
    diff = np.abs(got - want).max()
    worst = max(worst, diff)
    print(f"{len(ids):4d} tokens | largest logit difference {diff:.2e} (scale {np.abs(want).max():.1f}) | "
          f"top-1 agrees {(got.argmax(-1) == want.argmax(-1)).mean():.0%} | greedy {same}/32 identical")
print(f"{bits}-bit GPTQ against its weights unpacked: largest difference {worst:.2e}")
