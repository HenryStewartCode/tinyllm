"""Check `/classify` and `/v1/classify` on a model given a classification head here: a copy of
MODEL_DIR with a random `score.weight` (3 labels, named in `config.json`) is written to OUT_DIR,
tinyllm serves it, and each text's scores must be its `/v1/embeddings` vector times the head, up
to the one scale the embedding's length took out; the probabilities their softmax; the label the
largest. Only numpy is needed.

usage: classify_test.py TINYLLM MODEL_DIR OUT_DIR [PORT]"""
import json, os, shutil, struct, subprocess, sys, time, urllib.request
import numpy as np

tinyllm, source, out = sys.argv[1:4]
port = int(sys.argv[4]) if len(sys.argv) > 4 else 8177
os.makedirs(out, exist_ok=True)
config = json.load(open(os.path.join(source, "config.json")))
dim = config["hidden_size"]
names = ["negative", "neutral", "positive"]
config["id2label"] = {str(i): name for i, name in enumerate(names)}
json.dump(config, open(os.path.join(out, "config.json"), "w"))
for name in os.listdir(source):
    if name.endswith(".json") and name != "config.json":
        shutil.copy(os.path.join(source, name), out)
head = np.random.default_rng(0).standard_normal((3, dim)).astype(np.float32)
with open(os.path.join(source, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    data = f.read()
header["score.weight"] = {"dtype": "F32", "shape": [3, dim],
                          "data_offsets": [len(data), len(data) + head.nbytes]}
text = json.dumps(header).encode()
text += b" " * (-len(text) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(text)) + text + data + head.tobytes())

def post(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=120))

server = subprocess.Popen([tinyllm, "-m", out, "--serve", "--port", str(port)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    texts = ["I loved every minute of it.", "The parcel arrived on Tuesday.",
             "This is the worst purchase I have ever made, and I want my money back. " * 8]
    vectors = [np.array(d["embedding"]) for d in post("/v1/embeddings", {"input": texts})["data"]]
    native = post("/classify", {"text": texts})
    labelled = post("/v1/classify", {"input": texts})["data"]
    worst = 0.0
    for vector, one, row in zip(vectors, native, labelled):
        scores, expected = np.array(one["embedding"]), head @ vector
        scale = scores @ expected / (expected @ expected)
        assert scale > 0, scale
        worst = max(worst, np.abs(scores - scale * expected).max() / np.abs(scores).max())
        probs = np.exp(scores - scores.max())
        worst = max(worst, np.abs(probs / probs.sum() - np.array(row["probs"])).max())
        assert row["label"] == names[int(scores.argmax())] and row["num_classes"] == 3, row
    assert worst < 1e-4, worst
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        torch = None
    if torch is not None:
        # With `transformers` here: its sequence classifier with the same head, on the last token.
        tok = AutoTokenizer.from_pretrained(out)
        model = AutoModelForSequenceClassification.from_pretrained(out, num_labels=3, dtype=torch.float32).eval()
        model.config.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        largest = 0.0
        for text, one in zip(texts, native):
            with torch.no_grad():
                want = model(**tok(text, return_tensors="pt")).logits[0].numpy()
            largest = max(largest, np.abs(want - np.array(one["embedding"])).max() / np.abs(want).max())
        print(f"against transformers: largest relative difference {largest:.1e}")
        assert largest < 2e-2, largest
    single = post("/classify", {"text": texts[0]})
    assert np.allclose(single["embedding"], native[0]["embedding"], rtol=1e-4, atol=1e-4), single
    print(f"{len(texts)} texts: scores, probabilities and labels agree (largest difference {worst:.1e})")
finally:
    server.terminate()
