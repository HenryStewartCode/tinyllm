"""Expert parallelism against one GPU: the logits at every position of a few prompts and 32
greedily generated tokens must be the same bit for bit however many GPUs the experts are split
across. Standard library only.

usage: compare_ep.py HARNESS MODEL_DIR [GPUS...]   (default: 1 2)"""
import json, os, subprocess, sys, tempfile, hashlib
tool, model = sys.argv[1:3]
sizes = [int(s) for s in sys.argv[3:]] or [1, 2]
texts = ["The capital of France is",
         "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n" * 3,
         "Once upon a time, in a land far away, there lived a dragon who loved to read. " * 6,
         "Explain how a mixture of experts routes each token, step by step. " * 40]
tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "s.json"); json.dump(texts, open(p, "w"))
tokens = json.loads(subprocess.run([tool, "tokenize", model, p], check=True, capture_output=True, text=True).stdout)["special"]
ok = True
for ids in tokens:
    out = {}
    for size in sizes:
        env = {**os.environ, "DEVICE": "cuda", "EP_SIZE": str(size)}
        path = os.path.join(tmp, f"l{size}.bin")
        for cmd in ([tool, "logits", model, path, *map(str, ids)], [tool, "greedy", model, "32", *map(str, ids)]):
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
            if r.returncode: print(r.stderr[-1500:], flush=True); sys.exit(1)
        out[size] = (hashlib.sha256(open(path, "rb").read()).hexdigest(), r.stdout.strip())
    same = all(out[s] == out[sizes[0]] for s in sizes)
    ok &= same
    print(f"{len(ids):5d} tokens: logits {out[sizes[0]][0][:12]} " + ("identical on " if same else "DIFFER on ") + "/".join(map(str, sizes)) + " GPUs; greedy " + out[sizes[0]][1][:50], flush=True)
print("ALL IDENTICAL" if ok else "MISMATCH", flush=True)
