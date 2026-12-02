"""A running server: 8 seeded prompts of 20 to 4,000 words, each sent alone and then all at once;
all 8 replies must match. The replies sent alone are left in /tmp/alone.json, to compare between
servers. Standard library only.

usage: alone_batched.py BASE_URL [MAX_TOKENS]"""
import json, random, sys, threading, urllib.request

base = sys.argv[1]
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 48
words = "the sea mountain cat volcano river bicycle chess honey train cloud owl map glass tea bridge comet rain wolf maple lighthouse".split()
lengths = [20, 60, 150, 400, 900, 1600, 2800, 4000]


def prompt(i):
    rng = random.Random(i)
    return " ".join(rng.choice(words) for _ in range(lengths[i])) + ". Continue:"


def ask(i, out):
    body = {"prompt": prompt(i), "max_tokens": max_tokens, "temperature": 0.8, "seed": 100 + i}
    request = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    out[i] = json.load(urllib.request.urlopen(request, timeout=600))["choices"][0]["text"]


alone = {}
for i in range(8):
    ask(i, alone)
batched = {}
threads = [threading.Thread(target=ask, args=(i, batched)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
same = sum(alone[i] == batched.get(i) for i in range(8))
print(f"{same}/8 replies identical alone and batched")
print("sample:", repr(alone[0][:80]))
json.dump(alone, open("/tmp/alone.json", "w"))
