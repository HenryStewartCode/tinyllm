"""A real reward model through a running server against `transformers`: a few conversations are
written out with the model's chat template and scored by the server's `/classify` (and labelled
by `/v1/classify`), and the scores saved; then, with the server stopped (an 8B model doesn't fit
twice), `AutoModelForSequenceClassification` scores the same texts and the two are compared. The
text's token ids from `/tokenize` are compared with the template's tokens
as the model card tokenizes them (`apply_chat_template(..., tokenize=True)`).

usage: compare_reward.py BASE_URL MODEL_DIR SCORES.json            (the server's scores)
       compare_reward.py --reference MODEL_DIR SCORES.json [DEVICE]  (transformers: cuda in
       bfloat16, the default, or cpu in float32; needs torch and transformers)"""
import json, sys, urllib.request
from transformers import AutoTokenizer

url, source, saved = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(source)
question = "Jane has 12 apples. She gives 4 to Mark and then buys 1 more. How many apples does she have?"
conversations = [
    [{"role": "user", "content": question},
     {"role": "assistant", "content": "She has 12 - 4 = 8 apples after giving some to Mark, then 8 + 1 = 9. Jane has 9 apples."}],
    [{"role": "user", "content": question},
     {"role": "assistant", "content": "12 - 4 = 8, and 8 - 1 = 7. Jane has 7 apples."}],
    [{"role": "user", "content": "Write a haiku about autumn."},
     {"role": "assistant", "content": "Crimson leaves drifting\nwhispers of the cooling wind\nthe year exhales slow"}],
    [{"role": "user", "content": "Write a haiku about autumn."},
     {"role": "assistant", "content": "I don't want to."}],
    [{"role": "system", "content": "You are a helpful assistant."},
     {"role": "user", "content": "What is the capital of Australia?"},
     {"role": "assistant", "content": "The capital of Australia is Canberra."}],
    [{"role": "user", "content": "What is the capital of Australia?"},
     {"role": "assistant", "content": "Sydney, the largest city, is the capital of Australia."}],
]


texts = [tok.apply_chat_template(c, tokenize=False) for c in conversations]
ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def post(path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


if url != "--reference":
    scores = [post("/classify", {"text": t}) for t in texts]
    scores = [(s[0] if isinstance(s, list) else s)["embedding"][0] for s in scores]
    tokens = [post("/tokenize", {"prompt": t, "add_special_tokens": False})["tokens"] for t in texts]
    labels = post("/v1/classify", {"input": texts})
    json.dump({"scores": scores, "tokens": tokens, "labels": labels}, open(saved, "w"))
    print("served:", " ".join(f"{s:.4f}" for s in scores))
    print("/v1/classify:", json.dumps(labels)[:300])
    sys.exit()

import torch
from transformers import AutoModelForSequenceClassification
device = sys.argv[4] if len(sys.argv) > 4 else "cuda"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model = AutoModelForSequenceClassification.from_pretrained(source, dtype=dtype).to(device).eval()
served = json.load(open(saved))
worst = 0.0
for i, (score, theirs) in enumerate(zip(served["scores"], served["tokens"])):
    with torch.no_grad():
        want = model(torch.tensor([ids[i]], device=device)).logits[0, 0].float().item()
    worst = max(worst, abs(score - want))
    same = "same" if theirs == ids[i] else f"DIFFERENT ({len(theirs)})"
    print(f"{len(ids[i]):4d} tokens {same:9s} | served {score:8.4f} | transformers {want:8.4f} | difference {abs(score - want):.1e}")
print(f"largest difference {worst:.2e} (transformers on {device} in {dtype})")
