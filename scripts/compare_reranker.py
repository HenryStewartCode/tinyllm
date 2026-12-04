"""Check a BERT-style cross-encoder against `transformers`: for a few query and document pairs
(short, long enough to be cut, accented, CJK, symbols), the tokens of each pair and the model's
scores for it.

usage: compare_reranker.py HARNESS MODEL_DIR"""
import json, subprocess, sys, tempfile
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tool, model_dir = sys.argv[1:3]
pairs = [
    ["what is the capital of china?", "The capital of China is Beijing."],
    ["what is the capital of china?", "Gravity attracts bodies with mass towards each other."],
    ["How do I bake sourdough bread?", "Sourdough needs a starter, flour, water and salt; "
     "after a long, slow rise it is baked in a very hot oven. " * 40],
    ["Où se trouve la bibliothèque, s'il vous plaît ?", "La bibliothèque est à côté de l'église — "
     "tournez à gauche après le café « Chez André »."],
    ["北京的天气怎么样？", "今天北京晴，最高气温25°C，适合出门散步。"],
    ["price of a GPU in 2024 (USD)?", "An RTX-class card cost $1,599.99 at launch; e-mail "
     "sales@example.com or see https://example.com/gpus?id=42&ref=x_y for more."],
    ["   spaces\tand\nnewlines   ", "naïve café résumé coöperate Ångström"],
]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).eval()
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(pairs, f)
    f.flush()
    ours = json.loads(subprocess.run([tool, "pairs", model_dir, f.name], check=True,
                                     capture_output=True, text=True).stdout)
worst, same = 0.0, 0
for (query, document), mine in zip(pairs, ours):
    enc = tok(query, document, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        want = model(**enc).logits[0].numpy()
    ids = enc["input_ids"][0].tolist()
    match = ids == mine["tokens"]
    same += match
    diff = float(np.abs(want - np.array(mine["logits"])).max())
    if match:
        worst = max(worst, diff)
    print(f"{len(ids):4d} tokens {'same' if match else 'DIFFERENT'} | score {want[0]:8.4f} | "
          f"difference {diff:.1e} | {query[:36]!r}")
    if not match:
        at = next((i for i, (a, b) in enumerate(zip(ids, mine["tokens"])) if a != b), min(len(ids), len(mine["tokens"])))
        print("   transformers:", tok.convert_ids_to_tokens(ids[max(0, at - 2):at + 4]),
              "ours:", tok.convert_ids_to_tokens(mine["tokens"][max(0, at - 2):at + 4]))
print(f"{same}/{len(pairs)} pairs tokenized the same; largest score difference among them {worst:.1e}")
