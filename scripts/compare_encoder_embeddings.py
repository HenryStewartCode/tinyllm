"""Check a BERT-style embedding model (sentence-transformers' layout: `1_Pooling/config.json`,
`modules.json`) against `transformers`: each text's vector, pooled and normalized as those files
say, worked out here from transformers' hidden states.

usage: compare_encoder_embeddings.py HARNESS MODEL_DIR"""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer

tool, model_dir = sys.argv[1:3]
texts = ["The capital of China is Beijing.", "what is the capital of china?",
         "Sourdough needs a starter, flour, water and salt; after a long, slow rise it is baked. " * 40,
         "La bibliothèque est à côté de l'église — tournez à gauche après le café « Chez André ».",
         "今天北京晴，最高气温25°C，适合出门散步。", "   spaces\tand\nnewlines   naïve café"]
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(texts, f)
    f.flush()
    ours = np.array(json.loads(subprocess.run([tool, "texts", model_dir, f.name], check=True,
                                              capture_output=True, text=True).stdout))
pooling = json.load(open(os.path.join(model_dir, "1_Pooling/config.json")))
modules = json.load(open(os.path.join(model_dir, "modules.json")))
normalize = any(m["type"].endswith("Normalize") for m in modules)
limit = 512
if os.path.exists(os.path.join(model_dir, "sentence_bert_config.json")):
    limit = json.load(open(os.path.join(model_dir, "sentence_bert_config.json"))).get("max_seq_length", 512)
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModel.from_pretrained(model_dir, dtype=torch.float32).eval()
reference = []
for text in texts:
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=limit)
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[0]
    vector = hidden.mean(0) if pooling.get("pooling_mode_mean_tokens") else hidden[0]
    if normalize:
        vector = torch.nn.functional.normalize(vector, dim=0)
    reference.append(vector.numpy())
reference = np.array(reference)
difference = np.abs(ours - reference).max(axis=1)
cosine = (ours * reference).sum(1) / np.linalg.norm(ours, axis=1) / np.linalg.norm(reference, axis=1)
print(f"{os.path.basename(model_dir)}: {'mean' if pooling.get('pooling_mode_mean_tokens') else 'first-token'} pooling, "
      f"{'normalized' if normalize else 'not normalized'}; largest difference {difference.max():.2e}, "
      f"smallest cosine similarity {cosine.min():.7f} over {len(texts)} texts (at most {limit} tokens)")
