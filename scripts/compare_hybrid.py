"""Check a causal language model against transformers in 32 bits, running tinyllm first so that
the two models are never in memory at once (for larger models, and hybrid ones like Jamba whose
state is checked by the greedy replies: every generated token moves it on by one).

usage: compare_hybrid.py HARNESS MODEL_DIR [DEVICE]

For each of three prompts (plain text, the chat template, a longer repetitive one): the largest
logit difference over every prompt position, how often the top token agrees, and how many of 32
greedy tokens are the same."""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tool, model_dir = sys.argv[1:3]
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
env = {**os.environ, "DEVICE": device}
work = tempfile.mkdtemp()
n = 32
tok = AutoTokenizer.from_pretrained(model_dir)
chat = tok.apply_chat_template([{"role": "user", "content": "Write a haiku about the sea."}], tokenize=False,
                               add_generation_prompt=True)
prompts = ["The capital of France is", chat,
           "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n" * 3]
ids = [tok(text, add_special_tokens=(text != chat))["input_ids"] for text in prompts]
ours = []
for i, prompt in enumerate(ids):
    out = os.path.join(work, f"logits{i}.bin")
    subprocess.run([tool, "logits", model_dir, out, *map(str, prompt)], check=True, env=env, capture_output=True)
    greedy = json.loads(subprocess.check_output([tool, "greedy", model_dir, str(n), *map(str, prompt)], env=env,
                                                stderr=subprocess.DEVNULL))
    ours.append((np.fromfile(out, dtype=np.float32).reshape(len(prompt), -1), greedy))

model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
for prompt, (logits, greedy) in zip(ids, ours):
    with torch.no_grad():
        reference = model(torch.tensor([prompt])).logits[0].numpy()[:, :logits.shape[1]]
        generated = model.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt), dtype=torch.long),
                                   max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None,
                                   repetition_penalty=1.0, eos_token_id=None, pad_token_id=0)[0, len(prompt):].tolist()
    difference = np.abs(logits - reference)
    agree = (logits.argmax(-1) == reference.argmax(-1)).mean()
    same = next((i for i, (a, b) in enumerate(zip(generated, greedy)) if a != b), n)
    print(f"{len(prompt):3d} tokens | largest logit difference {difference.max():.2e} (logits up to "
          f"{np.abs(reference).max():.1f}) | top-1 agrees at {agree:.0%} | greedy {same}/{n} the same -> "
          f"{tok.decode(greedy[:24])!r}")
