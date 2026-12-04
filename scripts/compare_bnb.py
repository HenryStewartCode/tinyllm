"""Check bitsandbytes checkpoints against bitsandbytes itself: MODEL_DIR is quantized and saved
by `transformers` with `bitsandbytes` (on the CPU, which recent versions support) as NF4, NF4
with double quantization, FP4 and 8-bit; tinyllm's logits on each saved checkpoint are compared
with the quantized model's own, and its greedy tokens with theirs. (For 8-bit, with the stored
weights multiplied out in an ordinary model: bitsandbytes rounds the inputs to 8 bits as well.)

usage: compare_bnb.py HARNESS MODEL_DIR WORKDIR      (needs torch, transformers, bitsandbytes)"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tool, source, work = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(source)
texts = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n" * 3,
         "Once upon a time, in a land far away, there lived a dragon who loved to read. " * 4]
for kind in ["nf4", "nf4-double", "fp4", "int8"]:
    config = (BitsAndBytesConfig(load_in_8bit=True) if kind == "int8" else
              BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=kind.split("-")[0],
                                 bnb_4bit_use_double_quant=kind.endswith("double"),
                                 bnb_4bit_compute_dtype=torch.float32))
    model = AutoModelForCausalLM.from_pretrained(source, quantization_config=config, device_map="cpu",
                                                 dtype=torch.float32).eval()
    out = os.path.join(work, "bnb-" + kind)
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    if kind == "int8":
        # bitsandbytes multiplies 8-bit weights by inputs it rounds to 8 bits too, so its own
        # logits aren't these weights' in full precision: the reference is the stored weights
        # multiplied out (each row's bytes times its scale over 127) in an ordinary model.
        state = {}
        for name, value in model.state_dict().items():
            if name.endswith(".weight_format"):
                continue
            if name.endswith(".SCB"):
                weight = model.state_dict()[name[:-3] + "weight"].float()
                state[name[:-3] + "weight"] = weight * value.float()[:, None] / 127
            elif name not in state:
                state[name] = value
        del model
        model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
        model.load_state_dict(state)
    worst, agree, same = 0.0, [], []
    for text in texts:
        ids = tok(text)["input_ids"]
        with torch.no_grad():
            want = model(torch.tensor([ids])).logits[0].float().numpy()
            reply = model.generate(torch.tensor([ids]), max_new_tokens=16, do_sample=False, repetition_penalty=1.0)[0, len(ids):].tolist()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "logits.bin")
            subprocess.run([tool, "logits", out, path, *map(str, ids)], check=True, capture_output=True)
            got = np.fromfile(path, dtype=np.float32).reshape(len(ids), -1)
        greedy = json.loads(subprocess.run([tool, "greedy", out, "16", *map(str, ids)], check=True,
                                           capture_output=True, text=True).stdout)
        worst = max(worst, float(np.abs(got - want).max()))
        agree.append((got.argmax(-1) == want.argmax(-1)).mean())
        same.append(next((j for j, (x, y) in enumerate(zip(greedy, reply)) if x != y), min(len(greedy), len(reply))))
    size = os.path.getsize(os.path.join(out, "model.safetensors")) >> 20
    print(f"{kind:10s} ({size} MB): largest logit difference {worst:.1e} (scale {np.abs(want).max():.0f}), "
          f"top-1 agrees {min(agree):.0%}, greedy tokens the same for {min(same)}/16")
    assert worst < 5e-3 * np.abs(want).max(), worst
    shutil.rmtree(out)
    del model
