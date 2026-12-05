"""Check a vision-language model (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, InternVL) on a prompt with an image or a
video: the prompt's tokens, the logits at every position and a greedy reply, against transformers
in 32 bits.

usage: compare_vlm.py HARNESS MODEL_DIR [MEDIA] [DEVICE]

MEDIA is an image file; `-` (the default) draws a test picture (448 x 336, a whole number of
28-pixel blocks, so nothing is resampled for Qwen2/2.5-VL; Qwen3-VL's 32-pixel blocks resample
it); `video` or `video:N` draws a test video of N frames (default 6) of 448 x 448 at 2 frames a
second, a ball crossing a square, given to both as its frames. DEVICE (cpu, cuda or metal;
default cpu) is where tinyllm runs."""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForImageTextToText

tool, model_dir = sys.argv[1:3]
media = sys.argv[3] if len(sys.argv) > 3 else "-"
device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
steps = 24
fps = 2.0

work = tempfile.mkdtemp()
video = None
if media.startswith("video"):
    count = int(media.split(":")[1]) if ":" in media else 6
    video = []
    for i in range(count):
        frame = Image.new("RGB", (448, 448), (240, 240, 240))
        draw = ImageDraw.Draw(frame)
        draw.rectangle([150, 300, 300, 420], fill=(30, 140, 60))
        x = 40 + i * (368 // max(count - 1, 1))
        draw.ellipse([x - 30, 120, x + 30, 180], fill=(220, 30, 30))
        video.append(frame)
    paths = [os.path.join(work, f"frame{i}.png") for i in range(count)]
    for frame, path in zip(video, paths):
        frame.save(path)
    harness_media = f"video:{fps}:" + ",".join(paths)
    text = "What happens in this video? Answer in one sentence."
else:
    if media == "-":
        image = Image.new("RGB", (448, 336), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle([30, 40, 170, 180], fill=(220, 30, 30))
        draw.ellipse([230, 60, 400, 230], fill=(30, 60, 220))
        draw.polygon([(120, 300), (220, 200), (320, 300)], fill=(30, 170, 60))
        media = os.path.join(work, "picture.png")
        image.save(media)
    image = Image.open(media).convert("RGB")
    harness_media = media
    text = "Describe this picture in one sentence."

# tinyllm first, so that the two models aren't in memory at once.
out = os.path.join(work, "logits.bin")
run = subprocess.run([tool, "vlm", model_dir, harness_media, out, str(steps), text], check=True, capture_output=True,
                     text=True, env={**os.environ, "DEVICE": device})
ours = json.loads(run.stdout)
logits = np.fromfile(out, dtype=np.float32).reshape(len(ours["tokens"]), -1)

processor = AutoProcessor.from_pretrained(model_dir)
kind = "video" if video else "image"
messages = [{"role": "user", "content": [{"type": kind}, {"type": "text", "text": text}]}]
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
if video:
    metadata = {"fps": fps, "total_num_frames": len(video), "frames_indices": list(range(len(video)))}
    inputs = processor(text=[prompt], videos=[video], video_metadata=[metadata], do_sample_frames=False,
                       return_tensors="pt")
    grid = inputs["video_grid_thw"][0].tolist()
else:
    inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    # InternVL has no grid: a picture is always one square of patches.
    grid = inputs["image_grid_thw"][0].tolist() if "image_grid_thw" in inputs else list(inputs["pixel_values"].shape)
model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.float32).eval()
with torch.no_grad():
    reference = model(**inputs).logits[0].numpy()
    # Plain greedy: generate() would otherwise apply the repetition penalty in the model's
    # generation_config.json, which the harness's greedy reply doesn't.
    generated = model.generate(**inputs, max_new_tokens=steps, do_sample=False,
                               repetition_penalty=1.0)[0, inputs["input_ids"].shape[1]:].tolist()
    # Its reply appended to the prompt, for comparing logits along the same reply below.
    full = torch.cat([inputs["input_ids"], torch.tensor([generated])], dim=1)
    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
    if "mm_token_type_ids" in inputs:
        types = inputs["mm_token_type_ids"]
        extra["mm_token_type_ids"] = torch.cat([types, torch.zeros(1, len(generated), dtype=types.dtype)], dim=1)
    along = model(input_ids=full, attention_mask=torch.ones_like(full), **extra).logits[0].numpy()
placeholder = model.config.video_token_id if video else model.config.image_token_id
del model
import gc; gc.collect()

hf_tokens = inputs["input_ids"][0].tolist()
ours_grid = next((line for line in run.stderr.splitlines() if line.startswith("grid")), "")
print(f"grid: transformers {grid}, tinyllm {ours_grid[5:]}")
print(f"tokens: {len(hf_tokens)} from transformers, {len(ours['tokens'])} from tinyllm, "
      f"{'the same' if hf_tokens == ours['tokens'] else 'DIFFERENT'} ({run.stderr.strip().splitlines()[-1]})")
if hf_tokens != ours["tokens"]:
    sys.exit(f"transformers: {processor.decode(hf_tokens)!r}\ntinyllm:      {processor.decode(ours['tokens'])!r}")
media_rows = [i for i, t in enumerate(hf_tokens) if t == placeholder]
differences = np.abs(logits - reference).max(axis=1)
print(f"largest logit difference: {differences.max():.2e} ({kind} tokens {differences[media_rows].max():.2e}, "
      f"last token {differences[-1]:.2e}); logits up to {np.abs(reference).max():.1f}")
print(f"top-1 agrees at {(logits.argmax(1) == reference.argmax(1)).mean():.0%} of positions")
# The harness carries on past the end of the reply, where transformers stops.
eos = json.load(open(os.path.join(model_dir, "generation_config.json"))).get("eos_token_id", [])
stops = set(eos if isinstance(eos, list) else [eos])
ended = next((i + 1 for i, t in enumerate(ours["greedy"]) if t in stops), len(ours["greedy"]))
ours["greedy"] = ours["greedy"][:ended]
ours["text"] = processor.decode(ours["greedy"])
same = next((i for i, (a, b) in enumerate(zip(ours["greedy"], generated)) if a != b), min(len(generated), len(ours["greedy"])))
print(f"greedy: {same} of {len(generated)} tokens the same")
print("transformers:", repr(processor.decode(generated)))
print("tinyllm:     ", repr(ours["text"]))

# The same reply through both, to see whether they disagree about it or only part ways on a near
# tie: transformers' greedy reply, appended to the prompt.
forced = generated
run = subprocess.run([tool, "vlm", model_dir, harness_media, out, "1", text], check=True, capture_output=True,
                     text=True, env={**os.environ, "DEVICE": device, "VLM_FORCE": ",".join(map(str, forced))})
logits = np.fromfile(out, dtype=np.float32).reshape(-1, along.shape[1])
replied = slice(len(hf_tokens) - 1, len(hf_tokens) - 1 + len(forced))
gaps = np.sort(along[replied], axis=1)
print(f"along transformers' reply: largest logit difference {np.abs(logits[replied] - along[replied]).max():.2e}, "
      f"top-1 agrees {(logits[replied].argmax(1) == along[replied].argmax(1)).mean():.0%}, "
      f"smallest gap between transformers' top two {(gaps[:, -1] - gaps[:, -2]).min():.3f}")
