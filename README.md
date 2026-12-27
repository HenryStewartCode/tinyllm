# tinyllm

A small LLM serving engine in Rust, built on the same ideas as
[SGLang](https://github.com/sgl-project/sglang): continuous batching, a radix-tree prefix cache
and fast structured output, behind OpenAI-, Anthropic- and Ollama-compatible APIs. It runs
Llama-style models (Llama 2/3, Qwen2.5, Qwen3, Mistral, SmolLM2/3, Phi-3, Granite, Gemma 1–3,
TinyLlama), mixtures of experts (Qwen3-MoE, Mixtral, OLMoE, Granite MoE, Qwen2-MoE, GPT-OSS,
DeepSeek V2 and V3),
reasoning models, embedding models, a hybrid with Mamba layers (Jamba), the Qwen2-, Qwen2.5- and Qwen3-VL
models (which read pictures and videos) and InternVL3 straight from Hugging Face checkpoints, on
NVIDIA GPUs, Apple GPUs or the CPU, with no ML framework underneath. Everything from weight loading and
tokenization to the GPU and SIMD kernels and the HTTP server is here, in about 18,000 lines
including tests. See [How it compares with SGLang](#how-it-compares-with-sglang) for what's still
missing.

```text
$ cargo run --release -- -m models/SmolLM2-135M-Instruct --chat
Loaded llama model with 135M parameters (30 layers, 9 query / 3 key-value heads) in 0.1s
Chat started. Type a message and press Enter; /reset clears the conversation, /exit quits.

> What is the capital of France?
The capital of France is Paris.
[prompt: 37 tokens at 894.6 tok/s, 0 cached | reply: 8 tokens at 123.8 tok/s]

> And of Japan?
The capital of Japan is Tokyo.
[prompt: 15 tokens at 1115.5 tok/s, 44 cached | reply: 8 tokens at 135.5 tok/s]
```

## Quick start

```bash
./download.sh HuggingFaceTB/SmolLM2-135M-Instruct     # 270 MB, into models/SmolLM2-135M-Instruct
cargo run --release -- -m models/SmolLM2-135M-Instruct --chat
```

`download.sh` takes any Hugging Face repo name. Some good small models to try:

| Model | Download | Speed, one stream (M1 Max) | Notes |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | 270 MB | ~140 tok/s | tiny and fast, not very smart. Verified. |
| `Qwen/Qwen2.5-0.5B-Instruct` | 990 MB | ~60 tok/s | noticeably better answers. Verified. |
| `meta-llama/Llama-3.2-1B-Instruct` | 2.5 GB | ~18 tok/s | gated (see below). Verified. |
| `Qwen/Qwen3-0.6B` | 1.5 GB | ~50 tok/s | a reasoning model: thinks before it answers. Verified. |
| `ibm-granite/granite-3.3-2b-instruct` | 5 GB | | Verified. |
| `HuggingFaceTB/SmolLM3-3B` | 6 GB | | reasoning model. Verified. |
| `microsoft/Phi-3-mini-4k-instruct` | 7.6 GB | | Verified. |
| `Qwen/Qwen3-Embedding-0.6B` | 1.2 GB | | an embedding model, for `/v1/embeddings`. Verified. |
| `Qwen/Qwen2.5-VL-3B-Instruct` | 7.5 GB | | reads pictures and videos (see [Images and video](#images-and-video)). Verified. |
| `Qwen/Qwen2-VL-2B-Instruct`, `Qwen/Qwen3-VL-2B-Instruct` | 4.4 GB, 4.3 GB | | the same (not on the Apple GPU yet). Verified. |
| `OpenGVLab/InternVL3-1B-hf` | 1.9 GB | | reads pictures (not on the Apple GPU yet). Verified. |
| `ai21labs/AI21-Jamba-Reasoning-3B` | 6.4 GB | | a hybrid of Mamba and attention layers, CPU only (see [Hybrid models](#hybrid-models-jamba)). Verified. |
| `BAAI/bge-small-en-v1.5`, `sentence-transformers/all-MiniLM-L6-v2` | 130 MB, 90 MB | | BERT-style embedding models, CPU only. Verified. |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, `SmolLM2-1.7B-Instruct` | 720 MB, 3.4 GB | | same architecture as the 135M |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 2.2 GB | | Llama 2 style tokenizer |
| `google/gemma-3-1b-it`, `gemma-2-2b-it` | 2 GB, 5 GB | | gated. Checked with random weights only. |
| `ibm-granite/granite-3.1-1b-a400m-instruct` | 2.7 GB | ~36 tok/s (4 cores) | a mixture of 32 experts, 8 per token. Verified. |
| `allenai/OLMoE-1B-7B-0924-Instruct` | 14 GB | | 64 experts, 8 per token. Checked with random weights. |

"Verified" means checked against Hugging Face's reference implementation (see
[Correctness](#correctness)); the others use the same architecture and tokenizer code but
haven't been run. The speeds are for the CPU; see [Performance](#performance) for a GPU.

Gated repos such as `meta-llama/Llama-3.2-1B-Instruct` need an access token:
`HF_TOKEN=hf_... ./download.sh meta-llama/Llama-3.2-1B-Instruct`.

## GPUs

With an NVIDIA GPU from 2020 or later (Ampere or newer) on Linux, tinyllm uses it automatically.
It needs only the NVIDIA driver: not the CUDA toolkit, to build or to run. It loads the driver when
it starts, and falls back to the CPU if there's no suitable GPU. `--device cpu` or `--device cuda`
makes the choice explicit, and `CUDA_VISIBLE_DEVICES` chooses the GPU (one for now).

Weights are 16-bit `bfloat16` on the GPU by default. That's how most checkpoints are stored, so
they're used exactly, and they run on the GPU's tensor cores, which multiply several times faster
and take half the memory. The one approximation is that the input to each matrix multiplication
gets rounded to 16 bits. `--precision f32` uses 32-bit numbers throughout instead, which is slower
and agrees with a 32-bit reference run as closely as the CPU does.

On the GPU, the KV cache is organized in pages of 16 tokens, and only whole pages are shared
between requests, so a cached prompt can have up to 15 more tokens to recompute than on the CPU.

### Quantized weights

Fewer bytes per weight means less memory, and since each step's time goes mostly on reading the
weights, faster generation:

- **FP8 checkpoints** (such as `Qwen/Qwen3-0.6B-FP8` and other models published that way, with
  `weight_block_size: [128, 128]`) load as they are. The GPU keeps the 8-bit floats, widening them
  inside the matrix kernel; the CPU turns them into 32-bit numbers.
- **4-bit AWQ and GPTQ checkpoints** (such as `Qwen/Qwen2.5-7B-Instruct-AWQ` and
  `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`) load as they are. The NVIDIA GPU keeps the 4-bit values,
  with each group's zero point and scale, and multiplies them exactly; the CPU and Apple GPU
  unpack them into 32-bit numbers, which hold them exactly but take 8 times the memory.
- **GGUF files** (llama.cpp's format) load by being unpacked: `tinyllm -m model.gguf` writes a
  model directory beside the file once (`model.gguf.tinyllm/`) and loads that. Quantized
  tensors are multiplied out into 32-bit numbers, so the directory and the memory are the
  model's full size (a 4-bit 7B file becomes 28 GB). Llama-style dense models (`llama`, `qwen2`
  and `qwen3` architectures) with byte-level BPE tokenizers, in F32, F16, BF16, Q8_0, Q4_0,
  Q4_1, Q5_0, Q5_1 and the K types Q2_K to Q6_K.
- **bitsandbytes checkpoints** (a model saved after `load_in_4bit` or `load_in_8bit`): NF4 and
  FP4 with or without double quantization, and 8-bit, multiplied out into ordinary weights
  when loaded, on every backend.
- **8-bit GPTQ checkpoints** (such as `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8`) load too, unpacked
  into ordinary weights on every backend (16-bit on the NVIDIA GPU, so not exactly).
- **`--quantization int8`** stores each layer's weights in one byte, with a scale for every 128
  along a row, on the GPU. The embeddings and output projection stay 16-bit.

All of these use the tensor cores' `mma` instruction directly, with the weights stored in the
order each lane reads them. On an RTX 2000 Ada, tokens per second:

| | 1 request | 8 at once | 32 at once |
|---|---|---|---|
| Phi-3 mini, 16-bit / 8-bit | 26 / 44 | 202 / 339 | 728 / 1,033 |
| SmolLM3 3B, 16-bit / 8-bit | 31 / 50 | 243 / 382 | 851 / 1,181 |
| Qwen3 0.6B, 16-bit / 8-bit / FP8 checkpoint | 136 / 173 / 159 | 928 / 1,142 / 1,087 | 2,328 / 2,583 / 2,319 |
| Qwen2.5 0.5B, 16-bit / AWQ checkpoint | 164 / 232 | 1,118 / 1,527 | 2,822 / 3,252 |
| Qwen2.5 7B, AWQ checkpoint | 38 | 290 | 712 |

The 7B model takes 15 GB at 16 bits, too much for this 16 GB GPU with room for a KV cache; in 4 bits
it's 5.6 GB, and a single stream runs close to the speed of reading those bytes once per token.

Prompts in big batches are slower than with 16-bit weights, since there the work is arithmetic
rather than reading. With 8-bit weights Phi-3 mini's greedy generations matched 32-bit
`transformers` for all 32 tokens on all three test prompts, and its largest logit difference (6)
was a little more than `transformers`' own 16-bit mode (5). Small models are more sensitive:
Qwen2.5-0.5B and Qwen3-0.6B differ by up to 4-5. The FP8 checkpoint's results on the GPU match
the CPU's, which uses exactly the checkpoint's values, as closely as 16-bit weights do.

For 4-bit checkpoints, `scripts/compare_int4.py` unpacks the weights itself, following AutoAWQ's
and GPTQ's layouts, and runs `transformers` in 32 bits on them. On Qwen2.5-0.5B's AWQ and GPTQ
checkpoints the CPU matches that to within 2.3e-4, with 32-token greedy generations identical,
and the GPU as closely as 16-bit weights do (largest difference 0.3 to 1.9, the most likely token
agreeing at 95–100% of positions). Batching changes nothing on the GPU.
`scripts/compare_gptq.py` does the unpacking with numpy alone and compares tinyllm on the
checkpoint with tinyllm on the unpacked weights: on Qwen2.5-0.5B's 4- and 8-bit GPTQ checkpoints
the logits are the same numbers on the CPU, and the 8-bit one's on the Apple GPU and on an
NVIDIA GPU (in 16 bits both ways). The 8-bit checkpoint hasn't been compared with `transformers`.

The compiled kernels are in [`src/cuda/kernels.ptx`](src/cuda/kernels.ptx). To change them, edit
[`kernels.cu`](src/cuda/kernels.cu) and run [`build_kernels.sh`](src/cuda/build_kernels.sh), which
does need the CUDA toolkit.

### Apple GPUs

On a Mac, tinyllm uses the GPU through Metal, which every Mac has, so there's nothing to install:
the kernels ([`kernels.metal`](src/metal/kernels.metal)) are compiled from source when it starts.
`--device auto` picks it (after an NVIDIA GPU, which a Mac won't have), and `--device metal` asks
for it. The GPU shares memory with the CPU, so nothing is copied back and forth: the CPU reads the
logits where the GPU left them.

Weights stay as they're stored (bfloat16 or 32-bit) and all the arithmetic is 32-bit, as on the
CPU, so the two agree closely: within 1e-4 on Qwen3-0.6B's logits, and every random-weight
architecture matches `transformers` as closely as the CPU does. Results don't depend on batching
either. Apple's 8×8 simdgroup matrix instructions turn out to add their products with one fused
multiply-add after another, so the tiled kernel used for big batches and the simple one used for
small ones add every dot product in exactly the same order.

On an M1 Max with Qwen3-0.6B, in tokens per second:

| | 1 request | 8 at once | 32 at once | 64 at once | Reading a prompt |
|---|---|---|---|---|---|
| CPU, 4 threads | 65 | 186 | 200 | | 280 |
| Apple GPU | 147 | 642 | 851 | 1,016 | 2,200–2,700 |

For small batches (up to 8 rows), each lane of the matrix kernel takes one weight row and each of a
threadgroup's 8 simdgroups one run of its columns, so all the lanes of a simdgroup read the same
values of the batch at once, which the GPU fetches once for all of them; a kernel is compiled for 1,
2, 4, 6 and 8 rows, so none does more rows than it has. The KV cache is also one buffer rather
than two per layer: with many large buffers in use, everything on the GPU ran about a fifth slower,
matrix products included. On Qwen3-4B, a step for 5 rows of one sequence now takes 1.2× the GPU time
of a single row, and the harness decodes 33 tokens/s for one request (17 before), 135 for 5 at once
(40) and 131 for 8 (43); Qwen3-0.6B, 147 and 642 for 1 and 8 (126 and 374). Results are
bit-identical to before. A laptop's GPU slows down as it heats up under a long run (by about a
quarter after 20 seconds of decoding Qwen3-4B), so served replies come out somewhat slower.

Mixtures of experts run on Metal too (all the families below), and so does DeepSeek's
latent attention: with 64 GB of memory, the real DeepSeek-V2-Lite-Chat (16B parameters, 31 GB)
runs on the GPU of an M1 Max. GPT-OSS runs there with its experts unpacked to 16 bits: the real
`gpt-oss-20b` takes 50 GB of memory that way, loads in 44 s and writes 26 tokens a second on an
M1 Max with 64 GB. `--quantization int8` doesn't run on Metal yet; with
`--device auto` such a model runs on the CPU instead. The KV cache is 32-bit, and its size comes
from `--cache-mb` as on the CPU.

## Serving

```bash
cargo run --release -- -m models/Qwen2.5-0.5B-Instruct --serve        # http://127.0.0.1:8000/v1
```

Any OpenAI client works:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
for chunk in client.chat.completions.create(
    model="any",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    stream=True,
):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Structured output guarantees a reply's shape. Use OpenAI's `response_format`, or SGLang's `regex`
and `ebnf` fields:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Invent a person."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
    "required": ["name", "age"]
  }}}
}'
```

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Runs the model's own chat template. Streaming, `n`, logprobs, tool calls, `reasoning_content`. |
| `POST /v1/completions` | Text or token prompts, one or many. Streaming, `n`, logprobs, `echo`. |
| `POST /v1/embeddings` | Text or token inputs, `dimensions`, `encoding_format: "base64"`. |
| `POST /v1/classify`, `POST /classify` | For a model with a classification head: `input` or `text` (strings or token ids); labels with probabilities, or SGLang's raw scores. |
| `POST /v1/rerank`, `POST /rerank` | `query`, `documents`, `top_n`, `return_documents`, `instruction`: documents ranked by relevance, as Cohere's and Jina's APIs return them. |
| `POST /v1/messages` | Anthropic's Messages API: content blocks, `tool_use`, extended thinking, streaming events. Also `/v1/messages/count_tokens`. |
| `POST /api/chat`, `/api/generate`, `/api/embed` | Ollama's API, streaming one JSON object per line. Also `/api/tags`, `/api/show`, `/api/ps`, `/api/version`, `/api/embeddings`. |
| `GET /v1/models` | |
| `POST /generate` | SGLang's native API: `text` or `input_ids` (one or a list, answered as a list), `sampling_params` (`max_new_tokens: 0` just reads the prompt), `stream`, and `return_logprob` with `logprob_start_len` for the prompt's own tokens' log-probabilities. Enough for SGLang's frontend language to use tinyllm as its backend. |
| `POST /tokenize`, `/detokenize` | Token ids for text and back (also under `/v1`). |
| `GET /metrics` | Throughput, queue length and cache use, in Prometheus format. |
| `GET /health`, `/health_generate`, `/get_model_info`, `/get_server_info` | `/health_generate` checks that a token can actually be generated. |
| `POST /flush_cache` | Drop everything in the prefix cache that isn't in use. |
| `POST /load_lora_adapter`, `POST /unload_lora_adapter` | Add a LoRA adapter while running (`{"lora_name", "lora_path"}`), or stop offering one (`{"lora_name"}`), as SGLang does. |

Requests can set `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `top_k`,
`min_p`, `stop`, `stop_token_ids`, `seed`, `frequency_penalty`, `presence_penalty`,
`repetition_penalty`, `logit_bias`, `logprobs`, `top_logprobs`, `ignore_eos`,
`skip_special_tokens`, `stream_options.include_usage`, `response_format`, `regex`, `ebnf`,
`json_schema`, `chat_template_kwargs`, `tools`, `tool_choice`, `parallel_tool_calls`,
`separate_reasoning` and `thinking_budget`. Sampling settings left out come from the model's
`generation_config.json`. Replies say which stop string ended them, if one did, in
`matched_stop`.
`usage.prompt_tokens_details.cached_tokens` reports how much of the prompt came from the prefix
cache.

### Several servers

`--worker` runs tinyllm as a router in front of other tinyllm servers, on one machine or many,
with no model of its own:

```bash
tinyllm -m models/Qwen2.5-0.5B-Instruct --serve --port 8001 &
tinyllm -m models/Qwen2.5-0.5B-Instruct --serve --port 8002 &
tinyllm --worker http://127.0.0.1:8001 http://127.0.0.1:8002 --port 8000
```

Clients talk to the router as they would to one server, in any of the APIs, streaming included.
Like SGLang's router, it sends each request to the server most likely to have its prompt cached:
it remembers the recent prompts it sent each one, and picks the server sharing the longest prefix
with the new request if that's at least 30% of it. Otherwise, or when the servers are unevenly
loaded (64 more requests on the busiest than the least busy, and 1.5 times as many), the least busy
server gets it. A server that can't be reached is skipped and checked every 5 seconds until it's
back. `GET /workers` lists the servers with their load, and `POST /workers` and `DELETE /workers`
with `{"url": ...}` add and remove them while running. Each reply says which server answered in an
`x-tinyllm-worker` header.

With two Qwen2.5-0.5B servers sharing the RTX 2000 Ada, each with a 120 MB cache, and 128
requests in 8 conversations with 1,500-token system prompts, 32 at a time
([`scripts/router_test.py`](scripts/router_test.py)): sending requests to the servers in turn
managed 15.3 requests a second with 79% of prompt tokens cached; the router managed 22.7 a second
with 92% cached, each conversation staying on one server and the requests split evenly.

### Several GPUs

`--tp-size N` splits a model across N NVIDIA GPUs in one machine (tensor parallelism, as SGLang's
option of the same name does): each holds its share of every layer's attention heads and MLP, and
after each block they add up their parts. The GPUs pass their parts and signal each other
directly, through each other's memory, so the CPU isn't involved and steps are still recorded as
CUDA graphs. It needs GPUs that can reach each other's memory (any pair on the same PCIe switch or
with NVLink), and so far dense models with 16- or 32-bit weights.

```bash
tinyllm -m models/Qwen2.5-7B-Instruct --serve --tp-size 2
```

Qwen2.5-7B on two RTX PRO 4000 Blackwells, over PCIe, with SGLang 0.5.23 on the same machine
and the same requests (128-token replies):

| | tinyllm, 1 GPU | SGLang, 1 GPU | tinyllm, 2 GPUs | SGLang, 2 GPUs |
|---|---|---|---|---|
| One request | 37 tok/s | 41 tok/s | 50 tok/s | 75 tok/s |
| 32 at once | 885 tok/s | 951 tok/s | 1,033 tok/s | 1,422 tok/s |

So a second GPU gains less here than in SGLang (1.35× and 1.17×, against 1.8× and 1.5×): passing
parts between the GPUs still costs three kernels per block, where SGLang's all-reduce is one. Replies match one GPU's at first, but the sums
come out in a different order, so long 16-bit replies can drift apart (half of 32 128-token
replies differed); on the same GPUs they're always the same. It also runs models too large for
one GPU.

`--ep-size N` splits a mixture of experts' experts across N GPUs instead (expert parallelism):
each GPU holds a run of every layer's experts and a full copy of everything else, multiplies only
its own experts' pairs, and the sum over a row's experts passes down the line of GPUs in the
order one GPU adds it. So replies are the same as one GPU's, bit for bit (checked on Granite MoE
and DeepSeek-V2-Lite: every logit of four prompts, and 8 seeded replies alone and batched). It
can't be combined with `--tp-size` yet, and GPT-OSS's experts can't be split.

DeepSeek-V2-Lite on two A100 SXM 80 GB with NVLink, 128-token replies:

| | 1 GPU | 2 GPUs (`--ep-size 2`) |
|---|---|---|
| One request | 141 tok/s | 118 tok/s |
| 64 at once | 2,166 tok/s | 2,621 tok/s |
| 256 at once | 4,883 tok/s | 5,416 tok/s |

Attention still runs in full on every GPU, so the gain is small, and one request is slower for
the hand-off each layer. Both switches check at load that the GPUs really can write each other's
memory: on some rented pairs without NVLink (two A40s, two L4s) the driver says they can and the
writes are lost.

### Reasoning models

Models such as Qwen3, SmolLM3 and DeepSeek-R1 think between `<think>` and `</think>` before they
answer. As with SGLang's reasoning parsers, the thinking comes back as `reasoning_content`, in
streamed deltas too, and tool calls are only looked for in the answer. Structured output and
forced tool calls apply to the answer, after the thinking.

| | |
|---|---|
| `chat_template_kwargs: {"enable_thinking": false}` | Skip the thinking, for templates that offer that (Qwen3). |
| `thinking_budget: N` | Think for at most N tokens, after which the end of the thinking is forced. |
| `separate_reasoning: false` | Leave the thinking in `content`. |

Whether a model thinks is worked out from its chat template and vocabulary; `--reasoning-parser`
(`qwen3`, `deepseek-r1`, `none`) overrides that. A template that opens the block itself, or closes
an empty one to turn thinking off, is noticed from how the prompt ends. The Anthropic API's
`thinking` blocks and Ollama's `thinking` field come from the same place.

### Mixtures of experts

Qwen3-MoE, Mixtral, OLMoE, Granite MoE and Qwen2-MoE (with its shared expert) run on the CPU, the
NVIDIA GPU and the Apple GPU. A router scores the experts for each token, which goes through its best
few. Rows are grouped by expert, so each expert's weights are read once per step for all the rows
it has; on the GPU, choosing, grouping, multiplying and adding up all happen in kernels whose
launches don't depend on which experts were chosen, so CUDA graphs can still replay a step. Each
token's results are added up in order of expert, so batching changes nothing. The GPU keeps
experts' weights 16-bit.

On an RTX 2000 Ada, Granite 3.1's 1B mixture (400M parameters active per token) generates 159
tokens/s for one request and 4,314 for 128 at once.

DeepSeek V2 and V3 run on the CPU, the NVIDIA GPU and the Apple GPU: their multi-head latent
attention (each token's keys and values expanded from one small latent vector, with a rotated part
shared across heads, and queries through a latent of their own in V3), and their experts, chosen
among the best groups of experts (by softmax in V2; by sigmoid plus a learned correction in V3),
with shared experts every token goes through and dense first layers. On the GPUs the KV cache keeps
just the latent and the rotated part, as SGLang does: 576 numbers a token per layer, where every
head's keys and values would be 5,120 (DeepSeek-V2-Lite) or 40,960 (V3). Each head's query goes
through that head's key matrix first, so it scores against the latent directly, and attention's
blend of latents goes through the head's value matrix afterwards. The CPU keeps the expanded keys
and values.

The full DeepSeek-V2-Lite-Chat (31 GB) and Qwen3-30B-A3B (61 GB) are too big for the 16 GB RTX
2000 Ada, so they were measured on a B200 against SGLang 0.5.23 (`scripts/load.py`, 128 tokens
per request, total tokens per second). Greedy replies to six short chat prompts matched SGLang's
word for word, except one DeepSeek reply that took a different word after about 30 tokens. Here
the gap with SGLang is wide, mostly at low concurrency: at one request, kernels written for one
row at a time (attention over the latent cache, the small matrix products, the norms) leave most
of the B200's 148 multiprocessors idle.

| DeepSeek-V2-Lite-Chat, concurrent requests | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| tinyllm | 104 | 385 | 1,247 | 3,820 |
| SGLang | 328 | 961 | 2,514 | 7,631 |

Qwen3-30B-A3B (thinking off): tinyllm 73, 276, 932 and 2,682 tokens/s at 1, 4, 16 and 64
requests, SGLang 374, 1,041, 2,916 and 8,414.

### GPT-OSS

OpenAI's `gpt-oss-20b` runs on a 16 GB GPU: its experts stay in the MXFP4 they're published in
(4-bit floats with a power-of-two scale for each 32), which a tensor-core kernel decodes exactly as
it multiplies, and the rest is 16-bit, 13.7 GB in all. Its attention sinks, alternating 128-token
windows, YaRN and biases are supported, and so is its "harmony" reply format: the `analysis`
channel comes back as `reasoning_content`, the `final` channel as the answer, messages addressed to
`functions.NAME` as tool calls (streamed or not), and structured output applies to the answer only.
`tool_choice` "required" or a named tool isn't enforced for it yet.

```bash
tinyllm -m models/gpt-oss-20b --serve --batch-size 128 --parallel 16 --cache-mb 600
```

On the RTX 2000 Ada that's 39 tok/s for one request, 104 for four and 291 for sixteen. The memory
it leaves is small, hence the smaller batches and cache.

### Images and video

Qwen2-VL, Qwen2.5-VL and Qwen3-VL models read pictures and videos, and InternVL3
(`OpenGVLab/InternVL3-1B-hf`, transformers' layout of it) reads pictures, on the CPU and NVIDIA
GPUs (Qwen2.5-VL on the Apple GPU too; the others' vision encoders aren't there yet).
`download.sh` also fetches the `preprocessor_config.json`, `video_preprocessor_config.json` and
`chat_template.json` they need. Send a picture as a data URL, the way the OpenAI API takes one:

```bash
IMG=$(base64 < picture.png | tr -d '\n')
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "Describe this picture in one sentence."}]}]}'
```

The Anthropic API takes `{"type": "image", "source": {"type": "base64", "media_type": "image/png",
"data": ...}}` in a message's content, and Ollama's takes `"images": [base64, ...]` on a message
(`/api/chat`) or on the request (`/api/generate`). PNG, JPEG and WebP work.

A video goes in as its frames, each sent like a picture: Qwen's own `{"type": "video", "video":
[FRAME, ...], "fps": 2}`, or `{"type": "video_url", "video_url": {"url": [FRAME, ...], "fps": 2}}`.
**Video files themselves aren't decoded** (that needs a video decoder tinyllm doesn't have): a
`video_url` naming an `.mp4` is refused with that explanation, so take the frames out first
(`ffmpeg -i clip.mp4 -vf fps=2 frame%03d.png`). `fps` says how many frames a second they were
taken at (2 if not given, the rate the Qwen processors sample at), which sets the frames' times.

How a picture becomes tokens: it's resized to a whole number of blocks (28 pixels for Qwen2 and
2.5-VL, 32 for Qwen3-VL), cut into patches (14 or 16 pixels), and run through the model's vision
encoder, a transformer over the patches (Qwen2.5-VL's mostly looks within windows of 8×8
patches; Qwen3-VL's adds learned position embeddings, resampled to the picture's grid). Each 2×2
group of patches then becomes one token in the prompt, so a 448×336 picture is 192 tokens for
Qwen2.5-VL. Those tokens get positions in three dimensions (time, row and column) rather than one.
Qwen3-VL also takes features from three of its encoder's layers ("DeepStack") and adds them to the
picture's tokens after the language model's first three layers. Repeating a picture costs nothing
extra: the prefix cache recognizes it, so a follow-up question about the same picture only runs
the new words.

InternVL works differently: its processor cuts a picture into 448×448 tiles, in the grid of 1 to
12 tiles closest to its shape, plus the whole picture shrunk to one more tile if there's more than
one (a 448×336 picture is 4×3 tiles and the thumbnail, 3,328 tokens), and its encoder (InternViT,
a ViT with a class token, learned positions and no RoPE) reads each tile on its own; each 2×2
block of patches goes through a projector into one token, between `<img>` and `</img>`, at plain
one-after-another positions. Videos aren't done for it.

A video's frames are all resized to the size its first frame resizes to (under the video
processor's pixel limits; Qwen3-VL's count every frame against its limit), the last frame is
repeated if there's an odd number, and each pair of frames makes one step of the patches' time,
as the processors do. Each pair is encoded on its own. Its tokens' time positions step by one per
pair (Qwen2-VL), or by two per second of video (Qwen2.5-VL); Qwen3-VL instead puts each pair in
the prompt on its own, after its time as text (`<1.2 seconds>`).

Encoding the 448×336 test picture takes 5 s on the M1 Max's CPU, 0.11 s on the RTX 2000 Ada, and
0.05–0.09 s on the RTX PRO 4000 (Qwen3-VL-2B and Qwen2-VL-2B); six 448×448 frames take 0.5 s
there (Qwen2-VL-2B, 768 tokens), and InternVL3-1B's 13 tiles of the test picture 1.4 s.

Pictures and frames are sent as data, or, on a server started with `--fetch-images`, named by
`http` or `https` URL (up to 20 MB, a few redirects; the server then requests whatever address a
client names, so it's off unless asked for). Like `transformers`, tinyllm applies the repetition
penalty from the model's `generation_config.json` (1.05 for Qwen2.5-VL), which is why it may say
"picture" where an unpenalized run says "image" twice.
[`scripts/vision_test.py`](scripts/vision_test.py) tries every API format against a running
server.

### Embeddings

Embedding models built like decoders, such as Qwen3-Embedding, gte-Qwen2 and e5-mistral, use the
final hidden state of the last token, scaled to length 1. `/v1/embeddings` runs the inputs as one
batch; `dimensions` cuts the vectors short first, for models trained to allow that.

```bash
curl http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["The capital of China is Beijing.", "Gravity attracts bodies."]}'
```

Embedding models built like BERT, as sentence-transformers saves them (`BAAI/bge-*-en-v1.5`,
`sentence-transformers/all-MiniLM-L6-v2`), work too, with the pooling their
`1_Pooling/config.json` names (the first token's final hidden state, or the mean of every
token's), scaled to length 1 if their `modules.json` has a `Normalize` step, and cut at the
`max_seq_length` of their `sentence_bert_config.json` (`download.sh` fetches all three). A server
started on one serves only `/v1/embeddings`, on the CPU in 32 bits, one text at a time (no
`dimensions`, and no token ids as input):

```bash
./download.sh BAAI/bge-small-en-v1.5
tinyllm -m models/bge-small-en-v1.5 --serve
```

Checked against `transformers` on six texts each (short, past the length limit, accented, CJK,
whitespace): bge-small-en-v1.5 (first token) within 2.4e-7 and all-MiniLM-L6-v2 (mean, cut at
256 tokens) within 1.2e-7 of `transformers`' hidden states pooled the same way
([`scripts/compare_encoder_embeddings.py`](scripts/compare_encoder_embeddings.py)). Max pooling,
last-token pooling on an encoder, and the GPUs aren't done.

### Reranking

`/v1/rerank` ranks documents by how well they answer a query, the way Qwen3-Reranker works: each
query and document go into its prompt, which asks whether the document meets the query's needs,
and the score is the chance of "yes" against "no", from the model's scores for those two tokens.

```bash
tinyllm -m models/Qwen3-Reranker-0.6B --serve
curl http://127.0.0.1:8000/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query": "What is the capital of China?", "documents": ["The capital of China is Beijing.", "Gravity attracts bodies."]}'
```

Cross-encoders built like BERT work too: `cross-encoder/ms-marco-MiniLM-*` (BERT, WordPiece) and
`BAAI/bge-reranker-*` (XLM-RoBERTa, SentencePiece's unigram pieces). They read the query and each
document together and score the pair with a head of their own; the score returned is its sigmoid.
A server started on one serves only `/v1/rerank` (and `/rerank`), on the CPU in 32 bits:

```bash
./download.sh BAAI/bge-reranker-base
tinyllm -m models/bge-reranker-base --serve
```

### Hybrid models (Jamba)

Jamba mixes attention with Mamba layers, which read a sequence in order and carry a state from
token to token instead of looking back over keys and values (selective state spaces: each token
goes through a short causal convolution, then moves on each channel's state with a time step,
`B` and `C` worked out from the token itself; Jamba also normalizes those three). AI21's
`ai21labs/AI21-Jamba-Reasoning-3B` (26 Mamba layers and 2 attention layers, no mixture of
experts) runs on the CPU, in 32 bits for the Mamba layers' arithmetic:

```bash
./download.sh ai21labs/AI21-Jamba-Reasoning-3B
tinyllm -m models/AI21-Jamba-Reasoning-3B --device cpu --serve
```

A Mamba layer's state belongs to a sequence, not to each token, so it's kept per running sequence
(by its first KV slot) and moves on as the sequence's rows come through, prompt chunks and
generated tokens alike. That has costs the attention-only models don't: a cached prefix can't be
picked up part way (the state at that point wasn't kept), so a model with Mamba layers doesn't
reuse the prefix cache, and speculative decoding is refused (a rejected guess would have to be
taken back out of the state). Jamba checkpoints with a mixture of experts (Jamba 1.5 and the
original 52B) aren't supported, and neither GPU runs Mamba layers yet: that needs a convolution
and a scan kernel that neither backend has.

Checked against `transformers` (its PyTorch scan) in 32 bits: logits within 3.4e-5 to 8.6e-5 at
every position of three prompts (6, 44 and 70 tokens), and the same 32 greedy tokens after each
([`scripts/compare_hybrid.py`](scripts/compare_hybrid.py)); the tokenizer and chat template give
the same ids on `scripts/compare_text.py`'s strings and conversations. Through the server, eight
prompts of 20 to 4,000 words give the same replies alone and all at once
(`scripts/alone_batched.py`, 1,012 s on 24 threads of the RTX PRO 4000 pod's CPU).

### Classification and reward models

A checkpoint with a classification head on a decoder (`score.weight`, as `transformers`'
`...ForSequenceClassification` saves it: reward models such as Skywork-Reward-Llama are these
with one label) is served through `/v1/classify`, which gives each input's label and every
label's probability, and SGLang's `/classify`, which gives the raw scores as `embedding` (a
reward model's one score is its reward). The head reads the final hidden state of the last
token; the labels' names come from `config.json`'s `id2label`. Texts go in as they are, so a
conversation is sent already written out with the model's chat template (a text that starts with
the BOS token, as Llama 3's template writes it, doesn't get a second one).

```bash
curl http://127.0.0.1:8000/classify -H 'Content-Type: application/json' -d '{"text": "..."}'
```

### Speculative decoding

`--speculative-algorithm ngram` guesses up to `--speculative-num-draft-tokens` (6) tokens ahead by
copying what followed the last few tokens the previous time they appeared, as SGLang's NGRAM
algorithm does, and checks every guess in the same pass through the model. Each position is
sampled as ordinary decoding would sample it (every random draw depends only on the seed and the
position), so replies come out exactly the same, only sooner. On an RTX 2000 Ada, with prompts
that ask for code edits and copied text as well as poems and lists:

| | 1 request | 8 at once | 32 at once |
|---|---|---|---|
| Qwen2.5-0.5B, tok/s without / with | 162 / 259 (1.6×) | 1,000 / 1,389 (1.4×) | 1,517 / 2,202 (1.5×) |
| Qwen3-0.6B (mostly free-form thinking) | 133 / 156 (1.2×) | 843 / 915 (1.1×) | 2,150 / 2,153 (1.0×) |

All 20 replies were identical with and without guessing, in each case. Requests with grammars,
logprobs or thinking budgets don't guess, and the number of guesses per step is capped so that
large batches don't spend their time checking guesses.

`--speculative-algorithm standalone --speculative-draft-model-path DIR` guesses with a smaller
model that shares the tokenizer instead, as SGLang's STANDALONE does. It keeps each token's keys and
values in the same slot of its own cache as the model does, catches up on what the model has
accepted, and samples each guess exactly as the model will sample that position (the same
settings and the same random draw), so a good draft's guesses are often right even at a nonzero
temperature. With the model as its own draft, every guess is right. Qwen2.5-0.5B guessing 4 tokens
ahead for Qwen2.5-7B (AWQ) on the RTX 2000 Ada:

| | 1 request | 4 at once |
|---|---|---|
| tok/s without / with | 37 / 59 (1.6×) | 138 / 180 (1.3×) |

60% of the guesses were right, and the 20 replies were again identical. Without `--cache-mb`, the
model's cache gets 2 GiB on an NVIDIA GPU, leaving room for the draft model's.

`--speculative-algorithm eagle3 --speculative-draft-model-path DIR` guesses with an EAGLE-3 head
trained for the model, as SGLang's EAGLE3 does with `--speculative-eagle-topk 1`. A head is one
decoder layer that reads the model's own hidden states, the residual stream after three of its
layers (low, middle and high), next to each token's embedding, which it borrows from the model.
The model keeps those hidden states for every token it goes through. After each step the head
goes through the positions the model has just accepted, and the newest gives the first guess; each
further guess comes from the head's own output for the one before. Its output layer covers a
smaller vocabulary (32,000 of Qwen3's 151,936 tokens), mapped into the model's. As with the other
methods, guesses are sampled as the model will sample them, so replies come out exactly the same.

On the RTX 2000 Ada, Qwen3-4B with AngelSlim's head for it (`AngelSlim/Qwen3-4B_eagle3`), guessing
4 tokens ahead, requests sampled at temperature 0.8, 128 tokens each:

| | 1 request | 4 at once | 16 at once |
|---|---|---|---|
| tok/s without / with | 24 / 31 (1.3×) | 94 / 110 (1.2×) | 360 / 382 (1.1×) |

Greedy replies gain more: 2.2 tokens a step without thinking and 1.9 with it, at 42 and 37 tok/s
(1.8× and 1.5×). SGLang 0.5.23 with the same head and settings accepts about 2.0 tokens a step on
the same requests, at 44 and 38 tok/s; its EAGLE crashes on sampled requests on this machine,
whose CUDA toolkit can't compile its sampling kernel. The head's first guess agrees with the
model's own next token 69–75% of the time on the model's replies (`harness eagle`), the same on
the CPU and both GPUs, and all 20 test replies were identical with and without it on the NVIDIA
GPU and the Apple GPU. On the Apple GPU (an M1 Max laptop) the head accepts just as many tokens a
step, and checking 5 tokens takes 1.2× the GPU time of one, so greedy replies come out 1.3–1.5×
faster from a cool start (Qwen3-4B: 25 to 33 tok/s run back to back). Checking guesses is extra
work, though, so once a long run has the laptop's GPU slowing down to stay cool, the gain mostly
goes, and sampled replies, whose guesses are right less often, can come out slower.

`--speculative-eagle-topk K` checks up to K runs of guesses at once, a small tree of them. Others
branch off the main run where the head's second choice still looked at least 5% likely, and get
guessed on from there by the head too. The model checks every branch in the same step as the main
guesses, and the one that turns out right for longest is taken. A branch reads the same keys and
values as the main guesses until it splits off; from the page where it does it has pages of its
own, with the keys and values before the split copied in and its rows from that page worked out
again. So every guess is checked exactly as it would be on its own, and replies stay the same.
Branches are for requests that choose from the best few tokens (greedy, top-k, top-p); a request
sampled from every token keeps to one run.

Against SGLang 0.5.23 with the same head, on the RTX 2000 Ada, Qwen3-4B, the 5 greedy requests of
`scripts/speculative_test.py` (`GREEDY_ONLY=1`) one at a time (thinking on, 200 tokens each), after
a warm-up run; tinyllm's replies were identical to plain decoding in every run:

| | tinyllm | SGLang |
|---|---|---|
| no guessing | 23.7 tok/s | |
| one run of guesses (tinyllm 4 ahead; SGLang 4 steps, topk 1) | 37.6 tok/s | 39.2 tok/s |
| tinyllm 4 ahead, 4 runs; SGLang 4 steps, topk 4, 8 tokens | 41.4 tok/s | 44.4 tok/s |
| tinyllm 3 ahead, 6 runs; SGLang 5 steps, topk 8, 16 tokens | 43.4 tok/s | 45.4 tok/s |

Branches can split off other branches too: at each guess the head's likely alternatives, the
main run's and the branches', compete for the runs left, most likely first. On the 20 requests of
`scripts/speculative_test.py` (greedy and sampled) that changed little: 43.8 tok/s with 3 ahead
and 6 runs against 43.9 before, the same replies as plain decoding. Most runs still go to the
first guess's alternatives, and keeping half back for later guesses was slower (43.5). SGLang
checks a tree's tokens once each, where tinyllm works out a branch's rows from the page where it
splits off again (a branch off a branch from its parent's page).

The same requests on a B200: tinyllm 149 tok/s without guessing, 195 with 3 ahead and 6 runs, 192
with 4 ahead and 4 runs (replies identical to plain decoding); SGLang 657 tok/s with 3 steps and
topk 1, and 492–494 with trees. There, the gap is in tinyllm's kernels rather than its guessing.

On an RTX PRO 4000 Blackwell, against SGLang 1.0.0 with the same head, the same 5 greedy requests
one at a time and all 5 at once, after a warm-up run (tok/s; tinyllm's replies were identical to
plain decoding in every run):

| | tinyllm, 1 | SGLang, 1 | tinyllm, 5 | SGLang, 5 |
|---|---|---|---|---|
| no guessing | 68.3 | 69.6 | 318 | 330 |
| one run (tinyllm 4 ahead; SGLang 4 steps, topk 1, 5 tokens) | 108.3 | 102.0 | 388 | 398 |
| tinyllm 3 ahead (one run); SGLang 3 steps, topk 1, 4 tokens | | 103.5 | 409 | 387 |
| tinyllm 4 ahead, 4 runs; SGLang 4 steps, topk 4, 8 tokens | 111.4 | 116.2 | 336 | 471 |
| tinyllm 3 ahead, 6 runs; SGLang 5 steps, topk 8, 16 tokens | 115.0 | 116.6 | 340 | 397 |

So alone, tinyllm's guessing is level with SGLang's, chains and trees alike. With several
requests SGLang's trees pull ahead (471 tok/s at 5, 1.15x tinyllm's best): it checks a tree of 8
tokens per request once each, the head's most likely, where tinyllm checks whole runs and works
a branch's rows out again from the page where it splits off, so with several requests at once its
branches cost more than they gain. tinyllm therefore now branches only for a request generating
alone, and keeps to one run otherwise (the 409 above, with 3 ahead and 6 runs asked for; before
that change, 340 at 5 requests, and at 2 to 4 requests 177, 216 and 247 tok/s against 200, 256
and 289 with one run of 4). Closing the rest needs attention that reads a tree's guesses with a
mask, so a branch can use the main run's keys and values before its split in place.

On all 20 requests (sampled too), tinyllm without guessing / with: 68.6 / 99.4 tok/s one at a time
and 433 / 514 eight at a time with 4 ahead in one run, 68.6 / 111.5 and 433 / 592 with 3 ahead and
6 runs (one run with several requests). SGLang's EAGLE crashed on the sampled requests on this
machine: it compiles its speculative sampling kernel on first use, and the CUDA 12.8 toolkit there
can't compile the FlashInfer headers SGLang 1.0.0 ships (`cuda::maximum`); pointed at the CUDA 13
compiler from pip it failed on a header mismatch instead.

### LoRA adapters

`--lora NAME=PATH` (repeat it for more) loads a LoRA adapter in the PEFT format that Hugging Face
shares them in (`adapter_config.json` and `adapter_model.safetensors`). A request chooses one by
naming it as its `model`, as with vLLM, or in `lora_path`, as with SGLang (`/generate` takes
`lora_path` too); requests that don't use the model as it is. `/v1/models` lists the adapters.
`POST /load_lora_adapter` adds one while the server runs, and `/unload_lora_adapter` stops offering
one: requests already using it finish with it, and then its memory is given back.

```bash
tinyllm -m models/Qwen2.5-0.5B-Instruct --serve --lora sql=adapters/sql chat=adapters/chat
curl localhost:8000/v1/chat/completions -d '{"model": "sql", "messages": [...]}'
```

Rather than changing the weights, which would need a copy of the model per adapter, each step
adds `B (A x)` to a module's output for the rows that use an adapter, so a batch can mix requests
using different adapters and none. Prompts cached for one adapter aren't reused for another, since
its keys and values differ. Adapters can change any of the attention and MLP projections, with any
rank, `lora_alpha`, `alpha_pattern` and `use_rslora`, on the CPU and on both kinds of GPU.

On CUDA, loading or unloading an adapter leaves the other adapters' weights in place. Each
projection stores its own rank `r` and uses `4 * r * (in + out)` bytes for its two matrices.
The adapters share a scratch buffer that grows as needed and is freed with the last adapter.
CUDA graphs read the adapter addresses from each batch. Changing ranks reuses the graphs.
When a layer's stacked matrix gains its first adapter or loses its last, only graphs for
batches using LoRA need to be recorded again.

With the earlier CUDA kernels that packed all adapters together, Qwen2.5-0.5B on an RTX 2000 Ada
with a rank-16 adapter on all seven projections ran at 70–80% of the model's speed alone when
every row used the adapter (132 against 166 tok/s for one request, 2,130 against 2,825 for 32),
and prompts at 65%. Steps with no rows using an adapter skip the LoRA kernels.

### Tool calling

Pass `tools` as you would to OpenAI. Calls come back in `tool_calls`, a piece at a time if you're
streaming, and the model's answer to the results is one more request:

```python
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}}]
messages = [{"role": "user", "content": "What's the weather in Paris?"}]

reply = client.chat.completions.create(model="any", messages=messages, tools=tools).choices[0].message
messages.append(reply)
for call in reply.tool_calls or []:
    messages.append({"role": "tool", "tool_call_id": call.id, "content": '{"temp_c": 21}'})

print(client.chat.completions.create(model="any", messages=messages, tools=tools).choices[0].message.content)
```

| `tool_choice` | |
|---|---|
| `"auto"` (the default) | The model decides whether to call anything. |
| `"none"` | The model isn't shown the tools. |
| `"required"` | A grammar makes the model call at least one, with arguments that follow its schema. |
| `{"type": "function", "function": {"name": ...}}` | The same, with only that tool. |

Under `auto`, a tool with `"strict": true` has its arguments held to its schema, and
`parallel_tool_calls: false` allows at most one call. Both are done with a grammar that only
starts once a call does, so ordinary replies run at full speed. A schema that can't be followed is
an error for a strict tool; for any other tool, the arguments can be any JSON object instead.

The way the model writes calls comes from its chat template: `<tool_call>` tags (Qwen, Hermes),
`[TOOL_CALLS]` (Mistral, in both its layouts) or plain JSON (Llama 3). `--tool-call-parser` sets it
by hand, using SGLang's names (`qwen25`, `qwen`, `hermes`, `mistral`, `llama3`), and `none` leaves
calls as text. A template with no place for tools (SmolLM2, TinyLlama) means the model can't see
them, so `auto` just gets an answer, but `required` still works, using a plain JSON list.

Text that turns out not to be a call for one of the request's tools stays in `content`. Arguments
aren't guaranteed to be valid under `auto` without `strict`, as with OpenAI: check them before
acting on them. A forced reply from a Llama 3 model has only one call, since its templates can't
show more than that in a conversation.

## Command line

```bash
# Continue a piece of text (works with base and instruct models)
cargo run --release -- -m models/SmolLM2-135M-Instruct -p "Once upon a time"

# Ask one question using the model's chat format, then exit
cargo run --release -- -m models/Qwen2.5-0.5B-Instruct --chat -p "Explain recursion in one sentence."

# Interactive chat with a custom system prompt
cargo run --release -- -m models/Qwen2.5-0.5B-Instruct --chat --system "You are a pirate."
```

| Flag | Default | |
|---|---|---|
| `-m, --model DIR` | | directory with `config.json`, `tokenizer.json`, `*.safetensors` |
| `-p, --prompt TEXT` | | text to continue; with `--chat`, a single user message |
| `-c, --chat` | off | use the model's chat template; interactive without `--prompt` |
| `--serve` | off | run the HTTP server |
| `--host`, `--port` | 127.0.0.1, 8000 | where `--serve` listens |
| `--reasoning-parser P` | auto | `auto`, `none`, `qwen3`, `deepseek-r1` or `gpt-oss`: how `--serve` finds a reasoning model's thinking |
| `--tool-call-parser P` | auto | how `--serve` reads tool calls (see [Tool calling](#tool-calling)) |
| `--device D` | auto | `auto`, `cuda`, `metal` or `cpu` |
| `--precision P` | bf16 | on a GPU, `bf16` (16-bit weights) or `f32` |
| `--quantization Q` | | `int8`: 8-bit weights for the layers, on a GPU (see [Quantized weights](#quantized-weights)) |
| `--system TEXT` | template's own | system prompt for `--chat` |
| `-n, --max-tokens N` | 256 | tokens to generate per reply (command line only) |
| `-t, --temperature T` | 0.7 | 0 = greedy (always the most likely token) |
| `--top-k K` | 40 | sample from the K most likely tokens (0 = off) |
| `--top-p P` | 0.9 | ...and from the smallest set covering probability P |
| `--min-p P` | 0 | ...and drop tokens less than P times as likely as the best one |
| `--repeat-penalty R` | 1.0 | > 1 discourages repeating the last 64 tokens |
| `--seed N` | clock | for reproducible sampling |
| `--ctx-size N` | model max | longest allowed conversation, in tokens |
| `--threads N` | performance cores − 2 | CPU worker threads (on a GPU, all available, for choosing tokens) |
| `--parallel N` | 32 CPU, 256 GPU | requests in progress at once |
| `--speculative-algorithm A` | none | `ngram`, `standalone` or `eagle3` to guess tokens ahead (see [Speculative decoding](#speculative-decoding)) |
| `--speculative-draft-model-path DIR` | | the smaller model that guesses for `standalone` |
| `--fetch-images` | off | With `--serve`, fetch pictures that requests name by `http` or `https` URL. |
| `--schedule-policy P` | fcfs | `fcfs`, or `lpm` to start the requests with the longest cached prefix first (with up to 128 waiting) |
| `--speculative-num-draft-tokens N` | 6 | the most tokens to guess ahead per request |
| `--speculative-eagle-topk K` | 1 | with EAGLE-3: how many runs of guesses to check at once, a small tree of them |
| `--lora NAME=PATH` | | a LoRA adapter requests can choose (see [LoRA adapters](#lora-adapters)); without `--serve`, the first is used |
| `--batch-size N` | 64 CPU, 512 GPU | tokens run through the model per step |
| `--cache-mb N` | see right | KV cache size. CPU: ¼ of RAM up to 8 GiB, committed as used. GPU: what's left after loading |
| `--show-tokens` | off | print the prompt's token ids |

Sampling flags apply to the command line; the server takes those settings per request. Generated
text goes to stdout; timing and status go to stderr.

## How it works

Generating text is a loop: the model turns the tokens so far into a score (logit) for every
possible next token, the sampler picks one, and the new token is fed back in. A KV cache keeps
each earlier token's attention keys and values, so each step only runs new tokens through the
network. The forward pass, from [`model.rs`](src/model.rs):

```text
x = embed[token]
for each layer:
    x += attention(rmsnorm(x))   // grouped-query attention, RoPE on queries and keys
    x += mlp(rmsnorm(x))         // SwiGLU: down(silu(gate(x)) * up(x))
logits = lm_head(rmsnorm(x))
```

What makes it a server rather than a loop:

- **Continuous batching** ([`engine.rs`](src/engine.rs)). Every step is one batch: the next token
  of each generating sequence, plus as many prompt tokens as fit. Requests join and leave between
  steps. Speed on a CPU is mostly limited by how fast the weights can be read from memory, and a
  batch reads them once however many tokens it holds, so 16 streams together get several times
  the total throughput of one.
- **Prefix caching** ([`cache.rs`](src/cache.rs)), which SGLang calls RadixAttention. Every token's
  keys and values live in one pool of slots, and a radix tree maps token sequences to their slots.
  A new request starts from its longest cached prefix, and shares those slots rather than copying
  them. Old branches are evicted when the pool fills up, and if running requests need more room
  than there is, the newest one goes back in the queue and resumes later. Concurrent requests
  sharing a long prefix wait for the first one so the work isn't repeated.
- **Structured output** ([`grammar/`](src/grammar/mod.rs)). JSON schemas, regexes and EBNF all
  compile to a context-free grammar over bytes, run by a pushdown automaton whose states are
  discovered lazily and remembered, like a DFA. Walking a trie of the vocabulary alongside the
  automaton finds every allowed token in one sweep, and that's remembered per state too.
- **Determinism.** Kernels add numbers up in the same order whatever the batch looks like, so a
  seeded request gets exactly the same reply whether it runs alone or with 31 others.
- **GPU execution** ([`cuda/`](src/cuda/mod.rs)). The same forward pass, one kernel per step, with
  the driver loaded at run time. Weights are stored as contiguous 16×16 tiles for the tensor
  cores, and the KV cache lives in GPU memory. A forward pass is recorded as a CUDA graph and
  replayed for batches of up to 64. To avoid moving a whole vocabulary of scores across the bus
  for every token, a request sampled by temperature alone gets its token drawn on the GPU (adding
  Gumbel noise to the scores and taking the largest is the same as sampling from them); with
  top-k or top-p, the GPU first narrows each row to the tokens still in contention.
- **Apple GPU execution** ([`metal/`](src/metal/mod.rs)). The same steps again, through Metal's
  Objective-C API called directly from Rust, with buffers the CPU and GPU share.

| File | What it does |
|---|---|
| [`src/server.rs`](src/server.rs) | The HTTP API. |
| [`src/engine.rs`](src/engine.rs) | The scheduler: admission, batching, sampling, streaming, stop conditions. |
| [`src/cache.rs`](src/cache.rs) | The KV slot pool and radix tree. |
| [`src/grammar/`](src/grammar/mod.rs) | Structured output: automaton, regex, EBNF, JSON schema. |
| [`src/backend.rs`](src/backend.rs) | What a device has to provide, and the CPU implementation. |
| [`src/cuda/`](src/cuda/mod.rs) | The NVIDIA backend: [loading the driver](src/cuda/api.rs), [the kernels](src/cuda/kernels.cu), and running a batch. |
| [`src/model.rs`](src/model.rs) | The transformer's batched forward pass on the CPU. |
| [`src/mamba.rs`](src/mamba.rs) | Jamba's Mamba layers on the CPU, and each sequence's state in them. |
| [`src/encoder.rs`](src/encoder.rs) | BERT-style encoders on the CPU: cross-encoder rerankers and embedding models, with their WordPiece and unigram tokenizers. |
| [`src/vision.rs`](src/vision.rs) | Pictures and videos: decoding, resizing and tiling into patches, and the vision encoders (Qwen2/2.5/3-VL's, InternViT) on the CPU (and on the GPUs in [`metal/vision.rs`](src/metal/vision.rs) and [`cuda/vision.rs`](src/cuda/vision.rs)). |
| [`src/ops.rs`](src/ops.rs) | Numeric kernels: interleaved weight storage (32- or 16-bit) and a NEON matrix kernel, RMSNorm, RoPE, softmax, SwiGLU, vectorized `exp`. |
| [`src/pool.rs`](src/pool.rs) | A spinning fork-join thread pool: a forward pass is hundreds of parallel sections lasting microseconds each. |
| [`src/sampler.rs`](src/sampler.rs) | Temperature, top-k, top-p, min-p, repetition/frequency/presence penalties, logit bias. |
| [`src/chat.rs`](src/chat.rs) | Runs each model's Jinja chat template the way `transformers` does. |
| [`src/tokenizer.rs`](src/tokenizer.rs) | A BPE tokenizer that reads Hugging Face `tokenizer.json`. |
| [`src/safetensors.rs`](src/safetensors.rs), [`src/config.rs`](src/config.rs) | Checkpoint loading. |
| [`src/main.rs`](src/main.rs) | The command line. |

## Performance

On an RTX 2000 Ada, a 70 W, 16 GB workstation GPU, compared with SGLang 0.5.23 serving the same
checkpoint on the same GPU through the same client. Requests ran concurrently and generated 128
tokens each, at temperature 0.8. SGLang was warmed up first, because it compiles a graph for each
batch size on first use. Total tokens per second:

| Concurrent requests | Qwen2.5-0.5B, tinyllm | Qwen2.5-0.5B, SGLang | SmolLM2-135M, tinyllm | SmolLM2-135M, SGLang |
|---|---|---|---|---|
| 1 | 176 | 175 | 444 | 449 |
| 4 | 681 | 672 | 1,711 | 1,601 |
| 16 | 2,530 | 900 | 6,007 | 817 |
| 64 | 6,696 | 3,062 | 14,093 | 3,004 |
| 128 | 9,754 | 4,892 | 20,009 | 5,677 |
| 256 | 10,057 | 7,017 | 20,411 | 9,280 |

| Time to first token, ~1,400-token prompt | tinyllm | SGLang |
|---|---|---|
| Qwen2.5-0.5B, first time | 86 ms | 87 ms |
| Qwen2.5-0.5B, prompt already cached | 13–14 ms | 18–21 ms |
| SmolLM2-135M, first time | 42 ms | 35 ms |
| SmolLM2-135M, prompt already cached | 10–12 ms | 17–22 ms |

So from 16 concurrent requests up, tinyllm is ahead by 1.4× to 7× on these two models, and for a
single stream the two are level (within 1%). Both measured lower at high concurrency in this run
than in earlier ones (SGLang by 10–15%), which looks like the shared GPU rather than either
program. SGLang's own
numbers dip at 16 requests in every run, for reasons not looked into, so the largest ratios there
may say more about its default settings than about the GPU work.

Long prompts, with nothing cached, on Qwen3-0.6B ([`scripts/long_prompt.py`](scripts/long_prompt.py),
SGLang 0.5.23 on the same GPU): time to the first token, then the speed of the 64 tokens after it.

| Prompt | tinyllm: first token | SGLang: first token | tinyllm: decoding | SGLang: decoding |
|---|---|---|---|---|
| 3,100 tokens | 0.24 s | 0.47 s | 110 tok/s | 127 tok/s |
| 12,300 tokens | 1.4 s | 1.3 s | 71 tok/s | 77 tok/s |
| 23,100 tokens | 3.6 s | 2.5 s | 50 tok/s | 53 tok/s |

Attention now goes through cute-rs's port of FlashInfer's prefill kernel (built for tinyllm by
`kernelgen/src/attention.rs`, checked in here as `src/cuda/attention.ptx`), reading tinyllm's KV cache in
place, for every row of a step: prompts, rows checking speculative guesses and generation alike.
What FlashInfer chooses per batch is fixed instead, so a row's result doesn't depend on what else
is in its step: one tile shape (64 packed query rows), and keys always split into chunks of 1,024
tokens counted from position 0, each chunk's partial result merged by tinyllm in order (chunks
past a row's causal reach are skipped). Speculative replies stay identical to plain decoding.
Models it doesn't cover yet (sliding windows, soft-capping, attention sinks, latent attention,
32-bit) keep tinyllm's own kernels, and `TINYLLM_FLASHINFER=0` selects those for any model. Before
it, the 23,100-token prompt took 4.8 s and decoding after it ran at 47 tok/s.

On a B200 (180 GB, 148 SMs), against SGLang 0.5.23, with the same client and requests, total
tokens per second:

| Concurrent requests | Qwen2.5-0.5B, tinyllm | Qwen2.5-0.5B, SGLang | Qwen2.5-7B, tinyllm | Qwen2.5-7B, SGLang |
|---|---|---|---|---|
| 1 | 514 | 910 | 162 | 313 |
| 4 | 1,728 | 3,368 | 589 | 1,212 |
| 16 | 7,314 | 4,190 | 2,324 | 4,673 |
| 64 | 18,908 | 17,384 | 4,092 | 15,341 |
| 256 | 24,698 | 55,707 | 4,415 | 32,005 |

| Qwen3-0.6B, prompt | tinyllm: first token | SGLang: first token | tinyllm: decoding | SGLang: decoding |
|---|---|---|---|---|
| 3,100 tokens | 0.10 s | 0.014 s | 165 tok/s | 841 tok/s |
| 12,300 tokens | 0.66 s | 0.17 s | 88 tok/s | 722 tok/s |
| 23,100 tokens | 1.9 s | 0.10 s | 55 tok/s | 598 tok/s |

So on a large GPU tinyllm is well behind: its kernels were tuned on a 22-SM card, use the
tensor-core instructions of 2020's GPUs (Blackwell's own are several times faster), and its
matmul reads tiles straight from memory rather than staging them in shared memory, which only
pays off while a step has few rows. Splitting each matmul tile's inner dimension over 8 warps
(the same split for every batch size, so results don't change with the batch) was the first
fix: one request on Qwen2.5-7B went from 84 to 162 tok/s, one on Qwen2.5-0.5B from 297 to 514,
and 256 on Qwen2.5-0.5B from 19,600 to 24,700. The rows for 4 and 64 requests were measured with
an earlier form of that split (blocks of 4 tiles, 4 tiles in flight per warp, where the final
form has 1 and 8), which was slightly slower below 256 requests; the long-prompt rows were
measured before any of it.

Since then, 16-bit matrix products go through one of three kernels, which all add up the inner
dimension in the same ranges (an eighth of it each, in whole 32-column steps), each range from
zero and the ranges in order, so they give the same bits and a step can use whichever suits it:
a warp per range for up to 16 rows; blocks of 16 warps sharing their tiles through the cache for
more; and, for steps with enough rows to fill the GPU, `tinyllm_linear`, written with cute-rs
(`kernelgen/src/bin/tinyllm_linear.rs`, checked in here as `src/cuda/linear.ptx`), which stages 128x64 tiles in shared memory with
`cp.async`, reads them with `ldmatrix` and keeps three steps in flight. A test checks the three
against each other bit for bit. On the RTX 2000 Ada that took a 23,100-token prompt on Qwen3-0.6B
from 6.2 s to 4.9 s, and a 3,100-token one from 0.46 s to 0.29 s, and brought decoding with many
requests back from what the split had cost it there (256 requests on Qwen2.5-0.5B, 5,000 to
7,800 tok/s). The B200 tables above were measured before it.

4-bit AWQ and GPTQ weights have the same pair: `matmul_q4` for small steps, and for steps of 128
rows or more `tinyllm_linear_q4` (`kernelgen/`, `src/cuda/linear_q4.ptx`), the same GEMM with each
16-column block of a K tile unpacked from the 4-bit words into shared memory as `v - z`. Both add
up each group of 128 columns from zero and fold it in as `fma(sum, scale, total)`, so they give
the same bits, which the same test checks. On Qwen2.5-0.5B-AWQ it raised 128 and 256 requests
from 8,440 and 8,750 tok/s to 9,260 and 9,560; with 64 rows it was 7% slower, so smaller steps keep
`matmul_q4`.

On an H100 NVL (94 GB), against SGLang 0.5.23 with the same client, total tokens per second
(128-token replies):

| Concurrent requests | Qwen2.5-0.5B, tinyllm | SGLang | SmolLM2-135M, tinyllm | SGLang | DeepSeek-V2-Lite, tinyllm | SGLang |
|---|---|---|---|---|---|---|
| 1 | 652 | 693 | 802 | 350 | 191 | 223 |
| 16 | 8,652 | 8,567 | 10,358 | 9,211 | 1,285 | 1,402 |
| 64 | 20,792 | 25,454 | 31,749 | 26,485 | 3,402 | 3,865 |
| 256 | 35,334 | 45,130 | 57,469 | 51,103 | 7,241 | 10,067 |

What closed most of the gap at 64 and more requests (Qwen2.5-0.5B at 256: 17,380 tok/s on the
earlier H100, 21,200 on this one before):

- **Up to 256 requests at once** by default on a GPU (it was 128, so 256 clients ran in two waves).
- **Split inner dimensions past 16 rows** (`matmul_split`, 8 warps per output tile): the other
  kernel gave a narrow matrix such as `o_proj` only a dozen blocks on 132 SMs. At 64 requests
  11,700 -> 19,600 tok/s. All matmul kernels add up in the same order, so results don't change.
- **A step's attention plan sized to what it uses**: it held room for the longest possible
  sequence, 2.4 MB uploaded every step with the H100's 5.8 million cache slots (0.83 ms a step).
- **Recorded steps up to 256 rows** (they were up to 64), and 64-row blocks of
  `tinyllm_linear` (64 x 64 and 64 x 32) for matrices that 128-row blocks leave too few of.

DeepSeek-V2-Lite's latent attention now runs on cute-flashinfer's MLA kernel, which spreads a
sequence's cache over the GPU in 256-token chunks: after a 10,800-token prompt it decodes at
116-151 tok/s (runs vary), against 10 with tinyllm's own kernel (SGLang: 236), and the prompt
takes 1.5 s against 2.4 s (SGLang: 0.6 s). 512-token chunks decoded at 132 and 128-token ones
made prompts 11% slower. On GPUs with room for it (an H100), the kernel then runs FlashInfer's
pipeline for large shared memory, 2 stages of 64-token tiles (cute-rs `bd249f5`): on an H100 PCIe,
decoding after 10,800 tokens 95-100 -> 113-116 tok/s and the prompt 1.65 -> 1.4 s against the
1-stage, 16-token pipeline. `TINYLLM_MLA_KV=16`, `32` or `64` picks one. The small MoE kernels were then reworked (sorting pairs by expert a warp at a time instead of
each thread scanning every pair, more threads for gathering and combining): one request
150 -> 174 tok/s, 256 requests 6,350 -> 7,240. What's left is mostly the experts' matmul, which
reads weights at about half the memory bandwidth: at 256 requests it takes 14.7 ms of a 25 ms
step. Splitting its inner dimension as for dense matrices was slower (150 tok/s at one request,
half the speed at 256). Keeping 8 weight tiles in flight per warp instead of 4 took one request
to 191 tok/s.
A grouped GEMM for experts written with cute-rs (`kernelgen`'s `tinyllm_moe_linear`) was tried for MoE prompts on the earlier
H100 and changed nothing (0.86 s against 0.87 s on Qwen3-30B-A3B), so it isn't used.

On an RTX PRO 4000 Blackwell (24 GB, 70 SMs, 145 W), against SGLang 1.0.0 with the same client,
total tokens per second (128-token replies). SGLang ran with its defaults and again with CUDA
graphs for decoding up to 256 requests (`--cuda-graph-max-bs-decode 256`); the better of the two
is shown at each level (it was the default except for Qwen2.5-0.5B at 64 to 256 requests):

| Concurrent requests | Qwen2.5-7B, tinyllm | SGLang | Qwen2.5-0.5B, tinyllm | SGLang |
|---|---|---|---|---|
| 1 | 41 | 37 | 425 | 195 |
| 8 | 316 | 281 | | |
| 16 | | | 5,833 | 2,428 |
| 32 | 1,058 | 1,003 | | |
| 64 | 1,864 | 1,726 | 15,664 | 5,107 |
| 128 | 2,796 | 2,409 | 20,225 | 5,286 |
| 256 | 3,181 | 2,777 | 24,797 | 5,452 |

So with the same SGLang for both models, tinyllm leads at every level here, by 1.05-1.16x on the 7B
model and 2.2-4.6x on the 0.5B one. SGLang 1.0.0 is slower on this card than 0.5.23 was in an
earlier run (7B: 41, 313, 1,152, 2,087, 3,312 and 3,003 tok/s at these levels; 0.5B: 406 at one
request), for reasons not looked into; against those older figures tinyllm was 1.06-1.2x behind at
32 to 128 requests on the 7B model, with its own figures then about what they are now.

A 7B model's matrices are large enough that how `tinyllm_linear` is used decides its speed from
33 requests up, and three changes there took 64, 128 and 256 requests from 1,350, 2,140 and 2,500
tok/s to 1,835, 2,755 and 3,180 (Qwen2.5-0.5B at 256: from 22,300 to 24,910):

- **Blocks no taller than the step needs.** A step of 33 to 64 rows ran in 128-row blocks, half
  of each padding.
- **`tinyllm_linear` for more matrices.** It was only chosen where its blocks numbered at least
  twice the GPU's multiprocessors; a quarter of that is enough, since a wide matrix keeps each
  block busy for long. Qwen2.5-7B's 3,584 x 18,944 `down_proj` at 64 rows: 0.40 ms to 0.29.
- **A fourth shape, 128 x 128 outputs with 8 warps** (`tinyllm_linear_128`), for steps past 64
  rows: a block reads the step's rows half as often for the same products. The 37,888 x 3,584
  gate-and-up matrix at 256 rows: 1.35 ms to 1.07.

This card runs at its power limit under load and slows its clock to stay there, so a kernel's
speed is set by the work it does per joule, and timings of short bursts, or with zeros for data,
come out a quarter too fast. Measured sustained with random data (`harness linear`), PyTorch's
matmul (cuBLAS) takes 0.88 ms for that last product, so `tinyllm_linear` is still 1.2x behind
it there, and 1.15-1.35x at 128 rows; that was what was left of the gap to SGLang 0.5.23 at 64
and 128 requests. Wider K steps, more stages, and 256-row or 256-column blocks were no faster.

A later change, for long narrow matrices at 33 to 128 rows (`down_proj` here): **split kernels**
(`tinyllm_linear_split`, `tinyllm_linear_split_64`). The sums are added up in 8 ranges of the
inner dimension whichever kernel runs, so each range can have a block of its own: 8 times the
blocks for a matrix with few outputs, and one running sum per output in a thread's registers
where the others keep two, so 4 warps cover 128 x 128 outputs. Each block writes its range's sums
to working space the matrices share, and `tinyllm_linear_join` adds them up in the same order,
so the bits are the same. They are used where the sums written are a small part of the weights
read (`batch * 128 <= columns`; `TINYLLM_LINEAR_SPLIT=0` turns them off). On a second card of the
same model, with and without: 1,407 to 1,436 tok/s at 48 requests, 1,792 to 1,826 at 64, 2,157
to 2,274 at 96 and 2,692 to 2,786 at 128 (that card ran everything about 2% slower than the
table's). On the card of the table above, with and without, at 32, 64, 128 and 256 requests:
Qwen2.5-7B 1,061 against 1,055-1,065, 1,868 against 1,812-1,815, 2,803 against 2,755-2,757,
3,169 against 3,172-3,236; Qwen3-4B 1,737 against 1,732-1,745, 2,745 against 2,693-2,698, 3,972
against 3,890-4,015, 4,669 against 4,578-4,663 (two runs without). So they help at 64 requests
(2-3%) and a little at 128 on the 7B model, and change nothing measurable at 32 or 256, where
they aren't used (`batch * 128` is more than any matrix's columns past 148 rows on the 7B
model). Keeping the running total in the output instead, to free registers on every matrix,
was 2.5x slower: the output is rewritten 8 times.

On the same card, long prompts on Qwen3-0.6B with nothing cached
([`scripts/long_prompt.py`](scripts/long_prompt.py)): time to the first token, then the speed of
the 64 tokens after it, one request at a time, against SGLang 1.0.0:

| Prompt | tinyllm: first token | SGLang: first token | tinyllm: decoding | SGLang: decoding |
|---|---|---|---|---|
| 48 tokens | 11 ms | 21 ms | 380 tok/s | 410 tok/s |
| 479 tokens | 20 ms | 23 ms | 344 tok/s | 386 tok/s |
| 1,864 tokens | 63 ms | 47 ms | 310 tok/s | 353 tok/s |
| 7,325 tokens | 0.29 s | 0.19 s | 243 tok/s | 256 tok/s |
| 13,710 tokens | 0.69 s | 0.47 s | 181 tok/s | 194 tok/s |

Timed token by token like this, one stream is 1.05-1.14x behind SGLang here (whole requests, as in
the table above, come out ahead because tinyllm starts sooner), and long prompts take it 1.3-1.5x
longer to start. Decoding was 362, 328, 285, 228 and 177 tok/s (this card, the same lengths) before
four changes that don't change any result (logits compared bit for bit before and after):

- **Each row of logits searched for its candidates by 32 blocks**, not one (in three kernels:
  the best score, the counts near it, the tokens that make the cut, which are exactly the ones
  the single block found, as a test checks): 46 microseconds of each token's 2.7 ms down to 11.
- **`rope_store_bf16` with 1,024 threads a row** for steps of up to 16 rows (256 before): 6.5
  microseconds a layer to 3.7.
- **The attention kernel launched with no more blocks than the step's plan has work for**, up to
  8 rows, rounded up to a power of two (a recorded step is kept for each count): for one row of a
  short sequence, 8 blocks rather than 256, of which 248 had nothing to do.
- **The embeddings looked up by 256 threads a row**, not 32: 11 microseconds a step to 2.

What a profile shows is left between the matmuls, for one row: `rmsnorm_bf16` (2.7 microseconds,
twice a layer), the attention kernel (4.7), `rope_store_bf16` (3.7), `swiglu_bf16` (1.4) and
`merge_chunks` (1.1), about 0.45 of 2.6 ms a token. `rmsnorm_bf16` adds its sums in an order set
by its threads, so fewer or more of them would change results; `merge_chunks` for a row with one
chunk is only a copy into the matmul's layout, but the attention kernel (cute-rs) would have to
write that layout itself to save it.

Earlier, decoding was 314, 268, 210, 172 and 125 tok/s on 48 to 23,100-token prompts before three
changes:

- **Keys and values stored by 256 threads a row**, not one warp: that kernel took 15 of a
  layer's 90 microseconds for one request.
- **An attention grid sized to the step's rows**: for one row, starting the full grid's
  thousands of idle blocks took longer than the attention.
- **Attention chunks of 1,024 tokens** (they were 2,048): a block reads one chunk, so one row's
  keys are read by twice the blocks. With 512, prompts past 10,000 tokens were 15-25% slower.

On an RTX PRO 4500 Blackwell (32 GB, 200 W), against SGLang 1.0.0 with the same client (CUDA
graphs for decoding up to 256 requests made no difference to it), total tokens per second:

| Concurrent requests | Qwen2.5-7B, tinyllm | SGLang | Qwen2.5-0.5B, tinyllm | SGLang |
|---|---|---|---|---|
| 1 | 54 | 49 | 526 | 236 |
| 32 | 1,519 | 1,329 | | |
| 64 | 2,539 | 2,307 | 20,736 | 3,086 |
| 128 | 3,966 | 3,283 | | |
| 256 | 4,513 | 3,921 | 35,077 | 5,603 |

and long prompts on Qwen3-0.6B, one request at a time, where SGLang is ahead:

| Prompt | tinyllm: first token | SGLang: first token | tinyllm: decoding | SGLang: decoding |
|---|---|---|---|---|
| 48 tokens | 9 ms | 18 ms | 452 tok/s | 523 tok/s |
| 479 tokens | 15 ms | 17 ms | 406 tok/s | 493 tok/s |
| 1,864 tokens | 44 ms | 30 ms | 349 tok/s | 448 tok/s |
| 7,325 tokens | 0.20 s | 0.12 s | 296 tok/s | 332 tok/s |
| 13,710 tokens | 0.46 s | 0.30 s | 225 tok/s | 255 tok/s |

What a profile of this card says about those two gaps:

- **One stream.** Of a token's 2.2 ms, 1.6 are the matmuls, which read the weights at 680-820
  GB/s (the output projection, a sixth of the token, at 820): near what the memory gives. The
  rest is the layers' small kernels, 1 to 8 microseconds each whatever they do. `rope_store_bf16`
  now does the head norms' and the queries' work too (the same sums, so the same bits): 444 to
  452 tok/s.
- **Prompts.** A 512-row step's matmuls run at 55-82 TFLOPS, and sustained on Qwen2.5-7B's
  matrices `tinyllm_linear_128` reaches 87-104 where PyTorch's matmul (cuBLAS) reaches 128-147:
  1.4x behind on a card that isn't held back by its power limit. The two running sums per output
  aren't the reason: the same kernel with one sum and no ranges reaches 107-115. Keeping the
  totals in shared memory for 64 x 64 outputs a warp (one block a multiprocessor) reached 89;
  two stages, 64-column K steps, 256-row blocks, more blocks for narrow matrices, and reading
  each K block's fragments while the one before is multiplied changed nothing. Both kernels hold
  the card at its 200 W; cuBLAS does so with the clock at 2,340 MHz and `tinyllm_linear` at
  2,085, so it spends less energy on everything that isn't a tensor-core multiply. Where is
  what is left to find.

What's left for one stream is the dozen small kernels between a layer's matmuls (about 0.6 of
2.8 ms a token), and for prompts `tinyllm_linear`'s gap to cuBLAS; the attention kernel itself
runs a 12,300-token prompt at about 73 TFLOPS, near what this card sustains.

These requests set only a temperature. SmolLM2 has no sampling defaults of its own, so its tokens
are drawn on the GPU. Qwen2.5's generation config adds top-k, top-p and a repetition penalty, so
there the GPU narrows each row to its candidates instead.

Most of a single stream's time is now reading the weights from memory, which every step has to do
once: about 1 GB for Qwen2.5 and 270 MB for SmolLM2. At the 200 GB/s this GPU sustains, that's
about 5 of Qwen2.5's 6 ms per token, and 1.3 of SmolLM2's 2.2 ms.

On the CPU, weights stored as bfloat16 (most checkpoints) stay 16-bit and are widened inside the
matrix kernel, which is exact: logits are bit-identical to keeping them as 32-bit numbers, with
half the memory traffic. That made a single Qwen2.5-0.5B stream about 1.4× faster than in the
table below, which was measured before (M1 Max, 6 threads, other applications running, through
the HTTP server):

| Concurrent requests | SmolLM2-135M, total tok/s | Qwen2.5-0.5B, total tok/s | Qwen2.5 per stream |
|---|---|---|---|
| 1 | 125 | 46 | 49 |
| 4 | 377 | 140 | 39 |
| 8 | 591 | 213 | 32 |
| 16 | 693 | 293 | 21 |
| 32 | 853 | 300 | 11 |

On the CPU too, the prefix cache matters more than anything else for long shared prompts. For a
request with a system prompt of about 1,400 tokens:

| | SmolLM2-135M | Qwen2.5-0.5B |
|---|---|---|
| First request, time to first token | 1,775 ms | 3,718 ms |
| Later requests with that system prompt | 26 ms | 41 ms |

## Correctness

Checked against Hugging Face `transformers` (float32) and `tokenizers`:

- **Model:** for SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct, the
  logits at every position of three prompts (plain text, a chat prompt, code) match to within
  5e-4, with each prompt run as a single batch using deliberately scattered KV slots. The most
  likely next token agrees at every position, and 48-token greedy generations are identical token
  for token. The same holds for Qwen3-0.6B, Granite-3.3-2B, SmolLM3-3B and Phi-3-mini-4k (largest
  difference 4e-4, 32-token greedy generations identical on the CPU and GPU).
- **Every architecture:** random-weight models built by `transformers` for Llama, Qwen3 (with and
  without sliding windows), Mistral with a window, Phi-3, Granite, SmolLM3, Gemma, Gemma 2 (with
  soft-capping, and with 256-wide heads) and Gemma 3 (alternating sliding and global layers) match
  to within 8e-4 on the CPU and the GPU in 32 bits, and batching never changes a result. So do
  models with YaRN's longer-context RoPE scaling (as Qwen's long-context configurations and
  DeepSeek use it, including `mscale`), to within 2.5e-7, with prompts well past the original
  context. So do
  mixtures of experts (Qwen3-MoE, Qwen2-MoE, Mixtral, OLMoE, Granite MoE: within 2.2e-7 on the
  CPU, and on the GPU in 16 bits as closely as `transformers`' own 16-bit mode).
- **Reranking:** Qwen3-Reranker-0.6B's scores through `/v1/rerank` are the same as its model
  card's code with `transformers` gives, to six decimal places.
- **GGUF:** `scripts/gguf_test.py` checks against llama.cpp's own `gguf` Python package. Blocks
  of random bits in each of the ten quantized types unpack to exactly the values its
  `dequantize` gives. Qwen2.5-0.5B written as GGUF with its `GGUFWriter`, as llama.cpp's
  converter lays a file out, in F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0 and Q5_1 (what the package
  can quantize to): the rebuilt tokenizer gives the original's tokens, and the logits are the
  same numbers as from the weights unpacked by the package (on the CPU, and again on an NVIDIA
  GPU, where the two give identical logits in 16 bits too). No file from llama.cpp's converter
  or quantizer has been read, so its K-type files are covered by the block check alone.
- **bitsandbytes:** `scripts/compare_bnb.py` has `transformers` and `bitsandbytes` quantize and
  save a model as NF4, NF4 with double quantization, FP4 and 8-bit, and compares tinyllm on
  each checkpoint with the quantized model itself (for 8-bit, with the stored weights
  multiplied out, since bitsandbytes rounds its inputs to 8 bits too). SmolLM2-135M and
  Qwen2.5-0.5B: logits within 6e-4 on the CPU and the Apple GPU, the most likely token the same
  at every position, and Qwen's 16 greedy tokens the same (SmolLM2's part ways after 10 in two
  of the four, at a near-tie). On an NVIDIA GPU (RTX PRO 4000), Qwen2.5-0.5B in 32 bits
  (`PRECISION=f32`): within 1.8e-4 for all four, top token and 16 greedy tokens the same. In 16
  bits, the default there, the bound is 16-bit rounding instead (twice what the unquantized model
  differs by in 16 bits, 1.1 on logits up to 27): 0.5 to 1.2, the top token the same at 99-100% of
  positions, and greedy tokens parting at a near-tie after 0 to 16 tokens, as 16-bit weights do.
- **Cross-encoders:** `scripts/compare_reranker.py` compares the pairs' tokens and scores with
  `transformers` on seven pairs (short, cut at 512 tokens, accented, Chinese, symbols and URLs,
  stray whitespace): on `cross-encoder/ms-marco-MiniLM-L6-v2` and `BAAI/bge-reranker-base` the
  tokens are the same and the scores within 5e-6 (on an M1 Max, and again within 5.7e-6 on a Linux
  x86 machine). XLM-RoBERTa's text is normalized with NFKC,
  which stands in for SentencePiece's own table.
- **SGLang's frontend language:** `scripts/sgl_frontend_test.py` runs a program in it, with
  `sglang` 0.5.10's Python package, against a tinyllm server (Qwen2.5-0.5B on the Apple GPU):
  `gen` in a chat, `select` among three choices (which scores each choice's tokens), `gen` held
  to a regex, `fork` and `join`, streaming, and `run_batch`. The same passes with `sglang` 1.0.0
  against Qwen2.5-0.5B on an NVIDIA GPU (RTX PRO 4000 Blackwell).
- **Classification:** `scripts/classify_test.py` gives SmolLM2-135M a random three-label head;
  the served scores are the head times the `/v1/embeddings` vector (to 6e-7), and the
  probabilities and labels follow from them, and with `transformers` installed its sequence
  classifier with the same head agrees to within 6e-3 on an NVIDIA GPU (16-bit weights). A real
  reward model, `Skywork/Skywork-Reward-Llama-3.1-8B-v0.2` on an NVIDIA GPU (RTX PRO 4000, 16-bit
  weights), through `/classify` on six chat-templated conversations
  ([`scripts/compare_reward.py`](scripts/compare_reward.py)): the same tokens as the model card
  tokenizes them, and rewards from -26.3 to 16.2 within 0.14 of `transformers`' own in bfloat16 on
  the same GPU (whose outputs are themselves rounded to 0.06-0.125 at that size; 32 bits didn't fit
  the machine's 31 GB of memory). Each right answer scored above the wrong one to the same
  question. That check found that a template's BOS token got a second one added, which moved
  the rewards by up to 3.7; it no longer does.
- **DeepSeek:** random-weight V2 (group-limited softmax routing) and V3 (query latent, sigmoid
  routing with a correction, YaRN with `mscale`) models match `transformers` to within 4.8e-7 on
  the CPU, and on the NVIDIA GPU in 16 bits as closely as `transformers`' own 16-bit mode; so do
  V2 with 24 heads (more than one 16-row tile) and a V3 of dense layers only, which shows latent
  attention alone (largest difference 6e-3, against 7.9e-3 for `transformers` in 16 bits). The
  Apple GPU matches the CPU to within 4.3e-7 on all of them, and on the real
  DeepSeek-V2-Lite-Chat to within 1.2e-4 (logits up to 71), with 32-token greedy generations
  identical. Batching changes nothing on any device.
- **GPT-OSS:** a random-weight model with sinks, alternating windows, YaRN and the clamped
  activation matches `transformers` to within 2.1e-7 on the CPU, and on the GPU in 16 bits as
  closely as `transformers`' own 16-bit mode. Its experts packed in MXFP4 (`scripts/make_mxfp4.py`)
  give exactly the same logits as the same values unpacked on the CPU, and on the GPU within 9e-4
  of them, against 5.7e-2 for 16-bit rounding. The real `gpt-oss-20b` answers and reasons sensibly,
  keeps to JSON schemas in its answer, and calls a weather tool, then answers from its result.
  On the Apple GPU a small random GPT-OSS (`scripts/make_gpt_oss.py`), plain and packed in MXFP4,
  matches the CPU to within 4e-5, with the same 32 greedy tokens, and the real `gpt-oss-20b`
  reasons and answers a question there.
- **A real mixture of experts:** Granite 3.1 1B-A400M matches 32-bit `transformers` to within
  2.2e-4 on the CPU, and its greedy generations are identical for 32 tokens on the CPU and the GPU
  (where `transformers`' 16-bit mode diverged after one token on one prompt).
- **Embeddings:** Qwen3-Embedding-0.6B gives vectors with cosine similarity 1.000000 to
  `transformers`' in 32 bits (largest difference 3e-7), on the CPU and GPU, and at least 0.99996 in
  16 bits.
- **Reasoning and the other APIs:** `scripts/reasoning_test.py`, `anthropic_test.py` and
  `ollama_test.py` check thinking, budgets, structured output and tool calls after thinking, and
  the Anthropic and Ollama APIs end to end, on Qwen3-0.6B.
- **Batching:** logits are bit-identical (millions compared, none different) whether a sequence
  runs alone or batched with others. Through the server, seeded samples are identical too,
  including when an undersized KV cache forces requests to be retracted and resumed.
- **GPU, 32-bit (`--precision f32`):** for SmolLM2 and Qwen2.5, logits match to within 2e-4 and
  48-token greedy generations are identical.
- **GPU, 16-bit (the default):** compared against 32-bit `transformers` on four prompts, the
  largest logit difference is 0.2 to 1.8, where `transformers`' own `bfloat16` mode differs by
  0.7 to 3.6. The most likely next token agrees at every position but in one prompt, at 97.3%,
  where `transformers` in `bfloat16` agrees just as often, and it manages 88–100% across the
  others. Greedy generations stay the same for all 48 tokens in 6 of the 8 cases, but they can
  diverge where two tokens are nearly tied.
- **GPU batching:** logits are bit-identical whether a sequence runs alone or batched, in both
  precisions, tensor cores included (24 million compared in each, none different).
- **LoRA adapters:** `scripts/make_lora.py` builds a random adapter and the same model with it
  merged into the weights. On SmolLM2-135M and Qwen2.5-0.5B, with rank-16 adapters on all seven
  projections that move the logits by up to 20, running the adapter matches the merged model to
  within 6e-4 on the CPU, the Apple GPU and the NVIDIA GPU in 32 bits (greedy generations
  identical), and the NVIDIA GPU in 16 bits as closely as 16-bit weights usually do. Batching
  changes nothing. Through the server (`scripts/lora_test.py`), requests mixing two adapters and
  none get exactly the replies they get alone, and an adapter never reuses another's cached prompt.
  After one is unloaded and freed, the other still gives the same replies, and the same files
  loaded again under a new name give the replies they gave before (CPU, Apple GPU and NVIDIA GPU).
- **Apple GPU:** the random-weight mixtures of experts (Qwen3-MoE, Qwen2-MoE, Mixtral, OLMoE,
  Granite MoE) match the CPU to within 2e-7, with greedy generations identical and batching
  changing nothing.
- **Apple GPU, dense models:** the random-weight models of every dense architecture above match `transformers`
  as closely as the CPU does (within 2.5e-7 for the Llama-style ones, 5.4e-4 for Gemma 2 with
  256-wide heads, where the CPU is at 5.9e-4). On Qwen3-0.6B, Qwen2.5-0.5B and SmolLM2-135M the
  logits match the CPU's to within 1e-4 to 6e-4, and 32-token greedy generations are identical.
  Batching changes nothing (18 million logits compared), the reasoning, Anthropic and Ollama tests
  pass through the server, and speculative decoding gives the same 20 replies as without it.
- **Tokenizer:** identical token ids for 25 tricky strings (unicode, emoji, CJK, code, numbers,
  whitespace runs, special tokens), with and without special tokens, for five tokenizer styles:
  SmolLM2, Qwen2.5, Llama 3.2, TinyLlama (SentencePiece-style with byte fallback) and Mistral
  v0.3 (Metaspace). Decoding matches too. Qwen3, Granite, SmolLM3 and Phi-3 match on 26 more,
  checked against the `tokenizers` library reading `tokenizer.json` (`transformers` 5 rebuilds
  SmolLM2's tokenizer without its digit splitting, and differs from the file on one of them).
- **Chat templates:** token-identical to `apply_chat_template` for SmolLM2, Qwen2.5, Qwen3,
  Llama 3.2, Granite, SmolLM3, Phi-3 and Mistral v0.3, across single- and multi-turn conversations
  with and without tools, including
  earlier calls and their results as API clients send them. TinyLlama's
  rendered text is identical, but we add the `<s>` its training format expects and which its
  template leaves out, and `transformers` tokenizes the text after `</s>` slightly differently.
- **Structured output:** random walks through the allowed tokens, for JSON schemas, free-form
  JSON, regexes and EBNF, on all five vocabularies: every finished walk was valid (validated with
  Python's `jsonschema` and `re`).
- **Tool calling:** run through the official `openai` Python client on Qwen2.5 0.5B and Llama 3.2
  1B: each `tool_choice`, strict tools, parallel and limited calls, `n`, logprobs, cut-off replies,
  and whole conversations. Streamed replies came out the same as non-streamed ones, and of 256
  forced calls sent at once on each model all were valid. Random walks through the call grammars,
  for every notation on all five vocabularies, gave about 11,000 calls that the parser read back
  correctly and that followed their schemas. The Mistral notation has only been run on a model
  with random weights and the real tokenizer.
- **API:** exercised with the official `openai` Python client.
- **Images and video:** Qwen2-VL-2B and Qwen3-VL-2B against `transformers` in 32 bits
  ([`scripts/compare_vlm.py`](scripts/compare_vlm.py), RTX PRO 4000 pod), on the 448×336 test
  picture (which Qwen3-VL's 32-pixel blocks resample to 448×320, so its resizing is checked too):
  on the CPU, logits within 1.2e-2 (Qwen2-VL) and 2.5e-3 (Qwen3-VL) at every position, the top
  token the same at all of them, and the same greedy reply; on the NVIDIA GPU in 32 bits within
  8.1e-3 (Qwen2-VL); in 16 bits the same greedy replies, the top token the same at 85% (Qwen2-VL)
  and 99% (Qwen3-VL) of positions, the differences at the picture's own positions, whose scores
  nothing reads. A six-frame video (448×448, 2 frames a second, given to both as frames) on
  Qwen2-VL on the CPU: the same 800 prompt tokens, the top token the same at every position, within
  6.6e-4 at the last, and the same 13-token reply; on the GPU in 16 bits the reply parts ways after
  4 tokens at a near tie (0.015 apart in `transformers`' own scores), while in 32 bits a
  five-frame video (the last frame repeated) gives the same 16-token reply, the top token the same
  everywhere, within 2.0e-4 at the last position. Qwen2.5-VL-3B with the six-frame video (time
  positions two a second): on the CPU the same 12-token reply, within 7.8e-5 at the last position;
  on the GPU in 16 bits the same reply too. Qwen3-VL-2B (per-frame timestamps as text): five
  frames (the last repeated) on the CPU, within 4.6e-5 at the last position and the same 13-token
  reply; six frames on the GPU in 16 bits, the same reply. Qwen3-VL on the GPU in 32 bits, the picture: within 3.0e-3, the same
  reply. InternVL3-1B on the CPU, the picture in 13 tiles (3,346 prompt tokens, the same as
  `transformers`'): logits within 2.1e-3 at every position, the top token the same everywhere,
  and the same 17-token reply; on the GPU in 32 bits within 1.9e-3 and the same reply, in 16
  bits the reply's second word differs ("features" for "shows", 0.018 apart in `transformers`'
  scores). Qwen2.5-VL's logits are bit-identical to before these models were
  added, on the CPU, the Apple GPU and the NVIDIA GPU. Through the server on the NVIDIA GPU,
  `scripts/vision_test.py` passes for all four models: a picture in the OpenAI, Anthropic and
  Ollama forms, the prefix cache reusing it (208 of 220 prompt tokens cached the second time for
  Qwen2-VL, 3,344 of 3,346 for InternVL), a four-frame video in Qwen's and OpenAI's forms giving
  the same reply, a video file and a URL refused with their explanations, and a text, a picture
  and a video request giving the same replies together as alone.
- **Images (earlier):** Qwen2.5-VL-3B on the CPU against `transformers` in 32 bits: logits within 2.7e-3 at
  every position of a 220-token picture prompt, and the same greedy reply. The Apple GPU against
  the CPU: within 3.1e-3, with the same top token at all 220 positions. The NVIDIA GPU in 16 bits
  against the CPU: the same reply, and the same top token at 215 of 220 positions (the other five
  are near-ties, under 0.05 apart). A picture request and a text request give the same replies
  together as alone. On an NVIDIA GPU (RTX PRO 4000) `scripts/vision_test.py` passes with a
  `--fetch-images` server: the picture fetched from a local web server gives the same reply as
  sent as data, and a missing URL and a non-picture give errors.

`cargo test` runs the unit tests. The scripts behind these checks are in
[`scripts/`](scripts/README.md), driving the library through the `harness` example.

## How it compares with SGLang

SGLang is a large project aimed at GPU clusters. The serving design here is the same, and on
workstation GPUs (an RTX PRO 4000 and 4500 against SGLang 1.0.0) throughput is ahead at every
level tested on Qwen2.5-7B and -0.5B. On large GPUs (H100, B200) SGLang is ahead under load, and
token by token after long prompts it is ahead everywhere; what's missing otherwise is breadth.

| | SGLang | tinyllm |
|---|---|---|
| OpenAI-compatible API, native `/generate`, streaming | yes | yes |
| Anthropic and Ollama APIs | yes | yes |
| `/tokenize`, `/detokenize`, `/health_generate` | yes | yes |
| Continuous batching | yes | yes |
| Prefix caching with a radix tree, eviction, retraction | yes | yes |
| Longest-prefix-aware scheduling | yes | yes: `--schedule-policy lpm` starts the waiting requests with the most of their prompt cached first, and either way a request waits for an in-flight prompt it shares a long prefix with |
| JSON schema / regex / EBNF constraints | yes | yes |
| Model's own Jinja chat templates | yes | yes |
| Deterministic results across batch shapes | optional | always |
| Prometheus metrics | yes | yes |
| GPU execution | yes | NVIDIA GPUs (several for tensor and expert parallelism), or an Apple GPU through Metal; no AMD. See [Performance](#performance) |
| Reusable compiled batches (CUDA graphs) | yes | yes, for batches of up to 256 rows |
| Scheduling overlapped with the GPU's work | yes | not needed so far: scheduling, sampling and streaming take 0–3% of each step with up to 256 requests at once (Qwen2.5-0.5B on the RTX 2000 Ada), and the GPU is busy 96% of the time. `/metrics` shows the split as `tinyllm_forward_seconds_total` |
| Quantized weights | yes: FP8, INT8, AWQ, GPTQ, GGUF, bitsandbytes, MXFP4 and more | FP8, 4-bit AWQ/GPTQ and 8-bit GPTQ checkpoints, GGUF files (unpacked to full size), 8-bit integers, and GPT-OSS's MXFP4 experts, on the NVIDIA GPU (the CPU and Apple GPU unpack quantized checkpoints); bfloat16 weights stay 16-bit on the CPU. bitsandbytes checkpoints (4- and 8-bit, unpacked). **GGUF only for Llama-style models with byte-level BPE tokenizers, and no file made by llama.cpp itself has been tried** |
| Tool calling, with `tool_choice` and strict schemas | yes, with parsers for many model families | yes, for the families that run here: Qwen and Hermes, Mistral, Llama 3, and GPT-OSS's harmony messages |
| Reasoning parsers, thinking budgets | yes, for many families | yes, for `<think>` models (Qwen3, SmolLM3, DeepSeek-R1 and others) and GPT-OSS's harmony channels (budgets for `<think>` models only) |
| Speculative decoding | yes: EAGLE (with draft trees), MTP, draft models, n-grams | EAGLE-3 heads, draft models and n-grams, with replies exactly as without it; EAGLE-3 accepts as many tokens a step as SGLang's with the same head. EAGLE-3 draft trees as branches off the main guesses and off each other (`--speculative-eagle-topk`), for a request generating alone (level with SGLang's trees there; with several requests SGLang's are up to 1.15x faster). **No MTP** |
| LoRA adapters | yes, mixed in batches, loaded and unloaded while running | yes, mixed in batches, chosen by `model` or `lora_path`, loaded and unloaded while running (an unloaded adapter's memory is freed once the requests using it finish) |
| Architectures | many | Llama-style (Llama, Mistral, Qwen2/3, SmolLM2/3, Phi-3, Granite, Gemma 1–3) and mixtures of experts (Qwen3-MoE, Qwen2-MoE, Mixtral, OLMoE, Granite MoE, GPT-OSS, and DeepSeek V2/V3, with only the latent in the cache on the GPUs: on a B200, 2–3.2x behind SGLang on DeepSeek-V2-Lite-Chat and 3.1–5.1x on Qwen3-30B-A3B). Hybrid models: Jamba without experts (AI21-Jamba-Reasoning-3B), on the CPU only, without prefix caching or speculative decoding (see [Hybrid models](#hybrid-models-jamba)). **No Qwen3-Next or Qwen3.5 (Gated DeltaNet), no Jamba with experts, no hybrid model on a GPU** |
| Sliding-window attention, logit soft-capping | yes | yes |
| Embedding models | yes | yes: decoders with last-token pooling, and BERT-style encoders (sentence-transformers' bge, MiniLM) with first-token or mean pooling, the latter on the CPU only |
| Rerank models | yes | yes: rerankers that judge with "yes" and "no" (Qwen3-Reranker), and cross-encoders with classification heads (BERT and XLM-RoBERTa), the latter on the CPU only |
| Vision | yes, many models, with video | Qwen2-VL, Qwen2.5-VL, Qwen3-VL and InternVL3 on the CPU and NVIDIA GPUs (Qwen2.5-VL on the Apple GPU too), pictures sent as data or fetched by URL (`--fetch-images`), and videos sent as lists of frames (Qwen VL models). **Video files aren't decoded; no LLaVA, Gemma 3, Llama 4 or other vision families yet** |
| Reward models | yes | yes: classification heads on decoders, through `/classify` and `/v1/classify` (checked against `transformers` with a random head, and with Skywork-Reward-Llama-3.1-8B on an NVIDIA GPU) |
| Router across servers | yes: cache-aware, and prefill and decode on separate servers | yes, cache-aware (see [Several servers](#several-servers)). **No separate prefill and decode servers** |
| One model across GPUs or nodes (tensor, pipeline, expert parallelism) | yes | tensor parallelism for dense models and expert parallelism for mixtures of experts, across the GPUs of one machine (see [Several GPUs](#several-gpus)). **No pipeline parallelism, no multi-node, no quantized models split, and a mixture of experts' attention isn't split yet** |
| The SGL frontend language (`gen`, `select`, `fork`) | yes | yes, as a backend for it: SGLang's own Python package runs its programs against a tinyllm server (`sgl.RuntimeEndpoint`). tinyllm has no frontend package of its own |

Biggest gaps first, the plan is: the experts' matmul for DeepSeek and other mixtures of experts
(DeepSeek-V2-Lite 1.2x behind SGLang at one request and 1.4x at 256 on an H100, 1.6-2x decoding
after a long prompt), dense models' throughput at 256 requests on large GPUs (1.3x behind on
Qwen2.5-0.5B on an H100), long prompts' time to the first token, which is `tinyllm_linear`'s gap to
cuBLAS (1.3-1.5x behind SGLang 1.0.0 on Qwen3-0.6B on an RTX PRO 4000), one stream's decoding
(1.05-1.14x behind there), checking EAGLE trees' tokens once each with a tree mask in attention
(SGLang's trees 1.15x faster with 5 requests at once), then DeepSeek's multi-token prediction.

Hybrid models: Qwen3-Next itself is far too big for a 24 GB card, but its architecture (Gated
DeltaNet layers between gated attention) has small official checkpoints in Qwen3.5
(`Qwen/Qwen3.5-0.8B`, 2B, 4B, not gated), which also have partial RoPE, an attention output gate,
a vision encoder and multi-token prediction: that's the next hybrid to do, on the CPU first like
Jamba. Then Jamba's (and Qwen3.5's) recurrent layers on the NVIDIA GPU, which needs a causal
convolution and a scan kernel, and keeping states at page boundaries so that hybrid models can
reuse cached prefixes as SGLang does.

Other limitations: decoders only take BPE tokenizers (not SentencePiece Unigram or WordPiece,
though that covers the Llama family; the BERT-style encoders have their own), and sliding windows
limit what attention sees but don't yet save KV cache memory.
