# Verification scripts

How the claims in the main README were checked. Most compare tinyllm with Hugging Face
`transformers`, so they need Python with `torch`, `transformers` and `numpy` (and `aiohttp` or
`openai` for the server tests). The model comparisons drive the library directly through the
`harness` example:

```bash
cargo build --release --example harness      # target/release/examples/harness
```

`DEVICE=cpu|cuda|metal` and `PRECISION=bf16|f32` choose where the harness runs the model, and
`harness profile MODEL CONTEXT BATCH` shows where an Apple GPU's step time goes (`SAME_SEQUENCE=1`
makes the rows one sequence's, as when checking guesses). `CACHE_TOKENS=n` sizes the KV cache. Apple
laptops slow their GPU as it warms, so timings there are best taken from a cool start.

| Script | What it checks |
|---|---|
| `compare_random.py HARNESS WORKDIR [case...]` | Compares logits from small random-weight models with Hugging Face and checks that batching leaves them unchanged. Set `DEVICE=cpu` to skip CUDA. The `gemma2-window` case tests implicit alternating attention with a 9-token window. Needs the SmolLM2 tokenizer from `models/SmolLM2-135M-Instruct` or `TOKENIZER_DIR`. |
| `compare_checkpoint.py HARNESS MODEL_DIR` | A real checkpoint: logits at every position and greedy generations, CPU and GPU, against Hugging Face in 32 and 16 bits. |
| `gguf_test.py HARNESS MODEL_DIR WORKDIR` | GGUF reading against llama.cpp's `gguf` package (`pip install gguf`): every quantized type's blocks, and a checkpoint written as GGUF files in each type the package quantizes to. |
| `compare_bnb.py HARNESS MODEL_DIR WORKDIR` | A model quantized and saved by `bitsandbytes` (NF4, with double quantization, FP4, 8-bit) against the quantized model itself. Needs `torch`, `transformers` and `bitsandbytes`. |
| `compare_gptq.py HARNESS GPTQ_DIR WORKDIR` | A 4- or 8-bit GPTQ checkpoint against its weights unpacked here with `numpy` alone (`DEVICE` picks the backend). |
| `compare_int4.py HARNESS INT4_DIR WORKDIR` | A 4-bit AWQ or GPTQ checkpoint: unpacks its weights independently of tinyllm, runs `transformers` on them in 32 bits, and compares logits and greedy generations on the CPU and GPU. |
| `make_random_checkpoint.py CONFIG_JSON TOKENIZER_DIR OUT_DIR [LAYERS]` | A checkpoint with random bfloat16 weights for any config `transformers` knows, optionally with fewer layers, for measuring speed at a real model's sizes without downloading it. Only the names and shapes come from `transformers`. |
| `make_gpt_oss.py TOKENIZER_DIR OUT_DIR` | A small GPT-OSS checkpoint with random weights (sinks, alternating windows, YaRN, biases, the clamped activation), for checking one backend against another with `compare_devices.py`. Needs only `numpy`. |
| `make_mxfp4.py GPT_OSS_DIR MXFP4_DIR UNPACKED_DIR` | A GPT-OSS checkpoint's experts packed in MXFP4, and the same values unpacked, which must give the same results. Needs only `numpy`. |
| `make_lora.py MODEL_DIR ADAPTER_DIR [--merged DIR]` | A random LoRA adapter for a model in PEFT's format, and optionally the model with it merged into the weights. Needs only `numpy`. |
| `compare_vlm.py HARNESS MODEL_DIR [MEDIA] [DEVICE]` | A vision-language model (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, InternVL) reading a picture or a video: the grid, the prompt's tokens, logits at every position and the greedy reply, against `transformers`. MEDIA is an image file, `-` to draw a test picture, or `video[:N]` to draw a video of N frames given to both as frames. The harness's `vlm` command runs a picture (`vlm MODEL IMAGE ...`) or video (`vlm MODEL video:FPS:FRAME,FRAME,... ...`) prompt on its own. |
| `compare_hybrid.py HARNESS MODEL_DIR [DEVICE]` | A causal language model (written for Jamba's Mamba layers) against `transformers` in 32 bits, tinyllm first so the two are never in memory together: logits at every position of three prompts, and 32 greedy tokens after each. |
| `compare_encoder_embeddings.py HARNESS MODEL_DIR` | A BERT-style embedding model in sentence-transformers' layout against `transformers`' hidden states, pooled, normalized and cut as its `1_Pooling/config.json`, `modules.json` and `sentence_bert_config.json` say (`harness texts` gives tinyllm's vectors). |
| `long_prompt.py URL [LENGTH...]` | Long prompts against any server (tinyllm or SGLang), nothing cached: time to the first token and decoding speed after it, for each length. Standard library only. |
| `router_test.py URL [GROUPS] [PER_GROUP] [CONCURRENCY]` | Requests sharing long system prompts through a router (or several servers' URLs joined by commas, in turn), reporting throughput, how much of each prompt was cached, and which server each conversation went to. Standard library only. |
| `vision_test.py PICTURE PORT [URL] [FRAME.png ...]` | A running server: a picture in each API's format (OpenAI, Anthropic, Ollama), the prefix cache reusing it, errors for URLs and non-images (with URL, the same picture fetched by a `--fetch-images` server reading the same), a video given as frames in Qwen's and OpenAI's forms (the same reply either way), a video file refused, and the same replies whether a text, a picture and a video request run together or alone. Standard library only. |
| `compare_ep.py HARNESS MODEL_DIR [GPUS...]` | A mixture-of-experts model with its experts split across GPUs (`EP_SIZE` in the harness) against one GPU: logits and greedy tokens, bit for bit. Standard library only. |
| `alone_batched.py BASE_URL [MAX_TOKENS]` | A running server: 8 seeded prompts of 20 to 4,000 words get the same replies alone and all at once. Standard library only. |
| `compare_lora.py HARNESS MODEL_DIR ADAPTER_DIR MERGED_DIR [DEVICE]` | A model running an adapter against the merged model (they must agree) and against the model alone (they mustn't). `LORA=DIR` also makes the harness apply an adapter to every row. |
| `lora_test.py BASE_URL ADAPTER_1 ADAPTER_2` | Adapters through the server: mixed batches, the prefix cache, `model` and `lora_path`. |
| `compare_devices.py HARNESS MODEL_DIR [DEVICE [REFERENCE]]` | One backend against another (by default the Apple GPU against the CPU) on a real checkpoint: logits at every position and greedy generations. Needs only `numpy`. |
| `compare_model.py`, `compare_bf16.py` | Older versions of the same, holding both references on the GPU. |
| `compare_text.py HARNESS MODEL_DIR` | Tokenizer (ids and decoding of tricky strings) and chat template (text and ids) against `transformers`. |
| `classify_test.py TINYLLM MODEL_DIR OUT_DIR [PORT]` | `/classify` and `/v1/classify` on a copy of a model given a random classification head: scores against the head times its embeddings, probabilities and labels; with `transformers` installed, against its sequence classifier too. Needs only `numpy`. |
| `compare_reward.py BASE_URL MODEL_DIR SCORES.json`, then `compare_reward.py --reference MODEL_DIR SCORES.json [cuda\|cpu]` | A real reward model (a `...ForSequenceClassification` checkpoint) through a running server's `/classify`, on chat-templated conversations, against `transformers` run after the server is stopped: tokens and scores. |
| `sgl_frontend_test.py BASE_URL` | A program in SGLang's frontend language (`gen`, `select`, regex, `fork`, streaming, `run_batch`) with a tinyllm server as its backend. Needs `sglang`'s Python package (its frontend alone: `pip install --no-deps sglang`, plus requests, aiohttp, tqdm, numpy, pydantic, pybase64 and IPython). |
| `compare_reranker.py HARNESS MODEL_DIR` | A BERT or XLM-RoBERTa cross-encoder against `transformers`: each pair's tokens and scores. Needs `torch` and `transformers`. |
| `reasoning_test.py BASE_URL` | A reasoning model through the server: `reasoning_content`, streaming, `enable_thinking`, thinking budgets, structured output and tool calls after the thinking. |
| `serve_test.py BASE_URL CHECK` | Server behaviour: determinism, structured output, the prefix cache, cancellation. |
| `tools_test.py`, `tools_forced.py`, `tools_schemas.py`, `tools_diff.py` | Tool calling through the official `openai` client, compared with SGLang. |
| `client.py BASE_URL/v1` | The `openai` client end to end. |
| `speculative_test.py PLAIN SPEC [concurrency]` | Speculative decoding changes nothing but speed: the same 20 requests (greedy and sampled, thinking included) to a server without it and one with it give identical replies; also throughput and how many guesses were right. `PLAIN --save FILE` keeps the replies for comparing later, when the two servers don't fit on one GPU. |
| `harness eagle MODEL HEAD TOKENS...` | An EAGLE-3 head against its model: how often its first guess is the model's own next token over a text (`EAGLE_LAYERS=a,b,c` tries other layers), and a few guesses drafted on from the end. |
| `harness linear PTX NAME BM BN THREADS BK ROWS...` | One `tinyllm_linear` block shape (`kernelgen`'s `tinyllm_linear --try NAME BM BN BK STAGES WARPS_M WARPS_N PTX`) timed on Qwen2.5-7B's matrix sizes, sustained and with random data. `LINEAR_SPLIT=1` for a split kernel (`--try ... PTX split`), `LINEAR_RANGES=1` for one range, `LINEAR_SMEM=BYTES` for a kernel with more than 48 KB of shared memory (`--try ... PTX shared`, the totals in shared memory). |
| `load.py BASE_URL MAX_TOKENS CONCURRENCY...` | Throughput at several levels of concurrency. |
| `ttft.py BASE_URL` | Time to first token for a long shared prompt, cold and cached. |
| `pressure.py` | Retraction and resumption when the KV cache is too small. |
