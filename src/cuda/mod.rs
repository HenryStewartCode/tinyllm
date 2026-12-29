//! Running the model on an NVIDIA GPU with CUDA.
//!
//! This does the same work as the CPU forward pass in [`crate::model`], one kernel per step. The
//! kernels are in `kernels.cu`. Weights and the KV cache live in GPU memory; each step uploads
//! what's needed to describe the batch, queues the kernels, and reads back the logits.
//!
//! Weights can be kept as 16-bit bfloat16 (the default) or as 32-bit floats. 16-bit weights go
//! through the GPU's tensor cores, which are several times faster, and take half the memory.
//! Most checkpoints are stored in bfloat16 anyway, so nothing is lost by that; the difference is
//! that the input to each matrix multiplication gets rounded to 16 bits as well.

mod api;
pub mod paged;
mod parallel;
pub use parallel::TensorParallel;
mod vision;

pub use api::{Arg, Event, Gpu, Graph, Kernel, Module, Pointer};

use crate::backend::{Backend, LoadedModel, Logits};
use crate::config::{
    Activation, Architecture, Config, ExpertNaming, Experts as ConfigExperts, LatentAttention,
    Routing,
};
use crate::lora::{LoraAdapter, LoraPair, Module as LoraModule};
use crate::model::{LogitUse, Row, rope_positions};
use crate::pool::Pool;
use crate::safetensors::{FP8_BLOCK, SafeTensors, bf16_to_f32, f32_to_bf16};
use anyhow::{Context, Result, bail, ensure};
use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

/// Threads in each block of the kernels that give a whole block to a row's elementwise work.
const ROW_THREADS: usize = 256;

pub const KERNELS_PTX: &str = include_str!("kernels.ptx");
// The PTX files below other than `kernels.ptx` are written with cute-rs by the programs of
// `kernelgen/` (its own package, not part of tinyllm's build), from `kernelgen/` with
// `CUTE_MLIR_OPT` set to an `mlir-opt`:
//   cargo run --release --bin tinyllm_linear -- ../src/cuda/linear.ptx \
//       ../src/cuda/linear_64.ptx ../src/cuda/linear_64x32.ptx ../src/cuda/linear_128.ptx \
//       ../src/cuda/linear_split.ptx ../src/cuda/linear_split_64.ptx ../src/cuda/linear_join.ptx
//   cargo run --release --bin tinyllm_linear_q4 -- ../src/cuda/linear_q4.ptx
//   cargo run --release --bin tinyllm_attention -- ../src/cuda/attention.ptx
//   cargo run --release --bin tinyllm_mla -- ../src/cuda/mla.ptx

/// The 16-bit linear layer for steps with many rows, written with cute-rs (`kernelgen`'s
/// `tinyllm_linear`, its first path).
pub const LINEAR_PTX: &str = include_str!("linear.ptx");
/// `kernelgen`'s `tinyllm_linear_q4`: `tinyllm_linear` with 4-bit weights in `matmul_q4`'s format.
/// `tinyllm_linear` with blocks of 64 x 64 and 64 x 32 outputs, for steps with fewer rows and
/// narrower matrices (same program, its second and third paths). Every variant adds up in the
/// same order.
pub const LINEAR_64_PTX: &str = include_str!("linear_64.ptx");
pub const LINEAR_64X32_PTX: &str = include_str!("linear_64x32.ptx");
/// The same with blocks of 128 x 128 outputs and 8 warps (its fourth path), for the widest steps:
/// it reads a step's rows from memory half as often for the same work.
pub const LINEAR_128_PTX: &str = include_str!("linear_128.ptx");
/// The split kernels (its fifth and sixth paths; blocks of 128 x 128 and 64 x 128 outputs): each
/// block adds up one of the 8 ranges of the inner dimension, so a matrix gives 8 times the
/// blocks, and `tinyllm_linear_join` (its seventh) adds the ranges' sums up in the same order.
pub const LINEAR_SPLIT_PTX: &str = include_str!("linear_split.ptx");
pub const LINEAR_SPLIT_64_PTX: &str = include_str!("linear_split_64.ptx");
pub const LINEAR_JOIN_PTX: &str = include_str!("linear_join.ptx");
pub const LINEAR_Q4_PTX: &str = include_str!("linear_q4.ptx");
/// cute-flashinfer's attention for tinyllm, one module per head size and GQA group
/// (`kernelgen`'s `tinyllm_attention`), each after a line `// tinyllm module NAME`.
pub const ATTENTION_PTX: &str = include_str!("attention.ptx");
/// cute-flashinfer's MLA kernel for tinyllm, one module per head count and KV pipeline
/// (`kernelgen`'s `tinyllm_mla`), each after a line `// tinyllm module NAME`.
pub const MLA_PTX: &str = include_str!("mla.ptx");
/// The kernels that add up a mixture of experts split across GPUs (`kernelgen`'s `tinyllm_ep`,
/// `cargo run --release --bin tinyllm_ep -- ../src/cuda/ep.ptx`), each after a line
/// `// tinyllm module NAME`.
pub const EP_PTX: &str = include_str!("ep.ptx");
/// Threads per block of `tinyllm_ep`'s combine and push kernels (its `THREADS`).
const EP_THREADS: usize = 256;
/// Tokens per chunk the MLA kernel splits a sequence's latents into, from position 0.
const MLA_CHUNK: usize = 256;

/// `MLA_CHUNK`, or `TINYLLM_MLA_CHUNK` (a multiple of 16) to try others.
fn mla_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("TINYLLM_MLA_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|c: &usize| c % TILE == 0 && *c > 0)
            .unwrap_or(MLA_CHUNK)
    })
}
/// Packed query rows per work item of the MLA kernel (`mla::CTA_TILE_Q`).
const MLA_TILE_Q: usize = 64;
/// Rows of partial states (one per head and chunk) the MLA kernel has room for.
const MLA_SCRATCH_ROWS: usize = 1 << 17;
/// The MLA kernel's dynamic shared memory for KV tiles of `tile_kv` tokens (cute-flashinfer's
/// `SmemConfig::shared_bytes`): the 64-row Q tile and the KV stages, rows of 576 16-bit values,
/// and with 2 stages (QK sharded) the warpgroups' row maxima.
fn mla_shared_bytes(tile_kv: usize) -> usize {
    match tile_kv {
        16 => 80 * 576 * 2,
        _ => (64 + 2 * tile_kv) * 576 * 2 + 2 * 64 * 4,
    }
}
/// Blocks of the MLA kernel per multiprocessor, each looping over its list of work.
const MLA_BLOCKS_PER_SM: usize = 2;
/// Packed query rows per block of the attention kernel (`tinyllm::CTA_TILE_Q`).
const FLASH_TILE_Q: usize = 64;
/// Tokens per chunk the attention kernel splits a sequence's keys into, from position 0. Fixed,
/// so a row's result doesn't depend on its step. A block reads one chunk, so smaller chunks put
/// more blocks to reading one row's keys when decoding (Qwen3-0.6B on an RTX PRO 4000, after
/// 3,100 tokens: 245 tok/s with 2,048, 275 with 1,024), and cost long prompts more partial
/// results (23,100 tokens: 8% slower to the first token; with 512, 25%).
const FLASH_CHUNK: usize = 1024;

/// `FLASH_CHUNK`, or `TINYLLM_FLASH_CHUNK` to try others.
fn flash_chunk() -> usize {
    static CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        std::env::var("TINYLLM_FLASH_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(FLASH_CHUNK)
    })
}
/// Rows of partial states the attention kernel has room for; a step that needs more is split
/// into several launches.
const FLASH_SCRATCH_ROWS: usize = 8192;
/// Threads a row for `rope_store_bf16` in a step of `batch` rows: what each thread does doesn't
/// depend on how many there are (a head's norm is one warp's), so this changes speed only. With
/// 1,024 rather than 256, one request on Qwen3-0.6B decoded 3% faster (RTX PRO 4000); prompts
/// keep 256, which looked a little faster for them. `TINYLLM_ROPE_THREADS` to try others.
fn rope_threads(batch: usize) -> usize {
    match batch <= 16 {
        true => rope_threads_small(),
        false => ROW_THREADS,
    }
}

fn rope_threads_small() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("TINYLLM_ROPE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

/// Blocks a row of `candidates_*` (as in `kernels.cu`), and the counts each block keeps.
const CANDIDATE_BLOCKS: usize = 32;
const CANDIDATE_THREADS: usize = 256;
const GAP_LEVELS: usize = 7;

/// Queue finding each row's candidates (see `top_candidates` in `kernels.cu`): with `settings`
/// the rows' gaps and limits, into `out`, the counts (two entries a row), values and ids
/// (`capacity` a row). Steps with fewer rows than the GPU has multiprocessors spread each row over
/// `CANDIDATE_BLOCKS` blocks (in `scratch`), which finds exactly the same tokens.
#[allow(clippy::too_many_arguments)]
fn top_candidates(
    gpu: &Gpu,
    kernels: &Kernels,
    rows: usize,
    logits: Pointer,
    vocab: usize,
    [gaps, limits]: [Pointer; 2],
    [results, values, ids]: [Pointer; 3],
    capacity: usize,
    scratch: Pointer,
) -> Result<()> {
    if rows >= gpu.multiprocessors() || std::env::var_os("TINYLLM_ONE_BLOCK_CANDIDATES").is_some() {
        return gpu.launch_blocks(
            kernels.top_candidates,
            [rows, 1],
            SCAN_THREADS,
            &[
                Arg::Ptr(logits),
                Arg::Int(vocab),
                Arg::Ptr(gaps),
                Arg::Ptr(limits),
                Arg::Ptr(results),
                Arg::Ptr(values),
                Arg::Ptr(ids),
                Arg::Int(capacity),
            ],
        );
    }
    let best = scratch;
    let within = scratch.offset(rows * CANDIDATE_BLOCKS);
    let grid = [rows, CANDIDATE_BLOCKS];
    gpu.launch_blocks(
        kernels.candidates_best,
        grid,
        CANDIDATE_THREADS,
        &[
            Arg::Ptr(logits),
            Arg::Int(vocab),
            Arg::Ptr(gaps),
            Arg::Ptr(results),
            Arg::Ptr(best),
        ],
    )?;
    gpu.launch_blocks(
        kernels.candidates_count,
        grid,
        CANDIDATE_THREADS,
        &[
            Arg::Ptr(logits),
            Arg::Int(vocab),
            Arg::Ptr(gaps),
            Arg::Ptr(limits),
            Arg::Ptr(best),
            Arg::Ptr(within),
        ],
    )?;
    gpu.launch_blocks(
        kernels.candidates_pick,
        grid,
        CANDIDATE_THREADS,
        &[
            Arg::Ptr(logits),
            Arg::Int(vocab),
            Arg::Ptr(gaps),
            Arg::Ptr(limits),
            Arg::Ptr(best),
            Arg::Ptr(within),
            Arg::Ptr(results),
            Arg::Ptr(values),
            Arg::Ptr(ids),
            Arg::Int(capacity),
        ],
    )
}

/// Blocks per multiprocessor of the attention kernel, which loop over the plan's work.
const FLASH_BLOCKS_PER_SM: usize = 4;

/// Blocks (for each KV head) to launch the attention kernel with, for a step of `batch` rows whose
/// plan has `work` items. The blocks loop over the plan's work, so how many there are changes
/// nothing in the results. No more than a step of this many rows can use (a row of 32,000 tokens
/// has 32 chunks; with more, blocks take several): for one row, the thousands of idle blocks of
/// the full grid took longer to start than the attention itself. Up to 8 rows, no more than the
/// plan's work either, rounded up to a power of two, since recorded steps are kept for each
/// count (see `try_forward`): idle blocks still cost a microsecond or two a layer.
fn flash_blocks(multiprocessors: usize, batch: usize, work: usize) -> usize {
    let full = (FLASH_BLOCKS_PER_SM * multiprocessors).min(32 * batch);
    match batch <= 8 && std::env::var_os("TINYLLM_FLASH_FULL_GRID").is_none() {
        true => full.min(work.max(1).next_power_of_two()),
        false => full,
    }
}
/// Rows and output columns per block of `tinyllm_linear` (its `BM` and `BN`); its K tiles are 32
/// wide. Tile-layout inputs are padded to a whole number of `LINEAR_ROWS` rows, which it reads.
const LINEAR_ROWS: usize = 128;
const LINEAR_COLUMNS: usize = 64;
/// `tinyllm_linear` is used where a matrix's shape allows it, a step fills at least half its
/// blocks' rows, and it has at least this many blocks for each of the GPU's multiprocessors; with
/// fewer, `matmul_ranged` (or `matmul_split`, for 16 rows or fewer) keeps more of the GPU busy.
const LINEAR_BLOCKS_PER_SM: usize = 4;
/// For tests: 1 forces `tinyllm_linear` wherever the shape allows it, 2 forces `matmul_split`,
/// 3 forces `matmul_ranged`.
static LINEAR_CHOICE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
/// For tests: with `LINEAR_CHOICE` 1, which of `tinyllm_linear`'s block shapes to force (their
/// place in `launch_matmul`'s list), or `usize::MAX` for the usual choice.
static LINEAR_SHAPE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The most tokens read back per row when the rest can't matter. It's plenty for most text, and
/// if a row has more in contention, all its logits are read after all.
const MAX_CANDIDATES: usize = 4096;

/// Input and output buffers have room for this many more rows than the batch, for the padding
/// rows that the matrix kernels can touch when the last group of rows isn't full.
const PADDING_ROWS: usize = 64;

/// The 32-bit kernel multiplies this many weight rows at a time, so matrices are padded to
/// multiples of it.
const BLOCK_ROWS: usize = 8;

/// The 16-bit kernels work on tiles this wide and tall.
const TILE: usize = 16;

/// Weight tiles per block in the 16-bit kernels (`WARPS_ACROSS` in `kernels.cu`).
const WARPS_ACROSS: usize = 4;
/// Columns per block in the 16-bit SwiGLU kernel (`SWIGLU_COLUMNS` in `kernels.cu`).
const SWIGLU_COLUMNS: usize = 256;
/// Threads per block in the kernels that go through all of a row's logits (`SCAN_THREADS`).
const SCAN_THREADS: usize = 1024;
/// The largest batch to keep a recorded graph for. Each takes about 2 MB of GPU memory. (On an
/// H100, Qwen2.5-0.5B at 256 requests: 8% faster than recording up to 64 rows.)
const MAX_RECORDED_BATCH: usize = 256;

/// `MAX_RECORDED_BATCH`, or `TINYLLM_GRAPH_ROWS` to try others.
fn max_recorded_batch() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("TINYLLM_GRAPH_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MAX_RECORDED_BATCH)
    })
}

/// Teams of rows in a block of `attention_prefill` (`PREFILL_TILES` in `kernels.cu`).
const PREFILL_TILES: usize = 4;
/// Pages per stage of `attention_prefill` (`PREFILL_PAGES` in `kernels.cu`).
const PREFILL_PAGES: usize = 2;

/// The most warps in a block of 16-bit attention.
const ATTENTION_WARPS: usize = 16;

/// How many 16-element chunks a head can have. `kernels.cu` has an attention kernel for each.
const TILE_CHUNK_COUNTS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 16];

/// `kernels.cu` holds attention accumulators for at most this many warps of a head.
const MAX_HEAD_DIM: usize = 16 * 32;

/// GPU memory to leave free when sizing the KV cache by default.
const RESERVED_BYTES: usize = 1 << 30;

/// `kernels.cu`'s attention_latent has this many warps, each taking at most this many chunks of
/// a cached row and of its latent.
const LATENT_WARPS: usize = 4;
const LATENT_KEY_CHUNKS: usize = 10;
const LATENT_VALUE_CHUNKS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 16-bit weights on tensor cores: much faster, and accurate enough for serving.
    Bf16,
    /// 32-bit floats throughout, matching a 32-bit reference run as closely as the CPU does.
    F32,
}

/// A way of storing weights in fewer bits than they come in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    /// One signed byte per weight, with a scale for each group of 128 along a row, for the
    /// matrices inside each layer. The embeddings and output projection stay 16-bit.
    Int8,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub precision: Precision,
    /// Store the layers' weights in fewer bits (needs 16-bit precision).
    pub quantization: Option<Quantization>,
    /// The most tokens that will ever be passed to `forward` at once.
    pub max_batch: usize,
    /// The KV cache's size, or `None` to use the memory that's left over.
    pub cache_bytes: Option<usize>,
    /// CPU threads for work between GPU steps (choosing the next tokens).
    pub host_threads: usize,
    /// Another checkpoint to take the embeddings from if this one has none (an EAGLE head
    /// uses its model's).
    pub weights_from: Option<std::path::PathBuf>,
}

/// A weight matrix on the GPU.
#[derive(Clone, Copy)]
struct Matrix {
    data: Pointer,
    rows: usize,
    cols: usize,
    bias: Pointer,
    /// Working space for 16-bit multiplication, when `rows` isn't a multiple of 16.
    scratch: Pointer,
    /// The GPU's shared working space, when the split kernels may multiply by this matrix
    /// (`split_rows`): room for 8 ranges' sums for each output. Null otherwise.
    parts: Pointer,
    /// For 8-bit weights, the scale of each group of 128 in each row: weight = byte * scale.
    /// Null otherwise.
    scales: Pointer,
    /// 8-bit weights are floats (e4m3) rather than integers.
    fp8: bool,
    /// For 4-bit weights, the zero point of each group of 128 in each row, as bytes: weight =
    /// (value - zero) * scale. Null otherwise.
    zeros: Pointer,
}

struct Layer {
    attn_norm: Pointer,
    /// q_proj, k_proj and v_proj as one matrix, since they all take the same input.
    qkv: Matrix,
    /// For normalizing each head of the queries and of the keys, if the model does that.
    head_norms: Option<(Pointer, Pointer)>,
    o_proj: Matrix,
    /// Normalizes what attention adds to the residual stream, if the model does that.
    norm_after_attn: Option<Pointer>,
    mlp_norm: Pointer,
    feed_forward: FeedForward,
    /// The same for the MLP.
    norm_after_mlp: Option<Pointer>,
    k_pool: Pointer,
    v_pool: Pointer,
    rope_table: usize,
    /// How many tokens it can see.
    window: usize,
    /// Each head's attention sink, or null.
    sinks: Pointer,
    /// DeepSeek's latent attention, which uses `qkv` for its first projections (see
    /// [`LatentLayer`]) and keeps its cache in here instead of `k_pool` and `v_pool`.
    latent: Option<LatentLayer>,
}

/// DeepSeek's latent attention for a layer (see `kernels.cu`). The layer's `qkv` stacks the
/// projections that take the layer's input: `q_a_proj` (or `q_proj`, when queries have no latent
/// of their own) and then `kv_a_proj_with_mqa`.
struct LatentLayer {
    /// `q_a_layernorm` and `q_b_proj`, when queries go through a latent of their own.
    q_low: Option<(Pointer, Matrix)>,
    kv_a_norm: Pointer,
    /// Each head's key matrix from `kv_b_proj`, transposed: `[heads][rank, nope]`, as tiles.
    absorb_k: Pointer,
    /// Each head's value matrix from `kv_b_proj`: `[heads][v, rank]`, as tiles.
    absorb_v: Pointer,
    /// The cache: each slot's normalized latent and rotated key part, `[slots, rank + rope]` as
    /// tiles.
    pool: Pointer,
}

/// What an EAGLE-3 draft head has that a model doesn't (see [`crate::config::Eagle3`]), and its
/// working memory. Its one layer's `attn_norm` normalizes each token's embedding.
struct EagleParts {
    /// Folds the model's kept features (`3 * dim`) into one hidden state.
    fc: Matrix,
    hidden_norm: Pointer,
    /// The model's token id for each of the head's output rows.
    targets: Pointer,
    draft_vocab: usize,
    /// Each row's hidden state for the next forward, `width` a row (at most `3 * dim`), and the
    /// same as tiles for `fc`.
    hidden_in: Pointer,
    hidden_tiles: Pointer,
    width: usize,
    /// What's being copied to `hidden_in`, which has to stay put until the GPU has it.
    hidden_host: Vec<f32>,
    /// The layer's input: each row's normalized embedding, then its normalized hidden state, as
    /// tiles `[rows, 2 * dim]`.
    wide: Pointer,
    /// Scores for the head's own vocabulary, `[rows, draft_vocab]`.
    draft_logits: Pointer,
}

/// Working memory for latent attention, each per-head part `[heads][rows, ...]`.
struct LatentBuffers {
    /// `q_a_proj`'s outputs, normalized, as tiles (when queries have a latent).
    q_low: Pointer,
    /// The queries from `q_b_proj` (when queries have a latent; otherwise they're in `qkv`).
    q: Pointer,
    /// Each head's unrotated query part, `[heads][rows, nope]` as tiles.
    q_nope: Pointer,
    /// Each head's query through its key matrix, `[heads][rows, rank]`.
    q_latent: Pointer,
    /// Each head's blend of latents, `[heads][rows, rank]` as tiles.
    blended: Pointer,
    /// That through each head's value matrix, `[heads][rows, v]`.
    values: Pointer,
}

enum FeedForward {
    /// gate_proj and up_proj as one matrix, for the same reason as `qkv`, then down_proj.
    Dense {
        gate_up: Matrix,
        down: Matrix,
    },
    Sparse(Experts),
}

/// A layer's mixture of experts, all its experts' weights in the 16-bit tile layout, side by side.
struct Experts {
    router: Matrix,
    /// Each expert's gate_proj and up_proj stacked, `[2 * hidden, dim]`.
    gate_up: ExpertWeights,
    /// Each expert's down_proj, `[dim, hidden]`.
    down: ExpertWeights,
    /// Each expert's biases for those, `[2 * hidden]` and `[dim]`, if they have them (GPT-OSS).
    gate_up_bias: Pointer,
    down_bias: Pointer,
    /// What's added to the router's scores to choose experts by (DeepSeek V3), or null.
    correction: Pointer,
    /// An expert every token goes through as well, if there is one.
    shared: Option<SharedExpert>,
    /// The experts whose weights are here: all of them, or this GPU's run of them when they're
    /// split across GPUs (expert parallelism). The weights above are these experts' only.
    held: Range<usize>,
}

/// An expert every token goes through, alongside the ones it's routed to: an MLP like a dense
/// layer's.
struct SharedExpert {
    gate_up: Matrix,
    down: Matrix,
    /// Its own gate, `[1, dim]`, if it has one (Qwen2 MoE), whose sigmoid scales its output.
    gate: Option<Matrix>,
}

/// Every expert's matrix for one projection, one after another: 16-bit tiles, or MXFP4 in the
/// 4-bit lane order with `scales` (an exponent byte for each 32 columns of each row).
#[derive(Clone, Copy)]
struct ExpertWeights {
    data: Pointer,
    scales: Pointer,
}

/// Working memory for mixtures of experts.
struct MoeBuffers {
    scores: Pointer,
    topk_ids: Pointer,
    topk_weights: Pointer,
    slot_of: Pointer,
    sorted_rows: Pointer,
    group_expert: Pointer,
    num_groups: Pointer,
    /// The rows in expert order, 16-bit tiles `[slots, dim]`.
    x: Pointer,
    gate_up: Pointer,
    gated: Pointer,
    down: Pointer,
    /// A shared expert's gate, for each row.
    shared_gate: Pointer,
}

struct Kernels {
    embed: Kernel,
    rmsnorm: Kernel,
    matmul_1: Kernel,
    matmul_2: Kernel,
    matmul_4: Kernel,
    matmul_8: Kernel,
    rope_store: Kernel,
    attention: Kernel,
    swiglu: Kernel,
    geglu: Kernel,
    head_norm: Kernel,
    finish_logits: Kernel,
    rmsnorm_add: Kernel,
    embed_bf16: Kernel,
    rmsnorm_bf16: Kernel,
    matmul_bf16_1: Kernel,
    matmul_bf16_2: Kernel,
    matmul_bf16_4: Kernel,
    linear: Kernel,
    linear_64: Kernel,
    linear_128: Kernel,
    linear_split: Kernel,
    linear_split_64: Kernel,
    linear_join: Kernel,
    linear_64x32: Kernel,
    linear_q4: Kernel,
    queries_bf16: Kernel,
    merge_chunks: Kernel,
    matmul_i8_1: Kernel,
    matmul_i8_2: Kernel,
    matmul_i8_4: Kernel,
    matmul_f8_1: Kernel,
    matmul_f8_2: Kernel,
    matmul_f8_4: Kernel,
    matmul_q4_1: Kernel,
    matmul_q4_2: Kernel,
    matmul_q4_4: Kernel,
    lora_shrink: Kernel,
    lora_expand: Kernel,
    moe_clamped_glu: Kernel,
    moe_matmul_fp4_1: Kernel,
    moe_matmul_fp4_2: Kernel,
    moe_matmul_fp4_4: Kernel,
    swiglu_bf16: Kernel,
    geglu_bf16: Kernel,
    rope_store_bf16: Kernel,
    /// One for each entry of `TILE_CHUNK_COUNTS`.
    attention_bf16: Vec<Kernel>,
    top_candidates: Kernel,
    /// top_candidates in three kernels, `CANDIDATE_BLOCKS` blocks a row.
    candidates_best: Kernel,
    candidates_count: Kernel,
    candidates_pick: Kernel,
    draw_tokens: Kernel,
    moe_route: Kernel,
    moe_sort: Kernel,
    moe_gather: Kernel,
    moe_matmul_1: Kernel,
    moe_matmul_2: Kernel,
    moe_matmul_4: Kernel,
    moe_swiglu: Kernel,
    moe_geglu: Kernel,
    moe_combine: Kernel,
    moe_route_grouped: Kernel,
    add_gated: Kernel,
    matmul_heads_1: Kernel,
    matmul_heads_2: Kernel,
    matmul_heads_4: Kernel,
    latent_queries: Kernel,
    latent_store: Kernel,
    latent_store_f16: Kernel,
    mla_queries: Kernel,
    mla_merge: Kernel,
    attention_latent: Kernel,
    heads_to_tiles: Kernel,
    copy_rows: Kernel,
    tiles_bf16: Kernel,
    scatter_logits: Kernel,
    place_rows: Kernel,
    /// How many warps each of `attention_bf16`'s blocks has: as many as its registers allow, up
    /// to `ATTENTION_WARPS`.
    attention_warps: Vec<usize>,
    /// `attention_prefill` for each of the first 8 of `TILE_CHUNK_COUNTS` (heads up to 128 wide).
    attention_prefill: Vec<Kernel>,
    reduce_add: Kernel,
    tp_signal: Kernel,
    tp_push: Kernel,
    copy_pages: Kernel,
    vision_attention: Kernel,
    gelu_erf: Kernel,
    layer_norm: Kernel,
    vision_activation: Kernel,
    add_rows_at: Kernel,
}

impl Kernels {
    fn find(gpu: &Gpu, module: &Module) -> Result<Self> {
        Ok(Self {
            embed: gpu.kernel(module, "embed")?,
            rmsnorm: gpu.kernel(module, "rmsnorm")?,
            matmul_1: gpu.kernel(module, "matmul_1")?,
            matmul_2: gpu.kernel(module, "matmul_2")?,
            matmul_4: gpu.kernel(module, "matmul_4")?,
            matmul_8: gpu.kernel(module, "matmul_8")?,
            rope_store: gpu.kernel(module, "rope_store")?,
            attention: gpu.kernel(module, "attention")?,
            swiglu: gpu.kernel(module, "swiglu")?,
            geglu: gpu.kernel(module, "geglu")?,
            head_norm: gpu.kernel(module, "head_norm")?,
            finish_logits: gpu.kernel(module, "finish_logits")?,
            rmsnorm_add: gpu.kernel(module, "rmsnorm_add")?,
            embed_bf16: gpu.kernel(module, "embed_bf16")?,
            rmsnorm_bf16: gpu.kernel(module, "rmsnorm_bf16")?,
            matmul_bf16_1: gpu.kernel(module, "matmul_bf16_1")?,
            matmul_bf16_2: gpu.kernel(module, "matmul_bf16_2")?,
            matmul_bf16_4: gpu.kernel(module, "matmul_bf16_4")?,
            linear: gpu.kernel(&gpu.load_kernels(LINEAR_PTX)?, "tinyllm_linear")?,
            linear_64: gpu.kernel(&gpu.load_kernels(LINEAR_64_PTX)?, "tinyllm_linear_64")?,
            linear_128: gpu.kernel(&gpu.load_kernels(LINEAR_128_PTX)?, "tinyllm_linear_128")?,
            linear_split: gpu
                .kernel(&gpu.load_kernels(LINEAR_SPLIT_PTX)?, "tinyllm_linear_split")?,
            linear_split_64: gpu.kernel(
                &gpu.load_kernels(LINEAR_SPLIT_64_PTX)?,
                "tinyllm_linear_split_64",
            )?,
            linear_join: gpu.kernel(&gpu.load_kernels(LINEAR_JOIN_PTX)?, "tinyllm_linear_join")?,
            linear_64x32: gpu
                .kernel(&gpu.load_kernels(LINEAR_64X32_PTX)?, "tinyllm_linear_64x32")?,
            linear_q4: gpu.kernel(&gpu.load_kernels(LINEAR_Q4_PTX)?, "tinyllm_linear_q4")?,
            queries_bf16: gpu.kernel(module, "queries_bf16")?,
            merge_chunks: gpu.kernel(module, "merge_chunks")?,
            matmul_i8_1: gpu.kernel(module, "matmul_i8_1")?,
            matmul_i8_2: gpu.kernel(module, "matmul_i8_2")?,
            matmul_i8_4: gpu.kernel(module, "matmul_i8_4")?,
            matmul_f8_1: gpu.kernel(module, "matmul_f8_1")?,
            matmul_f8_2: gpu.kernel(module, "matmul_f8_2")?,
            matmul_f8_4: gpu.kernel(module, "matmul_f8_4")?,
            matmul_q4_1: gpu.kernel(module, "matmul_q4_1")?,
            matmul_q4_2: gpu.kernel(module, "matmul_q4_2")?,
            matmul_q4_4: gpu.kernel(module, "matmul_q4_4")?,
            lora_shrink: gpu.kernel(module, "lora_shrink")?,
            lora_expand: gpu.kernel(module, "lora_expand")?,
            moe_clamped_glu: gpu.kernel(module, "moe_clamped_glu")?,
            moe_matmul_fp4_1: gpu.kernel(module, "moe_matmul_fp4_1")?,
            moe_matmul_fp4_2: gpu.kernel(module, "moe_matmul_fp4_2")?,
            moe_matmul_fp4_4: gpu.kernel(module, "moe_matmul_fp4_4")?,
            moe_route: gpu.kernel(module, "moe_route")?,
            moe_sort: gpu.kernel(module, "moe_sort")?,
            moe_gather: gpu.kernel(module, "moe_gather")?,
            moe_matmul_1: gpu.kernel(module, "moe_matmul_1")?,
            moe_matmul_2: gpu.kernel(module, "moe_matmul_2")?,
            moe_matmul_4: gpu.kernel(module, "moe_matmul_4")?,
            moe_swiglu: gpu.kernel(module, "moe_swiglu")?,
            moe_geglu: gpu.kernel(module, "moe_geglu")?,
            moe_combine: gpu.kernel(module, "moe_combine")?,
            moe_route_grouped: gpu.kernel(module, "moe_route_grouped")?,
            add_gated: gpu.kernel(module, "add_gated")?,
            matmul_heads_1: gpu.kernel(module, "matmul_heads_1")?,
            matmul_heads_2: gpu.kernel(module, "matmul_heads_2")?,
            matmul_heads_4: gpu.kernel(module, "matmul_heads_4")?,
            latent_queries: gpu.kernel(module, "latent_queries")?,
            latent_store: gpu.kernel(module, "latent_store")?,
            latent_store_f16: gpu.kernel(module, "latent_store_f16")?,
            mla_queries: gpu.kernel(module, "mla_queries")?,
            mla_merge: gpu.kernel(module, "mla_merge")?,
            attention_latent: gpu.kernel(module, "attention_latent")?,
            heads_to_tiles: gpu.kernel(module, "heads_to_tiles")?,
            copy_rows: gpu.kernel(module, "copy_rows")?,
            tiles_bf16: gpu.kernel(module, "tiles_bf16")?,
            scatter_logits: gpu.kernel(module, "scatter_logits")?,
            place_rows: gpu.kernel(module, "place_rows")?,
            attention_prefill: (1..=8)
                .map(|chunks| gpu.kernel(module, &format!("attention_prefill_{chunks}")))
                .collect::<Result<_>>()?,
            attention_warps: TILE_CHUNK_COUNTS
                .iter()
                .map(|chunks| {
                    let kernel = gpu.kernel(module, &format!("attention_bf16_{chunks}"))?;
                    let most = (gpu.max_threads(kernel)? / 32).min(ATTENTION_WARPS);
                    // A power of two, so the shared memory sum below stays simple.
                    Ok(1 << most.ilog2())
                })
                .collect::<Result<_>>()?,
            reduce_add: gpu.kernel(module, "reduce_add")?,
            tp_signal: gpu.kernel(module, "tp_signal")?,
            tp_push: gpu.kernel(module, "tp_push")?,
            copy_pages: gpu.kernel(module, "copy_pages")?,
            vision_attention: gpu.kernel(module, "vision_attention")?,
            gelu_erf: gpu.kernel(module, "gelu_erf")?,
            layer_norm: gpu.kernel(module, "layer_norm")?,
            vision_activation: gpu.kernel(module, "vision_activation")?,
            add_rows_at: gpu.kernel(module, "add_rows_at")?,
            swiglu_bf16: gpu.kernel(module, "swiglu_bf16")?,
            geglu_bf16: gpu.kernel(module, "geglu_bf16")?,
            rope_store_bf16: gpu.kernel(module, "rope_store_bf16")?,
            attention_bf16: TILE_CHUNK_COUNTS
                .iter()
                .map(|chunks| gpu.kernel(module, &format!("attention_bf16_{chunks}")))
                .collect::<Result<_>>()?,
            top_candidates: gpu.kernel(module, "top_candidates")?,
            candidates_best: gpu.kernel(module, "candidates_best")?,
            candidates_count: gpu.kernel(module, "candidates_count")?,
            candidates_pick: gpu.kernel(module, "candidates_pick")?,
            draw_tokens: gpu.kernel(module, "draw_tokens")?,
        })
    }
}

/// A GPU buffer that grows when it needs to.
#[derive(Default)]
struct Growing {
    data: Pointer,
    capacity: usize,
}

impl Growing {
    /// Returns whether the buffer moved. The caller has to have waited for the GPU to finish
    /// with the old contents.
    fn reserve(&mut self, gpu: &Gpu, elements: usize) -> Result<bool> {
        if elements <= self.capacity {
            return Ok(false);
        }
        if self.capacity > 0 {
            gpu.free(self.data)?;
        }
        self.capacity = elements.next_power_of_two().max(1 << 16);
        self.data = gpu.alloc(self.capacity)?;
        Ok(true)
    }
}

/// Everything uploaded for one step, as `[u32]`, side by side in one buffer.
#[derive(Default)]
struct StepData {
    /// How far behind the best a token can be, per row that wants logits (negative = not this way).
    gaps: Vec<f32>,
    /// How many of the top tokens are enough, per row that wants logits (0 = no limit).
    limits: Vec<u32>,
    /// The temperature to draw a token at, per row that wants logits (negative = not this way).
    temperatures: Vec<f32>,
    /// The two halves of the key for that draw.
    keys: Vec<u32>,
    /// Whether each row that wants logits wants its final hidden state instead.
    hidden: Vec<bool>,
    tokens: Vec<u32>,
    write_slots: Vec<u32>,
    row_offset: Vec<u32>,
    row_len: Vec<u32>,
    /// Each row's LoRA adapter, 0 for none.
    adapters: Vec<u32>,
    team_size: Vec<u32>,
    /// For prompts' rows in 16-bit attention: how many rows (from this one) each block of
    /// `attention_prefill` takes, 0 if another row's block has this one (see `kernels.cu`).
    block_rows: Vec<u32>,
    scratch_offset: Vec<u32>,
    logit_rows: Vec<u32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    combined: Vec<u32>,
    /// The KV slots each sequence in the batch can see, concatenated.
    slot_lists: Vec<u32>,
    /// The rows given their own embeddings (an image's), and those embeddings.
    override_rows: Vec<u32>,
    overrides: Vec<f32>,
    /// Qwen3-VL's DeepStack: the rows (of an image) with features to add after each of the
    /// first `deepstack_layers` layers, and those features, a row's one after another.
    deepstack_rows: Vec<u32>,
    deepstack: Vec<f32>,
    deepstack_layers: usize,
}

pub struct CudaBackend {
    gpu: Gpu,
    kernels: Kernels,
    precision: Precision,
    quantization: Option<Quantization>,
    embeddings: Pointer,
    lm_head: Matrix,
    norm: Pointer,
    layers: Vec<Layer>,
    architecture: Architecture,
    /// What embeddings get multiplied by, at this precision.
    embedding_scale: f32,

    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden_dim: usize,
    vocab_size: usize,
    eps: f32,
    max_batch: usize,
    capacity: usize,
    /// Half of how much of each head RoPE rotates: how many angles each row has in a table.
    rope_half: usize,
    /// Rows of working memory, a whole number of 16-row groups: what separates one head's part
    /// of `latent_buffers` from the next.
    padded_rows: usize,

    x: Pointer,
    xb: Pointer,
    /// What a block adds to the residual stream, for models that normalize it first.
    added: Pointer,
    qkv: Pointer,
    attn_out: Pointer,
    gate_up: Pointer,
    gated: Pointer,
    logits_device: Pointer,
    step_buffer: Pointer,
    moe: Option<MoeBuffers>,
    latent_buffers: Option<LatentBuffers>,
    eagle: Option<EagleParts>,
    /// The layers whose output (the residual stream after them) each forward keeps for every
    /// row, where it goes on the GPU, `[rows, capture.len() * dim]`, and what came back.
    capture: Vec<usize>,
    features_device: Pointer,
    features: Vec<f32>,

    slot_list_buffer: Growing,
    scratch: Growing,
    /// cute-flashinfer's attention, for the models it covers.
    flash: Option<Flash>,
    mla: Option<Mla>,
    step: StepData,
    /// The kernels of a forward pass, recorded once per batch size, then replayed. That saves
    /// a little GPU time per kernel, which only matters when the batch is small.
    /// Keyed by the batch size, whether any row uses an adapter, (for an EAGLE head) whether
    /// its hidden states are its model's features, and the attention kernel's blocks.
    graphs: HashMap<(usize, bool, bool, usize), Graph>,

    /// Two entries per row that wants logits: how many candidates it has, and the token drawn.
    results_device: Pointer,
    candidate_values_device: Pointer,
    /// For `candidates_*`: each row's blocks' best scores, then their counts.
    candidate_scratch: Pointer,
    candidate_ids_device: Pointer,
    results: Vec<u32>,
    candidate_values: Vec<f32>,
    candidate_ids: Vec<u32>,
    candidates: Vec<(f32, u32)>,
    /// Where each row's candidates start in `candidates`; `u32::MAX` if its logits are in `logits`.
    candidate_start: Vec<u32>,
    candidate_end: Vec<u32>,
    /// Which logit rows were read in full, and where in `logits`.
    full_rows: Vec<usize>,
    logits: Vec<f32>,
    /// Final hidden states of the rows that want logits, when any want those.
    hidden: Vec<f32>,
    pool: Pool,
    gpu_name: String,
    /// LoRA adapters' corrections as given, for each layer and module, the first being adapter 1.
    adapters: Vec<Vec<[Option<LoraPair>; 7]>>,
    /// The number rows ask for each of `adapters` by (freed ones are taken out of both), and how
    /// many adapters have been added in all.
    adapter_numbers: Vec<u16>,
    adapters_added: u16,
    /// The same on the GPU, for each layer and each of `LORA_TARGETS`.
    lora: Vec<[LoraTarget; 4]>,
    /// Working space for `A x`, `[rows, largest rank]`.
    lora_hidden: Pointer,
    /// A vision-language model's image encoder.
    vision: Option<vision::VisionTower>,
    /// Where rows given their own embeddings get them from: the embeddings, and the row indices.
    override_values: Growing,
    deepstack_rows: Growing,
    deepstack_values: Growing,
    override_rows: Growing,
    /// This GPU's place among several sharing the model, if it does.
    tp: Option<TpLink>,
    /// This GPU's place among several sharing the model's experts, if it does.
    ep: Option<EpLink>,
    /// Room on the GPU for `copy_pages`'s list of pages, and how many words it holds.
    copy_pairs: (Pointer, usize),
}

/// What one GPU of several sharing a model (tensor parallelism) needs to combine their outputs.
/// Each block's output is a sum over the GPUs: each computes its part into its slot of
/// `parts[point]` (one point per attention and MLP block), copies it into the same slot on every
/// other GPU, then adds up every GPU's part into its `x`. The GPUs tell each other their parts
/// have arrived themselves, through flags in each other's memory, so the CPU isn't involved and
/// steps can be recorded.
pub(super) struct TpLink {
    pub(super) rank: usize,
    pub(super) size: usize,
    /// For each point, every GPU's part, `stride` floats apart.
    pub(super) parts: Vec<Pointer>,
    pub(super) stride: usize,
    /// For each point, where this GPU's part goes on every GPU.
    pub(super) peer_parts: Vec<Pointer>,
    /// For each point, how many times it's been reached (u32).
    pub(super) seq: Pointer,
    /// For each point, how many times each GPU has said it's reached it (u32, `[points, size]`).
    pub(super) flags: Pointer,
    /// For each point, every GPU's flags for that point, on this GPU.
    pub(super) peer_flags: Vec<Pointer>,
}

/// What one GPU of several sharing a model's experts (expert parallelism) needs to add up a
/// mixture of experts with the others. Each GPU holds a run of the experts, GPU 0 the first,
/// and everything else, so all of them route a row alike. A row's sum over its experts, in
/// order of expert, passes down the line of GPUs: each adds its own experts' results to the
/// partial sum the GPU before wrote into its memory (`prev`), and writes the result into the
/// next one's; the last GPU writes the total into every other GPU's `total`, and each adds it
/// to its `x`. Those are one GPU's additions in one GPU's order, so the result is the same bit
/// for bit. As with [`TpLink`], the GPUs tell each other through counts in each other's memory.
pub(super) struct EpLink {
    pub(super) rank: usize,
    pub(super) size: usize,
    /// `tinyllm_ep`'s kernels: the combine for this GPU's place in the line, and the rest.
    pub(super) combine: Kernel,
    pub(super) push: Kernel,
    pub(super) signal: Kernel,
    pub(super) add: Kernel,
    /// This GPU's sum for each row, `[rows, dim]`.
    pub(super) partial: Pointer,
    /// The GPU before's sums, written by it (not GPU 0).
    pub(super) prev: Pointer,
    /// The last GPU's sums, written by it (not on the last GPU).
    pub(super) total: Pointer,
    /// Where this GPU's sums go on other GPUs (`n_targets` 64-bit addresses): the next GPU's
    /// `prev`, or from the last GPU every other's `total`; and those GPUs' `flags`.
    pub(super) targets: Pointer,
    pub(super) target_flags: Pointer,
    pub(super) n_targets: usize,
    /// How many mixtures this GPU has added up (u32).
    pub(super) seq: Pointer,
    /// How many each GPU has told this one it has added up (u32, `[size]`).
    pub(super) flags: Pointer,
}

<<<<<<< Updated upstream
/// The matrices LoRA corrections go to, as stacked here, and the modules each stacks.
const LORA_TARGETS: [&[LoraModule]; 4] = [
    &[LoraModule::Q, LoraModule::K, LoraModule::V],
    &[LoraModule::O],
    &[LoraModule::Gate, LoraModule::Up],
    &[LoraModule::Down],
];

/// Every adapter's correction to one stacked matrix: `A` as `[adapters, rank, in]` and `B`
/// transposed, `[adapters, rank, out]`, padded with zeros to the largest rank. A rank of 0 means
/// no adapter changes this matrix.
#[derive(Clone, Copy, Default)]
struct LoraTarget {
    a: Pointer,
    b: Pointer,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
=======
/// The driver JIT must understand PTX 7.8, and the device must support sm_80 instructions.
fn check_cuda_support(cuda: (i32, i32), capability: (i32, i32)) -> Result<()> {
    if cuda < (11, 8) {
        // cuDriverGetVersion reports CUDA compatibility. The Linux driver release is
        // available separately, unless the host hides the kernel module's sysfs entry.
        let driver = std::fs::read_to_string("/sys/module/nvidia/version")
            .map(|v| format!(" {}", v.trim()))
            .unwrap_or_default();
        bail!(
            "PTX 7.8 requires NVIDIA driver >= 520.61.05 (CUDA >= 11.8), \
             installed driver{driver} supports CUDA {}.{}",
            cuda.0,
            cuda.1
        );
    }
    ensure!(
        capability >= (8, 0),
        "the CUDA backend requires compute capability >= 8.0, this GPU has {}.{}",
        capability.0,
        capability.1
    );
    Ok(())
>>>>>>> Stashed changes
}

impl CudaBackend {
    /// Whether a usable GPU is present.
    pub fn available() -> bool {
        Gpu::open().is_ok()
    }

    /// Load `config.json` and the weights onto the GPU.
    pub fn load(dir: &Path, options: &Options) -> Result<LoadedModel<Self>> {
        Self::load_shard(dir, options, 0, (0, 1), (0, 1))
    }

    /// Load GPU `device`'s share of a model split across GPUs. With `shard` `(rank, size)` and
    /// `size` over 1 (tensor parallelism), its share of the attention heads and of the MLP;
    /// with `expert_shard` likewise (expert parallelism), its run of each mixture's experts.
    /// Everything else is on every GPU.
    fn load_shard(
        dir: &Path,
        options: &Options,
        device: usize,
        shard: (usize, usize),
        expert_shard: (usize, usize),
    ) -> Result<LoadedModel<Self>> {
        let config = Config::load(dir)?;
        let st = SafeTensors::open_with(dir, options.weights_from.as_deref())?;
        let gpu = Gpu::open_device(device)?;
        check_cuda_support(gpu.driver_cuda_version()?, gpu.compute_capability()?)?;
        gpu.attach()?;
        let gpu_name = gpu.name();

        let dim = config.hidden_size;
        let size = shard.1;
        let n_heads = config.num_attention_heads / size;
        let n_kv_heads = config.n_kv_heads() / size;
        let head_dim = config.head_dim();
        let hidden_dim = config.intermediate_size / size;
        let vocab_size = config.vocab_size;
        let (q_dim, kv_dim) = (n_heads * head_dim, n_kv_heads * head_dim);
        let architecture = config.architecture()?;
        anyhow::ensure!(
            architecture.mamba.is_none(),
            "Jamba's Mamba layers only run on the CPU so far (--device cpu)"
        );
        // The experts this GPU holds: a run of them, GPU 0 the first, when they're split.
        let held = match (&architecture.experts, expert_shard) {
            (Some(spec), (rank, parts)) => {
                ensure!(
                    parts == 1 || (size == 1 && parts <= spec.count),
                    "{} experts can't be split across {parts} GPUs here",
                    spec.count
                );
                rank * spec.count / parts..(rank + 1) * spec.count / parts
            }
            (None, (_, parts)) => {
                ensure!(
                    parts == 1,
                    "splitting experts across GPUs needs a model with experts"
                );
                0..0
            }
        };
        if size > 1 {
            ensure!(
                config.num_attention_heads.is_multiple_of(size)
                    && config.n_kv_heads().is_multiple_of(size)
                    && config.intermediate_size.is_multiple_of(size),
                "the model's heads and MLP don't split evenly across {size} GPUs"
            );
            ensure!(
                architecture.latent.is_none()
                    && architecture.experts.is_none()
                    && architecture.eagle3.is_none()
                    && !architecture.combined_projections
                    && !architecture.attention_sinks
                    && !architecture.full_qk_norms
                    && !architecture.norms_after_blocks
                    && config.vision_config.is_none()
                    && options.quantization.is_none(),
                "splitting across GPUs only handles dense models with separate projections so far"
            );
        }
        let latent = architecture.latent;
        let eagle = architecture.eagle3;
        ensure!(
            eagle.is_none() || options.precision == Precision::Bf16,
            "EAGLE heads need 16-bit precision on the GPU"
        );
        // An EAGLE head's attention reads each token's embedding next to its hidden state.
        let attn_in = match eagle {
            Some(_) => 2 * dim,
            None => dim,
        };
        // What attention's output is: every head's value.
        let attn_width = latent.map_or(q_dim, |l| n_heads * l.v);
        if head_dim > MAX_HEAD_DIM {
            bail!("head size {head_dim} is too large for the GPU kernels (limit {MAX_HEAD_DIM})");
        }

        let module = gpu.load_kernels(KERNELS_PTX)?;
        let kernels = Kernels::find(&gpu, &module)?;
        // 16-bit attention works in tiles: all the query heads sharing a key/value head have to
        // fit in one tile's 16 rows, and heads have to be a whole number of 16-element chunks.
        let fits_tiles = latent.is_some()
            || n_heads / n_kv_heads <= TILE
                && head_dim.is_multiple_of(TILE)
                && TILE_CHUNK_COUNTS.contains(&(head_dim / TILE));
        if let Some(l) = latent {
            ensure!(
                options.precision == Precision::Bf16,
                "DeepSeek's latent attention needs 16-bit precision on the GPU"
            );
            ensure!(
                [
                    l.kv_lora_rank,
                    l.rope,
                    l.nope,
                    l.v,
                    l.q_lora_rank.unwrap_or(0)
                ]
                .iter()
                .all(|size| size.is_multiple_of(TILE)),
                "latent attention's sizes have to be multiples of 16 on the GPU"
            );
            ensure!(
                (l.kv_lora_rank + l.rope) / TILE <= LATENT_WARPS * LATENT_KEY_CHUNKS
                    && l.kv_lora_rank / TILE <= LATENT_WARPS * LATENT_VALUE_CHUNKS,
                "a latent of {} is too wide for the GPU kernels",
                l.kv_lora_rank
            );
        }
        if let Some(experts) = &architecture.experts {
            if let Routing::DeepSeek { groups, .. } = experts.routing {
                ensure!(
                    groups <= 32 && experts.count.is_multiple_of(groups),
                    "the GPU handles at most 32 groups of experts"
                );
            }
            ensure!(
                options.precision == Precision::Bf16,
                "mixtures of experts need 16-bit precision on the GPU"
            );
            ensure!(
                experts.top_k <= 16 && experts.count <= 512,
                "the GPU handles at most 512 experts and 16 per token"
            );
        }
        let precision = if options.precision == Precision::Bf16 && !fits_tiles {
            eprintln!("This model's attention heads don't fit 16-bit tiles, so using 32-bit.");
            Precision::F32
        } else {
            options.precision
        };
        // 8-bit weights feed the tensor cores, which take 16-bit inputs.
        let quantization = match (options.quantization, precision) {
            (Some(_), Precision::F32) => {
                eprintln!("8-bit weights need 16-bit precision, so they're staying 32-bit.");
                None
            }
            (quantization, _) => quantization,
        };
        let options = &Options {
            quantization,
            ..options.clone()
        };

        let batch_rows = options.max_batch + PADDING_ROWS;
        let mut num_params = 0;
        let vector_params = Cell::new(0);
        let upload_vector = |name: &str, len: usize| -> Result<Pointer> {
            // A head's norms can be missing, which leaves them doing nothing but normalize.
            let values: Vec<f32> = match st.contains(name) || len == dim {
                // Gemma's norm weights are stored as an offset from 1.
                true => (st.load(name, &[len])?.into_iter())
                    .map(|v| v + architecture.norm_offset)
                    .collect(),
                false => vec![1.0; len],
            };
            vector_params.set(vector_params.get() + len);
            let device = gpu.alloc(len)?;
            gpu.write_now(device, &values)?;
            Ok(device)
        };
        let norm = upload_vector("model.norm.weight", dim)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (l, shape) in architecture.layers.iter().enumerate() {
            let p = format!("model.layers.{l}");
            let attn = format!("{p}.self_attn");
            let attn_norm = upload_vector(&format!("{p}.input_layernorm.weight"), dim)?;
            let head_norms = match (architecture.head_norms, architecture.full_qk_norms) {
                (true, _) => Some((
                    upload_vector(&format!("{attn}.q_norm.weight"), head_dim)?,
                    upload_vector(&format!("{attn}.k_norm.weight"), head_dim)?,
                )),
                // A whole token's queries, and keys, normalized together (OLMoE).
                (_, true) => Some((
                    upload_vector(&format!("{attn}.q_norm.weight"), q_dim)?,
                    upload_vector(&format!("{attn}.k_norm.weight"), kv_dim)?,
                )),
                _ => None,
            };
            let (norm_after_attn, mlp_norm, norm_after_mlp) = if architecture.norms_after_blocks {
                (
                    Some(upload_vector(
                        &format!("{p}.post_attention_layernorm.weight"),
                        dim,
                    )?),
                    upload_vector(&format!("{p}.pre_feedforward_layernorm.weight"), dim)?,
                    Some(upload_vector(
                        &format!("{p}.post_feedforward_layernorm.weight"),
                        dim,
                    )?),
                )
            } else {
                // Elsewhere this name means the norm in front of the MLP.
                (
                    None,
                    upload_vector(&format!("{p}.post_attention_layernorm.weight"), dim)?,
                    None,
                )
            };
            let qkv_names = match (latent, architecture.combined_projections) {
                // The projections of the layer's input, which latent attention starts with.
                (Some(l), _) => vec![
                    match l.q_lora_rank {
                        Some(rank) => (format!("{attn}.q_a_proj"), rank),
                        None => (format!("{attn}.q_proj"), n_heads * (l.nope + l.rope)),
                    },
                    (
                        format!("{attn}.kv_a_proj_with_mqa"),
                        l.kv_lora_rank + l.rope,
                    ),
                ],
                (None, true) => vec![(format!("{attn}.qkv_proj"), q_dim + 2 * kv_dim)],
                (None, false) => vec![
                    (format!("{attn}.q_proj"), q_dim),
                    (format!("{attn}.k_proj"), kv_dim),
                    (format!("{attn}.v_proj"), kv_dim),
                ],
            };
            let qkv = upload_layer(
                &gpu,
                &st,
                precision,
                &mut num_params,
                &qkv_names,
                attn_in,
                batch_rows,
                1.0,
                options.quantization,
                shard,
                Split::Rows,
            )?;
            let o_proj = upload_layer(
                &gpu,
                &st,
                precision,
                &mut num_params,
                &[(format!("{attn}.o_proj"), dim)],
                attn_width,
                batch_rows,
                architecture.residual_scale,
                options.quantization,
                shard,
                Split::Cols,
            )?;
            let latent_layer = match latent {
                None => None,
                Some(l) => Some(LatentLayer {
                    q_low: match l.q_lora_rank {
                        Some(rank) => Some((
                            upload_vector(&format!("{attn}.q_a_layernorm.weight"), rank)?,
                            upload_stacked(
                                &gpu,
                                &st,
                                precision,
                                &mut num_params,
                                &[(format!("{attn}.q_b_proj"), n_heads * (l.nope + l.rope))],
                                rank,
                                batch_rows,
                                1.0,
                                options.quantization,
                            )?,
                        )),
                        None => None,
                    },
                    kv_a_norm: upload_vector(
                        &format!("{attn}.kv_a_layernorm.weight"),
                        l.kv_lora_rank,
                    )?,
                    absorb_k: Pointer::NULL,
                    absorb_v: Pointer::NULL,
                    pool: Pointer::NULL,
                }),
            };
            let latent_layer = match latent_layer {
                Some(mut layer) => {
                    let l = latent.expect("a latent layer has latent attention");
                    (layer.absorb_k, layer.absorb_v) =
                        upload_absorbed(&gpu, &st, &mut num_params, &attn, l, n_heads)?;
                    Some(layer)
                }
                None => None,
            };
            let feed_forward = match (shape.sparse, &architecture.experts) {
                (true, Some(spec)) => FeedForward::Sparse(upload_experts(
                    &gpu,
                    &st,
                    &mut num_params,
                    &p,
                    spec,
                    dim,
                    batch_rows,
                    architecture.residual_scale,
                    options.quantization,
                    held.clone(),
                )?),
                _ => {
                    let gate_up_names = match architecture.combined_projections {
                        true => vec![(format!("{p}.mlp.gate_up_proj"), 2 * hidden_dim)],
                        false => vec![
                            (format!("{p}.mlp.gate_proj"), hidden_dim),
                            (format!("{p}.mlp.up_proj"), hidden_dim),
                        ],
                    };
                    let gate_up = upload_layer(
                        &gpu,
                        &st,
                        precision,
                        &mut num_params,
                        &gate_up_names,
                        dim,
                        batch_rows,
                        1.0,
                        options.quantization,
                        shard,
                        Split::Rows,
                    )?;
                    let down = upload_layer(
                        &gpu,
                        &st,
                        precision,
                        &mut num_params,
                        &[(format!("{p}.mlp.down_proj"), dim)],
                        hidden_dim,
                        batch_rows,
                        architecture.residual_scale,
                        options.quantization,
                        shard,
                        Split::Cols,
                    )?;
                    FeedForward::Dense { gate_up, down }
                }
            };
            layers.push(Layer {
                attn_norm,
                qkv,
                head_norms,
                o_proj,
                norm_after_attn,
                mlp_norm,
                feed_forward,
                norm_after_mlp,
                k_pool: Pointer::NULL,
                v_pool: Pointer::NULL,
                rope_table: shape.rope_table,
                window: shape.window.unwrap_or(i32::MAX as usize),
                sinks: match architecture.attention_sinks {
                    true => {
                        let values = st.load(&format!("{attn}.sinks"), &[n_heads])?;
                        let device = gpu.alloc(n_heads)?;
                        gpu.write_now(device, &values)?;
                        device
                    }
                    false => Pointer::NULL,
                },
                latent: latent_layer,
            });
        }

        let embed = upload_stacked(
            &gpu,
            &st,
            precision,
            &mut num_params,
            &[("model.embed_tokens".to_string(), vocab_size)],
            dim,
            batch_rows,
            1.0,
            None,
        )?;
        let lm_head = if st.contains("lm_head.weight") {
            upload_stacked(
                &gpu,
                &st,
                precision,
                &mut num_params,
                // An EAGLE head scores its own, smaller, vocabulary.
                &[(
                    "lm_head".to_string(),
                    eagle.map_or(vocab_size, |e| e.draft_vocab),
                )],
                dim,
                batch_rows,
                1.0,
                None,
            )?
        } else {
            // Tied embeddings: the same matrix does both jobs.
            embed
        };

        // Working memory for the batch.
        let rows = options.max_batch + PADDING_ROWS;
        let logits_rows = options.max_batch;
        let x = gpu.alloc(rows * dim)?;
        let xb = input_buffer(&gpu, precision, rows, dim)?;
        // Also where final hidden states go, for embeddings.
        let added = gpu.alloc(rows * dim)?;
        let qkv_width = match latent {
            Some(l) => {
                l.q_lora_rank.unwrap_or(n_heads * (l.nope + l.rope)) + l.kv_lora_rank + l.rope
            }
            None => q_dim + 2 * kv_dim,
        };
        let qkv = gpu.alloc(rows * qkv_width)?;
        let attn_out = input_buffer(&gpu, precision, rows, attn_width)?;
        // Room for a shared expert too, which works like a dense MLP.
        let mlp_width = hidden_dim.max(
            (architecture.experts.as_ref())
                .and_then(|spec| spec.shared_hidden)
                .unwrap_or(0),
        );
        let gate_up = gpu.alloc(rows * 2 * mlp_width)?;
        let gated = input_buffer(&gpu, precision, rows, mlp_width)?;
        let padded_rows = rows.next_multiple_of(TILE);
        let eagle = match eagle {
            None => None,
            Some(e) => {
                ensure!(
                    config.num_hidden_layers == 1 && st.contains("lm_head.weight"),
                    "an EAGLE-3 head has one layer and an output projection of its own"
                );
                let targets = crate::model::eagle_targets(&st, e.draft_vocab, vocab_size)?;
                let targets_device = gpu.alloc(targets.len())?;
                gpu.write_now(targets_device, &targets)?;
                let hidden_norm = st.load("model.layers.0.hidden_norm.weight", &[dim])?;
                let hidden_norm_device = gpu.alloc(dim)?;
                gpu.write_now(hidden_norm_device, &hidden_norm)?;
                Some(EagleParts {
                    fc: upload_stacked(
                        &gpu,
                        &st,
                        precision,
                        &mut num_params,
                        &[("fc".to_string(), dim)],
                        3 * dim,
                        batch_rows,
                        1.0,
                        None,
                    )?,
                    hidden_norm: hidden_norm_device,
                    targets: targets_device,
                    draft_vocab: e.draft_vocab,
                    hidden_in: gpu.alloc(rows * 3 * dim)?,
                    hidden_tiles: input_buffer(&gpu, Precision::Bf16, rows, 3 * dim)?,
                    width: 0,
                    hidden_host: Vec::new(),
                    wide: input_buffer(&gpu, Precision::Bf16, rows, 2 * dim)?,
                    draft_logits: gpu.alloc(rows * e.draft_vocab)?,
                })
            }
        };
        let latent_buffers = match latent {
            Some(l) => Some(LatentBuffers {
                q_low: match l.q_lora_rank {
                    Some(rank) => input_buffer(&gpu, Precision::Bf16, rows, rank)?,
                    None => Pointer::NULL,
                },
                q: match l.q_lora_rank {
                    Some(_) => gpu.alloc(rows * n_heads * (l.nope + l.rope))?,
                    None => Pointer::NULL,
                },
                q_nope: input_buffer(&gpu, Precision::Bf16, n_heads * padded_rows, l.nope)?,
                q_latent: gpu.alloc(n_heads * padded_rows * l.kv_lora_rank)?,
                blended: input_buffer(
                    &gpu,
                    Precision::Bf16,
                    n_heads * padded_rows,
                    l.kv_lora_rank,
                )?,
                values: gpu.alloc(n_heads * padded_rows * l.v)?,
            }),
            None => None,
        };
        let moe = match &architecture.experts {
            Some(spec) => {
                let pairs = rows * spec.top_k;
                let slots = moe_slots(rows, spec.top_k, held.len());
                Some(MoeBuffers {
                    scores: gpu.alloc(rows * spec.count)?,
                    topk_ids: gpu.alloc(pairs)?,
                    topk_weights: gpu.alloc(pairs)?,
                    slot_of: gpu.alloc(pairs)?,
                    sorted_rows: gpu.alloc(slots)?,
                    group_expert: gpu.alloc(slots / TILE)?,
                    num_groups: gpu.alloc(1)?,
                    x: input_buffer(&gpu, Precision::Bf16, slots, dim)?,
                    gate_up: gpu.alloc(slots * 2 * spec.hidden)?,
                    gated: input_buffer(&gpu, Precision::Bf16, slots, spec.hidden)?,
                    down: gpu.alloc(slots * dim)?,
                    shared_gate: gpu.alloc(rows)?,
                })
            }
            None => None,
        };
        let logits_device = gpu.alloc((logits_rows + PADDING_ROWS) * vocab_size)?;
        let results_device = gpu.alloc(options.max_batch * 2)?;
        let candidate_values_device = gpu.alloc(options.max_batch * MAX_CANDIDATES)?;
        let candidate_ids_device = gpu.alloc(options.max_batch * MAX_CANDIDATES)?;
        let candidate_scratch =
            gpu.alloc(options.max_batch * CANDIDATE_BLOCKS * (1 + GAP_LEVELS))?;
        let rope_half = config.rope_dim() / 2;
        let rope_slots = 2 * options.max_batch * rope_half * architecture.rope_tables.len();
        let step_slots = 15 * options.max_batch + rope_slots + 16;
        let step_buffer = gpu.alloc(step_slots)?;

        // An image encoder's weights go on before the KV cache takes what's left.
        let vision = match &config.vision_config {
            Some(c) => Some(vision::VisionTower::load(
                &gpu,
                &st,
                precision,
                &mut num_params,
                c,
            )?),
            None => None,
        };

        // cute-flashinfer's attention covers 16-bit models with plain causal attention.
        // `TINYLLM_FLASHINFER=0` keeps tinyllm's own kernels, to compare.
        let group = n_heads / n_kv_heads.max(1);
        let flash = match precision == Precision::Bf16
            && latent.is_none()
            && architecture.attention_softcap == 0.0
            && layers
                .iter()
                .all(|l| l.window == i32::MAX as usize && l.sinks == Pointer::NULL)
            && matches!(head_dim, 64 | 128 | 256)
            && n_heads % n_kv_heads.max(1) == 0
            && (1..=8).contains(&group)
            && std::env::var("TINYLLM_FLASHINFER").map_or(true, |v| v != "0")
        {
            false => None,
            true => {
                let name = format!("tinyllm_attention_hd{head_dim}_g{group}");
                eprintln!("Attention through cute-flashinfer ({name})");
                let module =
                    gpu.load_kernels(attention_module(&name).expect("built for every group"))?;
                let q_dim = n_heads * head_dim;
                Some(Flash {
                    kernel: gpu.kernel(&module, &name)?,
                    block: [32, 4, 1],
                    group,
                    queries: gpu.alloc((rows.next_multiple_of(TILE) * q_dim).div_ceil(2))?,
                    tmp_o: gpu.alloc(FLASH_SCRATCH_ROWS * q_dim)?,
                    tmp_lse: gpu.alloc(FLASH_SCRATCH_ROWS * n_heads)?,
                    lse: gpu.alloc(rows.next_multiple_of(TILE) * n_heads)?,
                    plan: Growing::default(),
                    room: 0,
                    launches: Vec::new(),
                })
            }
        };

        // cute-flashinfer's MLA kernel covers DeepSeek's latents of 512 and rotated parts of 64.
        // `TINYLLM_MLA=0` keeps tinyllm's own kernel, to compare.
        // `TINYLLM_LINEAR=gemm`, `split` or `ranged` forces one 16-bit matmul, to compare.
        if let Ok(v) = std::env::var("TINYLLM_LINEAR") {
            let choice = match v.as_str() {
                "gemm" => 1,
                "split" => 2,
                "ranged" => 3,
                _ => 0,
            };
            LINEAR_CHOICE.store(choice, std::sync::atomic::Ordering::Relaxed);
        }
        let mla = match latent {
            Some(l)
                if precision == Precision::Bf16
                    && l.kv_lora_rank == 512
                    && l.rope == 64
                    && matches!(n_heads, 16 | 32 | 64 | 128)
                    && std::env::var("TINYLLM_MLA").map_or(true, |v| v != "0") =>
            {
                // FlashInfer's pipeline for the GPU's shared memory: 2 stages of 64 tokens where
                // it fits (H100), of 32 (A100), else 1 of 16. `TINYLLM_MLA_KV` picks one.
                let room = gpu.max_shared_per_block();
                let tile_kv = std::env::var("TINYLLM_MLA_KV")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|t| matches!(t, 16 | 32 | 64))
                    .unwrap_or_else(|| {
                        [64, 32, 16]
                            .into_iter()
                            .find(|&t| mla_shared_bytes(t) <= room)
                            .unwrap_or(16)
                    });
                let suffix = match tile_kv {
                    16 => String::new(),
                    t => format!("_kv{t}"),
                };
                let name = format!("tinyllm_mla_h{n_heads}{suffix}");
                eprintln!("Latent attention through cute-flashinfer ({name})");
                let module = gpu.load_kernels(
                    ptx_module(MLA_PTX, &name).expect("built for every head count"),
                )?;
                let kernel = gpu.kernel(&module, &name)?;
                gpu.allow_shared(kernel, mla_shared_bytes(tile_kv))?;
                let padded = rows.next_multiple_of(TILE) * n_heads;
                Some(Mla {
                    kernel,
                    shared_bytes: mla_shared_bytes(tile_kv),
                    q_nope: gpu.alloc(padded * 512 / 2)?,
                    q_pe: gpu.alloc(padded * 64 / 2)?,
                    partial_o: gpu.alloc(MLA_SCRATCH_ROWS * 512 / 2)?,
                    partial_lse: gpu.alloc(MLA_SCRATCH_ROWS)?,
                    clusters: MLA_BLOCKS_PER_SM * gpu.multiprocessors(),
                    plan: Growing::default(),
                    pages: Growing::default(),
                    launches: Vec::new(),
                })
            }
            _ => None,
        };

        // The KV cache gets what's left, unless told otherwise.
        let element_bytes = match precision {
            Precision::Bf16 => 2,
            Precision::F32 => 4,
        };
        // Latent attention keeps one latent (and rotated key part) per token instead.
        let kv_bytes_per_token = match latent {
            Some(l) => config.num_hidden_layers * (l.kv_lora_rank + l.rope) * 2,
            None => 2 * config.num_hidden_layers * kv_dim * element_bytes,
        };
        let cache_bytes = match options.cache_bytes {
            Some(bytes) => bytes,
            None => gpu.free_memory()?.saturating_sub(RESERVED_BYTES),
        };
        let capacity = (cache_bytes / kv_bytes_per_token).min(1 << 24);
        // 16-bit pools are organized in whole pages of 16 slots.
        let capacity = match precision {
            Precision::Bf16 => capacity - capacity % TILE,
            Precision::F32 => capacity,
        };
        if capacity < 16 {
            bail!("not enough GPU memory left for the KV cache");
        }
        for layer in &mut layers {
            if let (Some(latent_layer), Some(l)) = (&mut layer.latent, latent) {
                latent_layer.pool = gpu
                    .alloc((capacity * (l.kv_lora_rank + l.rope)).div_ceil(2))
                    .context("couldn't allocate the KV cache; try a smaller --cache-mb")?;
                continue;
            }
            let elements = (capacity * kv_dim * element_bytes).div_ceil(4);
            layer.k_pool = gpu
                .alloc(elements)
                .context("couldn't allocate the KV cache; try a smaller --cache-mb")?;
            layer.v_pool = gpu
                .alloc(elements)
                .context("couldn't allocate the KV cache; try a smaller --cache-mb")?;
        }

        let eps = config.rms_norm_eps;
        let embedding_scale = match precision {
            Precision::Bf16 => architecture.embedding_scale_bf16,
            Precision::F32 => architecture.embedding_scale,
        };
        Ok(LoadedModel {
            num_params: num_params + vector_params.get(),
            config,
            backend: Self {
                pool: Pool::new(options.host_threads),
                gpu,
                kernels,
                precision,
                quantization,
                embeddings: embed.data,
                lm_head,
                norm,
                layers,
                architecture,
                embedding_scale,
                dim,
                n_heads,
                n_kv_heads,
                head_dim,
                hidden_dim,
                vocab_size,
                eps,
                max_batch: options.max_batch,
                capacity,
                rope_half,
                padded_rows,
                x,
                xb,
                added,
                qkv,
                attn_out,
                gate_up,
                gated,
                moe,
                latent_buffers,
                eagle,
                capture: Vec::new(),
                flash,
                mla,
                features_device: Pointer::NULL,
                features: Vec::new(),
                logits_device,
                step_buffer,
                slot_list_buffer: Growing::default(),
                scratch: Growing::default(),
                step: StepData::default(),
                graphs: HashMap::new(),
                results_device,
                candidate_values_device,
                candidate_scratch,
                candidate_ids_device,
                results: Vec::new(),
                candidate_values: Vec::new(),
                candidate_ids: Vec::new(),
                candidates: Vec::new(),
                candidate_start: Vec::new(),
                candidate_end: Vec::new(),
                full_rows: Vec::new(),
                logits: Vec::new(),
                hidden: Vec::new(),
                gpu_name,
                adapters: Vec::new(),
                adapter_numbers: Vec::new(),
                adapters_added: 0,
                lora: Vec::new(),
                lora_hidden: Pointer::NULL,
                vision,
                override_values: Growing::default(),
                deepstack_rows: Growing::default(),
                deepstack_values: Growing::default(),
                override_rows: Growing::default(),
                tp: None,
                ep: None,
                copy_pairs: (Pointer::NULL, 0),
            },
        })
    }

    /// The prompt attention kernel, if this model's attention can use it: 16-bit, not latent,
    /// heads at most 128 wide.
    fn prefill_kernel(&self) -> Option<Kernel> {
        let chunks = self.head_dim / TILE;
        (self.precision == Precision::Bf16 && self.architecture.latent.is_none() && chunks <= 8)
            .then(|| self.kernels.attention_prefill[chunks - 1])
    }

    /// Queue copying the embeddings of rows given their own (an image's) into `x`. The embedding
    /// kernel leaves those rows alone, since their token is -1. This runs outside any recorded
    /// graph, so moving these buffers doesn't matter to one.
    fn place_overrides(&mut self) -> Result<()> {
        let k = self.step.override_rows.len();
        if k == 0 {
            return Ok(());
        }
        let deepstack = self.step.deepstack_rows.len();
        if deepstack > 0 {
            self.deepstack_values
                .reserve(&self.gpu, self.step.deepstack.len())?;
            self.deepstack_rows.reserve(&self.gpu, deepstack)?;
            self.gpu
                .write(self.deepstack_values.data, &self.step.deepstack)?;
            self.gpu
                .write(self.deepstack_rows.data, &self.step.deepstack_rows)?;
        }
        // The previous step has been waited for, so the buffers can be replaced.
        self.override_values.reserve(&self.gpu, k * self.dim)?;
        self.override_rows.reserve(&self.gpu, k)?;
        // The data stays in `self.step` until the next step, which waits for this one.
        self.gpu
            .write(self.override_values.data, &self.step.overrides)?;
        self.gpu
            .write(self.override_rows.data, &self.step.override_rows)?;
        self.gpu.launch(
            self.kernels.place_rows,
            [k, 1],
            &[
                Arg::Ptr(self.override_values.data),
                Arg::Ptr(self.override_rows.data),
                Arg::Ptr(self.x),
                Arg::Int(self.dim),
            ],
        )
    }

    /// Queue `out = W x`, or `out += W x` if `accumulate`.
    fn matmul(
        &self,
        w: &Matrix,
        x: Pointer,
        batch: usize,
        out: Pointer,
        accumulate: bool,
    ) -> Result<()> {
        launch_matmul(
            &self.gpu,
            &self.kernels,
            self.precision,
            w,
            x,
            batch,
            out,
            accumulate,
        )
    }

    /// Queue the rotation of queries and keys, and storing keys and values in their KV slots.
    /// The layer's head norms' weights, if `rope_store_bf16` applies them (see `kernels.cu`).
    fn fused_head_norms(&self, layer: &Layer) -> Option<(Pointer, Pointer)> {
        let fused = self.precision == Precision::Bf16 && !self.architecture.full_qk_norms;
        layer.head_norms.filter(|_| fused)
    }

    fn rope_and_store(&self, layer: &Layer, batch: usize, step: &StepPointers) -> Result<()> {
        let head_dim = self.head_dim;
        let kv_dim = self.n_kv_heads * head_dim;
        let args = [
            Arg::Ptr(self.qkv),
            Arg::Int(self.n_heads * head_dim + 2 * kv_dim),
            Arg::Ptr(step.cos.offset(layer.rope_table * batch * (head_dim / 2))),
            Arg::Ptr(step.sin.offset(layer.rope_table * batch * (head_dim / 2))),
            Arg::Int(self.n_heads),
            Arg::Int(self.n_kv_heads),
            Arg::Int(head_dim),
            Arg::Ptr(step.write_slots),
            Arg::Ptr(layer.k_pool),
            Arg::Ptr(layer.v_pool),
            Arg::Int(kv_dim / TILE),
            // The 16-bit kernel also normalizes the heads and writes the attention's queries.
            Arg::Ptr(
                self.fused_head_norms(layer)
                    .map_or(Pointer::NULL, |(q, _)| q),
            ),
            Arg::Ptr(
                self.fused_head_norms(layer)
                    .map_or(Pointer::NULL, |(_, k)| k),
            ),
            Arg::Float(self.eps),
            Arg::Ptr(
                self.flash
                    .as_ref()
                    .map_or(Pointer::NULL, |flash| flash.queries),
            ),
        ];
        match self.precision {
            // Many threads a row: with one warp this was 15 of a layer's 90 microseconds for
            // one request on Qwen3-0.6B.
            Precision::Bf16 => self.gpu.launch_blocks(
                self.kernels.rope_store_bf16,
                [batch, 1],
                rope_threads(batch),
                &args,
            ),
            Precision::F32 => self
                .gpu
                .launch(self.kernels.rope_store, [batch, 1], &args[..10]),
        }
    }

    /// Queue the attention step, which leaves its result in `attn_out`.
    fn attention(&self, layer: &Layer, batch: usize, step: &StepPointers) -> Result<()> {
        if let Some(flash) = &self.flash {
            return self.flash_attention(flash, layer, batch);
        }
        let head_dim = self.head_dim;
        let q_dim = self.n_heads * head_dim;
        let kv_dim = self.n_kv_heads * head_dim;
        let stride = q_dim + 2 * kv_dim;
        let scale = self.architecture.attention_scale;
        let softcap = self.architecture.attention_softcap;
        let lists = self.slot_list_buffer.data;
        if self.precision == Precision::Bf16 {
            let chunks = head_dim / TILE;
            let kernel = TILE_CHUNK_COUNTS
                .iter()
                .position(|&count| count == chunks)
                .expect("checked when the model was loaded");
            // Warps per block take turns over the pages (see `attention_tiles`). Fixed per model,
            // so results don't depend on the batch.
            let warps = self.kernels.attention_warps[kernel];
            let shared = 4 * (chunks * TILE * TILE + 2 * TILE);
            if let Some(prefill) = self.prefill_kernel() {
                // Two stages of PREFILL_PAGES pages of keys and values.
                let shared = 2 * PREFILL_PAGES * 2 * 2 * chunks * TILE * TILE;
                self.gpu.launch_with_shared(
                    prefill,
                    [batch * self.n_kv_heads, 1],
                    32 * PREFILL_TILES,
                    shared,
                    &[
                        Arg::Ptr(self.qkv),
                        Arg::Int(stride),
                        Arg::Ptr(layer.k_pool),
                        Arg::Ptr(layer.v_pool),
                        Arg::Int(kv_dim / TILE),
                        Arg::Ptr(lists),
                        Arg::Ptr(step.row_offset),
                        Arg::Ptr(step.row_len),
                        Arg::Ptr(step.block_rows),
                        Arg::Ptr(self.attn_out),
                        Arg::Int(self.n_heads),
                        Arg::Int(self.n_kv_heads),
                        Arg::Int(head_dim),
                        Arg::Float(scale),
                        Arg::Int(q_dim.div_ceil(TILE)),
                        Arg::Int(layer.window),
                        Arg::Float(softcap),
                        Arg::Ptr(layer.sinks),
                    ],
                )?;
            }
            return self.gpu.launch_with_shared(
                self.kernels.attention_bf16[kernel],
                [batch * self.n_kv_heads, 1],
                warps * 32,
                shared,
                &[
                    Arg::Ptr(self.qkv),
                    Arg::Int(stride),
                    Arg::Ptr(layer.k_pool),
                    Arg::Ptr(layer.v_pool),
                    Arg::Int(kv_dim / TILE),
                    Arg::Ptr(lists),
                    Arg::Ptr(step.row_offset),
                    Arg::Ptr(step.row_len),
                    Arg::Ptr(step.team_size),
                    Arg::Ptr(self.attn_out),
                    Arg::Int(self.n_heads),
                    Arg::Int(self.n_kv_heads),
                    Arg::Int(head_dim),
                    Arg::Float(scale),
                    Arg::Int(q_dim.div_ceil(TILE)),
                    Arg::Int(layer.window),
                    Arg::Float(softcap),
                    Arg::Ptr(layer.sinks),
                ],
            );
        }
        self.gpu.launch(
            self.kernels.attention,
            [batch * self.n_heads, 1],
            &[
                Arg::Ptr(self.qkv),
                Arg::Int(stride),
                Arg::Ptr(layer.k_pool),
                Arg::Ptr(layer.v_pool),
                Arg::Ptr(lists),
                Arg::Ptr(step.row_offset),
                Arg::Ptr(step.row_len),
                Arg::Ptr(self.scratch.data),
                Arg::Ptr(step.scratch_offset),
                Arg::Ptr(self.attn_out),
                Arg::Int(self.n_heads),
                Arg::Int(self.n_kv_heads),
                Arg::Int(head_dim),
                Arg::Float(scale),
                Arg::Int(layer.window),
                Arg::Float(softcap),
                Arg::Ptr(layer.sinks),
            ],
        )
    }

    /// Queue DeepSeek's latent attention (see `kernels.cu`), from the stacked projections of the
    /// layer's input in `qkv` to its result in `attn_out`, storing each row's latent in the cache.
    fn latent_attention(
        &self,
        layer: &Layer,
        latent: &LatentLayer,
        batch: usize,
        step: &StepPointers,
    ) -> Result<()> {
        let l = self
            .architecture
            .latent
            .expect("a latent layer has latent attention");
        let buffers = (self.latent_buffers.as_ref()).expect("allocated for latent attention");
        let (n, rank, rope, nope, v) = (self.n_heads, l.kv_lora_rank, l.rope, l.nope, l.v);
        let head_width = nope + rope;
        let q_width = l.q_lora_rank.unwrap_or(n * head_width);
        let stride = q_width + rank + rope;
        let rows = self.padded_rows;
        // Queries straight from the layer's input, or through a latent of their own.
        let (q, q_stride) = match &latent.q_low {
            Some((norm, q_b)) => {
                self.gpu.launch_blocks(
                    self.kernels.rmsnorm_bf16,
                    [batch, 1],
                    ROW_THREADS,
                    &[
                        Arg::Ptr(self.qkv),
                        Arg::Ptr(buffers.q_low),
                        Arg::Ptr(*norm),
                        Arg::Int(q_width),
                        Arg::Float(self.eps),
                        Arg::Ptr(Pointer::NULL),
                        Arg::Int(q_width / TILE),
                        Arg::Int(stride),
                    ],
                )?;
                self.matmul(q_b, buffers.q_low, batch, buffers.q, false)?;
                (buffers.q, n * head_width)
            }
            None => (self.qkv, stride),
        };
        let angles = layer.rope_table * batch * self.rope_half;
        let (cos, sin) = (step.cos.offset(angles), step.sin.offset(angles));
        self.gpu.launch_blocks(
            self.kernels.latent_queries,
            [batch, 1],
            ROW_THREADS,
            &[
                Arg::Ptr(q),
                Arg::Int(q_stride),
                Arg::Int(n),
                Arg::Int(nope),
                Arg::Int(rope),
                Arg::Ptr(cos),
                Arg::Ptr(sin),
                Arg::Ptr(buffers.q_nope),
                Arg::Int(rows * nope),
            ],
        )?;
        let store = [
            Arg::Ptr(self.qkv.offset(q_width)),
            Arg::Int(stride),
            Arg::Int(rank),
            Arg::Int(rope),
            Arg::Ptr(latent.kv_a_norm),
            Arg::Float(self.eps),
            Arg::Ptr(cos),
            Arg::Ptr(sin),
            Arg::Ptr(step.write_slots),
        ];
        // The MLA kernel's cache is the latents `[slots, rank]` and then the rotated parts
        // `[slots, rope]`, in 16-bit floats.
        let kpe = latent.pool.offset(self.capacity * rank / 2);
        match &self.mla {
            Some(_) => self.gpu.launch(
                self.kernels.latent_store_f16,
                [batch, 1],
                &[&store[..], &[Arg::Ptr(latent.pool), Arg::Ptr(kpe)]].concat(),
            )?,
            None => self.gpu.launch(
                self.kernels.latent_store,
                [batch, 1],
                &[&store[..], &[Arg::Ptr(latent.pool)]].concat(),
            )?,
        }
        // Each head's query through its key matrix, to score against latents directly.
        self.matmul_heads(
            latent.absorb_k,
            (rank, nope),
            buffers.q_nope,
            batch,
            buffers.q_latent,
        )?;
        if let Some(mla) = &self.mla {
            self.gpu.launch_blocks(
                self.kernels.mla_queries,
                [batch, n],
                ROW_THREADS,
                &[
                    Arg::Ptr(buffers.q_latent),
                    Arg::Int(rows * rank),
                    Arg::Ptr(q.offset(nope)),
                    Arg::Int(q_stride),
                    Arg::Int(head_width),
                    Arg::Int(n),
                    Arg::Int(rank),
                    Arg::Int(rope),
                    Arg::Ptr(mla.q_nope),
                    Arg::Ptr(mla.q_pe),
                ],
            )?;
            for launch in &mla.launches {
                self.gpu.launch_full(
                    mla.kernel,
                    [1, mla.clusters, 1],
                    [32, 4, 2],
                    mla.shared_bytes,
                    &[
                        Arg::Ptr(mla.q_nope),
                        Arg::Ptr(mla.q_pe),
                        Arg::Ptr(latent.pool),
                        Arg::Ptr(kpe),
                        Arg::Ptr(launch.kv_indices),
                        Arg::Ptr(launch.work_indptr),
                        Arg::Ptr(launch.work),
                        Arg::Ptr(Pointer::NULL),
                        Arg::Ptr(Pointer::NULL),
                        Arg::Ptr(Pointer::NULL),
                        Arg::Ptr(mla.partial_o),
                        Arg::Ptr(mla.partial_lse),
                        Arg::Ptr(Pointer::NULL),
                        Arg::Float(self.architecture.attention_scale * std::f32::consts::LOG2_E),
                    ],
                )?;
                self.gpu.launch_blocks(
                    self.kernels.mla_merge,
                    [launch.rows, n],
                    rank / 8,
                    &[
                        Arg::Ptr(mla.partial_o),
                        Arg::Ptr(mla.partial_lse),
                        Arg::Ptr(launch.merge_start),
                        Arg::Ptr(launch.merge_count),
                        Arg::Ptr(launch.merge_stride),
                        Arg::Int(launch.first_row),
                        Arg::Int(n),
                        Arg::Int(rank),
                        Arg::Ptr(buffers.blended),
                        Arg::Int(rows * rank),
                    ],
                )?;
            }
        } else {
            let chunks = (rank + rope) / TILE;
            let tile_bytes = TILE * TILE * 2;
            let shared =
                chunks * tile_bytes + LATENT_WARPS * 2 * tile_bytes + tile_bytes + 4 * TILE;
            self.gpu.launch_with_shared(
                self.kernels.attention_latent,
                [batch * n.div_ceil(TILE), 1],
                32 * LATENT_WARPS,
                shared,
                &[
                    Arg::Ptr(buffers.q_latent),
                    Arg::Int(rows * rank),
                    Arg::Ptr(q.offset(nope)),
                    Arg::Int(q_stride),
                    Arg::Int(head_width),
                    Arg::Ptr(latent.pool),
                    Arg::Int(chunks),
                    Arg::Int(rank / TILE),
                    Arg::Ptr(self.slot_list_buffer.data),
                    Arg::Ptr(step.row_offset),
                    Arg::Ptr(step.row_len),
                    Arg::Ptr(step.team_size),
                    Arg::Ptr(buffers.blended),
                    Arg::Int(rows * rank),
                    Arg::Int(n),
                    Arg::Float(self.architecture.attention_scale),
                ],
            )?;
        }
        // Each head's blend of latents through its value matrix, gathered for o_proj.
        self.matmul_heads(
            latent.absorb_v,
            (v, rank),
            buffers.blended,
            batch,
            buffers.values,
        )?;
        self.gpu.launch_blocks(
            self.kernels.heads_to_tiles,
            [batch, 1],
            ROW_THREADS,
            &[
                Arg::Ptr(buffers.values),
                Arg::Int(rows * v),
                Arg::Int(n),
                Arg::Int(v),
                Arg::Ptr(self.attn_out),
            ],
        )
    }

    /// Queue `out_h = W_h x_h` for each head `h`, with `W_h` an `(m, k)` matrix, `x_h` the
    /// head's `[rows, k]` and `out_h` its `[rows, m]` (all heads' parts `padded_rows` rows apart).
    fn matmul_heads(
        &self,
        w: Pointer,
        (m, k): (usize, usize),
        x: Pointer,
        batch: usize,
        out: Pointer,
    ) -> Result<()> {
        let (kernel, groups) = match batch {
            1..=16 => (self.kernels.matmul_heads_1, 1),
            17..=32 => (self.kernels.matmul_heads_2, 2),
            _ => (self.kernels.matmul_heads_4, 4),
        };
        let rows = self.padded_rows;
        self.gpu.launch_grid(
            kernel,
            [
                batch.div_ceil(TILE * groups),
                m.div_ceil(TILE * WARPS_ACROSS),
                self.n_heads,
            ],
            32 * WARPS_ACROSS * groups,
            0,
            &[
                Arg::Ptr(w),
                Arg::Int(m * k),
                Arg::Int(m),
                Arg::Int(k / TILE),
                Arg::Ptr(x),
                Arg::Int(rows * k),
                Arg::Int(batch),
                Arg::Ptr(out),
                Arg::Int(rows * m),
            ],
        )
    }

    /// Queue `x += W input`, normalizing the addition first if the model does that.
    #[allow(clippy::too_many_arguments)]
    fn add_block_output(
        &self,
        w: &Matrix,
        input: Pointer,
        batch: usize,
        norm: Option<Pointer>,
        lora: Option<(usize, usize)>,
        step: &StepPointers,
    ) -> Result<()> {
        if let Some(tp) = &self.tp {
            let (layer, target) = lora.expect("every block names its matrix");
            let point = 2 * layer + (target == 3) as usize;
            let own = tp.parts[point].offset(tp.rank * tp.stride);
            self.matmul(w, input, batch, own, false)?;
            let count = batch * self.dim;
            self.gpu.launch_blocks(
                self.kernels.tp_push,
                [(count / 4).div_ceil(256), 1],
                256,
                &[
                    Arg::Ptr(own),
                    Arg::Ptr(tp.peer_parts[point]),
                    Arg::Int(tp.rank),
                    Arg::Int(tp.size),
                    Arg::Int(count),
                ],
            )?;
            self.gpu.launch(
                self.kernels.tp_signal,
                [1, 1],
                &[
                    Arg::Ptr(tp.seq.offset(point)),
                    Arg::Ptr(tp.peer_flags[point]),
                    Arg::Int(tp.rank),
                    Arg::Int(tp.size),
                ],
            )?;
            return self.gpu.launch(
                self.kernels.reduce_add,
                [batch, 1],
                &[
                    Arg::Ptr(self.x),
                    Arg::Ptr(tp.parts[point]),
                    Arg::Int(tp.stride),
                    Arg::Ptr(tp.seq.offset(point)),
                    Arg::Ptr(tp.flags.offset(point * tp.size)),
                    Arg::Int(tp.rank),
                    Arg::Int(tp.size),
                    Arg::Int(self.dim),
                ],
            );
        }
        let out = match norm {
            Some(_) => self.added,
            None => self.x,
        };
        self.matmul(w, input, batch, out, norm.is_none())?;
        if let Some((layer, target)) = lora {
            self.lora(layer, target, input, batch, out, step)?;
        }
        let Some(norm) = norm else {
            return Ok(());
        };
        self.gpu.launch(
            self.kernels.rmsnorm_add,
            [batch, 1],
            &[
                Arg::Ptr(self.added),
                Arg::Ptr(self.x),
                Arg::Ptr(norm),
                Arg::Int(self.dim),
                Arg::Float(self.eps),
            ],
        )
    }

    /// Queue the LoRA corrections to stacked matrix `target` (one of `LORA_TARGETS`) of `layer`:
    /// `out += B (A input)` for each row using an adapter.
    fn lora(
        &self,
        layer: usize,
        target: usize,
        input: Pointer,
        batch: usize,
        out: Pointer,
        step: &StepPointers,
    ) -> Result<()> {
        let Some(t) = self.lora.get(layer).map(|targets| targets[target]) else {
            return Ok(());
        };
        if t.rank == 0 || !step.any_adapter {
            return Ok(());
        }
        // Rows per block in the LoRA kernels (`LORA_ROWS` in `kernels.cu`).
        const ROWS: usize = 4;
        self.gpu.launch_blocks(
            self.kernels.lora_shrink,
            [batch.div_ceil(ROWS), t.rank.div_ceil(8)],
            256,
            &[
                Arg::Ptr(input),
                Arg::Int((self.precision == Precision::Bf16) as usize),
                Arg::Int(t.in_dim),
                Arg::Ptr(t.a),
                Arg::Int(t.rank),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
                Arg::Ptr(self.lora_hidden),
            ],
        )?;
        self.gpu.launch_blocks(
            self.kernels.lora_expand,
            [batch.div_ceil(ROWS), t.out_dim.div_ceil(256)],
            256,
            &[
                Arg::Ptr(self.lora_hidden),
                Arg::Int(t.rank),
                Arg::Ptr(t.b),
                Arg::Int(t.out_dim),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
                Arg::Ptr(out),
            ],
        )
    }

    /// `(in, out)` for a module.
    fn module_shape(&self, module: LoraModule) -> (usize, usize) {
        let (q_dim, kv_dim) = (
            self.n_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
        );
        match module {
            LoraModule::Q => (self.dim, q_dim),
            LoraModule::K | LoraModule::V => (self.dim, kv_dim),
            LoraModule::O => (q_dim, self.dim),
            LoraModule::Gate | LoraModule::Up => (self.dim, self.hidden_dim),
            LoraModule::Down => (self.hidden_dim, self.dim),
        }
    }

    /// Put every adapter's corrections on the GPU, replacing what was there.
    fn upload_adapters(&mut self) -> Result<()> {
        for targets in self.lora.drain(..) {
            for target in targets.iter().filter(|t| t.rank > 0) {
                self.gpu.free(target.a)?;
                self.gpu.free(target.b)?;
            }
        }
        if self.lora_hidden != Pointer::NULL {
            self.gpu.free(self.lora_hidden)?;
        }
        let residual = self.architecture.residual_scale;
        let mut largest = 1;
        for l in 0..self.layers.len() {
            let mut targets = [LoraTarget::default(); 4];
            for (t, modules) in LORA_TARGETS.iter().enumerate() {
                let in_dim = self.module_shape(modules[0]).0;
                let outs: Vec<usize> = modules.iter().map(|&m| self.module_shape(m).1).collect();
                let out_dim: usize = outs.iter().sum();
                let rank_of = |adapter: &Vec<[Option<LoraPair>; 7]>| -> usize {
                    modules
                        .iter()
                        .map(|&m| adapter[l][m as usize].as_ref().map_or(0, |p| p.rank))
                        .sum()
                };
                let rank = self.adapters.iter().map(rank_of).max().unwrap_or(0);
                if rank == 0 {
                    continue;
                }
                let n = self.adapters.len();
                let (mut a, mut b) = (
                    vec![0.0f32; n * rank * in_dim],
                    vec![0.0f32; n * out_dim * rank],
                );
                for (i, adapter) in self.adapters.iter().enumerate() {
                    let (mut first_rank, mut first_out) = (0, 0);
                    for (&module, &out) in modules.iter().zip(&outs) {
                        if let Some(pair) = &adapter[l][module as usize] {
                            // The output projections' outputs are scaled, so their corrections are.
                            let scale = match module {
                                LoraModule::O | LoraModule::Down => residual,
                                _ => 1.0,
                            };
                            let at = (i * rank + first_rank) * in_dim;
                            a[at..at + pair.rank * in_dim].copy_from_slice(&pair.a);
                            // B is stored transposed: `[adapters, rank, out]`.
                            for o in 0..out {
                                for j in 0..pair.rank {
                                    b[(i * rank + first_rank + j) * out_dim + first_out + o] =
                                        pair.b[o * pair.rank + j] * scale;
                                }
                            }
                            first_rank += pair.rank;
                        }
                        first_out += out;
                    }
                }
                let a_device = self.gpu.alloc(a.len())?;
                self.gpu.write_now(a_device, &a)?;
                let b_device = self.gpu.alloc(b.len())?;
                self.gpu.write_now(b_device, &b)?;
                targets[t] = LoraTarget {
                    a: a_device,
                    b: b_device,
                    rank,
                    in_dim,
                    out_dim,
                };
                largest = largest.max(rank);
            }
            self.lora.push(targets);
        }
        self.lora_hidden = self.gpu.alloc((self.max_batch + PADDING_ROWS) * largest)?;
        // Recorded steps don't know about the new adapter.
        for (_, graph) in self.graphs.drain() {
            self.gpu.destroy_graph(graph)?;
        }
        Ok(())
    }

    /// Queue a mixture of experts on the normalized input in `xb`, adding its result to `x`.
    fn experts(&self, experts: &Experts, batch: usize) -> Result<()> {
        let moe = self
            .moe
            .as_ref()
            .expect("allocated for a mixture of experts");
        let spec = self
            .architecture
            .experts
            .expect("a sparse layer has experts");
        let (count, top_k, hidden, dim) = (spec.count, spec.top_k, spec.hidden, self.dim);
        let held = &experts.held;
        self.matmul(&experts.router, self.xb, batch, moe.scores, false)?;
        match spec.routing {
            Routing::Softmax { .. } => self.gpu.launch(
                self.kernels.moe_route,
                [batch, 1],
                &[
                    Arg::Ptr(moe.scores),
                    Arg::Int(count),
                    Arg::Int(top_k),
                    Arg::Int(spec.renormalize as usize),
                    Arg::Ptr(moe.topk_ids),
                    Arg::Ptr(moe.topk_weights),
                ],
            )?,
            Routing::DeepSeek {
                sigmoid,
                groups,
                top_groups,
                renormalize,
                scale,
            } => self.gpu.launch(
                self.kernels.moe_route_grouped,
                [batch, 1],
                &[
                    Arg::Ptr(moe.scores),
                    Arg::Int(count),
                    Arg::Int(top_k),
                    Arg::Int(renormalize as usize),
                    Arg::Int(sigmoid as usize),
                    Arg::Int(groups),
                    Arg::Int(top_groups),
                    Arg::Float(scale),
                    Arg::Ptr(experts.correction),
                    Arg::Ptr(moe.topk_ids),
                    Arg::Ptr(moe.topk_weights),
                ],
            )?,
        }
        self.gpu.launch_blocks(
            self.kernels.moe_sort,
            [1, 1],
            16 * 32,
            &[
                Arg::Ptr(moe.topk_ids),
                Arg::Int(batch),
                Arg::Int(top_k),
                Arg::Int(held.len()),
                Arg::Ptr(moe.sorted_rows),
                Arg::Ptr(moe.slot_of),
                Arg::Ptr(moe.group_expert),
                Arg::Ptr(moe.num_groups),
                Arg::Int(held.start),
            ],
        )?;
        // Launched for as many slots as there could be; the kernels stop at the real number.
        let slots = moe_slots(batch, top_k, held.len());
        self.gpu.launch_blocks(
            self.kernels.moe_gather,
            [slots, 1],
            128,
            &[
                Arg::Ptr(self.xb),
                Arg::Int(dim / TILE),
                Arg::Ptr(moe.sorted_rows),
                Arg::Ptr(moe.num_groups),
                Arg::Ptr(moe.x),
            ],
        )?;
        self.moe_matmul(experts.gate_up, 2 * hidden, dim, slots, moe.x, moe.gate_up)?;
        let common = [
            Arg::Ptr(moe.gate_up),
            Arg::Ptr(moe.gated),
            Arg::Int(hidden),
            Arg::Int(hidden / TILE),
            Arg::Ptr(moe.num_groups),
        ];
        let grid = [slots, hidden.div_ceil(SWIGLU_COLUMNS)];
        match (spec.glu, self.architecture.activation) {
            (Some(glu), _) => {
                let mut args = common.to_vec();
                args.extend([
                    Arg::Ptr(experts.gate_up_bias),
                    Arg::Ptr(moe.group_expert),
                    Arg::Float(glu.alpha),
                    Arg::Float(glu.limit),
                ]);
                self.gpu.launch(self.kernels.moe_clamped_glu, grid, &args)?;
            }
            (None, Activation::Silu) => self.gpu.launch(self.kernels.moe_swiglu, grid, &common)?,
            (None, Activation::Gelu) => self.gpu.launch(self.kernels.moe_geglu, grid, &common)?,
        }
        self.moe_matmul(experts.down, dim, hidden, slots, moe.gated, moe.down)?;
        match &self.ep {
            Some(ep) => self.combine_across(ep, batch, top_k)?,
            None => self.combine_here(experts, batch, top_k)?,
        }
        self.shared_expert(experts, batch)
    }

    /// Queue adding each row's experts' results up, in order of expert, and that to `x`.
    fn combine_here(&self, experts: &Experts, batch: usize, top_k: usize) -> Result<()> {
        let moe = self
            .moe
            .as_ref()
            .expect("allocated for a mixture of experts");
        let dim = self.dim;
        self.gpu.launch_blocks(
            self.kernels.moe_combine,
            [batch, dim.div_ceil(ROW_THREADS)],
            ROW_THREADS,
            &[
                Arg::Ptr(moe.down),
                Arg::Int(dim),
                Arg::Ptr(moe.slot_of),
                Arg::Ptr(moe.topk_weights),
                Arg::Int(top_k),
                Arg::Ptr(self.x),
                Arg::Ptr(moe.topk_ids),
                Arg::Ptr(experts.down_bias),
            ],
        )
    }

    /// As [`combine_here`](Self::combine_here) with the experts split across GPUs: add this
    /// GPU's experts' results to the GPU before's sums, pass the sums on, and add the last
    /// GPU's total to `x` (see [`EpLink`]).
    fn combine_across(&self, ep: &EpLink, batch: usize, top_k: usize) -> Result<()> {
        let moe = self
            .moe
            .as_ref()
            .expect("allocated for a mixture of experts");
        let dim = self.dim;
        let grid_y = dim.div_ceil(EP_THREADS);
        self.gpu.launch_blocks(
            ep.combine,
            [batch, grid_y],
            EP_THREADS,
            &[
                Arg::Ptr(moe.down),
                Arg::Ptr(moe.slot_of),
                Arg::Ptr(moe.topk_weights),
                Arg::Ptr(ep.prev),
                Arg::Ptr(ep.partial),
                Arg::Ptr(self.x),
                Arg::Ptr(ep.seq),
                Arg::Ptr(ep.flags.offset(ep.rank.saturating_sub(1))),
                Arg::Int(dim),
                Arg::Int(top_k),
                Arg::Int(grid_y),
            ],
        )?;
        let count = batch * dim;
        self.gpu.launch_blocks(
            ep.push,
            [count.div_ceil(EP_THREADS), 1],
            EP_THREADS,
            &[
                Arg::Ptr(ep.partial),
                Arg::Ptr(ep.targets),
                Arg::Int(ep.n_targets),
                Arg::Int(count),
            ],
        )?;
        self.gpu.launch_blocks(
            ep.signal,
            [1, 1],
            32,
            &[
                Arg::Ptr(ep.seq),
                Arg::Ptr(ep.target_flags),
                Arg::Int(ep.n_targets),
                Arg::Int(ep.rank),
            ],
        )?;
        if ep.rank + 1 == ep.size {
            return Ok(());
        }
        self.gpu.launch_blocks(
            ep.add,
            [batch, 1],
            32,
            &[
                Arg::Ptr(self.x),
                Arg::Ptr(ep.total),
                Arg::Ptr(ep.seq),
                Arg::Ptr(ep.flags.offset(ep.size - 1)),
                Arg::Int(dim),
            ],
        )
    }

    /// Queue the expert every row goes through, if the mixture has one, adding its result to `x`.
    fn shared_expert(&self, experts: &Experts, batch: usize) -> Result<()> {
        let moe = self
            .moe
            .as_ref()
            .expect("allocated for a mixture of experts");
        let spec = self
            .architecture
            .experts
            .expect("a sparse layer has experts");
        let dim = self.dim;
        let Some(shared) = &experts.shared else {
            return Ok(());
        };
        // Every row goes through the shared expert as well, as through a dense MLP.
        let hidden = spec.shared_hidden.expect("a shared expert has a width");
        self.matmul(&shared.gate_up, self.xb, batch, self.gate_up, false)?;
        let gated = match self.architecture.activation {
            Activation::Silu => self.kernels.swiglu_bf16,
            Activation::Gelu => self.kernels.geglu_bf16,
        };
        self.gpu.launch(
            gated,
            [batch, hidden.div_ceil(SWIGLU_COLUMNS)],
            &[
                Arg::Ptr(self.gate_up),
                Arg::Ptr(self.gated),
                Arg::Int(hidden),
                Arg::Int(hidden / TILE),
            ],
        )?;
        let Some(gate) = &shared.gate else {
            return self.matmul(&shared.down, self.gated, batch, self.x, true);
        };
        // Scaled by its own gate's sigmoid (Qwen2 MoE).
        self.matmul(gate, self.xb, batch, moe.shared_gate, false)?;
        self.matmul(&shared.down, self.gated, batch, self.added, false)?;
        self.gpu.launch(
            self.kernels.add_gated,
            [batch, 1],
            &[
                Arg::Ptr(self.added),
                Arg::Ptr(moe.shared_gate),
                Arg::Int(dim),
                Arg::Ptr(self.x),
            ],
        )
    }

    /// Queue `out = W_e x` for each 16-row group of `x` and its expert `e`, with each expert's
    /// `[m, cols]` weights one after another from `w`.
    fn moe_matmul(
        &self,
        w: ExpertWeights,
        m: usize,
        cols: usize,
        slots: usize,
        x: Pointer,
        out: Pointer,
    ) -> Result<()> {
        let moe = self
            .moe
            .as_ref()
            .expect("allocated for a mixture of experts");
        let groups = slots / TILE;
        if w.scales != Pointer::NULL {
            let (kernel, tx) = match groups {
                1 => (self.kernels.moe_matmul_fp4_1, 1),
                2 => (self.kernels.moe_matmul_fp4_2, 2),
                _ => (self.kernels.moe_matmul_fp4_4, 4),
            };
            return self.gpu.launch_blocks(
                kernel,
                [groups.div_ceil(tx), m.div_ceil(TILE * WARPS_ACROSS)],
                32 * WARPS_ACROSS * tx,
                &[
                    Arg::Ptr(w.data),
                    Arg::Int(m * cols / 8),
                    Arg::Ptr(w.scales),
                    Arg::Int(m * cols / 32),
                    Arg::Ptr(moe.group_expert),
                    Arg::Ptr(moe.num_groups),
                    Arg::Int(m),
                    Arg::Int(cols / TILE),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                ],
            );
        }
        let w = w.data;
        // Fewer groups per block when there are few, to give the GPU enough blocks (the variants
        // add up in the same order). On an H100, DeepSeek-V2-Lite at one request: 1 group per
        // block for its 6 is faster than 4.
        let per_block: usize = std::env::var("TINYLLM_MOE_TX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(match groups {
                ..=16 => 1,
                17..=64 => 2,
                _ => 4,
            });
        let (kernel, tx) = match per_block {
            1 => (self.kernels.moe_matmul_1, 1),
            2 => (self.kernels.moe_matmul_2, 2),
            _ => (self.kernels.moe_matmul_4, 4),
        };
        self.gpu.launch_blocks(
            kernel,
            [groups.div_ceil(tx), m.div_ceil(TILE * WARPS_ACROSS)],
            32 * WARPS_ACROSS * tx,
            &[
                Arg::Ptr(w),
                Arg::Int(m * cols),
                Arg::Ptr(moe.group_expert),
                Arg::Ptr(moe.num_groups),
                Arg::Int(m),
                Arg::Int(cols / TILE),
                Arg::Ptr(x),
                Arg::Ptr(out),
            ],
        )
    }

    /// Queue the normalization of a whole token's queries, and keys, as OLMoE does: the same
    /// kernel as for heads, treating each as one big head.
    fn full_qk_norms(&self, q_weight: Pointer, k_weight: Pointer, batch: usize) -> Result<()> {
        let (q_dim, kv_dim) = (
            self.n_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
        );
        let stride = q_dim + 2 * kv_dim;
        for (offset, n_q, n_k, len) in [(0, 1, 0, q_dim), (q_dim, 0, 1, kv_dim)] {
            self.gpu.launch(
                self.kernels.head_norm,
                [batch, 1],
                &[
                    Arg::Ptr(self.qkv.offset(offset)),
                    Arg::Int(stride),
                    Arg::Int(n_q),
                    Arg::Int(n_k),
                    Arg::Int(len),
                    Arg::Ptr(q_weight),
                    Arg::Ptr(k_weight),
                    Arg::Float(self.eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Queue the normalization of each head of the queries and keys.
    fn head_norms(&self, q_weight: Pointer, k_weight: Pointer, batch: usize) -> Result<()> {
        let head_dim = self.head_dim;
        self.gpu.launch(
            self.kernels.head_norm,
            [batch * (self.n_heads + self.n_kv_heads), 1],
            &[
                Arg::Ptr(self.qkv),
                Arg::Int(self.n_heads * head_dim + 2 * self.n_kv_heads * head_dim),
                Arg::Int(self.n_heads),
                Arg::Int(self.n_kv_heads),
                Arg::Int(head_dim),
                Arg::Ptr(q_weight),
                Arg::Ptr(k_weight),
                Arg::Float(self.eps),
            ],
        )
    }

    fn rmsnorm(
        &self,
        x: Pointer,
        out: Pointer,
        weight: Pointer,
        rows: usize,
        select: Pointer,
    ) -> Result<()> {
        let args = [
            Arg::Ptr(x),
            Arg::Ptr(out),
            Arg::Ptr(weight),
            Arg::Int(self.dim),
            Arg::Float(self.eps),
            Arg::Ptr(select),
            Arg::Int(self.dim.div_ceil(TILE)),
            Arg::Int(self.dim),
        ];
        match self.precision {
            Precision::Bf16 => {
                self.gpu
                    .launch_blocks(self.kernels.rmsnorm_bf16, [rows, 1], ROW_THREADS, &args)
            }
            Precision::F32 => self.gpu.launch(self.kernels.rmsnorm, [rows, 1], &args[..6]),
        }
    }

    /// Work out and queue the uploads that describe this batch.
    /// Returns pointers to the arrays inside the step buffer.
    /// Plan the attention kernel's launches for this step's rows and send the plans. Each launch's
    /// arrays have room for its rows' worst case, so with one launch they are at the same place
    /// for a given number of rows, as recorded steps need.
    fn upload_flash_plan(&mut self, rows: &[Row]) -> Result<()> {
        let Some(flash) = &mut self.flash else {
            return Ok(());
        };
        let slots: Vec<&[u32]> = rows.iter().map(|row| row.slots).collect();
        let plans = paged::attention_launches(
            &slots,
            flash.group,
            FLASH_TILE_Q,
            flash_chunk(),
            TILE,
            FLASH_SCRATCH_ROWS,
        );
        // Room for the per-block arrays and the page list: what this step needs, rounded up to a
        // power of two that only grows, so a recorded step finds them in the same places.
        let need = plans
            .iter()
            .map(|p| p.request_indices.len().max(p.table.kv_indices.len()))
            .max()
            .unwrap_or(0);
        let mut moved = false;
        if need > flash.room {
            flash.room = need.next_power_of_two().max(256);
            moved = true;
        }
        let room = flash.room;
        let mut data: Vec<u32> = Vec::new();
        let mut regions = Vec::new();
        for plan in &plans {
            let n = plan.rows;
            let mut put = |values: &[i32], room: usize| {
                let at = data.len();
                data.extend(values.iter().map(|&v| v as u32));
                data.resize(at + room, 0);
                at
            };
            let num_ctas = put(&[plan.request_indices.len() as i32], 1);
            let qo_indptr = put(&plan.qo_indptr, n + 1);
            let kv_indptr = put(&plan.table.kv_indptr, n + 1);
            let kv_last_page_len = put(&plan.table.kv_last_page_len, n);
            let o_indptr = put(&plan.o_indptr, n + 1);
            let merge_start = put(&plan.merge_start, n);
            let merge_count = put(&plan.merge_count, n);
            let request_indices = put(&plan.request_indices, room);
            let qo_tile_indices = put(&plan.qo_tile_indices, room);
            let kv_tile_indices = put(&plan.kv_tile_indices, room);
            let kv_indices = put(&plan.table.kv_indices, room);
            let blocks = flash_blocks(
                self.gpu.multiprocessors(),
                rows.len(),
                plan.request_indices.len(),
            );
            regions.push((
                plan.first_row,
                n,
                blocks,
                [
                    num_ctas,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_len,
                    request_indices,
                    qo_tile_indices,
                    kv_tile_indices,
                    o_indptr,
                    merge_start,
                    merge_count,
                ],
            ));
        }
        if flash.plan.reserve(&self.gpu, data.len())? || moved {
            // Recorded kernels hold on to the old addresses.
            for (_, graph) in self.graphs.drain() {
                self.gpu.destroy_graph(graph)?;
            }
        }
        self.gpu.write(flash.plan.data, &data)?;
        let base = flash.plan.data;
        flash.launches = regions
            .into_iter()
            .map(|(first_row, rows, blocks, at)| {
                let p = |i: usize| base.offset(at[i]);
                FlashLaunch {
                    first_row,
                    rows,
                    blocks,
                    num_ctas: p(0),
                    qo_indptr: p(1),
                    kv_indptr: p(2),
                    kv_indices: p(3),
                    kv_last_page_len: p(4),
                    request_indices: p(5),
                    qo_tile_indices: p(6),
                    kv_tile_indices: p(7),
                    o_indptr: p(8),
                    merge_start: p(9),
                    merge_count: p(10),
                }
            })
            .collect();
        Ok(())
    }

    /// Queue attention through cute-flashinfer's kernel: queries to bfloat16, then each
    /// launch's partial states and their merge into `attn_out`.
    fn flash_attention(&self, flash: &Flash, layer: &Layer, batch: usize) -> Result<()> {
        let head_dim = self.head_dim;
        let q_dim = self.n_heads * head_dim;
        let stride = q_dim + 2 * self.n_kv_heads * head_dim;
        let scale = self.architecture.attention_scale;
        // `rope_store_bf16` wrote the queries, unless the weights aren't 16-bit.
        if self.precision != Precision::Bf16 {
            self.gpu.launch_blocks(
                self.kernels.queries_bf16,
                [batch, 1],
                128,
                &[
                    Arg::Ptr(self.qkv),
                    Arg::Int(stride),
                    Arg::Ptr(flash.queries),
                    Arg::Int(q_dim),
                ],
            )?;
        }
        for launch in &flash.launches {
            self.gpu.launch_full(
                flash.kernel,
                [launch.blocks, self.n_kv_heads, 1],
                flash.block,
                0,
                &[
                    Arg::Ptr(flash.queries),
                    Arg::Ptr(layer.k_pool),
                    Arg::Ptr(layer.v_pool),
                    Arg::Ptr(launch.qo_indptr),
                    Arg::Ptr(launch.kv_indptr),
                    Arg::Ptr(launch.kv_indices),
                    Arg::Ptr(launch.kv_last_page_len),
                    Arg::Ptr(launch.request_indices),
                    Arg::Ptr(launch.qo_tile_indices),
                    Arg::Ptr(launch.kv_tile_indices),
                    Arg::Ptr(launch.o_indptr),
                    Arg::Ptr(self.attn_out),
                    Arg::Ptr(flash.lse),
                    Arg::Ptr(flash.tmp_o),
                    Arg::Ptr(flash.tmp_lse),
                    Arg::Ptr(launch.merge_start),
                    Arg::Int(self.n_kv_heads),
                    Arg::Float(scale * std::f32::consts::LOG2_E),
                    Arg::Int(flash_chunk()),
                    Arg::Float(scale),
                    Arg::Int(u32::MAX as usize),
                    Arg::Ptr(Pointer::NULL),
                    Arg::Ptr(Pointer::NULL),
                    Arg::Ptr(Pointer::NULL),
                    Arg::Float(1.0),
                    Arg::Ptr(launch.num_ctas),
                ],
            )?;
            self.gpu.launch_blocks(
                self.kernels.merge_chunks,
                [launch.rows, self.n_heads],
                head_dim,
                &[
                    Arg::Ptr(flash.tmp_o),
                    Arg::Ptr(flash.tmp_lse),
                    Arg::Ptr(launch.merge_start),
                    Arg::Ptr(launch.merge_count),
                    Arg::Int(launch.first_row),
                    Arg::Int(self.n_heads),
                    Arg::Int(head_dim),
                    Arg::Ptr(self.attn_out),
                    Arg::Int(q_dim.div_ceil(TILE)),
                ],
            )?;
        }
        Ok(())
    }

    /// Upload the MLA kernel's plans for this step (see `paged::mla_launches`).
    fn upload_mla_plan(&mut self, rows: &[Row]) -> Result<()> {
        let Some(mla) = &mut self.mla else {
            return Ok(());
        };
        let slots: Vec<&[u32]> = rows.iter().map(|row| row.slots).collect();
        let plans = paged::mla_launches(
            &slots,
            self.n_heads,
            MLA_TILE_Q,
            mla_chunk(),
            TILE,
            MLA_SCRATCH_ROWS,
            mla.clusters,
        );
        // Fixed-size arrays first, so a launch's places depend only on its rows.
        let (mut data, mut pages): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
        let mut regions = Vec::new();
        // The kernel reads each work item (8 words) with 16-byte loads.
        let aligned = |n: usize| n.next_multiple_of(8);
        for plan in &plans {
            data.resize(aligned(data.len()), 0);
            let at = data.len();
            for part in [
                &plan.work_indptr,
                &plan.merge_start,
                &plan.merge_count,
                &plan.merge_stride,
            ] {
                data.extend(part.iter().map(|&v| v as u32));
            }
            data.resize(aligned(data.len()), 0);
            data.extend(plan.work.iter().map(|&v| v as u32));
            let page_at = pages.len();
            pages.extend(plan.kv_indices.iter().map(|&v| v as u32));
            regions.push((plan.first_row, plan.rows, at, page_at));
        }
        let grown = mla.plan.reserve(&self.gpu, data.len())?;
        let grown = mla.pages.reserve(&self.gpu, pages.len().max(1))? || grown;
        if grown {
            // Recorded kernels hold on to the old addresses.
            for (_, graph) in self.graphs.drain() {
                self.gpu.destroy_graph(graph)?;
            }
        }
        self.gpu.write(mla.plan.data, &data)?;
        if !pages.is_empty() {
            self.gpu.write(mla.pages.data, &pages)?;
        }
        let (base, page_base, clusters, heads) =
            (mla.plan.data, mla.pages.data, mla.clusters, self.n_heads);
        mla.launches = regions
            .into_iter()
            .map(|(first_row, rows, at, page_at)| {
                let merge = rows * heads;
                let at = |i: usize| base.offset(at + i);
                MlaLaunch {
                    first_row,
                    rows,
                    work_indptr: at(0),
                    merge_start: at(clusters + 1),
                    merge_count: at(clusters + 1 + merge),
                    merge_stride: at(clusters + 1 + 2 * merge),
                    work: at((clusters + 1 + 3 * merge).next_multiple_of(8)),
                    kv_indices: page_base.offset(page_at),
                }
            })
            .collect();
        Ok(())
    }

    fn upload_step(&mut self, rows: &[Row]) -> Result<StepPointers> {
        self.upload_flash_plan(rows)?;
        self.upload_mla_plan(rows)?;
        let batch = rows.len();
        let half = self.rope_half;
        let prefill_kernel = self.prefill_kernel();
        let step = &mut self.step;
        step.tokens.clear();
        step.write_slots.clear();
        step.row_offset.clear();
        step.row_len.clear();
        step.adapters.clear();
        step.team_size.clear();
        step.block_rows.clear();
        step.scratch_offset.clear();
        step.logit_rows.clear();
        step.slot_lists.clear();
        step.gaps.clear();
        step.limits.clear();
        step.temperatures.clear();
        step.keys.clear();
        step.hidden.clear();
        step.override_rows.clear();
        step.overrides.clear();
        step.deepstack_rows.clear();
        step.deepstack.clear();
        step.deepstack_layers = 0;
        let tables = self.architecture.rope_tables.len();
        step.cos.resize(tables * batch * half, 0.0);
        step.sin.resize(tables * batch * half, 0.0);

        let mut scratch_total = 0usize;
        let mut r = 0;
        while r < batch {
            // Rows from one sequence are next to each other and share a list of slots: the
            // longest one, belonging to its last row in this batch.
            let start = rows[r].slots.as_ptr();
            let group = rows[r..]
                .iter()
                .take_while(|row| row.slots.as_ptr() == start)
                .count();
            let offset = step.slot_lists.len() as u32;
            let visible = rows[r + group - 1].slots;
            match self.precision {
                Precision::F32 => step.slot_lists.extend_from_slice(visible),
                // In pages, slot `p % 16` of a page holds token `p`, so a list of pages will do.
                Precision::Bf16 => step
                    .slot_lists
                    .extend(visible.iter().step_by(TILE).map(|&slot| slot / TILE as u32)),
            }
            // Query heads that share a key/value head: all of them, with latent attention.
            let heads_per_kv = match self.architecture.latent {
                Some(_) => self.n_heads,
                None => self.n_heads / self.n_kv_heads,
            };
            let team = (TILE / heads_per_kv).max(1);
            for (i, row) in rows[r..r + group].iter().enumerate() {
                let index = r + i;
                // A prompt's rows go to the prompt kernel, which gives the same results but reads
                // each page once for several teams.
                let prefill = prefill_kernel.is_some() && group >= 2 * team;
                let block = team * PREFILL_TILES;
                step.team_size.push(match (prefill, i % team) {
                    (false, 0) => team.min(group - i) as u32,
                    _ => 0,
                });
                step.block_rows.push(match (prefill, i % block) {
                    (true, 0) => block.min(group - i) as u32,
                    _ => 0,
                });
                match row.embedding {
                    // An image's token: its embedding goes in place of the embedding table's.
                    Some(embedding) => {
                        assert!(
                            embedding.len().is_multiple_of(self.dim),
                            "an embedding of the wrong size"
                        );
                        step.tokens.push(u32::MAX);
                        step.override_rows.push(index as u32);
                        step.overrides.extend_from_slice(&embedding[..self.dim]);
                        // Anything after the embedding is DeepStack features.
                        let layers = embedding.len() / self.dim - 1;
                        if layers > 0 {
                            assert!(
                                step.deepstack_layers == 0 || step.deepstack_layers == layers,
                                "image tokens with different numbers of DeepStack features"
                            );
                            step.deepstack_layers = layers;
                            step.deepstack_rows.push(index as u32);
                            step.deepstack.extend_from_slice(&embedding[self.dim..]);
                        }
                    }
                    None => {
                        let token = row.token as usize;
                        assert!(
                            token < self.vocab_size,
                            "token id {token} is outside the vocabulary"
                        );
                        step.tokens.push(row.token);
                    }
                }
                step.write_slots
                    .push(*row.slots.last().expect("a row needs a KV slot"));
                step.row_offset.push(offset);
                step.row_len.push(row.slots.len() as u32);
                step.adapters.push(crate::lora::adapter_slot(
                    &self.adapter_numbers,
                    row.adapter,
                ));
                step.scratch_offset.push(scratch_total as u32);
                scratch_total += row.slots.len() * self.n_heads;
                if row.want_logits {
                    step.logit_rows.push(index as u32);
                    let (gap, limit, temperature, key) = match row.sampling {
                        LogitUse::Candidates { gap, limit } => (gap, limit as u32, -1.0, 0),
                        LogitUse::Draw { temperature, key } => (-1.0, 0, temperature, key),
                        LogitUse::All | LogitUse::Hidden => (-1.0, 0, -1.0, 0),
                    };
                    step.hidden.push(row.sampling == LogitUse::Hidden);
                    step.gaps.push(gap);
                    step.limits.push(limit);
                    step.temperatures.push(temperature);
                    step.keys.push(key as u32);
                    step.keys.push((key >> 32) as u32);
                }
                let positions = rope_positions(row, self.architecture.mrope, half);
                for (table, frequencies) in self.architecture.rope_tables.iter().enumerate() {
                    let scale = self.architecture.rope_scales[table];
                    let start = (table * batch + index) * half;
                    for (j, &freq) in frequencies.iter().enumerate() {
                        let angle = positions[j] * freq;
                        step.cos[start + j] = angle.cos() * scale;
                        step.sin[start + j] = angle.sin() * scale;
                    }
                }
            }
            r += group;
        }

        // Everything's waited for at the end of each step, so buffers can be replaced here.
        let mut moved = self
            .slot_list_buffer
            .reserve(&self.gpu, step.slot_lists.len())?;
        if self.precision == Precision::F32 {
            moved |= self.scratch.reserve(&self.gpu, scratch_total)?;
        }
        if moved {
            // Recorded kernels hold on to the old addresses.
            for (_, graph) in self.graphs.drain() {
                self.gpu.destroy_graph(graph)?;
            }
        }

        // Put the arrays side by side and send them in one go.
        let bits =
            |values: &[f32], into: &mut Vec<u32>| into.extend(values.iter().map(|v| v.to_bits()));
        let combined = &mut step.combined;
        combined.clear();
        let mark = |combined: &Vec<u32>| self.step_buffer.offset(combined.len());
        let tokens = mark(combined);
        combined.extend_from_slice(&step.tokens);
        let write_slots = mark(combined);
        combined.extend_from_slice(&step.write_slots);
        let row_offset = mark(combined);
        combined.extend_from_slice(&step.row_offset);
        let row_len = mark(combined);
        combined.extend_from_slice(&step.row_len);
        let adapters = mark(combined);
        combined.extend_from_slice(&step.adapters);
        let team_size = mark(combined);
        combined.extend_from_slice(&step.team_size);
        let block_rows = mark(combined);
        combined.extend_from_slice(&step.block_rows);
        let scratch_offset = mark(combined);
        combined.extend_from_slice(&step.scratch_offset);
        let logit_rows = mark(combined);
        combined.extend_from_slice(&step.logit_rows);
        // Always the same room for this list, so that for a given batch size every array is at
        // the same address from one step to the next and recorded kernels stay valid.
        combined.resize(combined.len() + batch - step.logit_rows.len(), 0);
        let cos = mark(combined);
        bits(&step.cos, combined);
        let sin = mark(combined);
        bits(&step.sin, combined);
        // These only depend on which rows want logits, and aren't used by recorded kernels.
        let gaps = mark(combined);
        bits(&step.gaps, combined);
        let limits = mark(combined);
        combined.extend_from_slice(&step.limits);
        let temperatures = mark(combined);
        bits(&step.temperatures, combined);
        let keys = mark(combined);
        combined.extend_from_slice(&step.keys);

        self.gpu.write(self.step_buffer, combined)?;
        self.gpu
            .write(self.slot_list_buffer.data, &step.slot_lists)?;
        Ok(StepPointers {
            tokens,
            write_slots,
            row_offset,
            row_len,
            adapters,
            any_adapter: step.adapters.iter().any(|&a| a != 0),
            team_size,
            block_rows,
            scratch_offset,
            logit_rows,
            cos,
            sin,
            gaps,
            limits,
            temperatures,
            keys,
            n_logits: step.logit_rows.len(),
        })
    }

    /// Queue everything up to the last layer's output.
    fn launch_layers(&self, batch: usize, step: &StepPointers) -> Result<()> {
        let dim = self.dim;
        let embed_args = [
            Arg::Ptr(self.embeddings),
            Arg::Ptr(step.tokens),
            Arg::Ptr(self.x),
            Arg::Int(dim),
            Arg::Int(dim.div_ceil(TILE)),
            Arg::Float(self.embedding_scale),
        ];
        match self.precision {
            Precision::Bf16 => self.gpu.launch_blocks(
                self.kernels.embed_bf16,
                [batch, 1],
                ROW_THREADS,
                &embed_args,
            )?,
            Precision::F32 => self.gpu.launch(
                self.kernels.embed,
                [batch, 1],
                &[
                    Arg::Ptr(self.embeddings),
                    Arg::Ptr(step.tokens),
                    Arg::Ptr(self.x),
                    Arg::Int(dim),
                    Arg::Float(self.embedding_scale),
                ],
            )?,
        }
        let (gated_bf16, gated) = match self.architecture.activation {
            Activation::Silu => (self.kernels.swiglu_bf16, self.kernels.swiglu),
            Activation::Gelu => (self.kernels.geglu_bf16, self.kernels.geglu),
        };
        if let Some(eagle) = &self.eagle {
            self.eagle_input(eagle, batch)?;
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // Attention block: mix in information from earlier tokens.
            match &self.eagle {
                Some(eagle) => self.matmul(&layer.qkv, eagle.wide, batch, self.qkv, false)?,
                None => {
                    self.rmsnorm(self.x, self.xb, layer.attn_norm, batch, Pointer::NULL)?;
                    self.matmul(&layer.qkv, self.xb, batch, self.qkv, false)?;
                }
            }
            if let Some(latent) = &layer.latent {
                self.latent_attention(layer, latent, batch, step)?;
            } else {
                self.lora(l, 0, self.xb, batch, self.qkv, step)?;
                if let Some((q_weight, k_weight)) = layer.head_norms {
                    match self.architecture.full_qk_norms {
                        true => self.full_qk_norms(q_weight, k_weight, batch)?,
                        false if self.fused_head_norms(layer).is_some() => {}
                        false => self.head_norms(q_weight, k_weight, batch)?,
                    }
                }
                self.rope_and_store(layer, batch, step)?;
                self.attention(layer, batch, step)?;
            }
            self.add_block_output(
                &layer.o_proj,
                self.attn_out,
                batch,
                layer.norm_after_attn,
                Some((l, 1)),
                step,
            )?;

            // MLP block: process each token on its own.
            self.rmsnorm(self.x, self.xb, layer.mlp_norm, batch, Pointer::NULL)?;
            let (gate_up, down) = match &layer.feed_forward {
                FeedForward::Dense { gate_up, down } => (gate_up, down),
                FeedForward::Sparse(experts) => {
                    self.experts(experts, batch)?;
                    self.add_deepstack(l)?;
                    self.keep_features(l, batch)?;
                    continue;
                }
            };
            self.matmul(gate_up, self.xb, batch, self.gate_up, false)?;
            self.lora(l, 2, self.xb, batch, self.gate_up, step)?;
            let swiglu_args = [
                Arg::Ptr(self.gate_up),
                Arg::Ptr(self.gated),
                Arg::Int(self.hidden_dim),
                Arg::Int(self.hidden_dim.div_ceil(TILE)),
            ];
            match self.precision {
                Precision::Bf16 => self.gpu.launch(
                    gated_bf16,
                    [batch, self.hidden_dim.div_ceil(SWIGLU_COLUMNS)],
                    &swiglu_args,
                )?,
                Precision::F32 => self.gpu.launch(gated, [batch, 1], &swiglu_args[..3])?,
            }
            self.add_block_output(
                down,
                self.gated,
                batch,
                layer.norm_after_mlp,
                Some((l, 3)),
                step,
            )?;
            self.add_deepstack(l)?;
            self.keep_features(l, batch)?;
        }
        Ok(())
    }

    /// Queue adding Qwen3-VL's DeepStack features for layer `l` to the rows of an image, if this
    /// step has any.
    fn add_deepstack(&self, l: usize) -> Result<()> {
        let layers = self.step.deepstack_layers;
        if l >= layers {
            return Ok(());
        }
        self.gpu.launch(
            self.kernels.add_rows_at,
            [self.step.deepstack_rows.len(), 1],
            &[
                Arg::Ptr(self.deepstack_values.data.offset(l * self.dim)),
                Arg::Int(layers * self.dim),
                Arg::Ptr(self.deepstack_rows.data),
                Arg::Ptr(self.x),
                Arg::Int(self.dim),
            ],
        )
    }

    /// Queue keeping the residual stream after layer `l`, if it's one of those asked for.
    fn keep_features(&self, l: usize, batch: usize) -> Result<()> {
        let Some(k) = self.capture.iter().position(|&c| c == l) else {
            return Ok(());
        };
        self.gpu.launch(
            self.kernels.copy_rows,
            [batch, 1],
            &[
                Arg::Ptr(self.x),
                Arg::Int(self.dim),
                Arg::Ptr(self.features_device),
                Arg::Int(self.capture.len() * self.dim),
                Arg::Int(k * self.dim),
            ],
        )
    }

    /// Queue an EAGLE head's start (see [`EagleParts`]): with each row's embedding in `x`,
    /// normalize it into the left half of `wide`, then make the hidden state the residual
    /// stream (through `fc`, if it's the model's features) and normalize it into the right half.
    fn eagle_input(&self, eagle: &EagleParts, batch: usize) -> Result<()> {
        let dim = self.dim;
        let norm = |x: Pointer, out: Pointer, weight: Pointer| {
            self.gpu.launch(
                self.kernels.rmsnorm_bf16,
                [batch, 1],
                &[
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    Arg::Ptr(weight),
                    Arg::Int(dim),
                    Arg::Float(self.eps),
                    Arg::Ptr(Pointer::NULL),
                    Arg::Int(2 * dim / TILE),
                    Arg::Int(dim),
                ],
            )
        };
        norm(self.x, eagle.wide, self.layers[0].attn_norm)?;
        if eagle.width == 3 * dim {
            self.gpu.launch(
                self.kernels.tiles_bf16,
                [batch, 1],
                &[
                    Arg::Ptr(eagle.hidden_in),
                    Arg::Int(3 * dim),
                    Arg::Ptr(eagle.hidden_tiles),
                    Arg::Int(3 * dim / TILE),
                ],
            )?;
            self.matmul(&eagle.fc, eagle.hidden_tiles, batch, self.x, false)?;
        } else {
            self.gpu.launch(
                self.kernels.copy_rows,
                [batch, 1],
                &[
                    Arg::Ptr(eagle.hidden_in),
                    Arg::Int(dim),
                    Arg::Ptr(self.x),
                    Arg::Int(dim),
                    Arg::Int(0),
                ],
            )?;
        }
        // Column `dim` of a tile-layout row starts `dim / 16` whole tiles in.
        norm(
            self.x,
            eagle.wide.offset(dim / TILE * TILE * TILE / 2),
            eagle.hidden_norm,
        )
    }

    /// Record the kernels of one forward pass for this batch size.
    fn record_graph(&self, batch: usize, step: &StepPointers) -> Result<Graph> {
        self.gpu.begin_recording()?;
        let launched = self.launch_layers(batch, step);
        let graph = self.gpu.end_recording();
        launched?;
        graph
    }

    fn try_forward(&mut self, rows: &[Row]) -> Result<()> {
        // Another backend (a draft model's) may have made its own context current.
        self.gpu.attach()?;
        let batch = rows.len();
        assert!(batch <= self.max_batch, "batch larger than the buffers");
        let step = self.upload_step(rows)?;
        self.place_overrides()?;
        let one_launch = self.flash.as_ref().is_none_or(|f| f.launches.len() <= 1)
            && self.mla.as_ref().is_none_or(|m| m.launches.len() <= 1);
        // DeepStack's additions are only for the steps with an image's tokens in them.
        let deepstack = self.step.deepstack_layers > 0;
        if batch <= max_recorded_batch() && one_launch && !deepstack {
            let key = (
                batch,
                step.any_adapter,
                self.eagle.as_ref().is_some_and(|e| e.width == 3 * self.dim),
                self.flash
                    .as_ref()
                    .and_then(|f| f.launches.first())
                    .map_or(0, |l| l.blocks),
            );
            if !self.graphs.contains_key(&key) {
                let graph = self.record_graph(batch, &step)?;
                self.graphs.insert(key, graph);
            }
            self.gpu.launch_graph(&self.graphs[&key])?;
        } else {
            self.launch_layers(batch, &step)?;
        }

        let n_logits = step.n_logits;
        let any_candidates = self.step.gaps.iter().any(|&gap| gap >= 0.0);
        let any_draws = self.step.temperatures.iter().any(|&t| t >= 0.0);
        let any_hidden = self.step.hidden.iter().any(|&hidden| hidden);
        if any_hidden {
            // In 32 bits whatever the precision, for embeddings.
            self.gpu.launch(
                self.kernels.rmsnorm,
                [n_logits, 1],
                &[
                    Arg::Ptr(self.x),
                    Arg::Ptr(self.added),
                    Arg::Ptr(self.norm),
                    Arg::Int(self.dim),
                    Arg::Float(self.eps),
                    Arg::Ptr(step.logit_rows),
                ],
            )?;
            self.hidden.resize(n_logits * self.dim, 0.0);
            self.gpu.read(self.added, &mut self.hidden)?;
        }
        if !self.capture.is_empty() {
            let width = self.capture.len() * self.dim;
            self.features.resize(batch * width, 0.0);
            self.gpu.read(self.features_device, &mut self.features)?;
        }
        if n_logits > 0 {
            self.rmsnorm(self.x, self.xb, self.norm, n_logits, step.logit_rows)?;
            match &self.eagle {
                None => self.matmul(&self.lm_head, self.xb, n_logits, self.logits_device, false)?,
                // An EAGLE head's scores go to their tokens' places in the model's vocabulary.
                Some(eagle) => {
                    self.matmul(&self.lm_head, self.xb, n_logits, eagle.draft_logits, false)?;
                    self.gpu.launch_blocks(
                        self.kernels.scatter_logits,
                        [n_logits, 1],
                        SCAN_THREADS,
                        &[
                            Arg::Ptr(eagle.draft_logits),
                            Arg::Int(eagle.draft_vocab),
                            Arg::Ptr(eagle.targets),
                            Arg::Ptr(self.logits_device),
                            Arg::Int(self.vocab_size),
                        ],
                    )?;
                }
            }
            let (divisor, softcap) = (
                self.architecture.logit_divisor,
                self.architecture.logit_softcap,
            );
            if divisor != 1.0 || softcap != 0.0 {
                self.gpu.launch_blocks(
                    self.kernels.finish_logits,
                    [n_logits, 1],
                    SCAN_THREADS,
                    &[
                        Arg::Ptr(self.logits_device),
                        Arg::Int(self.vocab_size),
                        Arg::Float(divisor),
                        Arg::Float(softcap),
                    ],
                )?;
            }
            if any_candidates {
                top_candidates(
                    &self.gpu,
                    &self.kernels,
                    n_logits,
                    self.logits_device,
                    self.vocab_size,
                    [step.gaps, step.limits],
                    [
                        self.results_device,
                        self.candidate_values_device,
                        self.candidate_ids_device,
                    ],
                    MAX_CANDIDATES,
                    self.candidate_scratch,
                )?;
            }
            if any_draws {
                self.gpu.launch_blocks(
                    self.kernels.draw_tokens,
                    [n_logits, 1],
                    SCAN_THREADS,
                    &[
                        Arg::Ptr(self.logits_device),
                        Arg::Int(self.vocab_size),
                        Arg::Ptr(step.temperatures),
                        Arg::Ptr(step.keys),
                        Arg::Ptr(self.results_device),
                    ],
                )?;
            }
            self.results.resize(n_logits * 2, 0);
            self.gpu.read(self.results_device, &mut self.results)?;
            if any_candidates {
                self.candidate_values.resize(n_logits * MAX_CANDIDATES, 0.0);
                self.candidate_ids.resize(n_logits * MAX_CANDIDATES, 0);
                self.gpu
                    .read(self.candidate_values_device, &mut self.candidate_values)?;
                self.gpu
                    .read(self.candidate_ids_device, &mut self.candidate_ids)?;
            }
        }
        self.gpu.wait()?;
        self.collect_candidates(n_logits)
    }

    /// Turn what came back into one list of `(score, token)`, and fetch all the logits for any
    /// row that wants them or that had too many candidates.
    fn collect_candidates(&mut self, n_logits: usize) -> Result<()> {
        self.candidates.clear();
        self.candidate_start.clear();
        self.candidate_end.clear();
        self.full_rows.clear();
        for row in 0..n_logits {
            if self.step.hidden[row] {
                // No scores wanted.
                self.candidate_start.push(0);
                self.candidate_end.push(0);
                continue;
            }
            if self.step.temperatures[row] >= 0.0 {
                // Already drawn, which leaves just the one candidate.
                self.candidate_start.push(self.candidates.len() as u32);
                self.candidates.push((0.0, self.results[row * 2 + 1]));
                self.candidate_end.push(self.candidates.len() as u32);
                continue;
            }
            let count = self.results[row * 2] as usize;
            if self.step.gaps[row] < 0.0 || count > MAX_CANDIDATES {
                self.candidate_start.push(u32::MAX);
                self.candidate_end.push(self.full_rows.len() as u32);
                self.full_rows.push(row);
                continue;
            }
            self.candidate_start.push(self.candidates.len() as u32);
            let values = &self.candidate_values[row * MAX_CANDIDATES..][..count];
            let ids = &self.candidate_ids[row * MAX_CANDIDATES..][..count];
            self.candidates
                .extend(values.iter().copied().zip(ids.iter().copied()));
            self.candidate_end.push(self.candidates.len() as u32);
        }
        if !self.full_rows.is_empty() {
            let vocab = self.vocab_size;
            self.logits.resize(self.full_rows.len() * vocab, 0.0);
            for (index, &row) in self.full_rows.iter().enumerate() {
                self.gpu.read(
                    self.logits_device.offset(row * vocab),
                    &mut self.logits[index * vocab..(index + 1) * vocab],
                )?;
            }
            self.gpu.wait()?;
        }
        Ok(())
    }
}

/// cute-flashinfer's attention (see `ATTENTION_PTX`) and its buffers.
struct Flash {
    kernel: Kernel,
    /// Threads per block, in three dimensions.
    block: [usize; 3],
    group: usize,
    /// Each row's queries in bfloat16, `[rows, n_heads * head_dim]`.
    queries: Pointer,
    /// Partial states: outputs `[FLASH_SCRATCH_ROWS, n_heads, head_dim]` and their log-sum-exps.
    tmp_o: Pointer,
    tmp_lse: Pointer,
    /// What the kernel writes as the final log-sum-exp; not read.
    lse: Pointer,
    plan: Growing,
    /// Room in the plan for each per-block array and the page list.
    room: usize,
    launches: Vec<FlashLaunch>,
}

/// One launch of the attention kernel in this step: where its plan's arrays are.
struct FlashLaunch {
    first_row: usize,
    rows: usize,
    /// Blocks to launch (see `flash_blocks`).
    blocks: usize,
    num_ctas: Pointer,
    qo_indptr: Pointer,
    kv_indptr: Pointer,
    kv_indices: Pointer,
    kv_last_page_len: Pointer,
    request_indices: Pointer,
    qo_tile_indices: Pointer,
    kv_tile_indices: Pointer,
    o_indptr: Pointer,
    merge_start: Pointer,
    merge_count: Pointer,
}

/// The PTX of cute-flashinfer's attention module `name`, from `ATTENTION_PTX`.
fn attention_module(name: &str) -> Option<&'static str> {
    ptx_module(ATTENTION_PTX, name)
}

/// Module `name` of `ptx`, a file of modules each after a line `// tinyllm module NAME`.
fn ptx_module(ptx: &'static str, name: &str) -> Option<&'static str> {
    let marker = format!("// tinyllm module {name}\n");
    let start = ptx.find(&marker)? + marker.len();
    let end = ptx[start..]
        .find("// tinyllm module ")
        .map_or(ptx.len(), |i| start + i);
    Some(&ptx[start..end])
}

/// cute-flashinfer's MLA kernel (see `MLA_PTX`) and its buffers.
struct Mla {
    kernel: Kernel,
    /// Its dynamic shared memory per block.
    shared_bytes: usize,
    /// Each row's queries in 16-bit floats, `[rows, n_heads, 512]` and `[rows, n_heads, 64]`.
    q_nope: Pointer,
    q_pe: Pointer,
    /// Partial states: outputs `[MLA_SCRATCH_ROWS, 512]` in 16-bit floats, and their base-2
    /// log-sum-exps.
    partial_o: Pointer,
    partial_lse: Pointer,
    /// Blocks in the kernel's grid, each with a list of work.
    clusters: usize,
    /// The launches' plans and their page lists, which start at fixed places in a buffer each,
    /// so that a recorded step finds them for any rows of the same size.
    plan: Growing,
    pages: Growing,
    launches: Vec<MlaLaunch>,
}

/// One launch of the MLA kernel in this step: where its plan's arrays are.
struct MlaLaunch {
    first_row: usize,
    rows: usize,
    work_indptr: Pointer,
    work: Pointer,
    kv_indices: Pointer,
    merge_start: Pointer,
    merge_count: Pointer,
    merge_stride: Pointer,
}

struct StepPointers {
    tokens: Pointer,
    write_slots: Pointer,
    row_offset: Pointer,
    row_len: Pointer,
    adapters: Pointer,
    /// Some row uses a LoRA adapter.
    any_adapter: bool,
    team_size: Pointer,
    block_rows: Pointer,
    scratch_offset: Pointer,
    logit_rows: Pointer,
    cos: Pointer,
    sin: Pointer,
    gaps: Pointer,
    limits: Pointer,
    temperatures: Pointer,
    keys: Pointer,
    n_logits: usize,
}

/// Blocks per multiprocessor a `tinyllm_linear` variant needs to be chosen (`TINYLLM_LINEAR_BLOCKS`
/// to try others).
fn linear_blocks_per_sm() -> f64 {
    static BLOCKS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *BLOCKS.get_or_init(|| {
        std::env::var("TINYLLM_LINEAR_BLOCKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5)
    })
}

/// Blocks of the split kernels are `SPLIT_ROWS` or half as many rows by `SPLIT_COLUMNS` outputs.
const SPLIT_ROWS: usize = 128;
const SPLIT_COLUMNS: usize = 128;

/// The most rows a step may have for the split kernels to multiply it by a `[rows, cols]`
/// matrix: 0 if they never do. They suit long, narrow matrices and steps of up to 128 rows:
/// the 8 ranges' sums they write and read back are `16 * batch / cols` of the weights' bytes,
/// and with few outputs the other kernels have too few blocks to fill the GPU. On an RTX PRO
/// 4000 Blackwell, Qwen2.5-7B: 2,157 -> 2,274 tok/s at 96 requests, 2,692 -> 2,786 at 128.
/// `TINYLLM_LINEAR_SPLIT` is the `cols / batch` they need (0 for never).
fn split_rows(rows: usize, cols: usize) -> usize {
    static RATIO: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let ratio = *RATIO.get_or_init(|| {
        std::env::var("TINYLLM_LINEAR_SPLIT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    });
    match ratio > 0 && rows.is_multiple_of(SPLIT_COLUMNS) && cols.is_multiple_of(2 * TILE) {
        true => (cols / ratio).min(SPLIT_ROWS),
        false => 0,
    }
}

/// The fewest rows a step needs for `tinyllm_linear` (`TINYLLM_LINEAR_MIN` to try others).
fn linear_min() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("TINYLLM_LINEAR_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2 * TILE + 1)
    })
}

/// Whether the smaller `tinyllm_linear` blocks are used (`TINYLLM_LINEAR_SMALL=0` to compare).
fn linear_small() -> bool {
    static SMALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SMALL.get_or_init(|| std::env::var("TINYLLM_LINEAR_SMALL").map_or(true, |v| v != "0"))
}

/// Queue `out = W x`, or `out += W x` if `accumulate`, choosing the kernel for this batch size.
#[allow(clippy::too_many_arguments)]
fn launch_matmul(
    gpu: &Gpu,
    kernels: &Kernels,
    precision: Precision,
    w: &Matrix,
    x: Pointer,
    batch: usize,
    out: Pointer,
    accumulate: bool,
) -> Result<()> {
    // cute-rs's GEMMs, for steps with enough rows to fill the GPU with their 128-row blocks.
    let wanted = match LINEAR_CHOICE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 | 3 => false,
        _ => {
            batch >= LINEAR_ROWS / 2
                && batch.div_ceil(LINEAR_ROWS) * (w.rows / LINEAR_COLUMNS)
                    >= LINEAR_BLOCKS_PER_SM * gpu.multiprocessors()
        }
    };
    let fits = w.rows.is_multiple_of(LINEAR_COLUMNS) && w.cols.is_multiple_of(2 * TILE);
    if w.zeros != Pointer::NULL {
        // With 4-bit weights the GEMM only gains with whole 128-row blocks (on the RTX 2000
        // Ada, Qwen2.5-0.5B-AWQ: 10% faster with 128 or 256 requests, 7% slower with 64).
        let forced = LINEAR_CHOICE.load(std::sync::atomic::Ordering::Relaxed) == 1;
        if wanted && fits && (forced || batch >= LINEAR_ROWS) {
            // It adds up each group of 128 columns and folds it in with its scale as
            // `matmul_q4` does, so a row's results don't depend on which one ran it.
            return gpu.launch_blocks(
                kernels.linear_q4,
                [batch.div_ceil(LINEAR_ROWS), w.rows / LINEAR_COLUMNS],
                128,
                &[
                    Arg::Ptr(w.data),
                    Arg::Ptr(w.scales),
                    Arg::Ptr(w.zeros),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    Arg::Ptr(w.bias),
                    Arg::Int(w.rows),
                    Arg::Int(w.cols),
                    Arg::Int(batch),
                    Arg::Int(accumulate as usize),
                    Arg::Int((w.bias != Pointer::NULL) as usize),
                ],
            );
        }
        let (kernel, groups) = match batch {
            1..=16 => (kernels.matmul_q4_1, 1),
            17..=32 => (kernels.matmul_q4_2, 2),
            _ => (kernels.matmul_q4_4, 4),
        };
        return gpu.launch_blocks(
            kernel,
            [
                batch.div_ceil(TILE * groups),
                w.rows.div_ceil(TILE * WARPS_ACROSS),
            ],
            32 * WARPS_ACROSS * groups,
            &[
                Arg::Ptr(w.data),
                Arg::Ptr(w.scales),
                Arg::Ptr(w.zeros),
                Arg::Int(w.rows),
                Arg::Int(w.cols.div_ceil(TILE)),
                Arg::Ptr(x),
                Arg::Int(batch),
                Arg::Ptr(out),
                Arg::Ptr(w.bias),
                Arg::Int(accumulate as usize),
            ],
        );
    }
    if w.scales != Pointer::NULL {
        let (kernel, groups) = match (batch, w.fp8) {
            (1..=16, false) => (kernels.matmul_i8_1, 1),
            (17..=32, false) => (kernels.matmul_i8_2, 2),
            (_, false) => (kernels.matmul_i8_4, 4),
            (1..=16, true) => (kernels.matmul_f8_1, 1),
            (17..=32, true) => (kernels.matmul_f8_2, 2),
            (_, true) => (kernels.matmul_f8_4, 4),
        };
        return gpu.launch_blocks(
            kernel,
            [
                batch.div_ceil(TILE * groups),
                w.rows.div_ceil(TILE * WARPS_ACROSS),
            ],
            32 * WARPS_ACROSS * groups,
            &[
                Arg::Ptr(w.data),
                Arg::Ptr(w.scales),
                Arg::Int(w.rows),
                Arg::Int(w.cols.div_ceil(TILE)),
                Arg::Ptr(x),
                Arg::Int(batch),
                Arg::Ptr(out),
                Arg::Ptr(w.bias),
                Arg::Int(accumulate as usize),
            ],
        );
    }
    if precision == Precision::Bf16 {
        // Both kernels add up the inner dimension in the same ranges, in the same order, so a
        // row's results don't depend on which one ran it.
        let chunks = w.cols.div_ceil(TILE);
        // The largest blocks that still give the GPU enough of them, for steps past 32 rows.
        let choice = LINEAR_CHOICE.load(std::sync::atomic::Ordering::Relaxed);
        let forced = choice == 1 && LINEAR_SHAPE.load(std::sync::atomic::Ordering::Relaxed) == 4;
        let suits = choice == 0 && batch >= linear_min() && batch <= split_rows(w.rows, w.cols);
        if w.parts != Pointer::NULL && (suits || (forced && split_rows(w.rows, w.cols) > 0)) {
            // A block for each range of K, then the ranges' sums added up in order.
            let (kernel, bm) = match batch <= SPLIT_ROWS / 2 {
                true => (kernels.linear_split_64, SPLIT_ROWS / 2),
                false => (kernels.linear_split, SPLIT_ROWS),
            };
            let range_tiles = split_range(chunks) / 2;
            let ranges = (chunks / 2).div_ceil(range_tiles);
            let plane = batch.next_multiple_of(bm) * w.rows;
            gpu.launch_blocks(
                kernel,
                [batch.div_ceil(bm), w.rows / SPLIT_COLUMNS * ranges],
                128,
                &[
                    Arg::Ptr(w.data),
                    Arg::Ptr(x),
                    Arg::Ptr(w.parts),
                    Arg::Ptr(w.bias),
                    Arg::Int(w.rows),
                    Arg::Int(w.cols),
                    Arg::Int(batch),
                    Arg::Int(range_tiles),
                    Arg::Int(plane),
                    Arg::Int(0),
                ],
            )?;
            return gpu.launch_blocks(
                kernels.linear_join,
                [(batch * w.rows).div_ceil(ROW_THREADS), 1],
                ROW_THREADS,
                &[
                    Arg::Ptr(w.parts),
                    Arg::Ptr(out),
                    Arg::Ptr(w.bias),
                    Arg::Int(w.rows),
                    Arg::Int(batch * w.rows),
                    Arg::Int(plane),
                    Arg::Int(ranges),
                    Arg::Int(accumulate as usize),
                    Arg::Int((w.bias != Pointer::NULL) as usize),
                ],
            );
        }
        let enough = (linear_blocks_per_sm() * gpu.multiprocessors() as f64) as usize;
        let tiles = [
            (kernels.linear_128, 128, 128, 256),
            (kernels.linear, LINEAR_ROWS, LINEAR_COLUMNS, 128),
            (kernels.linear_64, 64, 64, 128),
            (kernels.linear_64x32, 64, 32, 128),
        ];
        let shape = tiles
            .iter()
            .filter(|&&(_, _, bn, _)| w.rows.is_multiple_of(bn) && w.cols.is_multiple_of(2 * TILE))
            // Not 128-row blocks where 64-row ones would multiply fewer rows of padding.
            .filter(|&&(_, bm, _, _)| batch.next_multiple_of(bm) == batch.next_multiple_of(64))
            .find(|&&(_, bm, bn, _)| batch.div_ceil(bm) * (w.rows / bn) >= enough)
            .or(match choice {
                1 => tiles
                    .iter()
                    .rev()
                    .find(|&&(_, _, bn, _)| w.rows.is_multiple_of(bn)),
                _ => None,
            })
            .map(|found| {
                let forced = LINEAR_SHAPE.load(std::sync::atomic::Ordering::Relaxed);
                match tiles.get(forced) {
                    Some(tile) if choice == 1 && w.rows.is_multiple_of(tile.2) => tile,
                    _ => found,
                }
            })
            .filter(|_| choice == 1 || (choice == 0 && batch >= linear_min() && linear_small()));
        if let Some(&(kernel, bm, bn, threads)) = shape.filter(|_| w.cols.is_multiple_of(2 * TILE))
        {
            return gpu.launch_blocks(
                kernel,
                [batch.div_ceil(bm), w.rows / bn],
                threads,
                &[
                    Arg::Ptr(w.data),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    Arg::Ptr(w.bias),
                    Arg::Int(w.rows),
                    Arg::Int(w.cols),
                    Arg::Int(batch),
                    Arg::Int(split_range(chunks) / 2),
                    Arg::Int(accumulate as usize),
                    Arg::Int((w.bias != Pointer::NULL) as usize),
                ],
            );
        }
        if wanted && fits {
            return gpu.launch_blocks(
                kernels.linear,
                [batch.div_ceil(LINEAR_ROWS), w.rows / LINEAR_COLUMNS],
                128,
                &[
                    Arg::Ptr(w.data),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    Arg::Ptr(w.bias),
                    Arg::Int(w.rows),
                    Arg::Int(w.cols),
                    Arg::Int(batch),
                    Arg::Int(split_range(chunks) / 2),
                    Arg::Int(accumulate as usize),
                    Arg::Int((w.bias != Pointer::NULL) as usize),
                ],
            );
        }
        let args = [
            Arg::Ptr(w.data),
            Arg::Int(w.rows),
            Arg::Int(w.cols.div_ceil(TILE)),
            Arg::Ptr(x),
            Arg::Int(batch),
            Arg::Ptr(out),
            Arg::Ptr(w.bias),
            Arg::Int(accumulate as usize),
            Arg::Ptr(w.scratch),
        ];
        let choice = LINEAR_CHOICE.load(std::sync::atomic::Ordering::Relaxed);
        // `matmul_ranged` only when asked for: `matmul_split` spreads narrow matrices over the
        // whole GPU (on an H100 at 64 rows, Qwen2.5-0.5B: 11,700 -> 19,600 tok/s).
        if choice == 3 {
            // Blocks of `WARPS_ACROSS` weight tiles by 2 or 4 input groups: `matmul_ranged`.
            let groups = if batch <= 2 * TILE { 2 } else { 4 };
            let kernel = if groups == 2 {
                kernels.matmul_bf16_2
            } else {
                kernels.matmul_bf16_4
            };
            return gpu.launch_blocks(
                kernel,
                [
                    batch.div_ceil(TILE * groups),
                    w.rows.div_ceil(TILE * WARPS_ACROSS),
                ],
                32 * WARPS_ACROSS * groups,
                &args,
            );
        }
        // One block per output tile, of `SPLIT_K` (8) warps: see `matmul_split` in kernels.cu.
        return gpu.launch_blocks(
            kernels.matmul_bf16_1,
            [batch.div_ceil(TILE), w.rows.div_ceil(TILE)],
            32 * 8,
            &args,
        );
    }
    let (kernel, group) = match batch {
        1 => (kernels.matmul_1, 1),
        2 | 3 => (kernels.matmul_2, 2),
        4..=7 => (kernels.matmul_4, 4),
        _ => (kernels.matmul_8, 8),
    };
    gpu.launch(
        kernel,
        [batch.div_ceil(group), w.rows.div_ceil(BLOCK_ROWS)],
        &[
            Arg::Ptr(w.data),
            Arg::Int(w.rows),
            Arg::Int(w.cols),
            Arg::Ptr(x),
            Arg::Int(batch),
            Arg::Ptr(out),
            Arg::Ptr(w.bias),
            Arg::Int(accumulate as usize),
        ],
    )
}

/// A zeroed buffer for matrix inputs: `rows` by `cols`, in whatever layout the precision uses.
/// The 16-element chunks in each range of the inner dimension that the 16-bit matmuls add up
/// separately (`matmul_split` in kernels.cu: an eighth of the chunks, rounded up to an even
/// number, so a range is whole K tiles of `tinyllm_linear`).
fn split_range(chunks: usize) -> usize {
    chunks.div_ceil(8).next_multiple_of(2)
}

fn input_buffer(gpu: &Gpu, precision: Precision, rows: usize, cols: usize) -> Result<Pointer> {
    let elements = match precision {
        Precision::Bf16 => {
            (rows.next_multiple_of(LINEAR_ROWS) * cols.div_ceil(TILE) * TILE).div_ceil(2)
        }
        Precision::F32 => rows * cols,
    };
    let buffer = gpu.alloc(elements)?;
    gpu.zero(buffer, elements)?;
    Ok(buffer)
}

/// Rearrange row-major bfloat16 values into the tile layout (see `kernels.cu`), padded with zeros
/// to a whole number of 16-row groups and 16-column chunks.
fn to_tiles<T: Copy + Default>(values: &[T], rows: usize, cols: usize) -> Vec<T> {
    let chunks = cols.div_ceil(TILE);
    let groups = rows.div_ceil(TILE);
    let mut tiles = vec![T::default(); groups * chunks * TILE * TILE];
    for (row, row_values) in values.chunks_exact(cols).enumerate() {
        for (column, &value) in row_values.iter().enumerate() {
            let tile = (row / TILE) * chunks + column / TILE;
            tiles[tile * TILE * TILE + (row % TILE) * TILE + column % TILE] = value;
        }
    }
    tiles
}

/// Upload `[rows, cols]` 32- or 16-bit values (whichever `precision` uses), and a bias.
#[allow(clippy::too_many_arguments)]
fn upload_plain(
    gpu: &Gpu,
    precision: Precision,
    f32_values: &[f32],
    bf16_values: &[u16],
    bias: Option<Vec<f32>>,
    rows: usize,
    cols: usize,
    batch_rows: usize,
) -> Result<Matrix> {
    let padded = rows.div_ceil(BLOCK_ROWS) * BLOCK_ROWS;
    let data = match precision {
        Precision::F32 => {
            let data = gpu.alloc(padded * cols)?;
            gpu.write_now(data, f32_values)?;
            if padded > rows {
                gpu.zero(data.offset(rows * cols), (padded - rows) * cols)?;
            }
            data
        }
        Precision::Bf16 => {
            let tiles = to_tiles(bf16_values, rows, cols);
            let data = gpu.alloc(tiles.len().div_ceil(2))?;
            gpu.write_now(data, &tiles)?;
            data
        }
    };
    let bias = match bias {
        Some(values) => {
            let device = gpu.alloc(rows)?;
            gpu.write_now(device, &values)?;
            device
        }
        None => Pointer::NULL,
    };
    let scratch = match precision == Precision::Bf16 && !rows.is_multiple_of(TILE) {
        true => gpu.alloc(tile_scratch_elements(batch_rows, rows))?,
        false => Pointer::NULL,
    };
    let parts = match split_rows(rows, cols).min(batch_rows) {
        most if precision == Precision::Bf16 && most >= linear_min() => {
            gpu.shared_scratch(8 * most.next_multiple_of(SPLIT_ROWS) * rows)?
        }
        _ => Pointer::NULL,
    };
    Ok(Matrix {
        data,
        rows,
        cols,
        bias,
        scratch,
        parts,
        scales: Pointer::NULL,
        fp8: false,
        zeros: Pointer::NULL,
    })
}

/// A layer's matrix: all of it, or GPU `shard.0`'s `split` of it when there are several.
#[allow(clippy::too_many_arguments)]
fn upload_layer(
    gpu: &Gpu,
    st: &SafeTensors,
    precision: Precision,
    num_params: &mut usize,
    layers: &[(String, usize)],
    cols: usize,
    batch_rows: usize,
    scale: f32,
    quantization: Option<Quantization>,
    shard: (usize, usize),
    split: Split,
) -> Result<Matrix> {
    match shard.1 {
        1 => upload_stacked(
            gpu,
            st,
            precision,
            num_params,
            layers,
            cols,
            batch_rows,
            scale,
            quantization,
        ),
        _ => upload_split(
            gpu, st, precision, num_params, layers, cols, batch_rows, scale, shard, split,
        ),
    }
}

/// Which part of a matrix one GPU of several holds.
#[derive(Clone, Copy)]
enum Split {
    /// Its share of each stacked matrix's rows (outputs).
    Rows,
    /// Its share of the columns (inputs); the bias goes with the first GPU's.
    Cols,
}

/// As [`upload_stacked`], for GPU `rank` of `size` holding its `split` of each matrix. `layers`
/// gives this GPU's row counts and `cols` its column count; the stored matrices are `size` times
/// that along the split.
#[allow(clippy::too_many_arguments)]
fn upload_split(
    gpu: &Gpu,
    st: &SafeTensors,
    precision: Precision,
    num_params: &mut usize,
    layers: &[(String, usize)],
    cols: usize,
    batch_rows: usize,
    scale: f32,
    (rank, size): (usize, usize),
    split: Split,
) -> Result<Matrix> {
    let rows: usize = layers.iter().map(|(_, rows)| rows).sum();
    let (mut f32_values, mut bf16_values) = (Vec::new(), Vec::new());
    let mut bias: Option<Vec<f32>> = None;
    let mut row = 0;
    for (name, count) in layers {
        let weight = format!("{name}.weight");
        let dtype = st.dtype(&weight);
        ensure!(
            matches!(dtype, Some("BF16" | "F16" | "F32")),
            "{weight}: only 16- and 32-bit weights can be split across GPUs so far"
        );
        let (full_rows, full_cols) = match split {
            Split::Rows => (count * size, cols),
            Split::Cols => (*count, cols * size),
        };
        let keep = |r: usize, c: usize| match split {
            Split::Rows => r / count == rank,
            Split::Cols => c / cols == rank,
        };
        match precision {
            Precision::F32 => {
                let all = st.load(&weight, &[full_rows, full_cols])?;
                for (i, &v) in all.iter().enumerate() {
                    if keep(i / full_cols, i % full_cols) {
                        f32_values.push(v * scale);
                    }
                }
            }
            Precision::Bf16 => {
                let all = st.load_bf16(&weight, &[full_rows, full_cols])?;
                for (i, &v) in all.iter().enumerate() {
                    if keep(i / full_cols, i % full_cols) {
                        bf16_values.push(match scale {
                            1.0 => v,
                            _ => f32_to_bf16(bf16_to_f32(v) * scale),
                        });
                    }
                }
            }
        }
        *num_params += count * cols;
        let bias_name = format!("{name}.bias");
        if st.contains(&bias_name) {
            let all = st.load(&bias_name, &[full_rows])?;
            let values = match split {
                Split::Rows => all[rank * count..][..*count].to_vec(),
                Split::Cols if rank == 0 => all,
                Split::Cols => vec![0.0; *count],
            };
            *num_params += values.len();
            bias.get_or_insert_with(|| vec![0.0; rows])[row..row + count]
                .copy_from_slice(&values.iter().map(|v| v * scale).collect::<Vec<_>>());
        }
        row += count;
    }
    upload_plain(
        gpu,
        precision,
        &f32_values,
        &bf16_values,
        bias,
        rows,
        cols,
        batch_rows,
    )
}

/// Upload some matrices with the same number of columns as one, one on top of the other. Padded
/// with zero rows to a whole number of blocks. `layers` lists each one's name and row count.
#[allow(clippy::too_many_arguments)]
fn upload_stacked(
    gpu: &Gpu,
    st: &SafeTensors,
    precision: Precision,
    num_params: &mut usize,
    layers: &[(String, usize)],
    cols: usize,
    batch_rows: usize,
    scale: f32,
    quantization: Option<Quantization>,
) -> Result<Matrix> {
    let rows: usize = layers.iter().map(|(_, rows)| rows).sum();
    // 4-bit checkpoints keep their 4-bit values, when the kernel can take their groups.
    let all_int4 = layers
        .iter()
        .all(|(name, _)| st.dtype(&format!("{name}.weight")) == Some("INT4"));
    if all_int4 && precision == Precision::Bf16 {
        match upload_int4(gpu, st, num_params, layers, cols, scale)? {
            Some(matrix) => return Ok(matrix),
            None => eprintln!(
                "{}: its 4-bit groups don't fit the GPU kernel, so using 16-bit weights",
                layers[0].0
            ),
        }
    }
    // FP8 checkpoints keep their 8-bit floats, with each block scale repeated down its rows.
    let all_fp8 = layers
        .iter()
        .all(|(name, _)| st.dtype(&format!("{name}.weight")) == Some("F8_E4M3"));
    if all_fp8 && precision == Precision::Bf16 {
        let groups = cols.div_ceil(QUANT_GROUP);
        let (mut bytes, mut scales) = (Vec::with_capacity(rows * cols), Vec::new());
        let mut bias: Option<Vec<f32>> = None;
        let mut row = 0;
        for (name, count) in layers {
            let (values, blocks) = st
                .load_fp8(&format!("{name}.weight"), &[*count, cols])?
                .expect("checked above");
            bytes.extend(values);
            for r in 0..*count {
                let blocks = &blocks[(r / FP8_BLOCK) * groups..][..groups];
                scales.extend(blocks.iter().map(|s| s * scale));
            }
            *num_params += count * cols;
            let bias_name = format!("{name}.bias");
            if st.contains(&bias_name) {
                let values = st.load(&bias_name, &[*count])?;
                bias.get_or_insert_with(|| vec![0.0; rows])[row..row + count]
                    .copy_from_slice(&values);
            }
            row += count;
        }
        bias.iter_mut().flatten().for_each(|v| *v *= scale);
        let tiles = to_lane_tiles(&bytes, rows, cols);
        let data = gpu.alloc(tiles.len().div_ceil(4))?;
        gpu.write_now(data, &tiles)?;
        let scales_device = gpu.alloc(scales.len())?;
        gpu.write_now(scales_device, &scales)?;
        let bias = match bias {
            Some(values) => {
                let device = gpu.alloc(rows)?;
                gpu.write_now(device, &values)?;
                device
            }
            None => Pointer::NULL,
        };
        let _ = batch_rows;
        return Ok(Matrix {
            data,
            rows,
            cols,
            bias,
            scratch: Pointer::NULL,
            parts: Pointer::NULL,
            scales: scales_device,
            fp8: true,
            zeros: Pointer::NULL,
        });
    }
    let mut bias: Option<Vec<f32>> = None;
    let mut f32_values: Vec<f32> = Vec::new();
    let mut bf16_values: Vec<u16> = Vec::new();
    let mut row = 0;
    for (name, count) in layers {
        let weight = format!("{name}.weight");
        match precision {
            Precision::F32 => f32_values.extend(st.load(&weight, &[*count, cols])?),
            Precision::Bf16 => bf16_values.extend(st.load_bf16(&weight, &[*count, cols])?),
        }
        *num_params += count * cols;
        let bias_name = format!("{name}.bias");
        if st.contains(&bias_name) {
            let values = st.load(&bias_name, &[*count])?;
            *num_params += values.len();
            bias.get_or_insert_with(|| vec![0.0; rows])[row..row + count].copy_from_slice(&values);
        }
        row += count;
    }
    // A layer whose output is always scaled has its weights scaled instead.
    if scale != 1.0 {
        f32_values.iter_mut().for_each(|v| *v *= scale);
        for v in &mut bf16_values {
            *v = f32_to_bf16(bf16_to_f32(*v) * scale);
        }
        bias.iter_mut().flatten().for_each(|v| *v *= scale);
    }

    if quantization == Some(Quantization::Int8) {
        let values: Vec<f32> = match precision {
            Precision::F32 => f32_values,
            Precision::Bf16 => bf16_values.iter().map(|&v| bf16_to_f32(v)).collect(),
        };
        let (bytes, scales) = quantize_groups(&values, rows, cols);
        let tiles = to_lane_tiles(&bytes, rows, cols);
        let data = gpu.alloc(tiles.len().div_ceil(4))?;
        gpu.write_now(data, &tiles)?;
        let scales_device = gpu.alloc(scales.len())?;
        gpu.write_now(scales_device, &scales)?;
        let bias = match bias {
            Some(values) => {
                let device = gpu.alloc(rows)?;
                gpu.write_now(device, &values)?;
                device
            }
            None => Pointer::NULL,
        };
        let _ = batch_rows;
        return Ok(Matrix {
            data,
            rows,
            cols,
            bias,
            scratch: Pointer::NULL,
            parts: Pointer::NULL,
            scales: scales_device,
            fp8: false,
            zeros: Pointer::NULL,
        });
    }

    upload_plain(
        gpu,
        precision,
        &f32_values,
        &bf16_values,
        bias,
        rows,
        cols,
        batch_rows,
    )
}

/// Stack 4-bit weights for the GPU kernel: their values two to a byte in the lane order of the
/// 8-bit kernel, and a scale (times `scale`) and zero point for each row and group of 128
/// columns. `None` if the kernel can't take them, because their groups aren't a whole number of
/// 128-column groups or GPTQ reordered their columns.
fn upload_int4(
    gpu: &Gpu,
    st: &SafeTensors,
    num_params: &mut usize,
    layers: &[(String, usize)],
    cols: usize,
    scale: f32,
) -> Result<Option<Matrix>> {
    let rows: usize = layers.iter().map(|(_, rows)| rows).sum();
    let groups = cols.div_ceil(QUANT_GROUP);
    let (mut values, mut scales, mut zeros) = (
        Vec::with_capacity(rows * cols),
        Vec::with_capacity(rows * groups),
        Vec::with_capacity(rows * groups),
    );
    let mut bias: Option<Vec<f32>> = None;
    let mut row = 0;
    for (name, count) in layers {
        let Ok(Some(matrix)) = st.load_int4(&format!("{name}.weight"), &[*count, cols]) else {
            return Ok(None);
        };
        if !matrix.group.is_multiple_of(QUANT_GROUP) || !cols.is_multiple_of(QUANT_GROUP) {
            return Ok(None);
        }
        // Each of the checkpoint's groups covers this many of the kernel's.
        let (own_groups, repeat) = (cols.div_ceil(matrix.group), matrix.group / QUANT_GROUP);
        values.extend_from_slice(&matrix.values);
        for r in 0..*count {
            for g in 0..groups {
                let at = r * own_groups + g / repeat;
                scales.push(matrix.scales[at] * scale);
                zeros.push(matrix.zeros[at]);
            }
        }
        *num_params += count * cols;
        let bias_name = format!("{name}.bias");
        if st.contains(&bias_name) {
            let values = st.load(&bias_name, &[*count])?;
            *num_params += values.len();
            bias.get_or_insert_with(|| vec![0.0; rows])[row..row + count].copy_from_slice(&values);
        }
        row += count;
    }
    bias.iter_mut().flatten().for_each(|v| *v *= scale);
    let packed = pack_int4(&values, rows, cols);
    let data = gpu.alloc(packed.len().div_ceil(4))?;
    gpu.write_now(data, &packed)?;
    let scales_device = gpu.alloc(scales.len())?;
    gpu.write_now(scales_device, &scales)?;
    let zeros_device = gpu.alloc(zeros.len().div_ceil(4))?;
    gpu.write_now(zeros_device, &zeros)?;
    let bias = match bias {
        Some(values) => {
            let device = gpu.alloc(rows)?;
            gpu.write_now(device, &values)?;
            device
        }
        None => Pointer::NULL,
    };
    Ok(Some(Matrix {
        data,
        rows,
        cols,
        bias,
        scratch: Pointer::NULL,
        parts: Pointer::NULL,
        scales: scales_device,
        fp8: false,
        zeros: zeros_device,
    }))
}

/// 4-bit values `[rows, cols]` in the 8-bit kernel's lane order (see [`to_lane_tiles`]), two to a
/// byte: each lane's 8 values of a tile become one 32-bit word, the first in the lowest nibble.
/// Row groups are packed side by side on all the CPU's threads.
fn pack_int4(values: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let chunks = cols.div_ceil(TILE);
    let groups = rows.div_ceil(TILE);
    let group_bytes = chunks * TILE * TILE / 2;
    let mut packed = vec![0u8; groups * group_bytes];
    let at = |row: usize, column: usize| -> u32 {
        match row < rows && column < cols {
            true => values[row * cols + column] as u32,
            false => 0,
        }
    };
    let pack_group = |group: usize, out: &mut [u8]| {
        for chunk in 0..chunks {
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                let mut word = 0u32;
                for half in 0..2 {
                    let row = group * TILE + half * 8 + g;
                    let column = chunk * TILE + 2 * t;
                    for (j, k) in [0, 1, 8, 9].into_iter().enumerate() {
                        word |= at(row, column + k) << (4 * (half * 4 + j));
                    }
                }
                let index = (chunk * 32 + lane) * 4;
                out[index..index + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per_thread = groups.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (part, out) in packed.chunks_mut(per_thread * group_bytes).enumerate() {
            scope.spawn(move || {
                for (i, group_out) in out.chunks_mut(group_bytes).enumerate() {
                    pack_group(part * per_thread + i, group_out);
                }
            });
        }
    });
    packed
}

/// The most slots a mixture of experts can need for `rows` rows on a GPU holding `experts` of
/// its experts: every (row, expert) pair, and each expert's run padded to a whole 16-row group.
fn moe_slots(rows: usize, top_k: usize, experts: usize) -> usize {
    (rows * top_k + experts * (TILE - 1)).next_multiple_of(TILE)
}

/// Upload a layer's mixture of experts: the router, and every expert's weights in the 16-bit tile
/// layout, one expert after another.
#[allow(clippy::too_many_arguments)]
fn upload_experts(
    gpu: &Gpu,
    st: &SafeTensors,
    num_params: &mut usize,
    p: &str,
    spec: &ConfigExperts,
    dim: usize,
    batch_rows: usize,
    residual: f32,
    quantization: Option<Quantization>,
    held: Range<usize>,
) -> Result<Experts> {
    let h = spec.hidden;
    ensure!(
        dim.is_multiple_of(TILE)
            && h.is_multiple_of(TILE)
            && spec.shared_hidden.unwrap_or(0).is_multiple_of(TILE),
        "experts' sizes have to be multiples of 16 on the GPU"
    );
    let router_name = match spec.naming {
        ExpertNaming::Qwen | ExpertNaming::DeepSeek => format!("{p}.mlp.gate"),
        ExpertNaming::Mixtral => format!("{p}.block_sparse_moe.gate"),
        ExpertNaming::Granite => format!("{p}.block_sparse_moe.router.layer"),
        ExpertNaming::GptOss => {
            ensure!(
                held == (0..spec.count),
                "these experts can't be split across GPUs so far"
            );
            return upload_gpt_oss_experts(gpu, st, num_params, p, spec, dim, batch_rows);
        }
    };
    let router = upload_stacked(
        gpu,
        st,
        Precision::Bf16,
        num_params,
        &[(router_name.clone(), spec.count)],
        dim,
        batch_rows,
        1.0,
        None,
    )?;
    let scaled = |values: Vec<u16>| -> Vec<u16> {
        match residual == 1.0 {
            true => values,
            false => values
                .into_iter()
                .map(|v| f32_to_bf16(bf16_to_f32(v) * residual))
                .collect(),
        }
    };
    let mut gate_up: Vec<u16> = Vec::with_capacity(held.len() * 2 * h * dim);
    let mut down: Vec<u16> = Vec::with_capacity(held.len() * dim * h);
    // Every expert's gate and up projections stacked in one tensor, and every down: Granite's
    // way, and how transformers 5 saves the others.
    let stacked = match spec.naming {
        ExpertNaming::Granite => Some((
            format!("{p}.block_sparse_moe.input_linear.weight"),
            format!("{p}.block_sparse_moe.output_linear.weight"),
        )),
        ExpertNaming::Mixtral => None,
        _ => Some((
            format!("{p}.mlp.experts.gate_up_proj"),
            format!("{p}.mlp.experts.down_proj"),
        ))
        .filter(|(input, _)| st.contains(input)),
    };
    match stacked {
        Some((input_name, output_name)) => {
            let input = st.load_bf16(&input_name, &[spec.count, 2 * h, dim])?;
            let output = st.load_bf16(&output_name, &[spec.count, dim, h])?;
            for e in held.clone() {
                gate_up.extend(to_tiles(
                    &input[e * 2 * h * dim..][..2 * h * dim],
                    2 * h,
                    dim,
                ));
                let expert_down = scaled(output[e * dim * h..][..dim * h].to_vec());
                down.extend(to_tiles(&expert_down, dim, h));
            }
        }
        None => {
            let (prefix, [gate, up, down_name]) = match spec.naming {
                ExpertNaming::Mixtral => {
                    (format!("{p}.block_sparse_moe.experts"), ["w1", "w3", "w2"])
                }
                _ => (
                    format!("{p}.mlp.experts"),
                    ["gate_proj", "up_proj", "down_proj"],
                ),
            };
            for e in held.clone() {
                let mut stacked =
                    st.load_bf16(&format!("{prefix}.{e}.{gate}.weight"), &[h, dim])?;
                stacked.extend(st.load_bf16(&format!("{prefix}.{e}.{up}.weight"), &[h, dim])?);
                gate_up.extend(to_tiles(&stacked, 2 * h, dim));
                let expert_down =
                    st.load_bf16(&format!("{prefix}.{e}.{down_name}.weight"), &[dim, h])?;
                down.extend(to_tiles(&scaled(expert_down), dim, h));
            }
        }
    }
    *num_params += held.len() * 3 * h * dim;
    let upload = |values: &[u16]| -> Result<Pointer> {
        let device = gpu.alloc(values.len().div_ceil(2))?;
        gpu.write_now(device, values)?;
        Ok(device)
    };
    // DeepSeek V3 chooses experts by their scores plus this.
    let correction_name = format!("{router_name}.e_score_correction_bias");
    let correction = match st.contains(&correction_name) {
        true => {
            let values = st.load(&correction_name, &[spec.count])?;
            let device = gpu.alloc(spec.count)?;
            gpu.write_now(device, &values)?;
            device
        }
        false => Pointer::NULL,
    };
    let shared = match spec.shared_hidden {
        None => None,
        Some(hidden) => {
            let prefix = match spec.shared_gated {
                true => format!("{p}.mlp.shared_expert"),
                false => format!("{p}.mlp.shared_experts"),
            };
            let mut matrix = |names: &[(String, usize)], cols: usize, scale: f32, quantization| {
                upload_stacked(
                    gpu,
                    st,
                    Precision::Bf16,
                    num_params,
                    names,
                    cols,
                    batch_rows,
                    scale,
                    quantization,
                )
            };
            Some(SharedExpert {
                gate_up: matrix(
                    &[
                        (format!("{prefix}.gate_proj"), hidden),
                        (format!("{prefix}.up_proj"), hidden),
                    ],
                    dim,
                    1.0,
                    quantization,
                )?,
                down: matrix(
                    &[(format!("{prefix}.down_proj"), dim)],
                    hidden,
                    residual,
                    quantization,
                )?,
                gate: match spec.shared_gated {
                    true => Some(matrix(
                        &[(format!("{p}.mlp.shared_expert_gate"), 1)],
                        dim,
                        1.0,
                        None,
                    )?),
                    false => None,
                },
            })
        }
    };
    Ok(Experts {
        router,
        gate_up: ExpertWeights {
            data: upload(&gate_up)?,
            scales: Pointer::NULL,
        },
        down: ExpertWeights {
            data: upload(&down)?,
            scales: Pointer::NULL,
        },
        gate_up_bias: Pointer::NULL,
        down_bias: Pointer::NULL,
        correction,
        shared,
        held,
    })
}

/// Split a layer's `kv_b_proj` into each head's key matrix, transposed, and value matrix, as
/// tiles for matmul_heads (see `kernels.cu`): `[heads][rank, nope]` and `[heads][v, rank]`.
fn upload_absorbed(
    gpu: &Gpu,
    st: &SafeTensors,
    num_params: &mut usize,
    attn: &str,
    l: LatentAttention,
    n_heads: usize,
) -> Result<(Pointer, Pointer)> {
    let (rank, per_head) = (l.kv_lora_rank, l.nope + l.v);
    let kv_b = st.load(
        &format!("{attn}.kv_b_proj.weight"),
        &[n_heads * per_head, rank],
    )?;
    *num_params += kv_b.len();
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    for head in kv_b.chunks_exact(per_head * rank) {
        let mut transposed = vec![0u16; rank * l.nope];
        for i in 0..l.nope {
            for c in 0..rank {
                transposed[c * l.nope + i] = f32_to_bf16(head[i * rank + c]);
            }
        }
        keys.extend(to_tiles(&transposed, rank, l.nope));
        let value: Vec<u16> = head[l.nope * rank..]
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        values.extend(to_tiles(&value, l.v, rank));
    }
    let upload = |values: &[u16]| -> Result<Pointer> {
        let device = gpu.alloc(values.len().div_ceil(2))?;
        gpu.write_now(device, values)?;
        Ok(device)
    };
    Ok((upload(&keys)?, upload(&values)?))
}

/// GPT-OSS's experts (see [`crate::model`]): MXFP4 weights stay 4-bit, in the lane order of 4-bit
/// weights with their scale bytes; plain ones (as `transformers` saves a model it built) become
/// 16-bit tiles. Gate rows, which alternate with up rows, are moved in front of them, along with
/// their biases.
fn upload_gpt_oss_experts(
    gpu: &Gpu,
    st: &SafeTensors,
    num_params: &mut usize,
    p: &str,
    spec: &ConfigExperts,
    dim: usize,
    batch_rows: usize,
) -> Result<Experts> {
    let (count, h) = (spec.count, spec.hidden);
    let router = upload_stacked(
        gpu,
        st,
        Precision::Bf16,
        num_params,
        &[(format!("{p}.mlp.router"), count)],
        dim,
        batch_rows,
        1.0,
        None,
    )?;
    let gate_up_name = format!("{p}.mlp.experts.gate_up_proj");
    let down_name = format!("{p}.mlp.experts.down_proj");
    // Where each row of gate_up comes from: the even rows (gates), then the odd ones (ups).
    let order: Vec<usize> = (0..h)
        .map(|i| 2 * i)
        .chain((0..h).map(|i| 2 * i + 1))
        .collect();
    let stored_bias = st.load(&format!("{gate_up_name}_bias"), &[count, 2 * h])?;
    let gate_up_bias: Vec<f32> = (0..count)
        .flat_map(|e| {
            order
                .iter()
                .map(|&r| stored_bias[e * 2 * h + r])
                .collect::<Vec<_>>()
        })
        .collect();
    let down_bias = st.load(&format!("{down_name}_bias"), &[count, dim])?;
    let upload_f32 = |values: &[f32]| -> Result<Pointer> {
        let device = gpu.alloc(values.len())?;
        gpu.write_now(device, values)?;
        Ok(device)
    };
    let upload_bytes = |values: &[u8]| -> Result<Pointer> {
        let device = gpu.alloc(values.len().div_ceil(4))?;
        gpu.write_now(device, values)?;
        Ok(device)
    };
    let (gate_up, down) = match st.load_mxfp4(&gate_up_name, count, 2 * h, dim)? {
        Some((blocks, scales)) => {
            ensure!(
                dim.is_multiple_of(32) && h.is_multiple_of(32),
                "MXFP4 experts need sizes that are multiples of 32"
            );
            let (down_blocks, down_scales) = st
                .load_mxfp4(&down_name, count, dim, h)?
                .context("down_proj needs to be MXFP4 as well")?;
            let pack = |blocks: &[u8],
                        scales: &[u8],
                        rows: usize,
                        cols: usize,
                        order: Option<&[usize]>| {
                let (row_bytes, row_scales) = (cols / 2, cols / 32);
                let mut words = Vec::with_capacity(count * rows * cols / 2);
                let mut all_scales = Vec::with_capacity(count * rows * row_scales);
                let mut codes = vec![0u8; rows * cols];
                for e in 0..count {
                    for r in 0..rows {
                        let from = e * rows + order.map_or(r, |order| order[r]);
                        let bytes = &blocks[from * row_bytes..][..row_bytes];
                        for (i, &byte) in bytes.iter().enumerate() {
                            codes[r * cols + 2 * i] = byte & 15;
                            codes[r * cols + 2 * i + 1] = byte >> 4;
                        }
                        all_scales.extend_from_slice(&scales[from * row_scales..][..row_scales]);
                    }
                    words.extend(pack_int4(&codes, rows, cols));
                }
                Ok::<_, anyhow::Error>(ExpertWeights {
                    data: upload_bytes(&words)?,
                    scales: upload_bytes(&all_scales)?,
                })
            };
            (
                pack(&blocks, &scales, 2 * h, dim, Some(&order))?,
                pack(&down_blocks, &down_scales, dim, h, None)?,
            )
        }
        None => {
            // Plain matrices are [experts, in, out].
            let full = st.load(&gate_up_name, &[count, dim, 2 * h])?;
            let full_down = st.load(&down_name, &[count, h, dim])?;
            let (mut gate_up, mut down) = (Vec::new(), Vec::new());
            for e in 0..count {
                let rows: Vec<u16> = (order.iter())
                    .flat_map(|&r| (0..dim).map(move |c| (r, c)))
                    .map(|(r, c)| f32_to_bf16(full[(e * dim + c) * 2 * h + r]))
                    .collect();
                gate_up.extend(to_tiles(&rows, 2 * h, dim));
                let rows: Vec<u16> = (0..dim)
                    .flat_map(|r| (0..h).map(move |c| (r, c)))
                    .map(|(r, c)| f32_to_bf16(full_down[(e * h + c) * dim + r]))
                    .collect();
                down.extend(to_tiles(&rows, dim, h));
            }
            let upload16 = |values: &[u16]| -> Result<Pointer> {
                let device = gpu.alloc(values.len().div_ceil(2))?;
                gpu.write_now(device, values)?;
                Ok(device)
            };
            (
                ExpertWeights {
                    data: upload16(&gate_up)?,
                    scales: Pointer::NULL,
                },
                ExpertWeights {
                    data: upload16(&down)?,
                    scales: Pointer::NULL,
                },
            )
        }
    };
    *num_params += count * (3 * h * dim + 2 * h + dim);
    Ok(Experts {
        router,
        gate_up,
        down,
        gate_up_bias: upload_f32(&gate_up_bias)?,
        down_bias: upload_f32(&down_bias)?,
        correction: Pointer::NULL,
        shared: None,
        held: 0..spec.count,
    })
}

/// Rearrange row-major bytes into 16x16 tiles in the order the 8-bit kernel's lanes read them (see
/// "8-bit weights" in `kernels.cu`), padded with zeros to whole tiles.
fn to_lane_tiles<T: Copy + Default>(values: &[T], rows: usize, cols: usize) -> Vec<T> {
    let chunks = cols.div_ceil(TILE);
    let groups = rows.div_ceil(TILE);
    let mut tiles = vec![T::default(); groups * chunks * TILE * TILE];
    let at = |row: usize, column: usize| -> T {
        match row < rows && column < cols {
            true => values[row * cols + column],
            false => T::default(),
        }
    };
    for group in 0..groups {
        for chunk in 0..chunks {
            let tile = &mut tiles[(group * chunks + chunk) * TILE * TILE..][..TILE * TILE];
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for half in 0..2 {
                    let row = group * TILE + half * 8 + g;
                    for (j, k) in [2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9]
                        .into_iter()
                        .enumerate()
                    {
                        tile[lane * 8 + half * 4 + j] = at(row, chunk * TILE + k);
                    }
                }
            }
        }
    }
    tiles
}

/// Weights in a group sharing one scale, for 8-bit weights.
const QUANT_GROUP: usize = 128;

/// Each row as signed bytes, with a scale for each group of 128 (its largest magnitude over 127)
/// so that `value ≈ byte * scale`. Scales are `[rows, groups]`.
fn quantize_groups(values: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let groups = cols.div_ceil(QUANT_GROUP);
    let mut bytes = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows * groups];
    for (r, row) in values.chunks_exact(cols).enumerate() {
        for (g, group) in row.chunks(QUANT_GROUP).enumerate() {
            let largest = group.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = largest / 127.0;
            scales[r * groups + g] = scale;
            if scale > 0.0 {
                let out = &mut bytes[r * cols + g * QUANT_GROUP..][..group.len()];
                for (byte, &v) in out.iter_mut().zip(group) {
                    *byte = (v / scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    (bytes, scales)
}

/// Floats needed for one 16x16 tile for each tile of a `[batch_rows, rows]` output.
fn tile_scratch_elements(batch_rows: usize, rows: usize) -> usize {
    batch_rows.div_ceil(TILE) * rows.div_ceil(TILE) * TILE * TILE
}

impl Backend for CudaBackend {
    fn encode_image(&mut self, patches: &crate::vision::Patches) -> Result<Vec<f32>> {
        self.encode_image_on_gpu(patches)
    }

    fn attach(&mut self) {
        self.gpu
            .attach()
            .expect("couldn't use the GPU from this thread");
    }

    fn copy_pages(&mut self, pairs: &[(u32, u32)]) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        if self.precision != Precision::Bf16 || self.architecture.latent.is_some() {
            bail!("only 16-bit caches without latent attention copy pages");
        }
        let flat: Vec<u32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        if self.copy_pairs.1 < flat.len() {
            self.copy_pairs = (self.gpu.alloc(flat.len().max(256))?, flat.len().max(256));
        }
        self.gpu.write_now(self.copy_pairs.0, &flat)?;
        let words = TILE * self.n_kv_heads * self.head_dim / 2;
        for layer in &self.layers {
            for pool in [layer.k_pool, layer.v_pool] {
                self.gpu.launch_with_shared(
                    self.kernels.copy_pages,
                    [pairs.len(), 1],
                    256,
                    0,
                    &[Arg::Ptr(pool), Arg::Ptr(self.copy_pairs.0), Arg::Int(words)],
                )?;
            }
        }
        Ok(())
    }

    fn describe(&self) -> String {
        let weights = match (self.precision, self.quantization) {
            _ if self.layers.first().is_some_and(|l| l.qkv.fp8) => "8-bit float",
            _ if self
                .layers
                .first()
                .is_some_and(|l| l.qkv.zeros != Pointer::NULL) =>
            {
                "4-bit"
            }
            (_, Some(Quantization::Int8)) => "8-bit",
            (Precision::Bf16, None) => "16-bit",
            (Precision::F32, None) => "32-bit",
        };
        let mxfp4 = self.layers.iter().any(|layer| {
            matches!(&layer.feed_forward, FeedForward::Sparse(experts) if experts.gate_up.scales != Pointer::NULL)
        });
        let experts = if mxfp4 { ", MXFP4 experts" } else { "" };
        let latent = match self.architecture.latent {
            Some(_) => ", latent attention",
            None => "",
        };
        format!(
            "{} (CUDA, {weights} weights{experts}{latent})",
            self.gpu_name
        )
    }

    fn forward(&mut self, rows: &[Row]) {
        self.try_forward(rows).expect("the GPU failed");
    }

    fn hidden(&self, row: usize) -> &[f32] {
        &self.hidden[row * self.dim..(row + 1) * self.dim]
    }

    fn logits(&self, row: usize) -> Logits<'_> {
        let (start, end) = (self.candidate_start[row], self.candidate_end[row]);
        if start == u32::MAX {
            let index = end as usize * self.vocab_size;
            Logits::All(&self.logits[index..index + self.vocab_size])
        } else {
            Logits::Candidates(&self.candidates[start as usize..end as usize])
        }
    }

    fn pool(&self) -> &Pool {
        &self.pool
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn page_size(&self) -> usize {
        match self.precision {
            Precision::Bf16 => TILE,
            Precision::F32 => 1,
        }
    }

    fn capture_layers(&mut self, layers: &[usize]) -> Result<()> {
        ensure!(
            layers.iter().all(|&l| l < self.layers.len()),
            "there are only {} layers",
            self.layers.len()
        );
        if !self.capture.is_empty() {
            self.gpu.free(self.features_device)?;
        }
        self.capture = layers.to_vec();
        self.features_device = Pointer::NULL;
        if !layers.is_empty() {
            let rows = self.max_batch + PADDING_ROWS;
            self.features_device = self.gpu.alloc(rows * layers.len() * self.dim)?;
        }
        // Recorded kernels don't keep anything.
        for (_, graph) in self.graphs.drain() {
            self.gpu.destroy_graph(graph)?;
        }
        Ok(())
    }

    fn features(&self, row: usize) -> &[f32] {
        let width = self.capture.len() * self.dim;
        self.features
            .get(row * width..(row + 1) * width)
            .unwrap_or(&[])
    }

    fn set_hidden_inputs(&mut self, width: usize, values: &[f32]) -> Result<()> {
        let dim = self.dim;
        let Some(eagle) = &mut self.eagle else {
            bail!("{} isn't an EAGLE head", self.gpu_name);
        };
        ensure!(
            width == dim || width == 3 * dim,
            "an EAGLE head takes hidden states {dim} or {} wide",
            3 * dim
        );
        ensure!(
            values.len() <= (self.max_batch + PADDING_ROWS) * width,
            "too many hidden states"
        );
        eagle.width = width;
        eagle.hidden_host.clear();
        eagle.hidden_host.extend_from_slice(values);
        self.gpu.write(eagle.hidden_in, &eagle.hidden_host)
    }

    fn add_adapter(&mut self, adapter: &LoraAdapter) -> Result<()> {
        ensure!(
            self.architecture.latent.is_none(),
            "LoRA adapters for DeepSeek's latent attention aren't supported"
        );
        ensure!(
            adapter.layers.len() == self.layers.len(),
            "{}: made for a model with {} layers, not {}",
            adapter.name,
            adapter.layers.len(),
            self.layers.len()
        );
        for (l, layer) in self.layers.iter().enumerate() {
            let changes_mlp = [LoraModule::Gate, LoraModule::Up, LoraModule::Down]
                .iter()
                .any(|&m| adapter.layers[l][m as usize].is_some());
            ensure!(
                !(changes_mlp && matches!(layer.feed_forward, FeedForward::Sparse(_))),
                "{}: adapters for mixtures of experts' MLPs aren't supported",
                adapter.name
            );
        }
        self.adapters.push(adapter.layers.clone());
        self.adapters_added += 1;
        self.adapter_numbers.push(self.adapters_added);
        self.upload_adapters()
    }

    fn remove_adapter(&mut self, number: u16) -> Result<()> {
        let Some(index) = self.adapter_numbers.iter().position(|&n| n == number) else {
            return Ok(());
        };
        self.adapters.remove(index);
        self.adapter_numbers.remove(index);
        self.upload_adapters()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::{bf16_to_f32, f32_to_bf16};

    #[test]
    fn bundled_ptx_supports_cuda_11_8() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda");
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "ptx") {
                continue;
            }
            // A file can contain several modules, each with its own PTX version.
            let ptx = std::fs::read_to_string(&path).unwrap();
            let mut found = false;
            for (i, line) in ptx.lines().enumerate() {
                let mut words = line.split_ascii_whitespace();
                if words.next() != Some(".version") {
                    continue;
                }
                let version = words.next().unwrap();
                let (major, minor) = version.split_once('.').unwrap();
                let version = (major.parse::<u32>().unwrap(), minor.parse::<u32>().unwrap());
                assert!(
                    version <= (7, 8),
                    "{}:{} exceeds PTX 7.8 ({line})",
                    path.display(),
                    i + 1
                );
                found = true;
            }
            assert!(found, "no .version in {}", path.display());
        }
        assert!(KERNELS_PTX.lines().any(|line| line == ".target sm_80"));
    }

    #[test]
    fn cuda_driver_and_compute_capability_are_checked_separately() {
        check_cuda_support((11, 8), (8, 0)).unwrap();
        check_cuda_support((12, 4), (8, 6)).unwrap();

        let driver = check_cuda_support((11, 7), (8, 6)).unwrap_err().to_string();
        assert!(driver.contains("520.61.05") && driver.contains("CUDA 11.7"));
        let gpu = check_cuda_support((12, 4), (7, 5)).unwrap_err().to_string();
        assert!(gpu.contains("compute capability >= 8.0") && gpu.contains("7.5"));
    }

    fn pseudo_random(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    /// Each of two GPUs writes into the other's memory from a kernel, as splitting a model
    /// across GPUs needs. Skips itself on machines with fewer than two GPUs. Some machines say
    /// their GPUs can reach each other's memory and then drop the writes (a pair of A40s on
    /// RunPod did, with driver 595.112.07): this fails on those, with `[floats lost by GPU 0's
    /// writes, by GPU 1's]`.
    #[test]
    fn gpus_write_each_others_memory() {
        if Gpu::count().unwrap_or(0) < 2 {
            return;
        }
        let gpus = [Gpu::open_device(0).unwrap(), Gpu::open_device(1).unwrap()];
        let count = 1 << 20;
        // What each GPU is written to at, its copy of what to write, and the address table.
        let name = "tinyllm_ep_push";
        let mut parts = Vec::new();
        for gpu in &gpus {
            gpu.attach().unwrap();
            let module = gpu.load_kernels(ptx_module(EP_PTX, name).unwrap()).unwrap();
            let push = gpu.kernel(&module, name).unwrap();
            let [target, source] = [(); 2].map(|_| gpu.alloc(count).unwrap());
            parts.push((push, target, source, gpu.alloc(2).unwrap()));
        }
        gpus[0].enable_peer_access(&gpus[1]).unwrap();
        gpus[1].enable_peer_access(&gpus[0]).unwrap();
        let mut lost = [0usize; 2];
        for round in 0..8 {
            let (from, to) = (round % 2, 1 - round % 2);
            let (writer, owner) = (&gpus[from], &gpus[to]);
            let (push, _, source, table) = parts[from];
            let target = parts[to].1;
            owner.attach().unwrap();
            owner.write_now(target, &vec![0.0f32; count]).unwrap();
            writer.attach().unwrap();
            let values = pseudo_random(count, 5 + round as u32);
            writer.write_now(source, &values).unwrap();
            writer.write_now(table, &[target.0]).unwrap();
            let args = [
                Arg::Ptr(source),
                Arg::Ptr(table),
                Arg::Int(1),
                Arg::Int(count),
            ];
            (writer.launch_blocks(push, [count.div_ceil(EP_THREADS), 1], EP_THREADS, &args))
                .unwrap();
            (writer.wait()).unwrap_or_else(|e| panic!("GPU {from} writing GPU {to}'s memory: {e}"));
            owner.attach().unwrap();
            let mut got = vec![0.0f32; count];
            owner.read(target, &mut got).unwrap();
            (owner.wait()).unwrap_or_else(|e| panic!("GPU {to} after GPU {from} wrote to it: {e}"));
            lost[from] += got.iter().zip(&values).filter(|(a, b)| a != b).count();
        }
        assert_eq!(
            lost,
            [0, 0],
            "floats that didn't reach the other GPU's memory"
        );
    }

    /// Multiply on the GPU and compare with doing the sum by hand, with shapes that land on and
    /// off tile boundaries in each direction. Skips itself on machines without a suitable GPU.
    #[test]
    fn top_candidates_finds_exactly_the_tokens_it_should() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        let vocab = 151_936;
        let row: Vec<f32> = pseudo_random(vocab, 21).iter().map(|v| v * 40.0).collect();
        let best = row.iter().copied().fold(f32::MIN, f32::max);
        // (gap, limit): no limit; a limit below the count in the smallest band; a large limit.
        let settings = [(0.25, 0u32), (2.0, 1u32), (0.5, 1000u32), (-1.0, 0u32)];
        let rows = settings.len();
        let logits = gpu.alloc(rows * vocab).unwrap();
        let all: Vec<f32> = (0..rows).flat_map(|_| row.iter().copied()).collect();
        gpu.write_now(logits, &all).unwrap();
        let gaps = gpu.alloc(rows).unwrap();
        let limits = gpu.alloc(rows).unwrap();
        gpu.write_now(gaps, &settings.map(|s| s.0)).unwrap();
        gpu.write_now(limits, &settings.map(|s| s.1)).unwrap();
        let results_device = gpu.alloc(rows * 2).unwrap();
        gpu.zero(results_device, rows * 2).unwrap();
        let capacity = 8192;
        let values_device = gpu.alloc(rows * capacity).unwrap();
        let ids_device = gpu.alloc(rows * capacity).unwrap();
        gpu.launch_blocks(
            kernels.top_candidates,
            [rows, 1],
            SCAN_THREADS,
            &[
                Arg::Ptr(logits),
                Arg::Int(vocab),
                Arg::Ptr(gaps),
                Arg::Ptr(limits),
                Arg::Ptr(results_device),
                Arg::Ptr(values_device),
                Arg::Ptr(ids_device),
                Arg::Int(capacity),
            ],
        )
        .unwrap();
        let mut results = vec![0u32; rows * 2];
        let mut values = vec![0f32; rows * capacity];
        let mut ids = vec![0u32; rows * capacity];
        gpu.read(results_device, &mut results).unwrap();
        gpu.read(values_device, &mut values).unwrap();
        gpu.read(ids_device, &mut ids).unwrap();
        gpu.wait().unwrap();

        // Spread over several blocks a row, the same tokens.
        let scratch = gpu
            .alloc(rows * CANDIDATE_BLOCKS * (1 + GAP_LEVELS))
            .unwrap();
        gpu.zero(results_device, rows * 2).unwrap();
        top_candidates(
            &gpu,
            &kernels,
            rows,
            logits,
            vocab,
            [gaps, limits],
            [results_device, values_device, ids_device],
            capacity,
            scratch,
        )
        .unwrap();
        let mut split_results = vec![0u32; rows * 2];
        let mut split_ids = vec![0u32; rows * capacity];
        gpu.read(results_device, &mut split_results).unwrap();
        gpu.read(ids_device, &mut split_ids).unwrap();
        gpu.wait().unwrap();
        for index in 0..rows {
            let count = results[index * 2] as usize;
            assert_eq!(split_results[index * 2] as usize, count);
            let sorted = |ids: &[u32]| {
                let mut ids = ids[index * capacity..][..count].to_vec();
                ids.sort_unstable();
                ids
            };
            assert_eq!(sorted(&split_ids), sorted(&ids));
        }

        for (index, &(gap, limit)) in settings.iter().enumerate() {
            let count = results[index * 2] as usize;
            if gap < 0.0 {
                assert_eq!(count, 0, "a negative gap skips the row");
                continue;
            }
            // Without a limit, it's exactly the tokens within the gap. With one, the band the
            // kernel settled on: it must contain the limit's worth of the best tokens.
            let expected: Vec<u32> = (0..vocab as u32)
                .filter(|&i| row[i as usize] >= best - gap)
                .collect();
            let mut got: Vec<u32> = ids[index * capacity..][..count].to_vec();
            got.sort_unstable();
            if limit == 0 {
                assert_eq!(got, expected);
            } else {
                assert!(count >= (limit as usize).min(expected.len()));
                assert!(got.iter().all(|i| expected.binary_search(i).is_ok()));
                // Nothing that made the cut can be worse than something left out of it.
                let cut = got
                    .iter()
                    .map(|&i| row[i as usize])
                    .fold(f32::MAX, f32::min);
                assert!(
                    (0..vocab as u32)
                        .all(|i| got.binary_search(&i).is_ok() || row[i as usize] <= cut)
                );
            }
            for (&value, &id) in values[index * capacity..][..count]
                .iter()
                .zip(&ids[index * capacity..][..count])
            {
                assert_eq!(value, row[id as usize]);
            }
        }
    }

    #[test]
    fn drawn_tokens_follow_the_distribution() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        let (vocab, rows, rounds) = (5000, 512, 200);
        let temperature = 0.7f32;
        // A few likely tokens, among many unlikely ones.
        let row: Vec<f32> = pseudo_random(vocab, 33)
            .iter()
            .enumerate()
            .map(|(i, v)| if i % 197 == 3 { 2.0 + v } else { v - 14.0 })
            .collect();
        let logits = gpu.alloc(rows * vocab).unwrap();
        let all: Vec<f32> = (0..rows).flat_map(|_| row.iter().copied()).collect();
        gpu.write_now(logits, &all).unwrap();
        let temperatures = gpu.alloc(rows).unwrap();
        gpu.write_now(temperatures, &vec![temperature; rows])
            .unwrap();
        let keys = gpu.alloc(rows * 2).unwrap();
        let results_device = gpu.alloc(rows * 2).unwrap();
        let mut counts = vec![0u64; vocab];
        let mut draw = 0usize;
        for _ in 0..rounds {
            let round: Vec<u32> = (0..rows)
                .flat_map(|_| {
                    draw += 1;
                    let key = crate::sampler::draw_key(1234, draw);
                    [key as u32, (key >> 32) as u32]
                })
                .collect();
            gpu.write_now(keys, &round).unwrap();
            gpu.launch_blocks(
                kernels.draw_tokens,
                [rows, 1],
                SCAN_THREADS,
                &[
                    Arg::Ptr(logits),
                    Arg::Int(vocab),
                    Arg::Ptr(temperatures),
                    Arg::Ptr(keys),
                    Arg::Ptr(results_device),
                ],
            )
            .unwrap();
            let mut results = vec![0u32; rows * 2];
            gpu.read(results_device, &mut results).unwrap();
            gpu.wait().unwrap();
            for result in results.chunks(2) {
                counts[result[1] as usize] += 1;
            }
        }

        let max = row.iter().copied().fold(f32::MIN, f32::max);
        let weights: Vec<f64> = row
            .iter()
            .map(|&l| (((l - max) / temperature) as f64).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let draws = (rows * rounds) as f64;
        // Pearson's chi-squared over the 40 likeliest tokens, plus everything else as one bin.
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
        let (top, rest) = order.split_at(40);
        let bins: Vec<(f64, f64)> = top
            .iter()
            .map(|&i| (counts[i] as f64, draws * weights[i] / total))
            .chain(std::iter::once((
                rest.iter().map(|&i| counts[i] as f64).sum(),
                rest.iter().map(|&i| draws * weights[i] / total).sum(),
            )))
            .collect();
        let chi2: f64 = bins.iter().map(|(o, e)| (o - e) * (o - e) / e).sum();
        // With 40 degrees of freedom, 100 is out past the 1 in 10 million mark.
        assert!(chi2 < 100.0, "chi-squared {chi2}: {bins:?}");
    }

    #[test]
    fn matmul_with_4_bit_weights_matches_arithmetic() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        // Whole groups of 128 columns, rows past one tile and not a whole number of them.
        for (m, n, batch) in [
            (16, 128, 1),
            (40, 256, 17),
            (24, 384, 3),
            (64, 256, 64),
            (8, 128, 2),
        ] {
            for (use_bias, accumulate) in [(false, false), (true, true)] {
                let groups = n / QUANT_GROUP;
                let values: Vec<u8> = (0..m * n).map(|i| ((i * 7 + i / 5) % 16) as u8).collect();
                let zeros: Vec<u8> = (0..m * groups).map(|i| ((i * 5) % 17) as u8).collect();
                let scales: Vec<f32> = pseudo_random(m * groups, 13)
                    .iter()
                    .map(|v| v * 0.1)
                    .collect();
                let dequantized: Vec<f32> = (0..m * n)
                    .map(|i| {
                        let g = (i / n) * groups + (i % n) / QUANT_GROUP;
                        (values[i] as f32 - zeros[g] as f32) * scales[g]
                    })
                    .collect();
                let x_values = pseudo_random(batch * n, 7);
                let bias_values = pseudo_random(m, 5);
                let start_values = pseudo_random(batch * m, 3);
                let packed = pack_int4(&values, m, n);
                let data = gpu.alloc(packed.len().div_ceil(4)).unwrap();
                gpu.write_now(data, &packed).unwrap();
                let scales_device = gpu.alloc(scales.len()).unwrap();
                gpu.write_now(scales_device, &scales).unwrap();
                let zeros_device = gpu.alloc(zeros.len().div_ceil(4)).unwrap();
                gpu.write_now(zeros_device, &zeros).unwrap();
                let x16: Vec<u16> = x_values.iter().map(|&v| f32_to_bf16(v)).collect();
                let rounded_x: Vec<f32> = x16.iter().map(|&h| bf16_to_f32(h)).collect();
                let x = input_buffer(&gpu, Precision::Bf16, batch + PADDING_ROWS, n).unwrap();
                gpu.write_now(x, &to_tiles(&x16, batch, n)).unwrap();
                let bias = match use_bias {
                    true => {
                        let device = gpu.alloc(m).unwrap();
                        gpu.write_now(device, &bias_values).unwrap();
                        device
                    }
                    false => Pointer::NULL,
                };
                let out = gpu.alloc((batch + PADDING_ROWS) * m).unwrap();
                gpu.write_now(out, &start_values).unwrap();
                let matrix = Matrix {
                    data,
                    rows: m,
                    cols: n,
                    bias,
                    scratch: Pointer::NULL,
                    parts: Pointer::NULL,
                    scales: scales_device,
                    fp8: false,
                    zeros: zeros_device,
                };
                launch_matmul(
                    &gpu,
                    &kernels,
                    Precision::Bf16,
                    &matrix,
                    x,
                    batch,
                    out,
                    accumulate,
                )
                .unwrap();
                let mut result = vec![0.0f32; batch * m];
                gpu.read(out, &mut result).unwrap();
                gpu.wait().unwrap();
                for b in 0..batch {
                    for r in 0..m {
                        let mut expected: f64 = (0..n)
                            .map(|i| dequantized[r * n + i] as f64 * rounded_x[b * n + i] as f64)
                            .sum();
                        if use_bias {
                            expected += bias_values[r] as f64;
                        }
                        if accumulate {
                            expected += start_values[b * m + r] as f64;
                        }
                        let got = result[b * m + r] as f64;
                        assert!(
                            (got - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                            "{m}x{n} batch {batch}: [{b}][{r}] = {got}, expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_with_8_bit_weights_matches_arithmetic() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        // Columns past one group of 128 (and not a whole number of them), rows past one tile.
        for (m, n, batch) in [
            (16, 16, 1),
            (40, 144, 17),
            (33, 300, 3),
            (64, 256, 64),
            (7, 129, 2),
        ] {
            for (use_bias, accumulate) in [(false, false), (true, true)] {
                let w_values = pseudo_random(m * n, 11);
                let x_values = pseudo_random(batch * n, 7);
                let bias_values = pseudo_random(m, 5);
                let start_values = pseudo_random(batch * m, 3);
                let (bytes, scales) = quantize_groups(&w_values, m, n);
                let groups = n.div_ceil(QUANT_GROUP);
                let dequantized: Vec<f32> = (0..m * n)
                    .map(|i| bytes[i] as f32 * scales[(i / n) * groups + (i % n) / QUANT_GROUP])
                    .collect();
                let tiles = to_lane_tiles(&bytes, m, n);
                let data = gpu.alloc(tiles.len().div_ceil(4)).unwrap();
                gpu.write_now(data, &tiles).unwrap();
                let scales_device = gpu.alloc(scales.len()).unwrap();
                gpu.write_now(scales_device, &scales).unwrap();
                let x16: Vec<u16> = x_values.iter().map(|&v| f32_to_bf16(v)).collect();
                let rounded_x: Vec<f32> = x16.iter().map(|&h| bf16_to_f32(h)).collect();
                let x = input_buffer(&gpu, Precision::Bf16, batch + PADDING_ROWS, n).unwrap();
                gpu.write_now(x, &to_tiles(&x16, batch, n)).unwrap();
                let bias = match use_bias {
                    true => {
                        let device = gpu.alloc(m).unwrap();
                        gpu.write_now(device, &bias_values).unwrap();
                        device
                    }
                    false => Pointer::NULL,
                };
                let out = gpu.alloc((batch + PADDING_ROWS) * m).unwrap();
                gpu.write_now(out, &start_values).unwrap();
                let matrix = Matrix {
                    data,
                    rows: m,
                    cols: n,
                    bias,
                    scratch: Pointer::NULL,
                    parts: Pointer::NULL,
                    scales: scales_device,
                    fp8: false,
                    zeros: Pointer::NULL,
                };
                launch_matmul(
                    &gpu,
                    &kernels,
                    Precision::Bf16,
                    &matrix,
                    x,
                    batch,
                    out,
                    accumulate,
                )
                .unwrap();
                let mut result = vec![0.0f32; batch * m];
                gpu.read(out, &mut result).unwrap();
                gpu.wait().unwrap();
                for b in 0..batch {
                    for r in 0..m {
                        let mut expected: f64 = (0..n)
                            .map(|i| dequantized[r * n + i] as f64 * rounded_x[b * n + i] as f64)
                            .sum();
                        if use_bias {
                            expected += bias_values[r] as f64;
                        }
                        if accumulate {
                            expected += start_values[b * m + r] as f64;
                        }
                        let got = result[b * m + r] as f64;
                        assert!(
                            (got - expected).abs() < 5e-4 * (1.0 + expected.abs()),
                            "{m}x{n} batch {batch}: [{b}][{r}] = {got}, expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn matmul_kernels_match_arithmetic() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        let shapes = [
            (16, 16, 1),
            (32, 16, 16),
            (20, 16, 3),
            (16, 40, 17),
            (40, 24, 33),
            (33, 17, 65),
            (7, 5, 2),
            (64, 64, 64),
            (65, 33, 100),
        ];
        for precision in [Precision::Bf16, Precision::F32] {
            for (m, n, batch) in shapes {
                for (use_bias, accumulate) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let w_values = pseudo_random(m * n, 11);
                    let x_values = pseudo_random(batch * n, 7);
                    let bias_values = pseudo_random(m, 5);
                    let start_values = pseudo_random(batch * m, 3);

                    let (data, x, rounded_w, rounded_x) = match precision {
                        Precision::Bf16 => {
                            let w16: Vec<u16> = w_values.iter().map(|&v| f32_to_bf16(v)).collect();
                            let x16: Vec<u16> = x_values.iter().map(|&v| f32_to_bf16(v)).collect();
                            let tiles = to_tiles(&w16, m, n);
                            let data = gpu.alloc(tiles.len().div_ceil(2)).unwrap();
                            gpu.write_now(data, &tiles).unwrap();
                            let x_tiles = to_tiles(&x16, batch, n);
                            let x = input_buffer(&gpu, precision, batch + PADDING_ROWS, n).unwrap();
                            gpu.write_now(x, &x_tiles).unwrap();
                            let widen =
                                |v: &[u16]| v.iter().map(|&h| bf16_to_f32(h)).collect::<Vec<f32>>();
                            (data, x, widen(&w16), widen(&x16))
                        }
                        Precision::F32 => {
                            let padded = m.div_ceil(BLOCK_ROWS) * BLOCK_ROWS;
                            let data = gpu.alloc(padded * n).unwrap();
                            gpu.zero(data, padded * n).unwrap();
                            gpu.write_now(data, &w_values).unwrap();
                            let x = input_buffer(&gpu, precision, batch + PADDING_ROWS, n).unwrap();
                            gpu.write_now(x, &x_values).unwrap();
                            (data, x, w_values.clone(), x_values.clone())
                        }
                    };
                    let bias = if use_bias {
                        let device = gpu.alloc(m).unwrap();
                        gpu.write_now(device, &bias_values).unwrap();
                        device
                    } else {
                        Pointer::NULL
                    };
                    let out = gpu.alloc((batch + PADDING_ROWS) * m).unwrap();
                    gpu.write_now(out, &start_values).unwrap();
                    let scratch = gpu
                        .alloc(tile_scratch_elements(batch + PADDING_ROWS, m))
                        .unwrap();
                    let matrix = Matrix {
                        data,
                        rows: m,
                        cols: n,
                        bias,
                        scratch,
                        parts: Pointer::NULL,
                        scales: Pointer::NULL,
                        fp8: false,
                        zeros: Pointer::NULL,
                    };
                    launch_matmul(
                        &gpu, &kernels, precision, &matrix, x, batch, out, accumulate,
                    )
                    .unwrap();
                    let mut result = vec![0.0f32; batch * m];
                    gpu.read(out, &mut result).unwrap();
                    gpu.wait().unwrap();

                    for b in 0..batch {
                        for r in 0..m {
                            let mut expected: f64 = (0..n)
                                .map(|i| rounded_w[r * n + i] as f64 * rounded_x[b * n + i] as f64)
                                .sum();
                            if use_bias {
                                expected += bias_values[r] as f64;
                            }
                            if accumulate {
                                expected += start_values[b * m + r] as f64;
                            }
                            let got = result[b * m + r] as f64;
                            assert!(
                                (got - expected).abs() < 5e-4 * (1.0 + expected.abs()),
                                "{precision:?} {m}x{n} batch {batch} bias {use_bias} add {accumulate}: [{b}][{r}] = {got}, expected {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Steps with many rows go through cute-rs's `tinyllm_linear`, steps with some through
    /// `matmul_ranged` and steps with few through `matmul_split`; a row's results must be the same
    /// bits whichever ran it.
    #[test]
    fn large_and_small_steps_match_bit_for_bit() {
        let Ok(gpu) = Gpu::open() else {
            return;
        };
        gpu.attach().unwrap();
        let module = gpu.load_kernels(KERNELS_PTX).unwrap();
        let kernels = Kernels::find(&gpu, &module).unwrap();
        for (m, n, rows) in [
            (128, 64, 100),
            (192, 96, 130),
            (64, 896, 200),
            (128, 4864, 70),
            (256, 160, 300),
        ] {
            for (use_bias, accumulate, quantized) in [
                (false, false, false),
                (true, true, false),
                (false, false, true),
                (true, true, true),
            ] {
                if quantized && n % QUANT_GROUP != 0 {
                    continue;
                }
                let w16: Vec<u16> = pseudo_random(m * n, 11)
                    .iter()
                    .map(|&v| f32_to_bf16(v))
                    .collect();
                let x16: Vec<u16> = pseudo_random(rows * n, 7)
                    .iter()
                    .map(|&v| f32_to_bf16(v))
                    .collect();
                let start = pseudo_random(rows * m, 3);
                let tiles = to_tiles(&w16, m, n);
                let data = gpu.alloc(tiles.len().div_ceil(2)).unwrap();
                gpu.write_now(data, &tiles).unwrap();
                let bias = if use_bias {
                    let device = gpu.alloc(m).unwrap();
                    gpu.write_now(device, &pseudo_random(m, 5)).unwrap();
                    device
                } else {
                    Pointer::NULL
                };
                let mut matrix = Matrix {
                    data,
                    rows: m,
                    cols: n,
                    bias,
                    scratch: Pointer::NULL,
                    parts: Pointer::NULL,
                    scales: Pointer::NULL,
                    fp8: false,
                    zeros: Pointer::NULL,
                };
                if !quantized && split_rows(m, n) > 0 {
                    matrix.parts = gpu
                        .alloc(8 * rows.next_multiple_of(SPLIT_ROWS) * m)
                        .unwrap();
                }
                if quantized {
                    let groups = n / QUANT_GROUP;
                    let values: Vec<u8> =
                        (0..m * n).map(|i| ((i * 7 + i / 5) % 16) as u8).collect();
                    let zeros: Vec<u8> = (0..m * groups).map(|i| ((i * 5) % 17) as u8).collect();
                    let scales: Vec<f32> = pseudo_random(m * groups, 13)
                        .iter()
                        .map(|v| v * 0.1)
                        .collect();
                    let packed = pack_int4(&values, m, n);
                    matrix.data = gpu.alloc(packed.len().div_ceil(4)).unwrap();
                    gpu.write_now(matrix.data, &packed).unwrap();
                    matrix.scales = gpu.alloc(scales.len()).unwrap();
                    gpu.write_now(matrix.scales, &scales).unwrap();
                    matrix.zeros = gpu.alloc(zeros.len().div_ceil(4)).unwrap();
                    gpu.write_now(matrix.zeros, &zeros).unwrap();
                }
                // `x16`'s rows from `first`, `count` of them, as one step.
                let step = |first: usize, count: usize| -> Vec<f32> {
                    let x = input_buffer(&gpu, Precision::Bf16, count, n).unwrap();
                    gpu.write_now(x, &to_tiles(&x16[first * n..(first + count) * n], count, n))
                        .unwrap();
                    // Room for the rows past the step's that the kernels may touch.
                    let out = gpu.alloc((count + PADDING_ROWS) * m).unwrap();
                    gpu.write_now(out, &start[first * m..(first + count) * m])
                        .unwrap();
                    launch_matmul(
                        &gpu,
                        &kernels,
                        Precision::Bf16,
                        &matrix,
                        x,
                        count,
                        out,
                        accumulate,
                    )
                    .unwrap();
                    let mut result = vec![0.0f32; count * m];
                    gpu.read(out, &mut result).unwrap();
                    gpu.wait().unwrap();
                    result
                };
                use std::sync::atomic::Ordering::Relaxed;
                LINEAR_CHOICE.store(1, Relaxed);
                let large = step(0, rows);
                // Each of `tinyllm_linear`'s block shapes that fits, then the split kernels.
                for shape in 0..5 {
                    LINEAR_SHAPE.store(shape, Relaxed);
                    let forced = step(0, rows);
                    assert!(
                        forced
                            .iter()
                            .zip(&large)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{m}x{n}, {rows} rows, bias {use_bias}, 4-bit {quantized}: block shape {shape}"
                    );
                }
                LINEAR_SHAPE.store(usize::MAX, Relaxed);
                LINEAR_CHOICE.store(3, Relaxed);
                let ranged = step(0, rows);
                for (i, (a, b)) in ranged.iter().zip(&large).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{m}x{n}, {rows} rows, bias {use_bias}, 4-bit {quantized}, matmul_ranged: row {}, column {}",
                        i / m,
                        i % m
                    );
                }
                LINEAR_CHOICE.store(2, Relaxed);
                let small_steps: Vec<_> = (0..rows)
                    .step_by(TILE)
                    .map(|first| (first, step(first, TILE.min(rows - first))))
                    .collect();
                LINEAR_CHOICE.store(0, Relaxed);
                for (first, small) in small_steps {
                    for (i, (a, b)) in small.iter().zip(&large[first * m..]).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{m}x{n}, {rows} rows, bias {use_bias}, 4-bit {quantized}: row {}, column {}",
                            first + i / m,
                            i % m
                        );
                    }
                }
            }
        }
    }
}
