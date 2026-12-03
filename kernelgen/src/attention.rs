//! tinyllm's attention: cute-flashinfer's prefill kernel ([`prefill::body_with`]) over
//! tinyllm's KV cache, for every row of a step (prompt rows, rows checking speculative guesses,
//! and rows of generation alike).
//!
//! tinyllm's results don't depend on what else is in a step, so a row must be computed the
//! same way whichever step it is in. That fixes everything FlashInfer would choose per batch:
//!
//! * One tile shape: [`CTA_TILE_Q`] packed query rows (queries times the GQA group), with
//!   [`TileConfig::sm89_hd`]'s K/V tile, whatever the GPU.
//! * Always split into chunks of a fixed number of tokens from position 0 (the plan's
//!   `kv_chunk_size`, chosen by tinyllm, not by the batch), each chunk's normalised state
//!   written to f32 scratch, and the chunks merged by tinyllm in order. A query sees the same
//!   chunks in any step; chunks past its causal reach come out with `lse = -inf` (and a NaN
//!   output), which the merge skips.
//! * K and V are read in tinyllm's tile layout ([`tile_vector`]): the pool of a layer is
//!   16-slot pages, each slot's row of all KV heads cut into 16-wide chunks, a page stored
//!   chunk by chunk, each chunk 16 slots' rows of 16 values. Queries are NHD BFloat16
//!   `[rows, num_qo_heads, head_dim]`.
//! * The kernel loops over the plan's CTAs (`blockIdx.x`, `+ gridDim.x`, up to the count at
//!   `num_ctas[0]`), so a step's launch is the same whatever the plan, and can be recorded
//!   in a CUDA graph.
//!
//! The parameters are the prefill kernel's ([`prefill::p`]), then `num_ctas`. Launch with a
//! grid of `(any, num_kv_heads)` blocks of [`TileConfig::block`] threads and
//! [`TileConfig::smem_bytes`]-equivalent shared memory (static here).
use cute_rs::prelude::*;

use flashinfer::decode::{KvDtype, Variant};
use flashinfer::prefill::{self, CtaCoords, KernelSpec, KvLayout, KvVector, Params, TileConfig};

/// Packed query rows per CTA.
pub const CTA_TILE_Q: usize = 64;
/// Tokens per page of tinyllm's KV cache.
pub const PAGE_SIZE: usize = 16;

/// The kernel's spec for head dimension `head_dim` and GQA group `group`.
pub fn spec(head_dim: usize, group: usize) -> KernelSpec {
    KernelSpec {
        tile: TileConfig::sm89_hd(CTA_TILE_Q, KvDtype::F16, head_dim),
        group,
        page_size: PAGE_SIZE,
        causal: true,
        partition: true,
        variant: Variant::NONE,
    }
}

/// The kernel's name for `head_dim` and `group`.
pub fn name(head_dim: usize, group: usize) -> String {
    format!("tinyllm_attention_hd{head_dim}_g{group}")
}

/// Where a vector of a K/V row is in tinyllm's tile layout. A slot's row of all KV heads is
/// cut into 16-wide chunks of 16 slots' rows each (32 vectors a chunk), so the vector 8 further
/// along a head is 4 chunks (128 vectors) on.
pub fn tile_vector(v: KvVector) -> Int32 {
    let hd = v.head_dim as i32;
    let col = v.kv_head * hd + v.vec * 8;
    ((v.row / 16) * (v.num_kv_heads * (hd / 16)) + col / 16) * 32
        + (v.row % 16) * 2
        + (col % 16) / 8
}

/// The attention kernel for head dimension `head_dim` (64, 128 or 256) and GQA group `group`.
pub fn kernel(head_dim: usize, group: usize) -> Kernel {
    let spec = spec(head_dim, group);
    Kernel::builder(name(head_dim, group))
        .block_dim(spec.tile.block())
        .build(|| {
            let prm = Params::declare_dt::<F16>("", true);
            let num_ctas = param_ptr::<i32>("num_ctas");
            let smem = make_smem_tensor_aligned::<F16>(
                Layout::col_major(spec.tile.smem_elems_hd(head_dim)),
                16,
            );
            let total = num_ctas.load_at(Int32::from(0));
            let tiles = KvLayout::Custom {
                vector: &tile_vector,
                step: 128,
            };
            for_range_carry(block_idx().x, total, grid_dim().x, (), |cta, ()| {
                // The previous CTA's reads of shared memory are done before this one writes it.
                sync_threads();
                let at = CtaCoords {
                    lane: thread_idx().x,
                    wq: thread_idx().y,
                    wkv: thread_idx().z,
                    kv_head: block_idx().y,
                    cta,
                };
                prefill::body_with::<F16>(&spec, head_dim, true, &prm, &smem, at, tiles);
            });
        })
}
