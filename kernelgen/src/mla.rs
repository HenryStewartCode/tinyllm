//! tinyllm's MLA kernel: cute-flashinfer's MLA kernel ([`mla::kernel_unmerged`]) over
//! tinyllm's cache, 16-token pages, causal, and without the fused merge.
//!
//! tinyllm's results don't depend on what else is in a step, so it splits every request into
//! chunks of a fixed number of tokens from position 0 itself, gives every work item a partial
//! row (`partial_indptr >= 0`), and merges each row's chunks in order with a kernel of its
//! own. Without the merge there is no grid-wide barrier either: the launch isn't cooperative,
//! takes any grid of `(1, clusters)` blocks (with `work_indptr` that long), and can be
//! recorded in a CUDA graph. The parameters are [`mla::p`]'s; `merge`, `o`, `lse` and
//! `barrier` are not read or written.
use cute_rs::prelude::*;
use flashinfer::mla::{self, KernelSpec, SmemConfig};

/// Tokens per page of tinyllm's cache.
pub const PAGE_SIZE: usize = 16;

/// The kernel for `num_heads` heads with the KV pipeline `smem` (named [`name`]); it needs
/// [`SmemConfig::shared_bytes`] of dynamic shared memory. A row's result depends on its own
/// query and keys and on `smem`, not on the other rows of its tile.
pub fn kernel(num_heads: usize, smem: SmemConfig) -> Kernel {
    let spec = KernelSpec {
        num_heads,
        page_size: PAGE_SIZE,
        causal: true,
        smem,
    };
    mla::kernel_unmerged(&spec, &name(num_heads, smem))
}

/// The kernel's name: `tinyllm_mla_h{num_heads}` and the config's [`SmemConfig::suffix`].
pub fn name(num_heads: usize, smem: SmemConfig) -> String {
    format!("tinyllm_mla_h{num_heads}{}", smem.suffix())
}
