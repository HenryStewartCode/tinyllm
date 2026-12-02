//! tinyllm's GPU kernels written with cute-rs and its FlashInfer port (`cute-flashinfer`), for
//! the programs in `src/bin` that write them as the PTX files tinyllm embeds (`../src/cuda`).
//!
//! * [`attention`]: FlashInfer's prefill kernel over tinyllm's tile-layout KV cache, for every
//!   row of a step.
//! * [`mla`]: FlashInfer's MLA kernel over tinyllm's cache, without its fused merge.
//! * [`ep`]: adding up a mixture of experts whose experts are split across GPUs.
//!
//! The linear layers (`tinyllm_linear`, `tinyllm_linear_q4`, `tinyllm_moe_linear`) are each in
//! their program, with the checks they run on cute-rs's simulator before writing PTX.

pub mod attention;
pub mod ep;
pub mod mla;
