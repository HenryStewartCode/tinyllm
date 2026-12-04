// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// This kernel is that of cute-rs's examples/runtime_gemm.rs, so it follows the
// design of a CuTe DSL example of NVIDIA CUTLASS 4.8.1:
//   examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py,
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// and takes its MMA, copy and shared-memory layouts and its swizzle from it.
// Those parts are under the BSD-3-Clause licence, and the rest of the file is
// cute-rs's own, under MIT OR Apache-2.0. cute-rs's THIRD-PARTY-NOTICES.md
// has the licence text and describes what is taken.
//! tinyllm's grouped matmul for mixtures of experts, for steps with many rows:
//! `tinyllm_linear` with each 128-row block of `x` multiplied by its own
//! expert's weights.
//!
//! tinyllm sorts a step's (row, expert) pairs by expert, each expert's run
//! padded to whole blocks, and `group_expert[g]` is the expert of 16-row
//! group `g`; a block's expert is that of its first group, and the experts'
//! weights are `expert_stride` elements apart. `num_groups[0]` groups are in
//! use; blocks past them stop at once. The whole of K is one range, summed
//! from zero in order, as tinyllm's `moe_matmul` adds it, so a row's results
//! don't depend on which of the two ran it. Every row of a block in use is
//! written, padding included, and nothing is added to `out`.
//!
//! The rest is as for tinyllm_linear:
//!
//! It is `runtime_gemm` with three changes for tinyllm:
//!
//! * `x` (`rows x k`) and `w` (`m x k`) are in tinyllm's tile layout: 16 x 16
//!   tiles, each row-major, a tile row's tiles one after another, and tile rows
//!   one after another. Element `(r, c)` is at
//!   `(r / 16) * 16k + (c / 16) * 256 + (r % 16) * 16 + c % 16`.
//! * The K dimension is added up in ranges of `range_tiles` K tiles: each
//!   range's products are summed from zero, in order, and the ranges' sums are
//!   then added in order. tinyllm's kernel for steps with few rows adds in
//!   exactly this order (one warp per range), and the ranges depend only on
//!   `k`, so a row's results don't depend on which kernel ran it, and so not
//!   on what else was in the step.
//! * `rows` is a runtime bound: rows past it are read (tinyllm's buffers are
//!   padded to a multiple of `BM` rows) but not written. Then `out` gets
//!   `out + sum` if `accumulate` is set, and `+ bias[c]` if `has_bias` is.
//!
//! `m` must be a multiple of `BN` and `k` of `BK`. Launch with a grid of
//! `(ceil(rows / BM), m / BN)` blocks of 128 threads.
//!
//! Run with `cargo run --release --bin tinyllm_moe_linear [PTX_PATH]` in `kernelgen/`;
//! with a path, the kernel's PTX for SM80 is written there.
use cute_rs::prelude::*;

pub const BM: usize = 128;
pub const BN: usize = 64;
pub const BK: usize = 32;
const STAGES: usize = 3;
/// A static upper bound on every mode, a multiple of every tile size.
const BOUND: usize = 1 << 26;

/// A tensor in tinyllm's tile layout, with `k` columns.
fn tiled<T: Numeric>(ptr: &Ptr<T>, k: Int32) -> Tensor<T> {
    make_tensor(
        ptr,
        Layout::with_strides(
            ((16, BOUND / 16), (16, BOUND / 16)),
            ((16, k * 16), (1, 256)),
        ),
    )
}

pub fn build() -> Kernel {
    Kernel::builder("tinyllm_moe_linear")
        .block_dim([128, 1, 1])
        .build(|| {
            let w = param_ptr::<BF16>("w");
            let expert_stride = param_extent("expert_stride", BN * BK);
            let group_expert = param_ptr::<i32>("group_expert");
            let num_groups = param_ptr::<i32>("num_groups");
            let x = param_ptr::<BF16>("x");
            let out = param_ptr::<f32>("out");
            let m = param_extent("m", BN);
            let k = param_extent("k", BK);
            let groups = num_groups.load_at(Int32::from(0));
            let first_group = block_idx().x * (BM / 16) as i32;

            let a = tiled(&x, k);
            // Blocks past the groups in use have nothing to do.
            if_(first_group.lt(groups), || {
                let expert = group_expert.load_at(first_group.as_index());
                let b = tiled(&w.offset((expert * expert_stride).as_index()), k);
                let c = make_tensor(&out, Layout::with_strides((BOUND, BOUND), (m, 1)));
                let ids = make_identity_tensor((BOUND, BOUND));

                let tid = thread_idx().x;
                let bid = block_idx();
                let cta = (bid.x, bid.y, ..);
                let g_a = local_tile_proj(&a, (BM, BN, BK), cta, &[true, false, true]);
                let g_b = local_tile_proj(&b, (BM, BN, BK), cta, &[false, true, true]);
                let g_c = local_tile_proj(&c, (BM, BN, BK), cta, &[true, true, false]);
                let g_ids = local_tile_proj(&ids, (BM, BN, BK), cta, &[true, true, false]);
                let k_tiles = k / BK as i32;

                let atom = Layout::row_major((8, 32));
                let sw = make_swizzle(2, 3, 3);
                let s_a = make_smem_tensor::<BF16>(make_composed_layout(
                    sw,
                    0,
                    tile_to_shape(&atom, (BM, BK, STAGES)),
                ));
                let s_b = make_smem_tensor::<BF16>(make_composed_layout(
                    sw,
                    0,
                    tile_to_shape(&atom, (BN, BK, STAGES)),
                ));

                let g2s_atom = make_copy_atom::<BF16>(CopyOp::CpAsync {
                    bytes: 16,
                    bypass_l1: true,
                });
                let g2s = make_tiled_copy_tv(
                    &g2s_atom,
                    &Layout::row_major((32, 4)),
                    &Layout::row_major((1, 8)),
                );
                let thr_g2s = g2s.copy_thread_view(tid);
                let t_a_g = thr_g2s.partition_s(&g_a);
                let t_a_s = thr_g2s.partition_d(&s_a);
                let t_b_g = thr_g2s.partition_s(&g_b);
                let t_b_s = thr_g2s.partition_d(&s_b);

                let mma = make_tiled_mma(
                    make_mma_atom(MmaOp::Sm80(MmaKind::M16N8K16F32BF16)),
                    Layout::col_major((2, 2, 1)),
                );
                let thr_mma = mma.mma_thread_view(tid);
                let r_a = thr_mma.create_fragment_a::<BF16, _>(&s_a.slice((.., .., 0)));
                let r_b = thr_mma.create_fragment_b::<BF16, _>(&s_b.slice((.., .., 0)));
                let t_c_g = thr_mma.create_thread_view_c(&g_c);
                let t_ids = thr_mma.create_thread_view_c(&g_ids);
                // `acc` holds the current range's sum, `total` the earlier ranges'.
                let acc = thr_mma.create_fragment_c::<f32, _>(&g_c);
                let total = thr_mma.create_fragment_c::<f32, _>(&g_c);
                acc.fill(0.0);
                total.fill(0.0);

                let s2r_a = make_tiled_copy_a(
                    &make_copy_atom::<BF16>(CopyOp::LdMatrix {
                        num: 4,
                        trans: false,
                    }),
                    &mma,
                );
                let s2r_b = make_tiled_copy_b(
                    &make_copy_atom::<BF16>(CopyOp::LdMatrix {
                        num: 2,
                        trans: false,
                    }),
                    &mma,
                );
                let thr_s2r_a = s2r_a.copy_thread_view(tid);
                let thr_s2r_b = s2r_b.copy_thread_view(tid);
                let t_a_s_view = thr_s2r_a.partition_s(&s_a);
                let t_b_s_view = thr_s2r_b.partition_s(&s_b);
                let r_a_view = thr_s2r_a.retile_d(&r_a);
                let r_b_view = thr_s2r_b.retile_d(&r_b);
                let k_blocks = r_a.shape().mode(2).size();

                for s in 0..STAGES - 1 {
                    if_(Int32::from(s).lt(k_tiles), || {
                        copy(
                            &g2s,
                            &t_a_g.slice((.., .., .., s)),
                            &t_a_s.slice((.., .., .., s)),
                        );
                        copy(
                            &g2s,
                            &t_b_g.slice((.., .., .., s)),
                            &t_b_s.slice((.., .., .., s)),
                        );
                    });
                    cp_async_commit_group();
                }

                let (total, _unused) =
                    for_range_carry(0, k_tiles, 1, (acc, total), |k_tile, (acc, total)| {
                        cp_async_wait_group((STAGES - 2) as u32);
                        sync_threads();

                        let next = k_tile + (STAGES - 1) as i32;
                        if_(next.lt(k_tiles), || {
                            let stage = next % STAGES as i32;
                            copy(
                                &g2s,
                                &t_a_g.slice((.., .., .., next)),
                                &t_a_s.slice((.., .., .., stage)),
                            );
                            copy(
                                &g2s,
                                &t_b_g.slice((.., .., .., next)),
                                &t_b_s.slice((.., .., .., stage)),
                            );
                        });
                        cp_async_commit_group();

                        let stage = k_tile % STAGES as i32;
                        for kb in 0..k_blocks {
                            copy(
                                &s2r_a,
                                &t_a_s_view.slice((.., .., kb, stage)),
                                &r_a_view.slice((.., .., kb)),
                            );
                            copy(
                                &s2r_b,
                                &t_b_s_view.slice((.., .., kb, stage)),
                                &r_b_view.slice((.., .., kb)),
                            );
                            gemm(
                                &mma,
                                &acc,
                                &r_a.slice((.., .., kb)),
                                &r_b.slice((.., .., kb)),
                                &acc,
                            );
                        }

                        (acc, total)
                    });

                for i in 0..total.size() {
                    if_(elem_less(t_ids.coord(i), (groups * 16, m)), || {
                        t_c_g.store(i, total.load(i))
                    });
                }
            });
        })
}

/// `rows x k` values in tinyllm's tile layout (rows padded to `padded`), from
/// the row-major `values`.
pub fn to_tiles(values: &[f32], rows: usize, padded: usize, k: usize) -> Vec<f32> {
    let mut tiles = vec![0.0; padded * k];
    for r in 0..rows {
        for c in 0..k {
            tiles[(r / 16) * 16 * k + (c / 16) * 256 + (r % 16) * 16 + c % 16] = values[r * k + c];
        }
    }
    tiles
}

fn bf16_arg(values: &[f32]) -> KernelArg {
    let data = values
        .iter()
        .flat_map(|&v| BF16::from_f32(v).0.to_le_bytes())
        .collect();
    KernelArg::Bytes {
        elem: DType::BF16,
        data,
    }
}

/// `len` integers from -8 to 8: exact in bf16, and their sums of products are
/// exact in f32, so the result is exact whatever the order.
fn small_integers(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % 17) as f32 - 8.0
        })
        .collect()
}

/// Simulate one step: `blocks` blocks of rows, each with its expert, `used` 16-row groups in use.
fn check(kernel: &Kernel, experts: &[i32], used: usize, m: usize, k: usize) {
    let rows = experts.len() * BM;
    let x = small_integers(rows * k, 1);
    let w = small_integers(3 * m * k, 2);
    let old = small_integers(rows * m, 3);
    let mut weights = Vec::new();
    for e in 0..3 {
        weights.extend(to_tiles(&w[e * m * k..(e + 1) * m * k], m, m, k));
    }
    let group_expert: Vec<i32> = experts.iter().flat_map(|&e| [e; BM / 16]).collect();
    let mut args = vec![
        bf16_arg(&weights),
        KernelArg::ScalarI32((m * k) as i32),
        KernelArg::I32(group_expert),
        KernelArg::I32(vec![used as i32]),
        bf16_arg(&to_tiles(&x, rows, rows, k)),
        KernelArg::f32(old.clone()),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32(k as i32),
    ];
    let launch = LaunchConfig::new([experts.len() as u32, (m / BN) as u32, 1], [128, 1, 1]);
    kernel
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let c = args[5].as_f32();
    for r in 0..rows {
        let e = experts[r / BM] as usize;
        for j in 0..m {
            let expected = if r < used * 16 {
                (0..k)
                    .map(|l| x[r * k + l] * w[e * m * k + j * k + l])
                    .sum()
            } else {
                old[r * m + j]
            };
            assert_eq!(c[r * m + j], expected, "out[{r},{j}]");
        }
    }
    println!("experts {experts:?}, {used} groups, {m}x{k}: correct");
}

fn main() {
    let kernel = build();
    check(&kernel, &[2, 0], 16, 64, 64);
    check(&kernel, &[1, 2, 0], 12, 128, 96);
    if let Some(path) = std::env::args().nth(1) {
        let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
        let ptx = kernel
            .compile_ptx(&tc, Arch::Sm80)
            .unwrap_or_else(|e| panic!("PTX compilation failed: {e}"));
        std::fs::write(&path, &ptx).expect("write the PTX");
        println!("wrote {} lines of PTX to {path}", ptx.lines().count());
    }
}
