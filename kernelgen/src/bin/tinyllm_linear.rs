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
//! tinyllm's linear layer for steps with many rows: `out = x * w^T` (plus
//! `out`'s old value and a bias), bf16 inputs, f32 output.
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
//! Run with `cargo run --release --bin tinyllm_linear [PTX_PATH...]` in
//! `kernelgen/`: the PTX for SM80 of each variant (see `VARIANTS`) is written to
//! the paths given.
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
    build_tiles("tinyllm_linear", BM, BN)
}

/// The kernel with blocks of `bm x bn` outputs (`bm` and `bn` multiples of 32): smaller blocks
/// for steps with fewer rows or narrower matrices. The tile shape doesn't change the order a
/// result is added up in, so every variant gives the same bits.
pub fn build_tiles(name: &str, bm: usize, bn: usize) -> Kernel {
    build_shape(name, bm, bn, BK, STAGES, (2, 2), false, false)
}

/// [`build_tiles`] with `bk` columns of K a step, `stages` steps in shared memory and a block of
/// `warps.0 x warps.1` warps (rows by columns of the output).
pub fn build_shape(
    name: &str,
    bm: usize,
    bn: usize,
    bk: usize,
    stages: usize,
    warps: (usize, usize),
    split: bool,
    shared_total: bool,
) -> Kernel {
    let threads = 32 * warps.0 * warps.1;
    Kernel::builder(name)
        .block_dim([threads as u32, 1, 1])
        .build(|| {
            let w = param_ptr::<BF16>("w");
            let x = param_ptr::<BF16>("x");
            let out = param_ptr::<f32>("out");
            let bias = param_ptr::<f32>("bias");
            let m = param_extent("m", bn);
            let k = param_extent("k", bk);
            let rows = param_scalar::<i32>("rows");
            let range_tiles = param_scalar::<i32>("range_tiles");
            let accumulate = param_scalar::<i32>("accumulate");
            let has_bias = param_scalar::<i32>("has_bias");

            let k_tiles = k / bk as i32;
            let ranges = (k_tiles + range_tiles - 1) / range_tiles;
            let bid = block_idx();
            // Split: `blockIdx.y` counts (column of blocks, range), and `accumulate` is the
            // number of floats between one range's sums and the next's in `out`.
            let (column, own_range) = match split {
                true => (bid.y / ranges, bid.y % ranges),
                false => (bid.y, Int32::from(0)),
            };
            let out = match split {
                true => out.offset(own_range * accumulate),
                false => out,
            };
            let a = tiled(&x, k);
            let b = tiled(&w, k);
            let c = make_tensor(&out, Layout::with_strides((BOUND, BOUND), (m, 1)));
            // The bias, the same for every row.
            let bias = make_tensor(&bias, Layout::with_strides((BOUND, BOUND), (0, 1)));
            let ids = make_identity_tensor((BOUND, BOUND));

            let tid = thread_idx().x;
            let cta = (bid.x, column, ..);
            let g_a = local_tile_proj(&a, (bm, bn, bk), cta, &[true, false, true]);
            let g_b = local_tile_proj(&b, (bm, bn, bk), cta, &[false, true, true]);
            let g_c = local_tile_proj(&c, (bm, bn, bk), cta, &[true, true, false]);
            let g_bias = local_tile_proj(&bias, (bm, bn, bk), cta, &[true, true, false]);
            let g_ids = local_tile_proj(&ids, (bm, bn, bk), cta, &[true, true, false]);

            let atom = Layout::row_major((8, 32));
            let sw = make_swizzle(2, 3, 3);
            let s_a = make_smem_tensor::<BF16>(make_composed_layout(
                sw,
                0,
                tile_to_shape(&atom, (bm, bk, stages)),
            ));
            let s_b = make_smem_tensor::<BF16>(make_composed_layout(
                sw,
                0,
                tile_to_shape(&atom, (bn, bk, stages)),
            ));

            let g2s_atom = make_copy_atom::<BF16>(CopyOp::CpAsync {
                bytes: 16,
                bypass_l1: true,
            });
            let g2s = make_tiled_copy_tv(
                &g2s_atom,
                &Layout::row_major((threads * 8 / bk, bk / 8)),
                &Layout::row_major((1, 8)),
            );
            let thr_g2s = g2s.copy_thread_view(tid);
            let t_a_g = thr_g2s.partition_s(&g_a);
            let t_a_s = thr_g2s.partition_d(&s_a);
            let t_b_g = thr_g2s.partition_s(&g_b);
            let t_b_s = thr_g2s.partition_d(&s_b);

            let mma = make_tiled_mma(
                make_mma_atom(MmaOp::Sm80(MmaKind::M16N8K16F32BF16)),
                Layout::col_major((warps.0, warps.1, 1)),
            );
            let thr_mma = mma.mma_thread_view(tid);
            let r_a = thr_mma.create_fragment_a::<BF16, _>(&s_a.slice((.., .., 0)));
            let r_b = thr_mma.create_fragment_b::<BF16, _>(&s_b.slice((.., .., 0)));
            let t_c_g = thr_mma.create_thread_view_c(&g_c);
            let t_bias = thr_mma.create_thread_view_c(&g_bias);
            let t_ids = thr_mma.create_thread_view_c(&g_ids);
            // `acc` holds the current range's sum, `total` the earlier ranges'.
            let acc = thr_mma.create_fragment_c::<f32, _>(&g_c);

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

            // The K tiles this block reads: all of them, or its own range's.
            let start = own_range * range_tiles;
            let stop = match split {
                true => {
                    let stop = start + range_tiles;
                    select(stop.lt(k_tiles), stop, k_tiles)
                }
                false => k_tiles,
            };
            for s in 0..stages - 1 {
                let tile = start + s as i32;
                if_(tile.lt(stop), || {
                    let stage = tile % stages as i32;
                    copy(
                        &g2s,
                        &t_a_g.slice((.., .., .., tile)),
                        &t_a_s.slice((.., .., .., stage)),
                    );
                    copy(
                        &g2s,
                        &t_b_g.slice((.., .., .., tile)),
                        &t_b_s.slice((.., .., .., stage)),
                    );
                });
                cp_async_commit_group();
            }

            // A range at a time: its sum from zero, then added to the total.
            let run_range = |range: Int32| {
                let first = range * range_tiles;
                let end = first + range_tiles;
                let end = select(end.lt(k_tiles), end, k_tiles);
                acc.fill(0.0);
                for_range_carry(first, end, 1, acc.clone(), |k_tile, acc| {
                    cp_async_wait_group((stages - 2) as u32);
                    sync_threads();

                    let next = k_tile + (stages - 1) as i32;
                    if_(next.lt(stop), || {
                        let stage = next % stages as i32;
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

                    let stage = k_tile % stages as i32;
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
                    acc
                })
            };
            if split {
                // One range's sums, for `tinyllm_linear_join` to add up: a thread keeps one sum
                // per output, not two, and a matrix gives `ranges` times the blocks.
                let acc = run_range(own_range);
                for i in 0..acc.size() {
                    if_(elem_less(t_ids.coord(i), (rows, m)), || {
                        t_c_g.store(i, acc.load(i))
                    });
                }
                return;
            }
            if shared_total {
                // The total in shared memory, each thread's own outputs: a thread keeps one sum
                // per output in registers, so a warp's block of outputs can be twice the size.
                let s_total = make_smem_tensor::<f32>(Layout::row_major((bm, bn)));
                let t_total = thr_mma.create_thread_view_c(&s_total);
                for i in 0..acc.size() {
                    t_total.store(i, Float32::from(0.0f32));
                }
                for_range_carry(0, ranges, 1, (), |range, ()| {
                    let acc = run_range(range);
                    for i in 0..acc.size() {
                        t_total.store(i, t_total.load(i) + acc.load(i));
                    }
                });
                for i in 0..acc.size() {
                    if_(elem_less(t_ids.coord(i), (rows, m)), || {
                        let total = t_total.load(i);
                        if_(accumulate.ne(0), || t_c_g.store(i, t_c_g.load(i) + total));
                        if_(accumulate.eq(0), || t_c_g.store(i, total));
                        if_(has_bias.ne(0), || {
                            t_c_g.store(i, t_c_g.load(i) + t_bias.load(i))
                        });
                    });
                }
                return;
            }
            let total = thr_mma.create_fragment_c::<f32, _>(&g_c);
            total.fill(0.0);
            let total = for_range_carry(0, ranges, 1, total, |range, total| {
                let acc = run_range(range);
                for i in 0..acc.size() {
                    total.store(i, total.load(i) + acc.load(i));
                }
                total
            });

            for i in 0..total.size() {
                if_(elem_less(t_ids.coord(i), (rows, m)), || {
                    if_(accumulate.ne(0), || {
                        t_c_g.store(i, t_c_g.load(i) + total.load(i))
                    });
                    if_(accumulate.eq(0), || t_c_g.store(i, total.load(i)));
                    if_(has_bias.ne(0), || {
                        t_c_g.store(i, t_c_g.load(i) + t_bias.load(i))
                    });
                });
            }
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

/// Simulate one problem and check it against a CPU product.
#[allow(clippy::too_many_arguments)]
fn check(
    kernel: &Kernel,
    (bm, bn, threads): (usize, usize, usize),
    rows: usize,
    m: usize,
    k: usize,
    range_tiles: usize,
    accumulate: bool,
    bias: bool,
) {
    let padded = rows.next_multiple_of(bm);
    let (x, w) = (small_integers(rows * k, 1), small_integers(m * k, 2));
    let old = small_integers(padded * m, 3);
    let b = small_integers(m, 4);
    let mut args = vec![
        bf16_arg(&to_tiles(&w, m, m, k)),
        bf16_arg(&to_tiles(&x, rows, padded, k)),
        KernelArg::f32(old.clone()),
        KernelArg::f32(b.clone()),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32(k as i32),
        KernelArg::ScalarI32(rows as i32),
        KernelArg::ScalarI32(range_tiles as i32),
        KernelArg::ScalarI32(accumulate as i32),
        KernelArg::ScalarI32(bias as i32),
    ];
    let launch = LaunchConfig::new(
        [padded.div_ceil(bm) as u32, (m / bn) as u32, 1],
        [threads as u32, 1, 1],
    );
    kernel
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let c = args[2].as_f32();
    for r in 0..padded {
        for j in 0..m {
            let mut expected: f32 = (0..k)
                .map(|l| x.get(r * k + l).copied().unwrap_or(0.0) * w[j * k + l])
                .sum();
            if r >= rows {
                expected = old[r * m + j]; // untouched
            } else {
                if accumulate {
                    expected += old[r * m + j];
                }
                if bias {
                    expected += b[j];
                }
            }
            assert_eq!(
                c[r * m + j],
                expected,
                "out[{r},{j}] of {rows}x{m}x{k}, ranges of {range_tiles}"
            );
        }
    }
    println!(
        "{bm}x{bn} blocks, {rows}x{m}x{k}, ranges of {range_tiles} K tiles, accumulate {accumulate}, bias {bias}: correct"
    );
}

/// Simulate a split kernel and check its ranges' sums, added up, against a CPU product.
fn check_split(
    kernel: &Kernel,
    (bm, bn, threads): (usize, usize, usize),
    rows: usize,
    m: usize,
    k: usize,
    range_tiles: usize,
) {
    let padded = rows.next_multiple_of(bm);
    let ranges = (k / BK).div_ceil(range_tiles);
    let (x, w) = (small_integers(rows * k, 1), small_integers(m * k, 2));
    let mut args = vec![
        bf16_arg(&to_tiles(&w, m, m, k)),
        bf16_arg(&to_tiles(&x, rows, padded, k)),
        KernelArg::f32(vec![f32::NAN; ranges * padded * m]),
        KernelArg::f32(vec![0.0; m]),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32(k as i32),
        KernelArg::ScalarI32(rows as i32),
        KernelArg::ScalarI32(range_tiles as i32),
        KernelArg::ScalarI32((padded * m) as i32),
        KernelArg::ScalarI32(0),
    ];
    let launch = LaunchConfig::new(
        [padded.div_ceil(bm) as u32, (m / bn * ranges) as u32, 1],
        [threads as u32, 1, 1],
    );
    kernel
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let parts = args[2].as_f32();
    for r in 0..rows {
        for j in 0..m {
            let expected: f32 = (0..k).map(|l| x[r * k + l] * w[j * k + l]).sum();
            let got: f32 = (0..ranges).map(|g| parts[(g * padded + r) * m + j]).sum();
            assert_eq!(got, expected, "split out[{r},{j}] of {rows}x{m}x{k}");
        }
    }
    println!("{bm}x{bn} blocks, {rows}x{m}x{k} split in {ranges} ranges: correct");
}

/// Threads per block of [`build_join`], one per output.
const JOIN_THREADS: usize = 256;

/// After a split kernel: `out[i] = (out[i] if accumulate) + (0 + parts[0][i] + parts[1][i] + ...)
/// + bias[i % m]` for `i < count`, range `g`'s sums `plane` floats after range `g - 1`'s. The
/// additions the other kernels make, in their order.
pub fn build_join() -> Kernel {
    Kernel::builder("tinyllm_linear_join")
        .block_dim([JOIN_THREADS as u32, 1, 1])
        .build(|| {
            let parts = param_ptr::<f32>("parts");
            let out = param_ptr::<f32>("out");
            let bias = param_ptr::<f32>("bias");
            let m = param_scalar::<i32>("m");
            let count = param_scalar::<i32>("count");
            let plane = param_scalar::<i32>("plane");
            let ranges = param_scalar::<i32>("ranges");
            let accumulate = param_scalar::<i32>("accumulate");
            let has_bias = param_scalar::<i32>("has_bias");
            let i = block_idx().x * JOIN_THREADS as i32 + thread_idx().x;
            if_(i.lt(count), || {
                let zero = Float32::from(0.0f32);
                let total = for_range_carry(0, ranges, 1, zero, |g, total: Float32| {
                    total + parts.load_at(g * plane + i)
                });
                let total = if_else_yield(accumulate.ne(0), || out.load_at(i) + total, || total);
                let total = if_else_yield(has_bias.ne(0), || total + bias.load_at(i % m), || total);
                out.store_at(i, total);
            });
        })
}

/// A split kernel and [`build_join`] together against a CPU product.
fn check_join(
    kernel: &Kernel,
    (bm, bn, threads): (usize, usize, usize),
    (rows, m, k): (usize, usize, usize),
    range_tiles: usize,
    accumulate: bool,
    bias: bool,
) {
    let padded = rows.next_multiple_of(bm);
    let ranges = (k / BK).div_ceil(range_tiles);
    let (x, w) = (small_integers(rows * k, 1), small_integers(m * k, 2));
    let old = small_integers(rows * m, 3);
    let b = small_integers(m, 4);
    let mut args = vec![
        bf16_arg(&to_tiles(&w, m, m, k)),
        bf16_arg(&to_tiles(&x, rows, padded, k)),
        KernelArg::f32(vec![f32::NAN; ranges * padded * m]),
        KernelArg::f32(vec![0.0; m]),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32(k as i32),
        KernelArg::ScalarI32(rows as i32),
        KernelArg::ScalarI32(range_tiles as i32),
        KernelArg::ScalarI32((padded * m) as i32),
        KernelArg::ScalarI32(0),
    ];
    let launch = LaunchConfig::new(
        [padded.div_ceil(bm) as u32, (m / bn * ranges) as u32, 1],
        [threads as u32, 1, 1],
    );
    kernel
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut args = vec![
        KernelArg::f32(args[2].as_f32().to_vec()),
        KernelArg::f32(old.clone()),
        KernelArg::f32(b.clone()),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32((rows * m) as i32),
        KernelArg::ScalarI32((padded * m) as i32),
        KernelArg::ScalarI32(ranges as i32),
        KernelArg::ScalarI32(accumulate as i32),
        KernelArg::ScalarI32(bias as i32),
    ];
    let launch = LaunchConfig::new(
        [(rows * m).div_ceil(JOIN_THREADS) as u32, 1, 1],
        [JOIN_THREADS as u32, 1, 1],
    );
    build_join()
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("join: {e}"));
    let out = args[1].as_f32();
    for r in 0..rows {
        for j in 0..m {
            let mut expected: f32 = (0..k).map(|l| x[r * k + l] * w[j * k + l]).sum();
            if accumulate {
                expected += old[r * m + j];
            }
            if bias {
                expected += b[j];
            }
            assert_eq!(out[r * m + j], expected, "joined out[{r},{j}]");
        }
    }
    println!(
        "{bm}x{bn} blocks, {rows}x{m}x{k} split in {ranges} ranges and joined, accumulate {accumulate}, bias {bias}: correct"
    );
}

/// The variants, in the order their PTX paths are given: `tinyllm_linear` (128 x 64 blocks),
/// `tinyllm_linear_64` (64 x 64), `tinyllm_linear_64x32` (64 x 32), `tinyllm_linear_128`
/// (128 x 128, with 8 warps where the others have 4), and the split kernels
/// `tinyllm_linear_split` (128 x 128) and `tinyllm_linear_split_64` (64 x 128), whose blocks each
/// add up one range of K. A seventh path is for `tinyllm_linear_join`.
const VARIANTS: [(&str, usize, usize, (usize, usize), bool); 6] = [
    ("tinyllm_linear", BM, BN, (2, 2), false),
    ("tinyllm_linear_64", 64, 64, (2, 2), false),
    ("tinyllm_linear_64x32", 64, 32, (2, 2), false),
    ("tinyllm_linear_128", 128, 128, (2, 4), false),
    ("tinyllm_linear_split", 128, 128, (2, 2), true),
    ("tinyllm_linear_split_64", 64, 128, (2, 2), true),
];

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    // `--try NAME BM BN BK STAGES WARPS_M WARPS_N PATH`: one shape to time, unchecked.
    if paths.first().is_some_and(|a| a == "--try") {
        let n = |i: usize| paths[i].parse::<usize>().unwrap();
        let split = paths.get(9).is_some_and(|a| a == "split");
        let shared = paths.get(9).is_some_and(|a| a == "shared");
        let kernel = build_shape(
            &paths[1],
            n(2),
            n(3),
            n(4),
            n(5),
            (n(6), n(7)),
            split,
            shared,
        );
        println!(
            "shared memory: {} bytes",
            kernel.signature().smem.launch_bytes(0)
        );
        let shape = (n(2), n(3), 32 * n(6) * n(7));
        match split {
            true => check_split(&kernel, shape, 2 * n(2) - 5, 2 * n(3), 5 * n(4), 2),
            false => check(
                &kernel,
                shape,
                2 * n(2) - 5,
                2 * n(3),
                4 * n(4),
                3,
                true,
                true,
            ),
        }
        let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
        let ptx = kernel.compile_ptx(&tc, Arch::Sm80).unwrap();
        std::fs::write(&paths[8], &ptx).expect("write the PTX");
        return;
    }
    for (i, &(name, bm, bn, warps, split)) in VARIANTS.iter().enumerate() {
        let kernel = build_shape(name, bm, bn, BK, STAGES, warps, split, false);
        let threads = 32 * warps.0 * warps.1;
        if split {
            let shape = (bm, bn, threads);
            check_split(&kernel, shape, 2 * bm - 5, 256, 160, 2);
            check_join(&kernel, shape, (bm + 9, 128, 256), 1, false, false);
            check_join(&kernel, shape, (bm - 30, 256, 224), 1, true, true);
        } else {
            check(
                &kernel,
                (bm, bn, threads),
                128,
                bn.max(64),
                64,
                1,
                false,
                false,
            );
            check(&kernel, (bm, bn, threads), 100, 128, 96, 2, true, true);
            check(&kernel, (bm, bn, threads), 200, 128, 160, 3, false, true);
        }
        if let Some(path) = paths.get(i) {
            let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
            let ptx = kernel
                .compile_ptx(&tc, Arch::Sm80)
                .unwrap_or_else(|e| panic!("PTX compilation failed: {e}"));
            std::fs::write(path, &ptx).expect("write the PTX");
            println!("wrote {} lines of PTX to {path}", ptx.lines().count());
        }
    }
    if let Some(path) = paths.get(VARIANTS.len()) {
        let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
        let ptx = build_join()
            .compile_ptx(&tc, Arch::Sm80)
            .unwrap_or_else(|e| panic!("PTX compilation failed: {e}"));
        std::fs::write(path, &ptx).expect("write the PTX");
        println!("wrote {} lines of PTX to {path}", ptx.lines().count());
    }
}
