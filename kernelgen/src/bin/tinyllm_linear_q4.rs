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
//! tinyllm's 4-bit linear layer for steps with many rows: `out = x * w^T`
//! (plus `out`'s old value and a bias), bf16 `x`, AWQ/GPTQ-style 4-bit `w`,
//! f32 output.
//!
//! It is `tinyllm_linear` with `w` read from tinyllm's 4-bit format instead of
//! bf16 tiles. Weight `(n, c)` is `(v - z) * s`, with `z` (`zeros`, bytes) and
//! `s` (`scales`, f32) per row `n` and group of 128 columns. The values `v`
//! are stored in the lane order of tinyllm's `matmul_q4` kernel: for each
//! 16-row block of `w` and each 16-column chunk, 32 words, word `lane` holding
//! (nibbles from the lowest) columns `2t, 2t+1, 2t+8, 2t+9` of row `g`, then
//! the same columns of row `g + 8`, where `g = lane / 4` and `t = lane % 4`.
//! Each block of a K tile's `v - z` (exact in bf16) is written to shared
//! memory, and K is added up in ranges of one group: each group's sum
//! `acc` is folded into the total as `fma(acc, s, total)`, as `matmul_q4` does,
//! so a row's results don't depend on which of the two kernels ran it.
//!
//! The rest is as for tinyllm_linear:
//!
//! (tinyllm_linear is `runtime_gemm` with three changes for tinyllm:)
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
//! Run with `cargo run --release --bin tinyllm_linear_q4 [PTX_PATH]` in `kernelgen/`;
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
    Kernel::builder("tinyllm_linear_q4")
        .block_dim([128, 1, 1])
        .build(|| {
            let w = param_ptr::<u32>("w");
            let scales = param_ptr::<f32>("scales");
            let zeros = param_ptr::<u8>("zeros");
            let x = param_ptr::<BF16>("x");
            let out = param_ptr::<f32>("out");
            let bias = param_ptr::<f32>("bias");
            let m = param_extent("m", BN);
            let k = param_extent("k", BK);
            let rows = param_scalar::<i32>("rows");
            let accumulate = param_scalar::<i32>("accumulate");
            let has_bias = param_scalar::<i32>("has_bias");

            let a = tiled(&x, k);
            let chunks = k / 16;
            let groups = (k + 127) / 128;
            let range_tiles = Int32::from((128 / BK) as i32);
            let c = make_tensor(&out, Layout::with_strides((BOUND, BOUND), (m, 1)));
            // The bias, the same for every row.
            let bias = make_tensor(&bias, Layout::with_strides((BOUND, BOUND), (0, 1)));
            let ids = make_identity_tensor((BOUND, BOUND));

            let tid = thread_idx().x;
            let bid = block_idx();
            let cta = (bid.x, bid.y, ..);
            let g_a = local_tile_proj(&a, (BM, BN, BK), cta, &[true, false, true]);
            let g_c = local_tile_proj(&c, (BM, BN, BK), cta, &[true, true, false]);
            let g_bias = local_tile_proj(&bias, (BM, BN, BK), cta, &[true, true, false]);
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
            // This thread's two words of each K tile of `w`: word `j` (`tid` and `tid + 128`) is
            // lane `j % 32` of block `j / 32 % 4` and chunk `j / 128` of the tile.
            let fill_b = |k_tile: Int32, stage: Int32| {
                for half in 0..2 {
                    let j = tid + half * 128;
                    let (lane, block, chunk) = (j % 32, (j / 32) % 4, j / 128);
                    let (g, t) = (lane / 4, lane % 4);
                    let n0 = block * 16 + g; // within the tile
                    let row = bid.y * BN as i32 + n0;
                    let word = w.load_at(
                        ((bid.y * 4 + block) * chunks * 32 + (k_tile * 2 + chunk) * 32 + lane)
                            .as_index(),
                    );
                    let group = k_tile / (128 / BK) as i32;
                    for h in 0..2 {
                        let z = zeros
                            .load_at(((row + h * 8) * groups + group).as_index())
                            .to::<i32>();
                        for i in 0..4 {
                            let nibble = h * 4 + i;
                            let v = ((word >> (4 * nibble) as u32) & 15u32).to::<i32>() - z;
                            let col = chunk * 16 + (i / 2) * 8 + t * 2 + i % 2;
                            s_b.store((n0 + h * 8, col, stage), v.to::<f32>().to::<BF16>());
                        }
                    }
                }
            };

            let mma = make_tiled_mma(
                make_mma_atom(MmaOp::Sm80(MmaKind::M16N8K16F32BF16)),
                Layout::col_major((2, 2, 1)),
            );
            let thr_mma = mma.mma_thread_view(tid);
            let r_a = thr_mma.create_fragment_a::<BF16, _>(&s_a.slice((.., .., 0)));
            let r_b = thr_mma.create_fragment_b::<BF16, _>(&s_b.slice((.., .., 0)));
            let t_c_g = thr_mma.create_thread_view_c(&g_c);
            let t_bias = thr_mma.create_thread_view_c(&g_bias);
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
                    fill_b(Int32::from(s as i32), Int32::from(s as i32));
                });
                cp_async_commit_group();
            }

            let (_acc, total) =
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
                        fill_b(next, stage);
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

                    // At the end of a range, add its sum to the total and start the next from zero.
                    let done = k_tile + 1;
                    let end = (done % range_tiles).eq(0) | done.eq(k_tiles);
                    // This group's scales, the same for every row.
                    let s = make_tensor(
                        &scales.offset((k_tile / range_tiles).as_index()),
                        Layout::with_strides((BOUND, BOUND), (0, groups)),
                    );
                    let t_s = thr_mma.create_thread_view_c(&local_tile_proj(
                        &s,
                        (BM, BN, BK),
                        cta,
                        &[true, true, false],
                    ));
                    for i in 0..acc.size() {
                        let (sum, t) = (acc.load(i), total.load(i));
                        total.store(i, select(end, fma(sum, t_s.load(i), t), t));
                        acc.store(i, select(end, 0.0f32, sum));
                    }
                    (acc, total)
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

/// `w`'s 4-bit values `v` (`m x k`, row-major) in `matmul_q4`'s lane order.
pub fn pack(v: &[u8], m: usize, k: usize) -> Vec<u32> {
    let chunks = k / 16;
    let mut words = vec![0u32; m / 16 * chunks * 32];
    for (index, word) in words.iter_mut().enumerate() {
        let (block, chunk, lane) = (index / (chunks * 32), index / 32 % chunks, index % 32);
        let (g, t) = (lane / 4, lane % 4);
        for nibble in 0..8 {
            let (h, i) = (nibble / 4, nibble % 4);
            let (n, c) = (
                block * 16 + h * 8 + g,
                chunk * 16 + (i / 2) * 8 + 2 * t + i % 2,
            );
            *word |= (v[n * k + c] as u32) << (4 * nibble);
        }
    }
    words
}

fn bytes_arg<T: Copy>(elem: DType, values: &[T], to: impl Fn(T) -> Vec<u8>) -> KernelArg {
    KernelArg::Bytes {
        elem,
        data: values.iter().flat_map(|&v| to(v)).collect(),
    }
}

fn lcg(len: usize, seed: u64, modulus: u64) -> Vec<u64> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % modulus
        })
        .collect()
}

/// Simulate one problem and check it against a CPU product. The values are small integers and
/// the scales 1 to 4, so every sum is exact and the order doesn't matter.
fn check(kernel: &Kernel, rows: usize, m: usize, k: usize, accumulate: bool, bias: bool) {
    let padded = rows.next_multiple_of(BM);
    let groups = k.div_ceil(128);
    let x: Vec<f32> = lcg(rows * k, 1, 17)
        .iter()
        .map(|&v| v as f32 - 8.0)
        .collect();
    let v: Vec<u8> = lcg(m * k, 2, 16).iter().map(|&v| v as u8).collect();
    let z: Vec<u8> = lcg(m * groups, 3, 16).iter().map(|&v| v as u8).collect();
    let s: Vec<f32> = lcg(m * groups, 4, 4)
        .iter()
        .map(|&v| v as f32 + 1.0)
        .collect();
    let old: Vec<f32> = lcg(padded * m, 5, 17)
        .iter()
        .map(|&v| v as f32 - 8.0)
        .collect();
    let b: Vec<f32> = lcg(m, 6, 17).iter().map(|&v| v as f32 - 8.0).collect();
    let mut args = vec![
        bytes_arg(DType::U32, &pack(&v, m, k), |w: u32| {
            w.to_le_bytes().to_vec()
        }),
        KernelArg::f32(s.clone()),
        bytes_arg(DType::U8, &z, |b: u8| vec![b]),
        bf16_arg(&to_tiles(&x, rows, padded, k)),
        KernelArg::f32(old.clone()),
        KernelArg::f32(b.clone()),
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarI32(k as i32),
        KernelArg::ScalarI32(rows as i32),
        KernelArg::ScalarI32(accumulate as i32),
        KernelArg::ScalarI32(bias as i32),
    ];
    let launch = LaunchConfig::new(
        [padded.div_ceil(BM) as u32, (m / BN) as u32, 1],
        [128, 1, 1],
    );
    kernel
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let c = args[4].as_f32();
    for r in 0..padded {
        for j in 0..m {
            let mut expected = 0.0f32;
            for g in 0..groups {
                let part: f32 = (g * 128..k.min(g * 128 + 128))
                    .map(|l| {
                        x.get(r * k + l).copied().unwrap_or(0.0)
                            * (v[j * k + l] as f32 - z[j * groups + g] as f32)
                    })
                    .sum();
                expected += part * s[j * groups + g];
            }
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
            assert_eq!(c[r * m + j], expected, "out[{r},{j}] of {rows}x{m}x{k}");
        }
    }
    println!("{rows}x{m}x{k}, accumulate {accumulate}, bias {bias}: correct");
}

fn main() {
    let kernel = build();
    check(&kernel, 128, 64, 128, false, false);
    check(&kernel, 100, 128, 288, true, true);
    if let Some(path) = std::env::args().nth(1) {
        let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
        let ptx = kernel
            .compile_ptx(&tc, Arch::Sm80)
            .unwrap_or_else(|e| panic!("PTX compilation failed: {e}"));
        std::fs::write(&path, &ptx).expect("write the PTX");
        println!("wrote {} lines of PTX to {path}", ptx.lines().count());
    }
}
