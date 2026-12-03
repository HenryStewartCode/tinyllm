//! Check tinyllm's expert-parallelism kernels ([`kernelgen::ep`]) on cute-rs's simulator, and
//! write them as PTX for SM80 into one file: the modules one after another, each preceded by a
//! line `// tinyllm module NAME`.
//!
//! `cargo run --release --bin tinyllm_ep -- ../src/cuda/ep.ptx` (in `kernelgen/`)
use cute_rs::prelude::*;
use kernelgen::ep::{self, Place, THREADS};

fn u32s(values: &[u32]) -> KernelArg {
    KernelArg::Bytes {
        elem: DType::U32,
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn random(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// One GPU's [`ep::combine`]: its `partial`, and `x` afterwards.
#[allow(clippy::too_many_arguments)]
fn run_combine(
    place: Place,
    down: &[f32],
    slot_of: &[i32],
    weights: &[f32],
    prev: &[f32],
    x: &[f32],
    (rows, dim, top_k): (usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let grid_y = dim.div_ceil(THREADS);
    let mut args = vec![
        KernelArg::f32(down.to_vec()),
        KernelArg::I32(slot_of.to_vec()),
        KernelArg::f32(weights.to_vec()),
        KernelArg::f32(prev.to_vec()),
        KernelArg::f32(vec![f32::NAN; rows * dim]),
        KernelArg::f32(x.to_vec()),
        // The layer before was number 6, and the GPU before has said it has finished number 7.
        u32s(&[6]),
        u32s(&[7]),
        KernelArg::ScalarI32(dim as i32),
        KernelArg::ScalarI32(top_k as i32),
        KernelArg::ScalarI32(grid_y as i32),
    ];
    let launch = LaunchConfig::new([rows as u32, grid_y as u32, 1], [THREADS as u32, 1, 1]);
    ep::combine(place)
        .simulate(launch, &mut args)
        .unwrap_or_else(|e| panic!("{}: {e}", place.name()));
    (args[4].as_f32().to_vec(), args[5].as_f32().to_vec())
}

/// `gpus` GPUs with the experts shared out in runs add up to exactly what one GPU's
/// `moe_combine` does: `x + (((0 + w0 d0) + w1 d1) + ...)`, each step one fused multiply-add.
fn check(gpus: usize, rows: usize, dim: usize, top_k: usize, experts: usize) {
    let down = random(rows * top_k * dim, 1);
    let weights = random(rows * top_k, 2);
    let x = random(rows * dim, 3);
    // Row r's experts, in order: every `experts / top_k`-th, from r on.
    let expert_of = |r: usize, k: usize| (r % (experts / top_k)) + k * (experts / top_k);
    let mut expected = x.clone();
    for r in 0..rows {
        for c in 0..dim {
            let mut sum = 0.0f32;
            for k in 0..top_k {
                sum = weights[r * top_k + k].mul_add(down[(r * top_k + k) * dim + c], sum);
            }
            expected[r * dim + c] += sum;
        }
    }
    let mut prev = vec![0.0; rows * dim];
    for gpu in 0..gpus {
        let (lo, hi) = (gpu * experts / gpus, (gpu + 1) * experts / gpus);
        // Each GPU has its own pairs' products in slots of its own, here in pair order.
        let mut slot_of = vec![-1; rows * top_k];
        let mut own = Vec::new();
        for pair in 0..rows * top_k {
            if (lo..hi).contains(&expert_of(pair / top_k, pair % top_k)) {
                slot_of[pair] = (own.len() / dim) as i32;
                own.extend_from_slice(&down[pair * dim..(pair + 1) * dim]);
            }
        }
        own.resize(own.len().max(dim), 0.0);
        let place = match gpu {
            0 => Place::First,
            g if g == gpus - 1 => Place::Last,
            _ => Place::Middle,
        };
        let shape = (rows, dim, top_k);
        let (partial, x_after) = run_combine(place, &own, &slot_of, &weights, &prev, &x, shape);
        match place {
            Place::Last => {
                assert!(
                    x_after
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{gpus} GPUs: x differs from one GPU's"
                );
                // The others add the last one's total with `add`.
                let mut args = vec![
                    KernelArg::f32(x.clone()),
                    KernelArg::f32(partial.clone()),
                    u32s(&[7]),
                    u32s(&[7]),
                    KernelArg::ScalarI32(dim as i32),
                ];
                let launch = LaunchConfig::new([rows as u32, 1, 1], [32, 1, 1]);
                ep::add()
                    .simulate(launch, &mut args)
                    .unwrap_or_else(|e| panic!("add: {e}"));
                assert!(
                    (args[0].as_f32().iter().zip(&expected))
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{gpus} GPUs: add's x differs from one GPU's"
                );
            }
            _ => assert_eq!(x_after, x, "only the last GPU adds to x in combine"),
        }
        prev = partial;
    }
    println!(
        "{gpus} GPUs, {rows} rows x {dim}, {top_k} of {experts} experts: as one GPU, bit for bit"
    );
}

fn main() {
    check(2, 3, 320, 6, 64);
    check(3, 2, 512, 8, 128);
    check(4, 5, 48, 4, 8);
    let Some(path) = std::env::args().nth(1) else {
        return;
    };
    let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
    let mut kernels: Vec<Kernel> = Place::ALL.into_iter().map(ep::combine).collect();
    kernels.extend([ep::push(), ep::signal(), ep::add()]);
    let mut out = String::new();
    for kernel in &kernels {
        let name = kernel.name().to_string();
        let ptx = kernel
            .compile_ptx(&tc, Arch::Sm80)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        out.push_str(&format!("// tinyllm module {name}\n"));
        out.push_str(&ptx);
        out.push('\n');
        eprintln!("{name}: {} lines", ptx.lines().count());
    }
    std::fs::write(&path, out).expect("write the PTX");
}
