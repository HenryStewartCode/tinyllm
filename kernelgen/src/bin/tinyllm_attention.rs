//! Write tinyllm's attention kernels ([`kernelgen::attention`]) as PTX for SM80, for every head
//! dimension tinyllm can use them for and GQA groups 1 to 8, into one file: the modules one
//! after another, each preceded by a line `// tinyllm module NAME`.
//!
//! `cargo run --release --bin tinyllm_attention -- ../src/cuda/attention.ptx` (in `kernelgen/`)
use cute_rs::prelude::*;
use kernelgen::attention;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: tinyllm_attention PATH");
    let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
    let mut out = String::new();
    for head_dim in [64, 128, 256] {
        for group in 1..=8 {
            let ptx = attention::kernel(head_dim, group)
                .compile_ptx(&tc, Arch::Sm80)
                .unwrap_or_else(|e| panic!("{}: {e}", attention::name(head_dim, group)));
            out.push_str(&format!(
                "// tinyllm module {}\n",
                attention::name(head_dim, group)
            ));
            out.push_str(&ptx);
            out.push('\n');
            eprintln!(
                "{}: {} lines",
                attention::name(head_dim, group),
                ptx.lines().count()
            );
        }
    }
    std::fs::write(&path, out).expect("write the PTX");
}
