//! Write tinyllm's MLA kernels ([`kernelgen::mla`]) as PTX, for the head counts DeepSeek's
//! models use and each KV pipeline, into one file: the modules one after another, each
//! preceded by a line `// tinyllm module NAME`.
//!
//! * `tinyllm_mla_h{H}`: 1 stage of 16-token tiles, 90 KB of shared memory, for SM80.
//! * `tinyllm_mla_h{H}_kv32`: 2 stages of 32-token tiles, QK sharded, 144.5 KB, for SM80.
//! * `tinyllm_mla_h{H}_kv64`: 2 stages of 64-token tiles, QK sharded, 216.5 KB, for SM90.
//!
//! Each module needs [`SmemConfig::shared_bytes`] of dynamic shared memory.
//!
//! `cargo run --release --bin tinyllm_mla -- ../src/cuda/mla.ptx` (in `kernelgen/`)
use cute_rs::prelude::*;
use flashinfer::mla::SmemConfig;
use kernelgen::mla;

fn main() {
    let path = std::env::args().nth(1).expect("usage: tinyllm_mla PATH");
    let tc = Toolchain::discover().expect("mlir-opt is needed for PTX (set CUTE_MLIR_OPT)");
    let mut out = String::new();
    for smem in SmemConfig::ALL {
        let arch = if smem.tile_kv == 64 {
            Arch::Sm90
        } else {
            Arch::Sm80
        };
        for heads in [16, 32, 64, 128] {
            let name = mla::name(heads, smem);
            let ptx = mla::kernel(heads, smem)
                .compile_ptx(&tc, arch)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            out.push_str(&format!("// tinyllm module {name}\n"));
            out.push_str(&ptx);
            out.push('\n');
            eprintln!(
                "{name}: {} lines, {} bytes of shared memory",
                ptx.lines().count(),
                smem.shared_bytes()
            );
        }
    }
    std::fs::write(&path, out).expect("write the PTX");
}
