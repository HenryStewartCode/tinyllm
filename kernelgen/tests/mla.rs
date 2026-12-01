//! tinyllm's MLA kernel ([`kernelgen::mla`]) on cute-rs's simulator: requests split into
//! fixed chunks from position 0 and merged in order, as tinyllm does, against cute-flashinfer's
//! f64 reference.

use cute::prelude::*;
use flashinfer::mla::*;
use kernelgen::mla::{kernel as tinyllm_kernel, name as tinyllm_name};

/// The names tinyllm looks the modules up by, and the shared memory each pipeline needs.
#[test]
fn names_and_shared_memory() {
    assert_eq!(tinyllm_name(64, SmemConfig::KV64), "tinyllm_mla_h64_kv64");
    assert_eq!(tinyllm_name(64, SmemConfig::KV16), "tinyllm_mla_h64");
    for smem in SmemConfig::ALL {
        let k = tinyllm_kernel(16, smem);
        assert_eq!(
            k.ir().shared_memory_bytes(),
            smem.shared_bytes(),
            "{smem:?}"
        );
    }
}

/// Runs tinyllm's kernel on the simulator: every request split into `chunk`-token chunks from
/// position 0, one 64-row tile per work item, every item writing partial rows, merged here in
/// order (as tinyllm's merge kernel). Returns the merged `o` and the raw partial buffers.
fn tinyllm_run(p: &Problem, chunk: usize, smem: SmemConfig) -> (Vec<f32>, Vec<F16>, Vec<f32>) {
    let h = p.num_heads;
    let mut work = vec![];
    // Per output row: its partial rows in chunk order.
    let mut parts: Vec<Vec<usize>> = vec![vec![]; p.num_tokens() * h];
    let mut prow = 0usize;
    for (b, (&ql, &kl)) in p.qo_lens.iter().zip(&p.kv_lens).enumerate() {
        let packed = ql * h;
        for q_start in (0..packed).step_by(CTA_TILE_Q) {
            let rows = CTA_TILE_Q.min(packed - q_start);
            // Causal: the last query of the tile sees up to this many keys.
            let last_q = (q_start + rows - 1) / h;
            let visible = kl - ql + last_q + 1;
            for kv_start in (0..visible).step_by(chunk) {
                let kv_end = (kv_start + chunk).min(kl);
                work.push([
                    p.qo_indptr[b],
                    p.kv_indptr[b],
                    prow as i32,
                    ql as i32,
                    kl as i32,
                    q_start as i32,
                    kv_start as i32,
                    kv_end as i32,
                ]);
                for r in 0..rows {
                    parts[p.qo_indptr[b] as usize * h + q_start + r].push(prow + r);
                }
                prow += CTA_TILE_Q;
            }
        }
    }
    let plan = Plan {
        num_sm: 3,
        cluster_size: 1,
        num_clusters: 3,
        kv_len_limit: chunk,
        work_indptr: (0..=3).map(|c| (work.len() * c / 3) as i32).collect(),
        work: work.concat(),
        merge: vec![0; 3 * MERGE_FIELDS],
        partial_rows: prow,
    };
    let mut args = p.args(&plan);
    let k = tinyllm_kernel(h, smem);
    k.simulate(LaunchConfig::new([1, 3, 1], [32, 4, 2]), &mut args)
        .unwrap_or_else(|e| panic!("{e}"));
    let po = args[p::PARTIAL_O].to_vec::<F16>();
    let pl = args[p::PARTIAL_LSE].as_f32().to_vec();
    let mut o = vec![0f32; parts.len() * HEAD_DIM_CKV];
    for (row, list) in parts.iter().enumerate() {
        let m = list
            .iter()
            .map(|&r| pl[r])
            .fold(f32::NEG_INFINITY, f32::max);
        let mut d = 0f32;
        for &r in list {
            let w = (pl[r] - m).exp2();
            d += w;
            for e in 0..HEAD_DIM_CKV {
                o[row * HEAD_DIM_CKV + e] += w * po[r * HEAD_DIM_CKV + e].to_f32();
            }
        }
        o[row * HEAD_DIM_CKV..(row + 1) * HEAD_DIM_CKV]
            .iter_mut()
            .for_each(|x| *x /= d);
    }
    (o, po, pl)
}

/// tinyllm's kernel with every pipeline, on chunks of 256 tokens and on chunks that are not
/// multiples of the 32- and 64-token tiles: the merged result matches the reference.
#[test]
fn tinyllm_chunks() {
    for smem in SmemConfig::ALL {
        for chunk in [256, 48, 80] {
            let p = Problem::new(&[1, 3, 2], &[300, 70, 129], 16, 16, true, 9);
            let (o, _, _) = tinyllm_run(&p, chunk, smem);
            let err = max_error(&o, &p.reference().0);
            assert!(err < 2e-3, "{smem:?} chunk {chunk}: |o| {err:.2e}");
        }
    }
}

/// A request's partial states are bit-identical whether it runs alone or with others in the
/// same tiles (tinyllm's results don't depend on what else is in a step).
#[test]
fn tinyllm_rows_independent() {
    for smem in [SmemConfig::KV32, SmemConfig::KV64] {
        // 16 heads, 2 queries: 32 packed rows; batched with 2 more queries, they share a tile.
        let alone = Problem::new(&[2], &[200], 16, 16, true, 3);
        let mut both = Problem::new(&[2, 2], &[200, 90], 16, 16, true, 4);
        // Same data for request 0.
        let n0 = 2 * 16;
        both.q_nope[..n0 * HEAD_DIM_CKV].copy_from_slice(&alone.q_nope);
        both.q_pe[..n0 * HEAD_DIM_KPE].copy_from_slice(&alone.q_pe);
        for t in 0..200 {
            let page = |p: &Problem, t: usize| p.kv_indices[t / 16] as usize * 16 + t % 16;
            let (a, b) = (page(&alone, t), page(&both, t));
            both.ckv[b * HEAD_DIM_CKV..(b + 1) * HEAD_DIM_CKV]
                .copy_from_slice(&alone.ckv[a * HEAD_DIM_CKV..(a + 1) * HEAD_DIM_CKV]);
            both.kpe[b * HEAD_DIM_KPE..(b + 1) * HEAD_DIM_KPE]
                .copy_from_slice(&alone.kpe[a * HEAD_DIM_KPE..(a + 1) * HEAD_DIM_KPE]);
        }
        let (oa, _, _) = tinyllm_run(&alone, 128, smem);
        let (ob, _, _) = tinyllm_run(&both, 128, smem);
        assert_eq!(oa, ob[..oa.len()], "{smem:?}");
        assert!(max_error(&ob, &both.reference().0) < 2e-3, "{smem:?}");
    }
}
