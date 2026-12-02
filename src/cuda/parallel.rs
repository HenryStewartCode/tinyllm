//! One model split across several GPUs (tensor parallelism).

use super::api::{Arg, Gpu};
use super::{
    CudaBackend, EP_PTX, EP_THREADS, EpLink, FeedForward, Options, PADDING_ROWS, TpLink, ptx_module,
};
use crate::backend::{Backend, LoadedModel, Logits};
use crate::model::Row;
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use anyhow::{Result, ensure};
use std::path::Path;

/// A model split across several GPUs (tensor parallelism): each holds its share of every layer's
/// attention heads and MLP, and they add up their outputs after each block. All of them run every
/// step, each from its own thread; the first's results are the ones read.
pub struct TensorParallel {
    ranks: Vec<CudaBackend>,
    /// Whether it's only the experts that are split (expert parallelism).
    experts_only: bool,
}

impl TensorParallel {
    /// Load a model split across the first `size` GPUs.
    pub fn load(dir: &Path, options: &Options, size: usize) -> Result<LoadedModel<Self>> {
        let available = Gpu::count()?;
        ensure!(
            size <= available,
            "{size} GPUs asked for, but there are {available}"
        );
        // Each GPU loads its share from its own thread, at the same time.
        let loaded = std::thread::scope(|scope| {
            let loads: Vec<_> = (0..size)
                .map(|rank| {
                    scope.spawn(move || {
                        CudaBackend::load_shard(dir, options, rank, (rank, size), (0, 1))
                    })
                })
                .collect();
            (loads.into_iter())
                .map(|load| load.join().expect("loading panicked"))
                .collect::<Result<Vec<_>>>()
        })?;
        let config = loaded[0].config.clone();
        // Embeddings, the output projection and norms are on every GPU: count them once.
        let shared = config.vocab_size
            * config.hidden_size
            * match SafeTensors::open_with(dir, None)?.contains("lm_head.weight") {
                true => 2,
                false => 1,
            };
        let num_params = loaded.iter().map(|l| l.num_params).sum::<usize>() - (size - 1) * shared;
        let mut ranks: Vec<CudaBackend> = loaded.into_iter().map(|l| l.backend).collect();
        for a in 0..size {
            for b in (0..size).filter(|&b| b != a) {
                ranks[a].gpu.enable_peer_access(&ranks[b].gpu)?;
            }
        }
        check_peer_writes(&ranks)?;
        let points = 2 * ranks[0].layers.len();
        let rows = ranks[0].max_batch + PADDING_ROWS;
        let dim = ranks[0].dim;
        ensure!(
            dim.is_multiple_of(4),
            "splitting needs the model's width in multiples of 4"
        );
        let stride = rows * dim;
        // Each GPU's parts, and its counts and flags, all zero to start.
        let mut own = Vec::new();
        for rank in &ranks {
            rank.gpu.attach()?;
            let parts = (0..points)
                .map(|_| rank.gpu.alloc(size * stride))
                .collect::<Result<Vec<_>>>()?;
            let (seq, flags) = (rank.gpu.alloc(points)?, rank.gpu.alloc(points * size)?);
            rank.gpu.zero(seq, points)?;
            rank.gpu.zero(flags, points * size)?;
            own.push((parts, seq, flags));
        }
        for (r, rank) in ranks.iter_mut().enumerate() {
            rank.gpu.attach()?;
            let (mut peer_parts, mut peer_flags) = (Vec::new(), Vec::new());
            for p in 0..points {
                let parts: Vec<u64> = (own.iter()).map(|o| o.0[p].offset(r * stride).0).collect();
                let flags: Vec<u64> = own.iter().map(|o| o.2.offset(p * size).0).collect();
                for (addresses, into) in [(parts, &mut peer_parts), (flags, &mut peer_flags)] {
                    let table = rank.gpu.alloc(2 * size)?;
                    rank.gpu.write_now(table, &addresses)?;
                    into.push(table);
                }
            }
            rank.tp = Some(TpLink {
                rank: r,
                size,
                parts: own[r].0.clone(),
                stride,
                peer_parts,
                seq: own[r].1,
                flags: own[r].2,
                peer_flags,
            });
        }
        ranks[0].gpu.attach()?;
        Ok(LoadedModel {
            config,
            num_params,
            backend: Self {
                ranks,
                experts_only: false,
            },
        })
    }

    /// Load a mixture-of-experts model with its experts split across the first `size` GPUs
    /// (expert parallelism): each holds a run of every layer's experts, and everything else.
    /// The GPUs add each row's experts up in one GPU's order (see [`EpLink`]), so the results
    /// are those of one GPU, bit for bit.
    pub fn load_experts(dir: &Path, options: &Options, size: usize) -> Result<LoadedModel<Self>> {
        let available = Gpu::count()?;
        ensure!(
            size <= available,
            "{size} GPUs asked for, but there are {available}"
        );
        let loaded = std::thread::scope(|scope| {
            let loads: Vec<_> = (0..size)
                .map(|rank| {
                    scope.spawn(move || {
                        CudaBackend::load_shard(dir, options, rank, (0, 1), (rank, size))
                    })
                })
                .collect();
            (loads.into_iter())
                .map(|load| load.join().expect("loading panicked"))
                .collect::<Result<Vec<_>>>()
        })?;
        let config = loaded[0].config.clone();
        // Everything but the experts is on every GPU: count it once.
        let held = |backend: &CudaBackend| -> usize {
            let spec = backend.architecture.experts.expect("checked on loading");
            (backend.layers.iter())
                .map(|layer| match &layer.feed_forward {
                    FeedForward::Sparse(experts) => {
                        experts.held.len() * 3 * spec.hidden * backend.dim
                    }
                    FeedForward::Dense { .. } => 0,
                })
                .sum()
        };
        let num_params =
            loaded[0].num_params + loaded[1..].iter().map(|l| held(&l.backend)).sum::<usize>();
        let mut ranks: Vec<CudaBackend> = loaded.into_iter().map(|l| l.backend).collect();
        for a in 0..size {
            for b in (0..size).filter(|&b| b != a) {
                ranks[a].gpu.enable_peer_access(&ranks[b].gpu)?;
            }
        }
        check_peer_writes(&ranks)?;
        let stride = (ranks[0].max_batch + PADDING_ROWS) * ranks[0].dim;
        // Each GPU's sums, the ones it's sent, and its counts and flags, zero to start.
        let mut own = Vec::new();
        for rank in &ranks {
            rank.gpu.attach()?;
            let [partial, prev, total] = [(); 3].map(|_| rank.gpu.alloc(stride));
            let (seq, flags) = (rank.gpu.alloc(1)?, rank.gpu.alloc(size)?);
            rank.gpu.zero(seq, 1)?;
            rank.gpu.zero(flags, size)?;
            own.push((partial?, prev?, total?, seq, flags));
        }
        let last = size - 1;
        for (r, rank) in ranks.iter_mut().enumerate() {
            rank.gpu.attach()?;
            // The next GPU carries on from this one's sums; the last one's go to all the others.
            let to: Vec<(u64, u64)> = match r == last {
                false => vec![(own[r + 1].1.0, own[r + 1].4.0)],
                true => own[..last].iter().map(|o| (o.2.0, o.4.0)).collect(),
            };
            let n_targets = to.len();
            let (targets, target_flags) = (
                rank.gpu.alloc(2 * n_targets)?,
                rank.gpu.alloc(2 * n_targets)?,
            );
            let addresses: Vec<u64> = to.iter().map(|t| t.0).collect();
            rank.gpu.write_now(targets, &addresses)?;
            let addresses: Vec<u64> = to.iter().map(|t| t.1).collect();
            rank.gpu.write_now(target_flags, &addresses)?;
            let kernel = |name: &str| -> Result<_> {
                let ptx = ptx_module(EP_PTX, name).expect("written by tinyllm_ep");
                rank.gpu.kernel(&rank.gpu.load_kernels(ptx)?, name)
            };
            let combine = match r {
                0 => "tinyllm_ep_combine_first",
                r if r == last => "tinyllm_ep_combine_last",
                _ => "tinyllm_ep_combine_middle",
            };
            rank.ep = Some(EpLink {
                rank: r,
                size,
                combine: kernel(combine)?,
                push: kernel("tinyllm_ep_push")?,
                signal: kernel("tinyllm_ep_signal")?,
                add: kernel("tinyllm_ep_add")?,
                partial: own[r].0,
                prev: own[r].1,
                total: own[r].2,
                targets,
                target_flags,
                n_targets,
                seq: own[r].3,
                flags: own[r].4,
            });
        }
        ranks[0].gpu.attach()?;
        Ok(LoadedModel {
            config,
            num_params,
            backend: Self {
                ranks,
                experts_only: true,
            },
        })
    }
}

/// Check that a kernel on each GPU can write every other's memory, which is how the GPUs pass
/// their results to each other. Some machines say they can and then drop the writes; waiting
/// for a result that never arrives would hang the first step.
fn check_peer_writes(ranks: &[CudaBackend]) -> Result<()> {
    const COUNT: usize = 1 << 20;
    let name = "tinyllm_ep_push";
    let values: Vec<f32> = (0..COUNT).map(|i| i as f32 + 1.0).collect();
    for (a, writer) in ranks.iter().enumerate() {
        for (b, owner) in ranks.iter().enumerate().filter(|&(b, _)| b != a) {
            owner.gpu.attach()?;
            let target = owner.gpu.alloc(COUNT)?;
            owner.gpu.write_now(target, &vec![0.0f32; COUNT])?;
            writer.gpu.attach()?;
            let ptx = ptx_module(EP_PTX, name).expect("written by tinyllm_ep");
            let push = writer.gpu.kernel(&writer.gpu.load_kernels(ptx)?, name)?;
            let (source, table) = (writer.gpu.alloc(COUNT)?, writer.gpu.alloc(2)?);
            writer.gpu.write_now(source, &values)?;
            writer.gpu.write_now(table, &[target.0])?;
            writer.gpu.launch_blocks(
                push,
                [COUNT.div_ceil(EP_THREADS), 1],
                EP_THREADS,
                &[
                    Arg::Ptr(source),
                    Arg::Ptr(table),
                    Arg::Int(1),
                    Arg::Int(COUNT),
                ],
            )?;
            writer.gpu.wait()?;
            writer.gpu.free(source)?;
            writer.gpu.free(table)?;
            owner.gpu.attach()?;
            let mut got = vec![0.0f32; COUNT];
            owner.gpu.read(target, &mut got)?;
            owner.gpu.wait()?;
            owner.gpu.free(target)?;
            let lost = got.iter().zip(&values).filter(|(a, b)| a != b).count();
            ensure!(
                lost == 0,
                "GPU {a} can't write GPU {b}'s memory, though the driver says it can ({lost} of \
                 {COUNT} values didn't arrive): a model can't be split across these GPUs"
            );
        }
    }
    Ok(())
}

impl Backend for TensorParallel {
    fn attach(&mut self) {
        self.ranks[0].attach();
    }

    fn describe(&self) -> String {
        format!(
            "{}, {} across {} GPUs",
            self.ranks[0].describe(),
            match self.experts_only {
                true => "its experts split",
                false => "split",
            },
            self.ranks.len()
        )
    }

    fn forward(&mut self, rows: &[Row]) {
        let (first, rest) = self.ranks.split_first_mut().expect("at least one GPU");
        std::thread::scope(|scope| {
            for rank in rest {
                scope.spawn(move || {
                    rank.attach();
                    rank.forward(rows);
                });
            }
            first.attach();
            first.forward(rows);
        });
    }

    fn logits(&self, row: usize) -> Logits<'_> {
        self.ranks[0].logits(row)
    }

    fn hidden(&self, row: usize) -> &[f32] {
        self.ranks[0].hidden(row)
    }

    fn pool(&self) -> &Pool {
        self.ranks[0].pool()
    }

    fn capacity(&self) -> usize {
        self.ranks.iter().map(|r| r.capacity()).min().unwrap_or(0)
    }

    fn page_size(&self) -> usize {
        self.ranks[0].page_size()
    }
}
