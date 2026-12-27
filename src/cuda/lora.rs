//! One allocation per adapter. Graphs capture the address of the step buffer, which supplies
//! fresh pointers to the weights and scratch space at every replay.

use super::{Arg, CudaBackend, Gpu, Graph, GraphCache, Pointer, Precision, StepPointers};
use crate::lora::{LoraAdapter, Module};
use anyhow::{Result, ensure};

/// Each stacked matrix's consecutive projections, in the order of Module::ALL.
const TARGETS: [&[Module]; 4] = [
    &[Module::Q, Module::K, Module::V],
    &[Module::O],
    &[Module::Gate, Module::Up],
    &[Module::Down],
];

/// Matches LoraPart in kernels.cu. An absent projection has width and rank zero.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Part {
    offset: u64,
    rank: u32,
    first_rank: u32,
    first_out: u32,
    width: u32,
}

/// The table at the start of one adapter's allocation, followed by just its weights.
struct Packed {
    parts: Vec<Part>,
    weights: Vec<f32>,
    /// Which (layer, stacked matrix) pairs need the two LoRA kernels.
    targets: Vec<(usize, usize)>,
    /// Largest sum of ranks of any one stacked matrix.
    stride: usize,
}

impl Packed {
    fn new(
        adapter: &LoraAdapter,
        shape: impl Fn(Module) -> (usize, usize),
        residual: f32,
    ) -> Result<Self> {
        let mut parts = vec![Part::default(); adapter.layers.len() * Module::ALL.len()];
        let header = size_of_val(parts.as_slice()) / 4;
        let elements = adapter
            .layers
            .iter()
            .flatten()
            .flatten()
            .map(|p| p.a.len() + p.b.len())
            .sum();
        let mut weights = Vec::with_capacity(elements);
        let mut targets = Vec::new();
        let mut stride = 0;
        for (l, layer) in adapter.layers.iter().enumerate() {
            for (target, modules) in TARGETS.iter().enumerate() {
                let (mut first_rank, mut first_out) = (0, 0);
                for &module in *modules {
                    let (input, out) = shape(module);
                    if let Some(pair) = &layer[module as usize] {
                        let rank = pair.rank;
                        ensure!(
                            rank > 0 && pair.a.len() == rank * input && pair.b.len() == rank * out,
                            "{}: wrong LoRA shape for layer {l}, {module:?}",
                            adapter.name
                        );
                        parts[l * Module::ALL.len() + module as usize] = Part {
                            offset: (header + weights.len()) as u64,
                            rank: rank.try_into()?,
                            first_rank: first_rank.try_into()?,
                            first_out: first_out.try_into()?,
                            width: out.try_into()?,
                        };
                        weights.extend_from_slice(&pair.a);
                        // B is transposed so neighboring threads read neighboring outputs.
                        let scale = match module {
                            Module::O | Module::Down => residual,
                            _ => 1.0,
                        };
                        for j in 0..rank {
                            weights.extend(pair.b[j..].iter().step_by(rank).map(|v| v * scale));
                        }
                        first_rank += rank;
                    }
                    first_out += out;
                }
                if first_rank > 0 {
                    targets.push((l, target));
                    stride = stride.max(first_rank);
                }
            }
        }
        ensure!(stride > 0, "{}: no LoRA weights", adapter.name);
        Ok(Self {
            parts,
            weights,
            targets,
            stride,
        })
    }
}

struct Resident {
    data: Pointer,
    targets: Vec<(usize, usize)>,
}

/// Resources removed from the live model but still owned by its CUDA context.
enum Retired<G> {
    Buffer(Pointer),
    Graph(G),
}

/// Only the driver operations needed to exercise adapter changes, including their failure paths.
pub(super) trait Device {
    type Graph;
    fn attach(&self) -> Result<()>;
    fn alloc(&self, elements: usize) -> Result<Pointer>;
    fn write_now<T: Copy>(&self, to: Pointer, data: &[T]) -> Result<()>;
    fn free(&self, pointer: Pointer) -> Result<()>;
    fn try_destroy_graph(&self, graph: &mut Self::Graph) -> Result<()>;
}

impl Device for Gpu {
    type Graph = Graph;

    fn attach(&self) -> Result<()> {
        Gpu::attach(self)
    }

    fn alloc(&self, elements: usize) -> Result<Pointer> {
        Gpu::alloc(self, elements)
    }

    fn write_now<T: Copy>(&self, to: Pointer, data: &[T]) -> Result<()> {
        Gpu::write_now(self, to, data)
    }

    fn free(&self, pointer: Pointer) -> Result<()> {
        Gpu::free(self, pointer)
    }

    fn try_destroy_graph(&self, graph: &mut Graph) -> Result<()> {
        Gpu::try_destroy_graph(self, graph)
    }
}

pub(super) struct Lora<G = Graph> {
    /// Adapter numbers are permanent, starting at 1. Unloading leaves a hole.
    adapters: Vec<Option<Resident>>,
    /// Number of adapters using each stacked matrix. Only transitions to or from zero
    /// change which kernel launches are recorded.
    users: Vec<[u16; 4]>,
    hidden: Pointer,
    stride: usize,
    pending: Vec<Retired<G>>,
}

impl<G> Lora<G> {
    pub(super) fn new(layers: usize) -> Self {
        Self {
            adapters: Vec::new(),
            users: vec![[0; 4]; layers],
            hidden: Pointer::NULL,
            stride: 0,
            pending: Vec::new(),
        }
    }

    /// Append a LoraRow, two 64-bit device addresses, to the step buffer.
    pub(super) fn append_row(&self, words: &mut Vec<u32>, number: u16, row: usize) {
        if number == 0 {
            words.extend([0; 4]);
            return;
        }
        let adapter = self.adapters[number as usize - 1]
            .as_ref()
            .expect("adapter unloaded");
        for address in [adapter.data, self.hidden.offset(row * self.stride)] {
            words.extend([address.0 as u32, (address.0 >> 32) as u32]);
        }
    }

    fn changes_launches(&self, targets: &[(usize, usize)], before: u16) -> bool {
        targets.iter().any(|&(l, t)| self.users[l][t] == before)
    }

    fn insert(&mut self, data: Pointer, targets: Vec<(usize, usize)>) {
        for &(l, t) in &targets {
            self.users[l][t] += 1;
        }
        self.adapters.push(Some(Resident { data, targets }));
    }

    fn retire_graphs(&mut self, graphs: &mut GraphCache<G>) {
        // Remove every incompatible graph from the replay cache even without a current context.
        self.pending.extend(
            graphs
                .extract_if(|key, _| key.1)
                .map(|(_, g)| Retired::Graph(g)),
        );
    }

    /// Only called with our context current. Try every resource, keeping only failures for retry.
    fn cleanup(&mut self, gpu: &impl Device<Graph = G>) -> Result<()> {
        let mut first = Ok(());
        self.pending.retain_mut(|item| {
            let result = match item {
                Retired::Buffer(p) => gpu.free(*p),
                Retired::Graph(g) => gpu.try_destroy_graph(g),
            };
            let failed = result.is_err();
            if first.is_ok() {
                first = result;
            }
            failed
        });
        first
    }

    fn upload(
        &mut self,
        gpu: &impl Device<Graph = G>,
        graphs: &mut GraphCache<G>,
        max_batch: usize,
        packed: Packed,
    ) -> Result<()> {
        ensure!(
            self.adapters.len() < u16::MAX as usize,
            "out of LoRA adapter numbers"
        );
        gpu.attach()?;
        self.cleanup(gpu)?;
        let header = size_of_val(packed.parts.as_slice()) / 4;
        let data = gpu.alloc(header + packed.weights.len())?;
        let mut scratch = None;
        // Stage all allocations and copies before touching live buffers or recorded launches.
        let upload = (|| -> Result<()> {
            gpu.write_now(data, &packed.parts)?;
            gpu.write_now(data.offset(header), &packed.weights)?;
            if packed.stride > self.stride {
                scratch = Some(gpu.alloc(max_batch * packed.stride)?);
            }
            if self.changes_launches(&packed.targets, 0) {
                self.retire_graphs(graphs);
                self.cleanup(gpu)?;
            }
            if scratch.is_some() && self.hidden != Pointer::NULL {
                gpu.free(self.hidden)?;
            }
            Ok(())
        })();
        if let Err(err) = upload {
            // Failed cleanup must not mask the upload error or lose a device address.
            for p in [Some(data), scratch].into_iter().flatten() {
                if gpu.free(p).is_err() {
                    self.pending.push(Retired::Buffer(p));
                }
            }
            return Err(err);
        }
        if let Some(hidden) = scratch {
            self.hidden = hidden;
            self.stride = packed.stride;
        }
        self.insert(data, packed.targets);
        Ok(())
    }

    fn unload(
        &mut self,
        gpu: &impl Device<Graph = G>,
        graphs: &mut GraphCache<G>,
        number: u16,
    ) -> Result<()> {
        // The engine retires a number once. Transfer ownership before any fallible driver calls.
        if let Some(index) = number.checked_sub(1)
            && let Some(slot) = self.adapters.get_mut(index as usize)
            && let Some(adapter) = slot.take()
        {
            if self.changes_launches(&adapter.targets, 1) {
                self.retire_graphs(graphs);
            }
            for (l, t) in adapter.targets {
                self.users[l][t] -= 1;
            }
            self.pending.push(Retired::Buffer(adapter.data));
            if self.users.iter().flatten().all(|&n| n == 0) {
                self.pending.push(Retired::Buffer(self.hidden));
                self.hidden = Pointer::NULL;
                self.stride = 0;
            }
        }
        if !self.pending.is_empty() {
            gpu.attach()?;
            self.cleanup(gpu)?;
        }
        Ok(())
    }

    pub(super) fn attach_for_step(&mut self, gpu: &impl Device<Graph = G>) -> Result<()> {
        gpu.attach()?;
        // Retired resources cannot be replayed. A failed retry needn't interrupt live requests.
        if !self.pending.is_empty() {
            let _ = self.cleanup(gpu);
        }
        Ok(())
    }
}

impl CudaBackend {
    pub(super) fn upload_adapter(&mut self, adapter: &LoraAdapter) -> Result<()> {
        let packed = Packed::new(
            adapter,
            |m| self.module_shape(m),
            self.architecture.residual_scale,
        )?;
        self.lora
            .upload(&self.gpu, &mut self.graphs, self.max_batch, packed)
    }

    pub(super) fn unload_adapter(&mut self, number: u16) -> Result<()> {
        self.lora.unload(&self.gpu, &mut self.graphs, number)
    }

    /// Queue out += B (A input) for each row with an adapter.
    pub(super) fn lora(
        &self,
        layer: usize,
        target: usize,
        input: Pointer,
        batch: usize,
        out: Pointer,
        step: &StepPointers,
    ) -> Result<()> {
        if !step.any_adapter || self.lora.users[layer][target] == 0 {
            return Ok(());
        }
        let modules = TARGETS[target];
        let module = layer * Module::ALL.len() + modules[0] as usize;
        let in_dim = self.module_shape(modules[0]).0;
        let widths = modules.iter().map(|&m| self.module_shape(m).1);
        let widest = widths.clone().max().unwrap();
        let out_dim = widths.sum();
        // LORA_ROWS in kernels.cu. Two blocks of 8 warps cover rank 16 in one pass;
        // larger ranks use the same grid, so changing ranks doesn't change a graph.
        let blocks = batch.div_ceil(4);
        self.gpu.launch_grid(
            self.kernels.lora_shrink,
            [blocks, 2, modules.len()],
            256,
            0,
            &[
                Arg::Ptr(input),
                Arg::Int((self.precision == Precision::Bf16) as usize),
                Arg::Int(in_dim),
                Arg::Int(module),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
            ],
        )?;
        self.gpu.launch_grid(
            self.kernels.lora_expand,
            [blocks, widest.div_ceil(256), modules.len()],
            256,
            0,
            &[
                Arg::Int(in_dim),
                Arg::Int(out_dim),
                Arg::Int(module),
                Arg::Ptr(step.adapters),
                Arg::Int(batch),
                Arg::Ptr(out),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::LoraPair;
    use std::cell::{Cell, RefCell};

    #[test]
    fn packed_weights_skip_missing_projections_but_keep_their_output_offsets() {
        let mut adapter = LoraAdapter {
            name: "sparse".into(),
            layers: vec![Default::default(); 2],
        };
        let pair = |rank, a: &[f32], b: &[f32]| {
            Some(LoraPair {
                rank,
                a: a.to_vec(),
                b: b.to_vec(),
            })
        };
        adapter.layers[0][Module::Q as usize] = pair(2, &[1., 2., 3., 4.], &[5., 6., 7., 8.]);
        adapter.layers[0][Module::V as usize] = pair(1, &[9., 10.], &[11.]);
        adapter.layers[1][Module::Down as usize] = pair(1, &[12., 13.], &[14., 16.]);
        let shape = |m| {
            (
                2,
                if matches!(m, Module::K | Module::V) {
                    1
                } else {
                    2
                },
            )
        };
        let packed = Packed::new(&adapter, shape, 0.5).unwrap();
        assert_eq!(size_of::<Part>(), 24);
        let header = 2 * 7 * 6;
        let [q, k, v] = packed.parts[..3] else {
            unreachable!()
        };
        assert_eq!(
            (q.offset, q.rank, q.first_rank, q.first_out, q.width),
            (header, 2, 0, 0, 2)
        );
        assert_eq!((k.rank, k.width), (0, 0));
        assert_eq!(
            (v.offset, v.rank, v.first_rank, v.first_out, v.width),
            (header + 8, 1, 2, 3, 1)
        );
        let down = packed.parts[7 + Module::Down as usize];
        assert_eq!(
            (down.offset, down.first_rank, down.first_out),
            (header + 11, 0, 0)
        );
        assert_eq!(
            packed.weights,
            [
                1., 2., 3., 4., 5., 7., 6., 8., 9., 10., 11., 12., 13., 7., 8.
            ]
        );
        assert_eq!(packed.stride, 3);
        assert_eq!(packed.targets, [(0, 0), (1, 3)]);
        assert!(Packed::new(&adapter, |_| (3, 3), 1.).is_err());
    }

    #[derive(Default)]
    struct TestDevice {
        fail_attach: Cell<bool>,
        fail_alloc_size: Cell<usize>,
        fail_free: Cell<bool>,
        fail_graph: Cell<u32>,
        next: Cell<u64>,
        live: RefCell<Vec<Pointer>>,
        destroyed: RefCell<Vec<u32>>,
    }

    impl Device for TestDevice {
        type Graph = u32;

        fn attach(&self) -> Result<()> {
            ensure!(!self.fail_attach.get(), "attach");
            Ok(())
        }

        fn alloc(&self, elements: usize) -> Result<Pointer> {
            ensure!(elements != self.fail_alloc_size.get(), "alloc");
            let p = Pointer(self.next.get() + 0x100000000);
            self.next.set(p.0);
            self.live.borrow_mut().push(p);
            Ok(p)
        }

        fn write_now<T: Copy>(&self, _: Pointer, _: &[T]) -> Result<()> {
            Ok(())
        }

        fn free(&self, p: Pointer) -> Result<()> {
            assert!(!self.fail_attach.get());
            ensure!(!self.fail_free.get(), "free");
            let mut live = self.live.borrow_mut();
            let i = live.iter().position(|&ptr| ptr == p).expect("double free");
            live.swap_remove(i);
            Ok(())
        }

        fn try_destroy_graph(&self, graph: &mut u32) -> Result<()> {
            assert!(!self.fail_attach.get());
            ensure!(*graph != self.fail_graph.get(), "destroy");
            assert!(!self.destroyed.borrow().contains(graph));
            self.destroyed.borrow_mut().push(*graph);
            Ok(())
        }
    }

    fn packed(module: Module, rank: usize) -> Packed {
        let mut adapter = LoraAdapter {
            name: "test".into(),
            layers: vec![Default::default()],
        };
        adapter.layers[0][module as usize] = Some(LoraPair {
            rank,
            a: vec![1.; 2 * rank],
            b: vec![1.; 2 * rank],
        });
        Packed::new(&adapter, |_| (2, 2), 1.).unwrap()
    }

    fn cached() -> (TestDevice, Lora<u32>, GraphCache<u32>) {
        let gpu = TestDevice::default();
        let mut lora = Lora::new(1);
        let mut graphs = GraphCache::new();
        lora.upload(&gpu, &mut graphs, 8, packed(Module::Q, 8))
            .unwrap();
        graphs.insert((1, false, false, 0), 1);
        graphs.insert((1, true, false, 0), 2);
        graphs.insert((2, true, false, 0), 3);
        (gpu, lora, graphs)
    }

    #[test]
    fn changing_adapters_keeps_other_addresses_and_compatible_launches() {
        let (gpu, mut lora, mut graphs) = cached();
        lora.upload(&gpu, &mut graphs, 8, packed(Module::K, 8))
            .unwrap();
        lora.unload(&gpu, &mut graphs, 1).unwrap();
        lora.upload(&gpu, &mut graphs, 8, packed(Module::V, 64))
            .unwrap();
        // 1 and 2 were the first adapter and scratch, 3 and 4 are adapters 2 and 3.
        // The wider adapter moves scratch to allocation 5. All three graphs still work.
        let mut words = Vec::new();
        for (row, number) in [2, 0, 3].into_iter().enumerate() {
            lora.append_row(&mut words, number, row);
        }
        assert_eq!(words, [0, 3, 0, 5, 0, 0, 0, 0, 0, 4, 512, 5]);
        assert_eq!(graphs.len(), 3);
        lora.unload(&gpu, &mut graphs, 2).unwrap();
        lora.unload(&gpu, &mut graphs, 3).unwrap();
        assert_eq!(lora.users, [[0; 4]]);
        assert!(gpu.live.borrow().is_empty());
        assert_eq!(graphs, GraphCache::from([((1, false, false, 0), 1)]));
    }

    #[test]
    fn failed_attach_retires_graphs_and_retries_cleanup_on_next_step() {
        let (gpu, mut lora, mut graphs) = cached();
        gpu.fail_attach.set(true);
        assert!(lora.unload(&gpu, &mut graphs, 1).is_err());
        assert_eq!(graphs, GraphCache::from([((1, false, false, 0), 1)]));
        assert_eq!(lora.users, [[0; 4]]);
        assert_eq!(lora.hidden, Pointer::NULL);
        assert_eq!(lora.stride, 0);
        assert_eq!(lora.pending.len(), 4);
        gpu.fail_attach.set(false);
        lora.attach_for_step(&gpu).unwrap();
        assert!(gpu.live.borrow().is_empty());
        assert!(lora.pending.is_empty());
        assert_eq!(gpu.destroyed.borrow().len(), 2);
        lora.unload(&gpu, &mut graphs, 1).unwrap();
        assert_eq!(lora.users, [[0; 4]]);
    }

    #[test]
    fn retry_only_failed_resources_and_preserve_first_error() {
        let (gpu, mut lora, mut graphs) = cached();
        gpu.fail_graph.set(2);
        gpu.fail_free.set(true);
        let err = lora.unload(&gpu, &mut graphs, 1).unwrap_err();
        assert_eq!(err.to_string(), "destroy");
        assert_eq!(*gpu.destroyed.borrow(), [3]);
        assert_eq!(lora.pending.len(), 3);
        gpu.fail_graph.set(0);
        lora.attach_for_step(&gpu).unwrap();
        assert_eq!(*gpu.destroyed.borrow(), [3, 2]);
        assert_eq!(lora.pending.len(), 2);
        gpu.fail_free.set(false);
        lora.unload(&gpu, &mut graphs, 1).unwrap();
        assert!(gpu.live.borrow().is_empty());
        assert!(lora.pending.is_empty());
    }

    #[test]
    fn scratch_oom_keeps_graphs_and_rolls_back_without_consuming_a_number() {
        let (gpu, mut lora, mut graphs) = cached();
        let old = lora.hidden;
        let recorded = graphs.clone();
        gpu.fail_alloc_size.set(8 * 64);
        gpu.fail_free.set(true);
        let err = lora
            .upload(&gpu, &mut graphs, 8, packed(Module::Down, 64))
            .unwrap_err();
        assert_eq!(err.to_string(), "alloc");
        assert_eq!(graphs, recorded);
        assert_eq!((lora.hidden, lora.stride), (old, 8));
        assert_eq!(lora.users, [[1, 0, 0, 0]]);
        assert_eq!(lora.adapters.len(), 1);
        assert_eq!(lora.pending.len(), 1);
        gpu.fail_alloc_size.set(0);
        gpu.fail_free.set(false);
        lora.upload(&gpu, &mut graphs, 8, packed(Module::Down, 64))
            .unwrap();
        assert_eq!(lora.adapters.len(), 2);
        assert_eq!(lora.users, [[1, 0, 0, 1]]);
        assert_eq!(graphs, GraphCache::from([((1, false, false, 0), 1)]));
        assert!(lora.pending.is_empty());
        assert_eq!(gpu.live.borrow().len(), 3);
    }

    #[test]
    fn failed_scratch_replacement_never_queues_the_live_buffer() {
        let (gpu, mut lora, mut graphs) = cached();
        let old = gpu.live.borrow().clone();
        gpu.fail_free.set(true);
        let err = lora
            .upload(&gpu, &mut graphs, 8, packed(Module::Q, 64))
            .unwrap_err();
        assert_eq!(err.to_string(), "free");
        assert_eq!(lora.pending.len(), 2);
        assert_eq!(lora.adapters.len(), 1);
        assert_eq!((lora.hidden, lora.stride), (old[1], 8));
        gpu.fail_free.set(false);
        lora.attach_for_step(&gpu).unwrap();
        assert_eq!(*gpu.live.borrow(), old);
        assert_eq!(graphs.len(), 3);
        lora.unload(&gpu, &mut graphs, 1).unwrap();
        assert!(gpu.live.borrow().is_empty());
    }

    #[test]
    fn failed_graph_destruction_returns_both_staged_buffers() {
        let (gpu, mut lora, mut graphs) = cached();
        let old = gpu.live.borrow().clone();
        gpu.fail_graph.set(2);
        assert!(
            lora.upload(&gpu, &mut graphs, 8, packed(Module::Down, 64))
                .is_err()
        );
        assert_eq!(lora.hidden, old[1]);
        assert_eq!(*gpu.live.borrow(), old);
        assert_eq!(lora.pending.len(), 1);
        assert_eq!(lora.adapters.len(), 1);
        assert_eq!(graphs.len(), 1);
        gpu.fail_graph.set(0);
        lora.attach_for_step(&gpu).unwrap();
        assert!(lora.pending.is_empty());
        assert_eq!(*gpu.destroyed.borrow(), [3, 2]);
    }
}
