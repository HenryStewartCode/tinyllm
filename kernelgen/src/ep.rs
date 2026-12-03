//! tinyllm's kernels for expert parallelism: a mixture of experts' experts split across GPUs.
//!
//! Each GPU holds a run of the experts (GPU 0 the first ones) and everything else, so every GPU
//! routes each row alike and multiplies only its own experts' pairs. A row's sum over its
//! experts, in order of expert, then passes down the line: GPU 0 adds its pairs up from zero and
//! writes the partial sum into GPU 1's memory, which carries on from it, and so on; the last GPU
//! writes the total back to all the others, and every GPU adds it to its `x`. Those are the
//! additions tinyllm's `moe_combine` makes on one GPU, in the same order, so the result is the
//! same bit for bit.
//!
//! The GPUs tell each other a sum has arrived through counts in each other's memory, with no
//! help from the CPU, so a step can be recorded in a CUDA graph: each GPU counts the layers it
//! has combined (`seq`) and writes that count into its place in the flags of the GPUs it sent
//! its sums to.
//!
//! * [`combine`]: wait for the GPU before's partial sum, add this GPU's pairs to it.
//! * [`push`]: copy the sums into other GPUs' memory.
//! * [`signal`]: count the layer and tell those GPUs.
//! * [`add`]: wait for the last GPU's total and add it to `x`.
use cute_rs::prelude::*;

/// Threads per block of [`combine`], and of [`push`].
pub const THREADS: usize = 256;

/// Which GPU of the line [`combine`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// GPU 0: sums from zero.
    First,
    /// Carries on from the GPU before's sum.
    Middle,
    /// Carries on from the GPU before's sum, and adds the total to `x`.
    Last,
}

impl Place {
    pub const ALL: [Place; 3] = [Place::First, Place::Middle, Place::Last];

    pub fn name(self) -> &'static str {
        match self {
            Place::First => "tinyllm_ep_combine_first",
            Place::Middle => "tinyllm_ep_combine_middle",
            Place::Last => "tinyllm_ep_combine_last",
        }
    }
}

fn volatile() -> LoadOptions {
    LoadOptions {
        sem: MemoryOrder::Volatile,
        ..LoadOptions::default()
    }
}

/// A load that doesn't trust the L1 cache: for memory another GPU writes.
fn global() -> LoadOptions {
    LoadOptions {
        cop: Some(CacheOperator::Cg),
        ..LoadOptions::default()
    }
}

/// Thread 0 waits until `flag[0]` has reached `want`; then the block goes on together. `flag`
/// is one of a GPU's flags, so only 4 bytes aligned.
fn wait_for(flag: &Ptr<u32>, want: Value<u32>) {
    if_(thread_idx().x.eq(0), || {
        while_carry(Int32::from(0), |_| load(flag, volatile()).lt(want), |i| i);
    });
    sync_threads();
    fence_acq_rel_sys();
}

/// One block per (row, `blockIdx.y`) of [`THREADS`] threads, a row's columns shared out among
/// its `grid_y` blocks: `partial[row] = prev[row] + sum of weight * down[slot]` over the row's
/// `top_k` pairs in order, leaving out those with a `slot_of` of -1 (another GPU's experts).
/// `prev` is zero for [`Place::First`]; otherwise the block first waits for `flag[0]` to reach
/// `seq[0] + 1`. [`Place::Last`] also adds the sum to `x`.
///
/// Parameters: `down` (`[slots, dim]` f32), `slot_of` and `topk_weights` (`[rows, top_k]`),
/// `prev`, `partial` and `x` (`[rows, dim]` f32), `seq`, `flag`, `dim`, `top_k`, `grid_y`.
pub fn combine(place: Place) -> Kernel {
    Kernel::builder(place.name())
        .block_dim([THREADS as u32, 1, 1])
        .build(|| {
            let down = param_ptr::<f32>("down");
            let slot_of = param_ptr::<i32>("slot_of");
            let weights = param_ptr::<f32>("topk_weights");
            let prev = param_ptr::<f32>("prev");
            let partial = param_ptr::<f32>("partial");
            let x = param_ptr::<f32>("x");
            let seq = param_ptr::<u32>("seq");
            let flag = param_ptr_aligned::<u32>("flag", 4);
            let dim = param_scalar::<i32>("dim");
            let top_k = param_scalar::<i32>("top_k");
            let grid_y = param_scalar::<i32>("grid_y");
            if place != Place::First {
                wait_for(&flag, seq.load_at(0) + 1u32);
            }
            let row = block_idx().x;
            let first = block_idx().y * THREADS as i32 + thread_idx().x;
            for_range(first, dim, grid_y * THREADS as i32, |c| {
                let at = row * dim + c;
                let start = match place {
                    Place::First => Float32::from(0.0f32),
                    _ => load(&prev.offset(at), global()),
                };
                let sum = for_range_carry(0, top_k, 1, start, |k, sum: Float32| {
                    let slot = slot_of.load_at(row * top_k + k);
                    if_else_yield(
                        slot.ge(0),
                        || {
                            fma(
                                weights.load_at(row * top_k + k),
                                down.load_at(slot * dim + c),
                                sum,
                            )
                        },
                        || sum,
                    )
                });
                partial.store_at(at, sum);
                if place == Place::Last {
                    x.store_at(at, x.load_at(at) + sum);
                }
            });
        })
}

/// One thread per float, [`THREADS`] a block: copy `partial[i]` to the same place at each of
/// the `n_targets` addresses in `targets` (64-bit, memory of other GPUs), for `i < count`.
pub fn push() -> Kernel {
    Kernel::builder("tinyllm_ep_push")
        .block_dim([THREADS as u32, 1, 1])
        .build(|| {
            let partial = param_ptr::<f32>("partial");
            let targets = param_ptr::<i64>("targets");
            let n_targets = param_scalar::<i32>("n_targets");
            let count = param_scalar::<i32>("count");
            let i = block_idx().x * THREADS as i32 + thread_idx().x;
            if_(i.lt(count), || {
                let v = partial.load_at(i);
                for_range(0, n_targets, 1, |t| {
                    let to = inttoptr::<f32>(targets.load_at(t), AddressSpace::Gmem);
                    to.store_at(i, v);
                });
            });
        })
}

/// One thread: count this layer in `seq[0]`, and write the count into `flags[rank]` at each of
/// the `n_targets` addresses in `target_flags`. Launch after [`push`], with one block.
pub fn signal() -> Kernel {
    Kernel::builder("tinyllm_ep_signal")
        .block_dim([32, 1, 1])
        .build(|| {
            let seq = param_ptr::<u32>("seq");
            let target_flags = param_ptr::<i64>("target_flags");
            let n_targets = param_scalar::<i32>("n_targets");
            let rank = param_scalar::<i32>("rank");
            if_(thread_idx().x.eq(0), || {
                let next = seq.load_at(0) + 1u32;
                seq.store_at(0, next);
                fence_acq_rel_sys();
                for_range(0, n_targets, 1, |t| {
                    let flags = inttoptr::<u32>(target_flags.load_at(t), AddressSpace::Gmem);
                    flags.store_at(rank, next);
                });
            });
        })
}

/// One warp per row, on every GPU but the last, after its [`signal`]: once `flag[0]` (the last
/// GPU's) has reached `seq[0]`, `x[row] += total[row]`.
pub fn add() -> Kernel {
    Kernel::builder("tinyllm_ep_add")
        .block_dim([32, 1, 1])
        .build(|| {
            let x = param_ptr::<f32>("x");
            let total = param_ptr::<f32>("total");
            let seq = param_ptr::<u32>("seq");
            let flag = param_ptr_aligned::<u32>("flag", 4);
            let dim = param_scalar::<i32>("dim");
            wait_for(&flag, seq.load_at(0));
            let row = block_idx().x * dim;
            for_range(thread_idx().x, dim, 32, |i| {
                let at = row + i;
                x.store_at(at, x.load_at(at) + load(&total.offset(at), global()));
            });
        })
}
