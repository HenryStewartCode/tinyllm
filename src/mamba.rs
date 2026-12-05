//! Mamba layers (selective state spaces), as Jamba has them between its attention layers, on the
//! CPU in 32 bits.
//!
//! A Mamba layer reads its tokens in order and keeps a state from one to the next, instead of
//! looking back over every earlier token's keys and values. Each token is projected to `inner`
//! channels and a gate; the channels go through a short causal convolution (each channel on its
//! own, over the last `conv` tokens) and SiLU; from that come the token's time step `dt` (one per
//! channel, through a low-rank projection), and `B` and `C` (`state` values each, shared by the
//! channels). Then each channel's state of `state` values moves on:
//!
//! ```text
//! h = exp(dt * A) * h + dt * B * x        y = C · h + D * x
//! ```
//!
//! with `A` and `D` learned per channel, and `y` times SiLU of the gate goes back out to the
//! model's width. Jamba also normalizes `dt`, `B` and `C` (RMS norms) before using them.
//!
//! The state is a sequence's, not a token's, so it's kept per sequence (by its first KV slot) in
//! [`States`], and moves on as the sequence's rows come through, in order. A sequence's state
//! can't be rebuilt from part of it, so a model with Mamba layers doesn't reuse cached prefixes
//! or guess ahead (see [`crate::backend::Backend::recurrent`]).

use crate::config::MambaShape;
use crate::model::{Linear, Row};
use crate::ops::rmsnorm;
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use anyhow::Result;
use std::collections::HashMap;

/// One Mamba layer's weights.
pub struct Mamba {
    shape: MambaShape,
    /// `[2 * inner, dim]`: the channels, then the gate.
    in_proj: Linear,
    /// `[inner, conv]`, and `[inner]`.
    conv_weight: Vec<f32>,
    conv_bias: Vec<f32>,
    /// `[dt_rank + 2 * state, inner]`: the time step's low rank, then `B`, then `C`.
    x_proj: Linear,
    dt_norm: Vec<f32>,
    b_norm: Vec<f32>,
    c_norm: Vec<f32>,
    /// `[inner, dt_rank]`, with a bias.
    dt_proj: Linear,
    /// `-exp(A_log)`, `[inner, state]`.
    a: Vec<f32>,
    d: Vec<f32>,
    out_proj: Linear,
}

/// One sequence's state in one Mamba layer.
#[derive(Clone)]
pub struct LayerState {
    /// The last `conv - 1` tokens' channels, oldest first: `[conv - 1, inner]`.
    conv: Vec<f32>,
    /// `[inner, state]`.
    ssm: Vec<f32>,
}

/// One sequence's state in every Mamba layer, and the position of the next token it expects.
pub struct SequenceState {
    next: usize,
    layers: HashMap<usize, LayerState>,
    last_used: u64,
}

/// Every sequence's state, by the sequence's first KV slot.
#[derive(Default)]
pub struct States {
    sequences: HashMap<u32, SequenceState>,
    clock: u64,
}

/// Past this many sequences' states, the least recently used are dropped. Running sequences use
/// theirs every step they're in, which is far fewer.
const MAX_STATES: usize = 1024;

impl States {
    /// Get ready for a batch: a sequence starting at position 0 starts from nothing; any other
    /// must carry on from where its state is.
    pub fn begin(&mut self, rows: &[Row]) {
        self.clock += 1;
        let mut r = 0;
        while r < rows.len() {
            let key = rows[r].slots[0];
            let group = rows[r..]
                .iter()
                .take_while(|row| row.slots[0] == key)
                .count();
            let first = rows[r].slots.len() - 1;
            let state = self.sequences.entry(key).or_insert_with(|| SequenceState {
                next: 0,
                layers: HashMap::new(),
                last_used: 0,
            });
            if first == 0 {
                state.layers.clear();
            } else {
                assert_eq!(
                    state.next, first,
                    "a Mamba layer's state was lost: the sequence continues at {first}, its state \
                     is at {}",
                    state.next
                );
            }
            state.next = rows[r + group - 1].slots.len();
            state.last_used = self.clock;
            r += group;
        }
        if self.sequences.len() > MAX_STATES {
            let mut ages: Vec<u64> = self.sequences.values().map(|s| s.last_used).collect();
            ages.sort_unstable();
            let cutoff = ages[ages.len() - MAX_STATES / 2];
            self.sequences.retain(|_, s| s.last_used >= cutoff);
        }
    }
}

/// `log(1 + e^x)`, as torch's softplus (linear past 20).
fn softplus(x: f32) -> f32 {
    match x > 20.0 {
        true => x,
        false => x.exp().ln_1p(),
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Mamba {
    pub fn load(st: &SafeTensors, p: &str, dim: usize, shape: MambaShape) -> Result<Self> {
        let MambaShape {
            inner,
            state,
            conv,
            dt_rank,
            ..
        } = shape;
        let a_log = st.load(&format!("{p}.A_log"), &[inner, state])?;
        Ok(Self {
            shape,
            in_proj: Linear::load(st, &format!("{p}.in_proj"), 2 * inner, dim)?,
            conv_weight: st.load(&format!("{p}.conv1d.weight"), &[inner, 1, conv])?,
            conv_bias: match shape.conv_bias {
                true => st.load(&format!("{p}.conv1d.bias"), &[inner])?,
                false => vec![0.0; inner],
            },
            x_proj: Linear::load(st, &format!("{p}.x_proj"), dt_rank + 2 * state, inner)?,
            dt_norm: st.load(&format!("{p}.dt_layernorm.weight"), &[dt_rank])?,
            b_norm: st.load(&format!("{p}.b_layernorm.weight"), &[state])?,
            c_norm: st.load(&format!("{p}.c_layernorm.weight"), &[state])?,
            dt_proj: Linear::load(st, &format!("{p}.dt_proj"), inner, dt_rank)?,
            a: a_log.iter().map(|v| -v.exp()).collect(),
            d: st.load(&format!("{p}.D"), &[inner])?,
            out_proj: Linear::load(st, &format!("{p}.out_proj"), dim, inner)?,
        })
    }

    pub fn num_params(&self) -> usize {
        self.in_proj.num_params()
            + self.conv_weight.len()
            + self.conv_bias.len()
            + self.x_proj.num_params()
            + self.dt_norm.len()
            + self.b_norm.len()
            + self.c_norm.len()
            + self.dt_proj.num_params()
            + self.a.len()
            + self.d.len()
            + self.out_proj.num_params()
    }

    /// The layer's output for each row of `x` (normalized input, `[batch, dim]`) into `out`, moving
    /// each row's sequence's state on (layer `layer` in `states`, which [`States::begin`] has
    /// readied for these rows).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        pool: &Pool,
        rows: &[Row],
        x: &[f32],
        out: &mut [f32],
        scratch: &mut Vec<f32>,
        states: &mut States,
        layer: usize,
        eps: f32,
    ) {
        let MambaShape {
            inner,
            state: n,
            conv,
            dt_rank,
            ..
        } = self.shape;
        let batch = rows.len();
        let mut projected = vec![0.0; batch * 2 * inner];
        self.in_proj.forward(pool, &mut projected, scratch, x);

        // The convolution, each sequence's rows in order.
        let mut channels = vec![0.0; batch * inner];
        let mut r = 0;
        while r < batch {
            let key = rows[r].slots[0];
            let group = rows[r..]
                .iter()
                .take_while(|row| row.slots[0] == key)
                .count();
            let sequence = states.sequences.get_mut(&key).expect("readied by begin");
            let state = sequence.layers.entry(layer).or_insert_with(|| LayerState {
                conv: vec![0.0; (conv - 1) * inner],
                ssm: vec![0.0; inner * n],
            });
            for t in r..r + group {
                let input = &projected[t * 2 * inner..t * 2 * inner + inner];
                let to = &mut channels[t * inner..(t + 1) * inner];
                for c in 0..inner {
                    let w = &self.conv_weight[c * conv..(c + 1) * conv];
                    let mut sum = self.conv_bias[c];
                    for k in 0..conv - 1 {
                        sum += w[k] * state.conv[k * inner + c];
                    }
                    sum += w[conv - 1] * input[c];
                    to[c] = silu(sum);
                }
                // The window moves on by one token.
                state.conv.copy_within(inner.., 0);
                let last = (conv - 2) * inner;
                state.conv[last..last + inner].copy_from_slice(input);
            }
            r += group;
        }

        // Each row's time step, B and C.
        let width = dt_rank + 2 * n;
        let mut dbc = vec![0.0; batch * width];
        self.x_proj.forward(pool, &mut dbc, scratch, &channels);
        let mut low = vec![0.0; batch * dt_rank];
        let (mut b, mut c) = (vec![0.0; batch * n], vec![0.0; batch * n]);
        for t in 0..batch {
            let row = &dbc[t * width..(t + 1) * width];
            low[t * dt_rank..(t + 1) * dt_rank].copy_from_slice(&row[..dt_rank]);
            b[t * n..(t + 1) * n].copy_from_slice(&row[dt_rank..dt_rank + n]);
            c[t * n..(t + 1) * n].copy_from_slice(&row[dt_rank + n..]);
        }
        let (mut low_normed, mut b_normed, mut c_normed) =
            (vec![0.0; low.len()], vec![0.0; b.len()], vec![0.0; c.len()]);
        rmsnorm(pool, &mut low_normed, &low, &self.dt_norm, eps);
        rmsnorm(pool, &mut b_normed, &b, &self.b_norm, eps);
        rmsnorm(pool, &mut c_normed, &c, &self.c_norm, eps);
        let mut dt = vec![0.0; batch * inner];
        self.dt_proj.forward(pool, &mut dt, scratch, &low_normed);

        // The scan, each sequence's rows in order.
        let mut y = vec![0.0; batch * inner];
        let mut r = 0;
        while r < batch {
            let key = rows[r].slots[0];
            let group = rows[r..]
                .iter()
                .take_while(|row| row.slots[0] == key)
                .count();
            let sequence = states.sequences.get_mut(&key).expect("readied by begin");
            let state = sequence.layers.get_mut(&layer).expect("made above");
            for t in r..r + group {
                let (bt, ct) = (&b_normed[t * n..(t + 1) * n], &c_normed[t * n..(t + 1) * n]);
                let gate = &projected[t * 2 * inner + inner..(t + 1) * 2 * inner];
                for ch in 0..inner {
                    let step = softplus(dt[t * inner + ch]);
                    let input = channels[t * inner + ch];
                    let h = &mut state.ssm[ch * n..(ch + 1) * n];
                    let a = &self.a[ch * n..(ch + 1) * n];
                    let mut sum = 0.0;
                    for k in 0..n {
                        h[k] = (step * a[k]).exp() * h[k] + step * bt[k] * input;
                        sum += h[k] * ct[k];
                    }
                    y[t * inner + ch] = (sum + self.d[ch] * input) * silu(gate[ch]);
                }
            }
            r += group;
        }
        self.out_proj.forward(pool, out, scratch, &y);
    }
}
