//! The Qwen VL models' vision encoders on NVIDIA GPUs: the same steps as on the CPU
//! ([`crate::vision::VisionEncoder`]), with the language model's matrix, norm and RoPE kernels.
//! Attention has its own kernel (`vision_attention`), since the language model's keep a score per
//! key (too much for a whole image) or read keys in pages of 16 (which windows don't fill).

use super::api::{Arg, Gpu, Pointer};
use super::{
    CudaBackend, Matrix, PADDING_ROWS, Precision, SWIGLU_COLUMNS, TILE, input_buffer,
    launch_matmul, to_tiles,
};
use crate::config::{VisionConfig, VisionKind};
use crate::safetensors::SafeTensors;
use crate::vision::{
    EPS, Layout, Patches, internvit_positions, layout, position_embeddings, reorder, unorder,
};
use anyhow::{Context, Result, ensure};

/// The largest head `vision_attention` takes.
const VISION_HEAD: usize = 128;

/// A norm's weights: RMS (no bias) or LayerNorm, and its epsilon.
#[derive(Clone, Copy)]
struct Norm {
    weight: Pointer,
    bias: Option<Pointer>,
    eps: f32,
}

enum Mlp {
    /// The gate and up projections, stacked, each padded with zero rows to a multiple of 16, as
    /// `down` is with zero columns.
    Gated { gate_up: Matrix, down: Matrix },
    /// `fc2(act(fc1(x)))`; `activation` as `vision_activation` takes it.
    Plain {
        fc1: Matrix,
        fc2: Matrix,
        activation: usize,
    },
}

struct Block {
    norm1: Norm,
    qkv: Matrix,
    proj: Matrix,
    norm2: Norm,
    mlp: Mlp,
}

/// A merger: a norm over each patch (or over each block of patches, for DeepStack's and
/// InternVL's projector), then `fc2(gelu(fc1(x)))`, `fc1` being `mid` wide.
struct Merger {
    norm: Norm,
    whole_block: bool,
    fc1: Matrix,
    fc2: Matrix,
    mid: usize,
}

/// The vision encoder's weights on the GPU.
pub(super) struct VisionTower {
    config: VisionConfig,
    /// The MLP's width, padded to a multiple of 16.
    inner: usize,
    patch_embed: Matrix,
    /// Qwen3-VL's learned position embeddings, kept on the CPU, which resamples them to each
    /// image's grid.
    pos_embed: Option<Vec<f32>>,
    /// InternViT's class token, on the CPU, which adds its position embedding.
    cls: Option<Vec<f32>>,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<Merger>,
}

/// What loading needs.
struct Loader<'a> {
    gpu: &'a Gpu,
    st: &'a SafeTensors,
    precision: Precision,
    num_params: &'a mut usize,
}

impl VisionTower {
    pub(super) fn load(
        gpu: &Gpu,
        st: &SafeTensors,
        precision: Precision,
        num_params: &mut usize,
        c: &VisionConfig,
    ) -> Result<Self> {
        let d = c.hidden_size;
        let head_dim = d / c.num_heads;
        let (patch_len, merged) = (c.patch_len(), d * c.spatial_merge_size.pow(2));
        ensure!(
            head_dim <= VISION_HEAD
                && head_dim.is_multiple_of(2)
                && [d, merged, c.out_hidden_size]
                    .iter()
                    .all(|size| size.is_multiple_of(TILE)),
            "the CUDA kernels need the vision encoder's sizes in multiples of 16"
        );
        let inner = c.intermediate_size.next_multiple_of(TILE);
        let mut l = Loader {
            gpu,
            st,
            precision,
            num_params,
        };
        if c.kind == VisionKind::InternVit {
            return Self::load_internvit(&mut l, c, inner);
        }
        let layer = c.layer_norms();
        let names = c.names();
        let mut blocks = Vec::with_capacity(c.depth);
        for i in 0..c.depth {
            let p = format!("visual.blocks.{i}");
            let mlp = |k: usize| format!("{p}.mlp.{}", names.mlp[k]);
            blocks.push(Block {
                norm1: l.norm(&format!("{p}.norm1"), d, layer)?,
                qkv: l.padded(&[format!("{p}.attn.qkv")], [3 * d, d], [3 * d, d])?,
                proj: l.padded(&[format!("{p}.attn.proj")], [d, d], [d, d])?,
                norm2: l.norm(&format!("{p}.norm2"), d, layer)?,
                mlp: match c.kind {
                    VisionKind::Qwen25 => Mlp::Gated {
                        gate_up: l.padded(
                            &[mlp(0), mlp(1)],
                            [c.intermediate_size, d],
                            [inner, d],
                        )?,
                        down: l.padded(&[mlp(2)], [d, c.intermediate_size], [d, inner])?,
                    },
                    kind => Mlp::Plain {
                        fc1: l.padded(&[mlp(0)], [c.intermediate_size, d], [inner, d])?,
                        fc2: l.padded(&[mlp(1)], [d, c.intermediate_size], [d, inner])?,
                        activation: match kind {
                            VisionKind::Qwen2 => 1,
                            _ => 2,
                        },
                    },
                },
            });
        }
        let mut merger = |[norm, fc1, fc2]: [String; 3], whole_block: bool| -> Result<Merger> {
            Ok(Merger {
                norm: l.norm(&norm, if whole_block { merged } else { d }, layer)?,
                whole_block,
                fc1: l.padded(&[fc1], [merged, merged], [merged, merged])?,
                fc2: l.padded(
                    &[fc2],
                    [c.out_hidden_size, merged],
                    [c.out_hidden_size, merged],
                )?,
                mid: merged,
            })
        };
        let main = merger(names.merger.map(|n| format!("visual.{n}")), false)?;
        let deepstack = (0..c.deepstack_visual_indexes.len())
            .map(|j| {
                let p = format!("visual.deepstack_merger_list.{j}");
                merger(
                    [
                        format!("{p}.norm"),
                        format!("{p}.linear_fc1"),
                        format!("{p}.linear_fc2"),
                    ],
                    true,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let pos_embed = match c.num_position_embeddings {
            0 => None,
            count => {
                *l.num_params += count * d;
                Some(st.load("visual.pos_embed.weight", &[count, d])?)
            }
        };
        Ok(Self {
            config: c.clone(),
            inner,
            // A convolution with as many weights as a patch has values.
            patch_embed: l.padded(
                &["visual.patch_embed.proj".to_string()],
                [d, patch_len],
                [d, patch_len],
            )?,
            pos_embed,
            cls: None,
            blocks,
            merger: main,
            deepstack,
        })
    }

    /// InternVL's InternViT and projector (see [`VisionKind::InternVit`]), its layer scales
    /// folded into the matrices before them.
    fn load_internvit(l: &mut Loader, c: &VisionConfig, inner: usize) -> Result<Self> {
        let (d, patch_len) = (c.hidden_size, c.patch_len());
        let merged = d * c.spatial_merge_size.pow(2);
        let out = c.out_hidden_size;
        let st = l.st;
        let e = "vision_tower.embeddings";
        let mut blocks = Vec::with_capacity(c.depth);
        for i in 0..c.depth {
            let p = format!("vision_tower.encoder.layer.{i}");
            let attn = |n: &str| format!("{p}.attention.{n}");
            let scale_1 = st.load(&format!("{p}.lambda_1"), &[d])?;
            let scale_2 = st.load(&format!("{p}.lambda_2"), &[d])?;
            blocks.push(Block {
                norm1: l.norm_eps(&format!("{p}.layernorm_before"), d, true, c.norm_eps)?,
                qkv: l.padded(
                    &[attn("q_proj"), attn("k_proj"), attn("v_proj")],
                    [d, d],
                    [d, d],
                )?,
                proj: l.scaled(&[attn("projection_layer")], [d, d], [d, d], Some(&scale_1))?,
                norm2: l.norm_eps(&format!("{p}.layernorm_after"), d, true, c.norm_eps)?,
                mlp: Mlp::Plain {
                    fc1: l.padded(
                        &[format!("{p}.mlp.fc1")],
                        [c.intermediate_size, d],
                        [inner, d],
                    )?,
                    fc2: l.scaled(
                        &[format!("{p}.mlp.fc2")],
                        [d, c.intermediate_size],
                        [d, inner],
                        Some(&scale_2),
                    )?,
                    activation: 0,
                },
            });
        }
        let [norm, fc1, fc2] = c.names().merger;
        let positions = st
            .shape(&format!("{e}.position_embeddings"))
            .context("InternViT has no position embeddings")?
            .iter()
            .product::<usize>()
            / d;
        *l.num_params += (positions + 1) * d;
        Ok(Self {
            config: c.clone(),
            inner,
            patch_embed: l.padded(
                &[format!("{e}.patch_embeddings.projection")],
                [d, patch_len],
                [d, patch_len],
            )?,
            pos_embed: Some(st.load(&format!("{e}.position_embeddings"), &[1, positions, d])?),
            cls: Some(st.load(&format!("{e}.cls_token"), &[1, 1, d])?),
            blocks,
            // nn.LayerNorm's default epsilon.
            merger: Merger {
                norm: l.norm_eps(norm, merged, true, 1e-5)?,
                whole_block: true,
                fc1: l.padded(&[fc1.to_string()], [out, merged], [out, merged])?,
                fc2: l.padded(&[fc2.to_string()], [out, out], [out, out])?,
                mid: out,
            },
            deepstack: Vec::new(),
        })
    }
}

impl Loader<'_> {
    /// A norm's weight, and its bias if it's a LayerNorm.
    fn norm(&mut self, name: &str, len: usize, layer: bool) -> Result<Norm> {
        self.norm_eps(name, len, layer, EPS)
    }

    fn norm_eps(&mut self, name: &str, len: usize, layer: bool, eps: f32) -> Result<Norm> {
        Ok(Norm {
            weight: self.vector(&format!("{name}.weight"), len)?,
            bias: match layer {
                true => Some(self.vector(&format!("{name}.bias"), len)?),
                false => None,
            },
            eps,
        })
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Pointer> {
        let values = self.st.load(name, &[len])?;
        *self.num_params += len;
        let device = self.gpu.alloc(len)?;
        self.gpu.write_now(device, &values)?;
        Ok(device)
    }

    /// Matrices of `[rows, cols]` (whatever shape they're stored in), each laid out in
    /// `[padded_rows, padded_cols]` with zeros around it, stacked, and their biases if any.
    fn padded(&mut self, parts: &[String], size: [usize; 2], padded: [usize; 2]) -> Result<Matrix> {
        self.scaled(parts, size, padded, None)
    }

    /// `padded`, with each row (and its bias) multiplied by `scale`'s value for it, if given.
    fn scaled(
        &mut self,
        parts: &[String],
        [rows, cols]: [usize; 2],
        [padded_rows, padded_cols]: [usize; 2],
        scale: Option<&[f32]>,
    ) -> Result<Matrix> {
        let total = parts.len() * padded_rows;
        let mut f32_values = Vec::new();
        let mut bf16_values = Vec::new();
        match self.precision {
            Precision::F32 => f32_values.resize(total * padded_cols, 0.0f32),
            Precision::Bf16 => bf16_values.resize(total * padded_cols, 0u16),
        }
        let mut bias: Option<Vec<f32>> = None;
        for (i, part) in parts.iter().enumerate() {
            let name = format!("{part}.weight");
            let shape = self
                .st
                .shape(&name)
                .context("a vision weight is missing")?
                .to_vec();
            ensure!(
                shape.iter().product::<usize>() == rows * cols,
                "{name} has {shape:?} weights, not {rows} x {cols}"
            );
            let first = i * padded_rows * padded_cols;
            let scaled = |mut values: Vec<f32>, scale: &[f32]| {
                for (r, row) in values.chunks_mut(cols).enumerate() {
                    row.iter_mut().for_each(|v| *v *= scale[r]);
                }
                values
            };
            match (self.precision, scale) {
                (Precision::F32, Some(scale)) => place(
                    &mut f32_values,
                    &scaled(self.st.load(&name, &shape)?, scale),
                    first,
                    cols,
                    padded_cols,
                ),
                (Precision::Bf16, Some(scale)) => place(
                    &mut bf16_values,
                    &(scaled(self.st.load(&name, &shape)?, scale).iter())
                        .map(|&v| crate::safetensors::f32_to_bf16(v))
                        .collect::<Vec<_>>(),
                    first,
                    cols,
                    padded_cols,
                ),
                (Precision::F32, None) => place(
                    &mut f32_values,
                    &self.st.load(&name, &shape)?,
                    first,
                    cols,
                    padded_cols,
                ),
                (Precision::Bf16, None) => place(
                    &mut bf16_values,
                    &self.st.load_bf16(&name, &shape)?,
                    first,
                    cols,
                    padded_cols,
                ),
            }
            *self.num_params += rows * cols;
            let bias_name = format!("{part}.bias");
            if self.st.contains(&bias_name) {
                let mut values = self.st.load(&bias_name, &[rows])?;
                if let Some(scale) = scale {
                    values.iter_mut().zip(scale).for_each(|(v, s)| *v *= s);
                }
                *self.num_params += rows;
                bias.get_or_insert_with(|| vec![0.0; total])[i * padded_rows..][..rows]
                    .copy_from_slice(&values);
            }
        }
        let gpu = self.gpu;
        let data = match self.precision {
            Precision::F32 => {
                let data = gpu.alloc(total * padded_cols)?;
                gpu.write_now(data, &f32_values)?;
                data
            }
            Precision::Bf16 => {
                let tiles = to_tiles(&bf16_values, total, padded_cols);
                let data = gpu.alloc(tiles.len().div_ceil(2))?;
                gpu.write_now(data, &tiles)?;
                data
            }
        };
        let bias = match bias {
            Some(values) => {
                let device = gpu.alloc(total)?;
                gpu.write_now(device, &values)?;
                device
            }
            None => Pointer::NULL,
        };
        Ok(Matrix {
            data,
            rows: total,
            cols: padded_cols,
            bias,
            scratch: Pointer::NULL,
            parts: Pointer::NULL,
            scales: Pointer::NULL,
            fp8: false,
            zeros: Pointer::NULL,
        })
    }
}

/// Copy `values`' rows (`cols` long) into `to` from `first` on, `padded_cols` apart.
fn place<T: Copy>(to: &mut [T], values: &[T], first: usize, cols: usize, padded_cols: usize) {
    for (r, row) in values.chunks(cols).enumerate() {
        to[first + r * padded_cols..][..cols].copy_from_slice(row);
    }
}

/// GPU memory for one image, freed when dropped (after waiting for the GPU to be done with it).
struct Buffers<'a> {
    gpu: &'a Gpu,
    pointers: Vec<Pointer>,
}

impl Buffers<'_> {
    fn keep(&mut self, pointer: Pointer) -> Pointer {
        self.pointers.push(pointer);
        pointer
    }

    fn floats(&mut self, count: usize) -> Result<Pointer> {
        let pointer = self.gpu.alloc(count)?;
        Ok(self.keep(pointer))
    }

    fn upload<T: Copy>(&mut self, values: &[T]) -> Result<Pointer> {
        let pointer = self.floats(values.len())?;
        self.gpu.write_now(pointer, values)?;
        Ok(pointer)
    }

    /// A matrix input in the precision's layout.
    fn input(&mut self, precision: Precision, rows: usize, cols: usize) -> Result<Pointer> {
        let pointer = input_buffer(self.gpu, precision, rows, cols)?;
        Ok(self.keep(pointer))
    }
}

impl Drop for Buffers<'_> {
    fn drop(&mut self) {
        let _ = self.gpu.wait();
        for &pointer in &self.pointers {
            let _ = self.gpu.free(pointer);
        }
    }
}

impl CudaBackend {
    /// An image's tokens for the language model, as the CPU's encoder gives them.
    pub(super) fn encode_image_on_gpu(&mut self, patches: &Patches) -> Result<Vec<f32>> {
        // Another backend (a draft model's) may have made its own context current.
        self.lora.attach_for_step(&self.gpu)?;
        let tower = self
            .vision
            .as_ref()
            .context("this model has no vision encoder")?;
        let (gpu, k, precision) = (&self.gpu, &self.kernels, self.precision);
        let c = &tower.config;
        let (d, heads, inner) = (c.hidden_size, c.num_heads, tower.inner);
        let head_dim = d / heads;
        let unit = c.spatial_merge_size.pow(2);
        let (patch_len, merged, out_dim) = (c.patch_len(), d * unit, c.out_hidden_size);
        // InternViT looks at each tile of a picture on its own.
        let [tiles, grid_h, grid_w] = patches.grid;
        if tower.cls.is_some() && tiles > 1 {
            let len = patches.values.len() / tiles;
            let mut out = Vec::new();
            for values in patches.values.chunks(len) {
                let tile = Patches::new(values.to_vec(), [1, grid_h, grid_w]);
                out.extend(self.encode_image_on_gpu(&tile)?);
            }
            return Ok(out);
        }
        let Layout {
            order,
            windows,
            frames,
            input,
            cos,
            sin,
        } = layout(c, patches)?;
        let n = input.len() / patch_len;
        let tokens = n / unit;
        // InternViT's class token goes first, and with it every row is one further on.
        let first = tower.cls.is_some() as usize;
        let m = n + first;
        // The matrix kernels can touch rows past the last.
        let rows = m + PADDING_ROWS;

        let mut b = Buffers {
            gpu,
            pointers: Vec::new(),
        };
        // Room for the padding rows too.
        let x_in = b.floats(rows * patch_len)?;
        gpu.zero(x_in, rows * patch_len)?;
        gpu.write_now(x_in, &input)?;
        let in_tiles = match precision {
            Precision::Bf16 => {
                let tiles = b.input(precision, rows, patch_len)?;
                gpu.launch(
                    k.tiles_bf16,
                    [n, 1],
                    &[
                        Arg::Ptr(x_in),
                        Arg::Int(patch_len),
                        Arg::Ptr(tiles),
                        Arg::Int(patch_len.div_ceil(TILE)),
                    ],
                )?;
                tiles
            }
            Precision::F32 => x_in,
        };
        let x = b.floats(rows * d)?;
        let xb = b.input(precision, rows, d)?;
        let qkv = b.floats(rows * 3 * d)?;
        let (keys, values, attended) = (b.floats(m * d)?, b.floats(m * d)?, b.floats(m * d)?);
        let gate_up = b.floats(rows * 2 * inner)?;
        let gated = b.input(precision, rows, inner)?;
        // InternViT has no RoPE: turning by nothing leaves its queries and keys as they are.
        let (cos, sin) = match first {
            0 => (b.upload(&cos)?, b.upload(&sin)?),
            _ => (
                b.upload(&vec![1.0f32; m * head_dim / 2])?,
                b.upload(&vec![0.0f32; m * head_dim / 2])?,
            ),
        };
        // The patches are their own KV slots. Each sees its window's, or its frame's (with
        // InternViT, every row).
        let slots = b.upload(&(0..m as i32).collect::<Vec<_>>())?;
        let mut segments = |starts: &[usize]| -> Result<(Pointer, Pointer)> {
            let (mut first, mut len) = (vec![0i32; m], vec![0i32; m]);
            for w in starts.windows(2) {
                first[w[0]..w[1]].fill(w[0] as i32);
                len[w[0]..w[1]].fill((w[1] - w[0]) as i32);
            }
            Ok((b.upload(&first)?, b.upload(&len)?))
        };
        let windowed = segments(&windows)?;
        let whole = match first {
            0 => segments(&frames)?,
            _ => segments(&[0, m])?,
        };
        let token_rows = tokens + PADDING_ROWS;
        // `[n, d]` row-major is `[tokens, merged]`.
        let normed = b.floats(token_rows * merged)?;
        let m_input = match precision {
            Precision::Bf16 => b.input(precision, token_rows, merged)?,
            Precision::F32 => normed,
        };
        let hidden = b.floats(token_rows * merged.max(tower.merger.mid))?;
        let outs = (0..1 + tower.deepstack.len())
            .map(|_| b.floats(token_rows * out_dim))
            .collect::<Result<Vec<_>>>()?;

        let matmul = |w: &Matrix, input: Pointer, batch: usize, output: Pointer, add: bool| {
            launch_matmul(gpu, k, precision, w, input, batch, output, add)
        };
        // Normalize `count` rows of `dim` from `from` into `to`, in the tile layout if `tiles`.
        let norm_rows =
            |norm: Norm, from: Pointer, to: Pointer, count: usize, dim: usize, tiles: bool| {
                let chunks = if tiles { dim / TILE } else { 0 };
                match (norm.bias, tiles) {
                    (Some(bias), _) => gpu.launch(
                        k.layer_norm,
                        [count, 1],
                        &[
                            Arg::Ptr(from),
                            Arg::Ptr(to),
                            Arg::Ptr(norm.weight),
                            Arg::Ptr(bias),
                            Arg::Int(dim),
                            Arg::Float(norm.eps),
                            Arg::Int(chunks),
                        ],
                    ),
                    (None, true) => gpu.launch(
                        k.rmsnorm_bf16,
                        [count, 1],
                        &[
                            Arg::Ptr(from),
                            Arg::Ptr(to),
                            Arg::Ptr(norm.weight),
                            Arg::Int(dim),
                            Arg::Float(norm.eps),
                            Arg::Ptr(Pointer::NULL),
                            Arg::Int(chunks),
                            Arg::Int(dim),
                        ],
                    ),
                    (None, false) => gpu.launch(
                        k.rmsnorm,
                        [count, 1],
                        &[
                            Arg::Ptr(from),
                            Arg::Ptr(to),
                            Arg::Ptr(norm.weight),
                            Arg::Int(dim),
                            Arg::Float(norm.eps),
                            Arg::Ptr(Pointer::NULL),
                        ],
                    ),
                }
            };
        let norm = |weights: Norm| norm_rows(weights, x, xb, m, d, precision == Precision::Bf16);
        // The patches' rows, after any class token.
        let patches_x = x.offset(first * d);
        // 32-bit values into the tile layout, for the next 16-bit matrix.
        let tiles = |from: Pointer, count: usize, cols: usize, to: Pointer| {
            gpu.launch(
                k.tiles_bf16,
                [count, 1],
                &[
                    Arg::Ptr(from),
                    Arg::Int(cols),
                    Arg::Ptr(to),
                    Arg::Int(cols / TILE),
                ],
            )
        };
        let activate = |values: Pointer, count: usize, kind: usize| match kind {
            0 => gpu.launch_blocks(
                k.gelu_erf,
                [count.div_ceil(256), 1],
                256,
                &[Arg::Ptr(values), Arg::Int(count)],
            ),
            _ => gpu.launch_blocks(
                k.vision_activation,
                [count.div_ceil(256), 1],
                256,
                &[Arg::Ptr(values), Arg::Int(count), Arg::Int(kind)],
            ),
        };
        // Each block of patches becomes one token: normalized row-major in both precisions,
        // since `[n, d]` only reads as `[tokens, merged]` that way.
        let merge = |merger: &Merger, out: Pointer| -> Result<()> {
            match merger.whole_block {
                true => norm_rows(merger.norm, patches_x, normed, tokens, merged, false)?,
                false => norm_rows(merger.norm, patches_x, normed, n, d, false)?,
            }
            if precision == Precision::Bf16 {
                tiles(normed, tokens, merged, m_input)?;
            }
            let mid = merger.mid;
            matmul(&merger.fc1, m_input, tokens, hidden, false)?;
            activate(hidden, tokens * mid, 0)?;
            let fc2_input = match precision {
                Precision::Bf16 => {
                    tiles(hidden, tokens, mid, m_input)?;
                    m_input
                }
                Precision::F32 => hidden,
            };
            matmul(&merger.fc2, fc2_input, tokens, out, false)
        };

        // Qwen3-VL's position embeddings go in first, for the patch embedding to add to.
        // (InternViT's too, and its class token with its own, before the patches.)
        let embed_into = match (&tower.pos_embed, &tower.cls) {
            (Some(table), Some(cls)) => {
                let mut added = internvit_positions(table, d, patches.grid, c.spatial_merge_size)?;
                added[..d].iter_mut().zip(cls).for_each(|(a, c)| *a += c);
                gpu.write_now(x, &added)?;
                true
            }
            (Some(table), None) => {
                let added = position_embeddings(table, d, patches.grid, c.spatial_merge_size);
                gpu.write_now(x, &reorder(&order, &added, unit * d))?;
                true
            }
            _ => false,
        };
        matmul(&tower.patch_embed, in_tiles, n, patches_x, embed_into)?;
        for (l, block) in tower.blocks.iter().enumerate() {
            let (starts, lens) = match c.windowed(l) {
                true => windowed,
                false => whole,
            };
            norm(block.norm1)?;
            matmul(&block.qkv, xb, m, qkv, false)?;
            gpu.launch(
                k.rope_store,
                [m, 1],
                &[
                    Arg::Ptr(qkv),
                    Arg::Int(3 * d),
                    Arg::Ptr(cos),
                    Arg::Ptr(sin),
                    Arg::Int(heads),
                    Arg::Int(heads),
                    Arg::Int(head_dim),
                    Arg::Ptr(slots),
                    Arg::Ptr(keys),
                    Arg::Ptr(values),
                ],
            )?;
            gpu.launch(
                k.vision_attention,
                [m, heads],
                &[
                    Arg::Ptr(qkv),
                    Arg::Int(3 * d),
                    Arg::Ptr(keys),
                    Arg::Ptr(values),
                    Arg::Int(d),
                    Arg::Int(head_dim),
                    Arg::Ptr(starts),
                    Arg::Ptr(lens),
                    Arg::Float(1.0 / (head_dim as f32).sqrt()),
                    Arg::Ptr(attended),
                ],
            )?;
            match precision {
                Precision::Bf16 => {
                    tiles(attended, m, d, xb)?;
                    matmul(&block.proj, xb, m, x, true)?;
                }
                Precision::F32 => matmul(&block.proj, attended, m, x, true)?,
            }
            norm(block.norm2)?;
            match &block.mlp {
                Mlp::Gated { gate_up: w, down } => {
                    matmul(w, xb, m, gate_up, false)?;
                    match precision {
                        Precision::Bf16 => gpu.launch(
                            k.swiglu_bf16,
                            [m, inner.div_ceil(SWIGLU_COLUMNS)],
                            &[
                                Arg::Ptr(gate_up),
                                Arg::Ptr(gated),
                                Arg::Int(inner),
                                Arg::Int(inner / TILE),
                            ],
                        )?,
                        Precision::F32 => gpu.launch(
                            k.swiglu,
                            [m, 1],
                            &[Arg::Ptr(gate_up), Arg::Ptr(gated), Arg::Int(inner)],
                        )?,
                    }
                    matmul(down, gated, m, x, true)?;
                }
                Mlp::Plain {
                    fc1,
                    fc2,
                    activation,
                } => {
                    // `gate_up` has room for the first matrix's output, `[n, inner]`.
                    matmul(fc1, xb, m, gate_up, false)?;
                    activate(gate_up, m * inner, *activation)?;
                    let input = match precision {
                        Precision::Bf16 => {
                            tiles(gate_up, m, inner, gated)?;
                            gated
                        }
                        Precision::F32 => gate_up,
                    };
                    matmul(fc2, input, m, x, true)?;
                }
            }
            if let Some(j) = c.deepstack_visual_indexes.iter().position(|&i| i == l) {
                merge(&tower.deepstack[j], outs[1 + j])?;
            }
        }
        merge(&tower.merger, outs[0])?;
        let mut host = vec![vec![0.0f32; tokens * out_dim]; outs.len()];
        for (out, values) in outs.iter().zip(&mut host) {
            gpu.read(*out, values)?;
        }
        gpu.wait()?;
        drop(b);
        let mut joined = Vec::with_capacity(tokens * out_dim * host.len());
        for t in 0..tokens {
            for values in &host {
                joined.extend_from_slice(&values[t * out_dim..(t + 1) * out_dim]);
            }
        }
        Ok(unorder(&order, &joined))
    }
}
