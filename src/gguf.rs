//! GGUF checkpoints (llama.cpp's format), read by unpacking them: [`unpack`] writes a model
//! directory next to the file (`model.gguf.tinyllm/`: `config.json`, `tokenizer.json`,
//! `tokenizer_config.json`, `generation_config.json` and `model.safetensors`, with the names
//! Hugging Face uses), once, and everything else loads that as it loads any other.
//!
//! Quantized weights are multiplied out into 32-bit numbers, which hold them exactly but take
//! their full size, on disk and in memory; 16-bit ones stay 16-bit. Covered: Llama-style dense
//! models (`llama`, `qwen2`, `qwen3` architectures) with byte-level BPE tokenizers (`gpt2`), and
//! the tensor types F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.

use crate::safetensors::{bf16_to_f32, f16_to_f32};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Whether `path` is a GGUF file (by its name).
pub fn is_gguf(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// A metadata value.
#[derive(Debug, Clone)]
enum Meta {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    List(Vec<Meta>),
}

impl Meta {
    fn int(&self) -> Option<i64> {
        match self {
            Meta::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn float(&self) -> Option<f64> {
        match self {
            Meta::Float(v) => Some(*v),
            Meta::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Meta::Text(v) => Some(v),
            _ => None,
        }
    }

    fn list(&self) -> &[Meta] {
        match self {
            Meta::List(v) => v,
            _ => &[],
        }
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len());
        let end = end.context("the GGUF file ends early")?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn value(&mut self, kind: u32) -> Result<Meta> {
        Ok(match kind {
            0 => Meta::Int(self.take(1)?[0] as i64),
            1 => Meta::Int(self.take(1)?[0] as i8 as i64),
            2 => Meta::Int(u16::from_le_bytes(self.take(2)?.try_into().expect("2")) as i64),
            3 => Meta::Int(i16::from_le_bytes(self.take(2)?.try_into().expect("2")) as i64),
            4 => Meta::Int(self.u32()? as i64),
            5 => Meta::Int(self.u32()? as i32 as i64),
            6 => Meta::Float(f32::from_bits(self.u32()?) as f64),
            7 => Meta::Bool(self.take(1)?[0] != 0),
            8 => Meta::Text(self.string()?),
            9 => {
                let (kind, count) = (self.u32()?, self.u64()? as usize);
                let mut items = Vec::with_capacity(count.min(1 << 24));
                for _ in 0..count {
                    items.push(self.value(kind)?);
                }
                Meta::List(items)
            }
            10 => Meta::Int(self.u64()? as i64),
            11 => Meta::Int(self.u64()? as i64),
            12 => Meta::Float(f64::from_bits(self.u64()?)),
            other => bail!("a GGUF value of unknown type {other}"),
        })
    }
}

/// A tensor's place in the file.
struct TensorInfo {
    name: String,
    /// As PyTorch has them: GGUF lists them the other way round.
    shape: Vec<usize>,
    kind: u32,
    offset: usize,
}

/// A tensor type's name, and for the quantized ones the values and bytes of a block.
fn tensor_type(kind: u32) -> Result<(&'static str, usize, usize)> {
    Ok(match kind {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        30 => ("BF16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        other => bail!("GGUF tensors of type {other} aren't supported"),
    })
}

fn half(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// The scale and minimum of sub-block `j` of a Q4_K or Q5_K block, 6 bits each, from its 12
/// bytes of them.
fn scale_min(j: usize, q: &[u8]) -> (f32, f32) {
    let (scale, min) = match j < 4 {
        true => (q[j] & 63, q[j + 4] & 63),
        false => (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        ),
    };
    (scale as f32, min as f32)
}

/// One block of a quantized tensor as 32-bit values, as llama.cpp's `dequantize_row_*` give
/// them. `out` is a block long.
fn dequantize_block(kind: u32, b: &[u8], out: &mut [f32]) {
    match kind {
        // Q4_0: a scale, then 32 values of 4 bits, offset by 8.
        2 => {
            let d = half(b);
            for i in 0..16 {
                out[i] = ((b[2 + i] & 0xF) as i32 - 8) as f32 * d;
                out[i + 16] = ((b[2 + i] >> 4) as i32 - 8) as f32 * d;
            }
        }
        // Q4_1: a scale and a minimum.
        3 => {
            let (d, m) = (half(b), half(&b[2..]));
            for i in 0..16 {
                out[i] = (b[4 + i] & 0xF) as f32 * d + m;
                out[i + 16] = (b[4 + i] >> 4) as f32 * d + m;
            }
        }
        // Q5_0 and Q5_1: the fifth bits come first, 32 of them.
        6 | 7 => {
            let offset = kind == 7;
            let d = half(b);
            let m = if offset { half(&b[2..]) } else { 0.0 };
            let at = if offset { 4 } else { 2 };
            let high = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            let qs = &b[at + 4..];
            for i in 0..16 {
                let low = (qs[i] & 0xF) as u32 | (((high >> i) & 1) << 4);
                let up = (qs[i] >> 4) as u32 | (((high >> (i + 16)) & 1) << 4);
                match offset {
                    true => {
                        out[i] = low as f32 * d + m;
                        out[i + 16] = up as f32 * d + m;
                    }
                    false => {
                        out[i] = (low as i32 - 16) as f32 * d;
                        out[i + 16] = (up as i32 - 16) as f32 * d;
                    }
                }
            }
        }
        // Q8_0: a scale and 32 bytes.
        8 => {
            let d = half(b);
            for i in 0..32 {
                out[i] = (b[2 + i] as i8) as f32 * d;
            }
        }
        // Q2_K: 16 sub-blocks of 16 values of 2 bits, each with a 4-bit scale and minimum.
        10 => {
            let (scales, qs) = (&b[..16], &b[16..80]);
            let (d, dmin) = (half(&b[80..]), half(&b[82..]));
            let mut is = 0;
            for (n, q) in qs.chunks_exact(32).enumerate() {
                for j in 0..4 {
                    for part in 0..2 {
                        let sc = scales[is];
                        is += 1;
                        let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                        for l in 0..16 {
                            let value = (q[l + 16 * part] >> (2 * j)) & 3;
                            out[n * 128 + j * 32 + part * 16 + l] = dl * value as f32 - ml;
                        }
                    }
                }
            }
        }
        // Q3_K: 2 bits and a sign-like third bit a value, with 6-bit scales packed in 12 bytes.
        11 => {
            let (hmask, qs, packed) = (&b[..32], &b[32..96], &b[96..108]);
            let d_all = half(&b[108..]);
            let word = |i: usize| u32::from_le_bytes(packed[4 * i..4 * i + 4].try_into().unwrap());
            let (a0, a1, tmp) = (word(0), word(1), word(2));
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let aux = [
                (a0 & k2) | ((tmp & k1) << 4),
                (a1 & k2) | (((tmp >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
            ];
            let scale = |i: usize| (aux[i / 4] >> (8 * (i % 4))) as u8 as i8 as f32 - 32.0;
            let (mut is, mut bit) = (0, 0u32);
            for (n, q) in qs.chunks_exact(32).enumerate() {
                for j in 0..4 {
                    for part in 0..2 {
                        let dl = d_all * scale(is);
                        is += 1;
                        for l in 0..16 {
                            let at = l + 16 * part;
                            let value = ((q[at] >> (2 * j)) & 3) as i32;
                            let low = if hmask[at] & (1 << bit) != 0 { 0 } else { 4 };
                            out[n * 128 + j * 32 + part * 16 + l] = dl * (value - low) as f32;
                        }
                    }
                    bit += 1;
                }
            }
        }
        // Q4_K: 8 sub-blocks of 32 values of 4 bits, each with a 6-bit scale and minimum.
        12 => {
            let (d, dmin) = (half(b), half(&b[2..]));
            let (scales, qs) = (&b[4..16], &b[16..144]);
            for (pair, q) in qs.chunks_exact(32).enumerate() {
                let (s1, m1) = scale_min(2 * pair, scales);
                let (s2, m2) = scale_min(2 * pair + 1, scales);
                for l in 0..32 {
                    out[pair * 64 + l] = d * s1 * (q[l] & 0xF) as f32 - dmin * m1;
                    out[pair * 64 + 32 + l] = d * s2 * (q[l] >> 4) as f32 - dmin * m2;
                }
            }
        }
        // Q5_K: the same with a fifth bit from 32 more bytes.
        13 => {
            let (d, dmin) = (half(b), half(&b[2..]));
            let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
            for (pair, q) in qs.chunks_exact(32).enumerate() {
                let (s1, m1) = scale_min(2 * pair, scales);
                let (s2, m2) = scale_min(2 * pair + 1, scales);
                for l in 0..32 {
                    let high1 = if qh[l] & (1 << (2 * pair)) != 0 {
                        16
                    } else {
                        0
                    };
                    let high2 = if qh[l] & (2 << (2 * pair)) != 0 {
                        16
                    } else {
                        0
                    };
                    out[pair * 64 + l] = d * s1 * ((q[l] & 0xF) + high1) as f32 - dmin * m1;
                    out[pair * 64 + 32 + l] = d * s2 * ((q[l] >> 4) + high2) as f32 - dmin * m2;
                }
            }
        }
        // Q6_K: 16 sub-blocks of 16 values of 6 bits, each with an 8-bit scale.
        14 => {
            let (ql, qh, scales) = (&b[..128], &b[128..192], &b[192..208]);
            let d = half(&b[208..]);
            for n in 0..2 {
                let (ql, qh, sc) = (&ql[n * 64..], &qh[n * 32..], &scales[n * 8..]);
                for l in 0..32 {
                    let is = l / 16;
                    let quad = [
                        (ql[l] & 0xF) | ((qh[l] & 3) << 4),
                        (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4),
                        (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
                        (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
                    ];
                    for (part, &q) in quad.iter().enumerate() {
                        let scale = sc[is + 2 * part] as i8 as f32;
                        out[n * 128 + part * 32 + l] = d * scale * (q as i32 - 32) as f32;
                    }
                }
            }
        }
        _ => unreachable!("checked by tensor_type"),
    }
}

/// A quantized tensor's bytes as 32-bit values (`kind` as in a GGUF file: see [`tensor_type`]).
pub fn dequantize(kind: u32, bytes: &[u8]) -> Result<Vec<f32>> {
    let (name, values, size) = tensor_type(kind)?;
    ensure!(values > 1, "{name} tensors aren't quantized");
    ensure!(
        bytes.len().is_multiple_of(size),
        "a {name} tensor of {} bytes",
        bytes.len()
    );
    let mut out = vec![0.0f32; bytes.len() / size * values];
    for (block, out) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(values)) {
        dequantize_block(kind, block, out);
    }
    Ok(out)
}

/// The name Hugging Face gives the tensor llama.cpp calls `name`.
fn hugging_face_name(name: &str) -> Option<String> {
    let fixed = match name {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" => Some("model.norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        _ => None,
    };
    if let Some(fixed) = fixed {
        return Some(fixed.to_string());
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, part) = rest.split_once('.')?;
    let (part, kind) = part.rsplit_once('.')?;
    let part = match part {
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "attn_norm" => "input_layernorm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{part}.{kind}"))
}

/// The pre-tokenizer `tokenizer.json` would have for llama.cpp's `tokenizer.ggml.pre`.
fn pre_tokenizer(pre: &str) -> Value {
    let byte_level = |use_regex: bool| {
        json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                "use_regex": use_regex })
    };
    let split = |digits: &str| {
        let regex = format!(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|{digits}| \
             ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        );
        json!({ "type": "Sequence", "pretokenizers": [
            { "type": "Split", "pattern": { "Regex": regex }, "behavior": "Isolated",
              "invert": false },
            byte_level(false),
        ] })
    };
    match pre {
        // Qwen takes digits one at a time, Llama 3 up to three.
        "qwen2" => split("\\p{N}"),
        "llama-bpe" | "llama3" | "llama-v3" => split("\\p{N}{1,3}"),
        _ => byte_level(true),
    }
}

/// Unpack `file` into a model directory beside it, unless that's there already, and return the
/// directory.
pub fn unpack(file: &Path) -> Result<PathBuf> {
    let mut name = file.as_os_str().to_owned();
    name.push(".tinyllm");
    let dir = PathBuf::from(name);
    if dir.join("config.json").is_file() && dir.join("model.safetensors").is_file() {
        return Ok(dir);
    }
    let bytes = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    let mut r = Reader {
        bytes: &bytes,
        at: 0,
    };
    ensure!(
        r.take(4)? == b"GGUF",
        "{} isn't a GGUF file",
        file.display()
    );
    let version = r.u32()?;
    ensure!(
        (2..=3).contains(&version),
        "GGUF version {version} isn't supported"
    );
    let (tensor_count, meta_count) = (r.u64()? as usize, r.u64()? as usize);
    let mut meta = BTreeMap::new();
    for _ in 0..meta_count {
        let key = r.string()?;
        let kind = r.u32()?;
        meta.insert(key, r.value(kind)?);
    }
    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r.string()?;
        let dims = r.u32()? as usize;
        let mut shape = Vec::with_capacity(dims);
        for _ in 0..dims {
            shape.push(r.u64()? as usize);
        }
        shape.reverse();
        let (kind, offset) = (r.u32()?, r.u64()? as usize);
        tensors.push(TensorInfo {
            name,
            shape,
            kind,
            offset,
        });
    }
    let alignment = meta
        .get("general.alignment")
        .and_then(Meta::int)
        .unwrap_or(32) as usize;
    let data = &bytes[r.at.next_multiple_of(alignment).min(bytes.len())..];

    let arch = (meta.get("general.architecture").and_then(Meta::text))
        .context("the GGUF file doesn't say what architecture it is")?
        .to_string();
    ensure!(
        matches!(arch.as_str(), "llama" | "qwen2" | "qwen3"),
        "GGUF files of the {arch} architecture aren't supported (llama, qwen2 and qwen3 are)"
    );
    let number = |key: &str| meta.get(&format!("{arch}.{key}")).and_then(Meta::float);
    let need =
        |key: &str| number(key).with_context(|| format!("the GGUF file has no {arch}.{key}"));
    let model = meta
        .get("tokenizer.ggml.model")
        .and_then(Meta::text)
        .unwrap_or("");
    ensure!(
        model == "gpt2",
        "GGUF files with a {model:?} tokenizer aren't supported (byte-level BPE, \"gpt2\", is)"
    );
    let tokens: Vec<&str> = (meta
        .get("tokenizer.ggml.tokens")
        .map(Meta::list)
        .unwrap_or(&[]))
    .iter()
    .filter_map(Meta::text)
    .collect();
    ensure!(!tokens.is_empty(), "the GGUF file has no vocabulary");
    let token = |key: &str| {
        (meta.get(key).and_then(Meta::int)).and_then(|id| tokens.get(id as usize).copied())
    };

    std::fs::create_dir_all(&dir)?;
    // The weights, under Hugging Face's names.
    let mut header = serde_json::Map::new();
    let mut plan = Vec::new();
    let mut at = 0usize;
    for tensor in &tensors {
        let Some(name) = hugging_face_name(&tensor.name) else {
            bail!(
                "the GGUF tensor {} isn't one of a Llama-style model's",
                tensor.name
            );
        };
        let (kind, values, size) = tensor_type(tensor.kind)?;
        let count: usize = tensor.shape.iter().product();
        let stored = count / values * size;
        ensure!(
            count.is_multiple_of(values) && tensor.offset + stored <= data.len(),
            "the GGUF tensor {} runs past the end of the file",
            tensor.name
        );
        // Quantized tensors come out as 32-bit numbers; the others as they are.
        let (dtype, bytes_out) = match values {
            1 => (kind, stored),
            _ => ("F32", count * 4),
        };
        header.insert(
            name,
            json!({ "dtype": dtype, "shape": tensor.shape, "data_offsets": [at, at + bytes_out] }),
        );
        plan.push((tensor, stored));
        at += bytes_out;
    }
    let mut text = serde_json::to_vec(&Value::Object(header.clone()))?;
    text.resize(text.len().next_multiple_of(8), b' ');
    let partial = dir.join("model.safetensors.part");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&partial)?);
    out.write_all(&(text.len() as u64).to_le_bytes())?;
    out.write_all(&text)?;
    for (tensor, stored) in plan {
        let raw = &data[tensor.offset..tensor.offset + stored];
        match tensor_type(tensor.kind)?.1 {
            1 => out.write_all(raw)?,
            _ => {
                for value in dequantize(tensor.kind, raw)? {
                    out.write_all(&value.to_le_bytes())?;
                }
            }
        }
    }
    out.flush()?;
    drop(out);

    // config.json, from the file's metadata.
    let heads = need("attention.head_count")? as usize;
    let dim = need("embedding_length")? as usize;
    let (bos, eos) = (
        meta.get("tokenizer.ggml.bos_token_id").and_then(Meta::int),
        meta.get("tokenizer.ggml.eos_token_id").and_then(Meta::int),
    );
    let mut config = json!({
        "model_type": arch,
        // The embeddings' rows: a file may list fewer tokens than the model has rows for.
        "vocab_size": (tensors.iter().find(|t| t.name == "token_embd.weight"))
            .and_then(|t| t.shape.first().copied())
            .unwrap_or(tokens.len()),
        "hidden_size": dim,
        "intermediate_size": need("feed_forward_length")? as usize,
        "num_hidden_layers": need("block_count")? as usize,
        "num_attention_heads": heads,
        "num_key_value_heads": number("attention.head_count_kv").map_or(heads, |v| v as usize),
        "rms_norm_eps": number("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        "rope_theta": number("rope.freq_base").unwrap_or(10000.0),
        "max_position_embeddings": number("context_length").unwrap_or(4096.0) as usize,
        "hidden_act": "silu",
        "tie_word_embeddings": !header.contains_key("lm_head.weight"),
        "torch_dtype": "float32",
    });
    if let Some(head_dim) = number("attention.key_length") {
        config["head_dim"] = json!(head_dim as usize);
    }
    if let Some(bos) = bos {
        config["bos_token_id"] = json!(bos);
    }
    if let Some(eos) = eos {
        config["eos_token_id"] = json!(eos);
        std::fs::write(
            dir.join("generation_config.json"),
            serde_json::to_vec_pretty(&json!({ "eos_token_id": eos }))?,
        )?;
    }

    // tokenizer.json: the vocabulary and merges, and control tokens as added tokens.
    let kinds = meta
        .get("tokenizer.ggml.token_type")
        .map(Meta::list)
        .unwrap_or(&[]);
    let vocab: serde_json::Map<String, Value> = (tokens.iter().enumerate())
        .map(|(id, token)| (token.to_string(), json!(id)))
        .collect();
    let added: Vec<Value> = (tokens.iter().enumerate())
        .filter_map(|(id, token)| {
            // 3 is a control token, 4 one the user defined: both are matched whole.
            let kind = kinds.get(id).and_then(Meta::int).unwrap_or(1);
            matches!(kind, 3 | 4).then(|| {
                json!({ "id": id, "content": token, "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": false, "special": kind == 3 })
            })
        })
        .collect();
    let merges: Vec<&str> = (meta
        .get("tokenizer.ggml.merges")
        .map(Meta::list)
        .unwrap_or(&[]))
    .iter()
    .filter_map(Meta::text)
    .collect();
    let pre = meta
        .get("tokenizer.ggml.pre")
        .and_then(Meta::text)
        .unwrap_or("default");
    let add_bos = matches!(
        meta.get("tokenizer.ggml.add_bos_token"),
        Some(Meta::Bool(true))
    );
    let post = match (add_bos, bos, token("tokenizer.ggml.bos_token_id")) {
        (true, Some(id), Some(text)) => json!({
            "type": "TemplateProcessing",
            "single": [{ "SpecialToken": { "id": text, "type_id": 0 } },
                       { "Sequence": { "id": "A", "type_id": 0 } }],
            "special_tokens": { text: { "id": text, "ids": [id], "tokens": [text] } },
        }),
        _ => json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                     "use_regex": false }),
    };
    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": if pre == "qwen2" { json!({ "type": "NFC" }) } else { Value::Null },
        "pre_tokenizer": pre_tokenizer(pre),
        "post_processor": post,
        "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                     "use_regex": false },
        "model": { "type": "BPE", "unk_token": null, "fuse_unk": false, "byte_fallback": false,
                   "vocab": vocab, "merges": merges },
    });
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    let mut tokenizer_config = json!({});
    if let Some(template) = meta.get("tokenizer.chat_template").and_then(Meta::text) {
        tokenizer_config["chat_template"] = json!(template);
    }
    if let Some(text) = token("tokenizer.ggml.bos_token_id") {
        tokenizer_config["bos_token"] = json!(text);
    }
    if let Some(text) = token("tokenizer.ggml.eos_token_id") {
        tokenizer_config["eos_token"] = json!(text);
    }
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tokenizer_config)?,
    )?;
    // Last, so that a directory with these two is a whole one.
    std::fs::rename(&partial, dir.join("model.safetensors"))?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    Ok(dir)
}

/// For checking [`dequantize`] against llama.cpp's own: a BF16 or F16 tensor as 32-bit values.
pub fn widen(kind: u32, bytes: &[u8]) -> Vec<f32> {
    (bytes.chunks_exact(2))
        .map(|b| match kind {
            30 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            _ => half(b),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_blocks_unpack() {
        // Q8_0: the scale 0.5 (0x3800 as a half), then the bytes.
        let mut block = vec![0x00, 0x38];
        block.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let values = dequantize(8, &block).unwrap();
        assert_eq!(values[0], -8.0);
        assert_eq!(values[31], 7.5);
        // Q4_0: nibbles less 8, the low ones first.
        let mut block = vec![0x00, 0x3c];
        block.extend([0x10u8; 16]);
        let values = dequantize(2, &block).unwrap();
        assert_eq!((values[0], values[16]), (-8.0, -7.0));
    }

    #[test]
    fn names_map() {
        let name = hugging_face_name("blk.7.attn_output.weight").unwrap();
        assert_eq!(name, "model.layers.7.self_attn.o_proj.weight");
        assert_eq!(
            hugging_face_name("blk.0.ffn_gate.bias").unwrap(),
            "model.layers.0.mlp.gate_proj.bias"
        );
        assert!(hugging_face_name("blk.0.something.weight").is_none());
    }
}
