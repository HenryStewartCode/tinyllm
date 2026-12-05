//! Encoders built like BERT. Cross-encoder rerankers read a query and a document together and a
//! head scores the pair, as `transformers`' `BertForSequenceClassification` and
//! `XLMRobertaForSequenceClassification` do (`cross-encoder/ms-marco-MiniLM-*`,
//! `BAAI/bge-reranker-*`). Embedding models (sentence-transformers' `BAAI/bge-*-en-v1.5`,
//! `all-MiniLM-L6-v2`) have no head: a text's vector is its first token's final hidden state or
//! the mean of all of them, as their `1_Pooling/config.json` says, scaled to length 1 if their
//! `modules.json` has a `Normalize` step.
//!
//! These aren't the decoders the rest of tinyllm runs: every token attends to every other, the
//! positions are learned vectors, each block normalizes after its residual (LayerNorm, with a
//! bias), and the tokenizers are WordPiece (BERT) or SentencePiece's unigram (XLM-RoBERTa). So
//! this is a small model of its own, on the CPU in 32 bits, one pair at a time.

use crate::ops::{self, Matrix};
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Whether `config.json` describes a model this module runs.
pub fn is_encoder(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    matches!(
        config["model_type"].as_str(),
        Some("bert" | "roberta" | "xlm-roberta")
    )
}

// ---------------------------------------------------------------------------------------------
// Tokenizers
// ---------------------------------------------------------------------------------------------

enum Pieces {
    /// BERT's: the longest piece of the vocabulary that starts a word, then the longest
    /// `##piece` that goes on from there, and so on.
    WordPiece {
        vocab: HashMap<String, u32>,
        unk: u32,
        prefix: String,
        max_chars: usize,
        lowercase: bool,
        strip_accents: bool,
        chinese: bool,
        clean: bool,
    },
    /// SentencePiece's unigram model: each piece has a log-probability, and a word is cut into
    /// the pieces whose log-probabilities add up to the most.
    Unigram {
        pieces: HashMap<String, (u32, f64)>,
        unk: u32,
        /// What a character outside the vocabulary costs.
        unk_score: f64,
        max_chars: usize,
    },
}

struct PairTokenizer {
    pieces: Pieces,
    /// The tokens around a pair: before the query, between it and the document, and after.
    start: Vec<u32>,
    middle: Vec<u32>,
    end: Vec<u32>,
    /// The token type of the document's tokens and what follows (BERT's is 1).
    second_type: u32,
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// Punctuation as BERT counts it: ASCII's symbols too, and Unicode's punctuation blocks.
fn is_punctuation(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(c as u32,
            0xA1 | 0xA7 | 0xAB | 0xB6 | 0xB7 | 0xBB | 0xBF | 0x2010..=0x2027 | 0x2030..=0x205E
            | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F | 0xFF01..=0xFF0F
            | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
}

/// Characters that take no space and carry no text (Unicode's "format" characters).
fn is_format(c: char) -> bool {
    matches!(c as u32, 0xAD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0xFEFF)
}

impl Pieces {
    fn from_json(json: &Value) -> Result<Self> {
        let model = &json["model"];
        match model["type"].as_str() {
            Some("WordPiece") => {
                let vocab: HashMap<String, u32> = (model["vocab"].as_object())
                    .context("tokenizer.json has no model.vocab")?
                    .iter()
                    .map(|(token, id)| (token.clone(), id.as_u64().unwrap_or(0) as u32))
                    .collect();
                let unk_token = model["unk_token"].as_str().unwrap_or("[UNK]");
                let normalizer = &json["normalizer"];
                let lowercase = normalizer["lowercase"].as_bool().unwrap_or(true);
                Ok(Pieces::WordPiece {
                    unk: *vocab.get(unk_token).context("no unknown token")?,
                    prefix: (model["continuing_subword_prefix"].as_str())
                        .unwrap_or("##")
                        .to_string(),
                    max_chars: model["max_input_chars_per_word"].as_u64().unwrap_or(100) as usize,
                    lowercase,
                    // Unset, accents go when the text is lowercased.
                    strip_accents: normalizer["strip_accents"].as_bool().unwrap_or(lowercase),
                    chinese: normalizer["handle_chinese_chars"].as_bool().unwrap_or(true),
                    clean: normalizer["clean_text"].as_bool().unwrap_or(true),
                    vocab,
                })
            }
            Some("Unigram") => {
                let list = model["vocab"].as_array().context("no model.vocab")?;
                let mut pieces = HashMap::with_capacity(list.len());
                let mut lowest = 0.0f64;
                for (id, entry) in list.iter().enumerate() {
                    let piece = entry[0].as_str().context("a piece without text")?;
                    let score = entry[1].as_f64().context("a piece without a score")?;
                    lowest = lowest.min(score);
                    pieces
                        .entry(piece.to_string())
                        .or_insert((id as u32, score));
                }
                Ok(Pieces::Unigram {
                    unk: model["unk_id"].as_u64().context("no unk_id")? as u32,
                    // SentencePiece's penalty for a character it doesn't know.
                    unk_score: lowest - 10.0,
                    max_chars: pieces.keys().map(|p| p.chars().count()).max().unwrap_or(1),
                    pieces,
                })
            }
            other => bail!("{other:?} tokenizers aren't supported for encoders"),
        }
    }

    /// The pieces' ids for `text`, without the tokens that go around it.
    fn encode(&self, text: &str, out: &mut Vec<u32>) {
        match self {
            Pieces::WordPiece {
                vocab,
                unk,
                prefix,
                max_chars,
                lowercase,
                strip_accents,
                chinese,
                clean,
            } => {
                let mut cleaned = String::with_capacity(text.len());
                for c in text.chars() {
                    if *clean && (c == '\0' || c == '\u{fffd}' || is_format(c)) {
                        continue;
                    }
                    if c.is_whitespace() {
                        cleaned.push(' ');
                    } else if *clean && c.is_control() {
                        continue;
                    } else if *chinese && is_cjk(c) {
                        cleaned.extend([' ', c, ' ']);
                    } else {
                        cleaned.push(c);
                    }
                }
                let cleaned: String = match strip_accents {
                    true => cleaned.nfd().filter(|&c| !is_combining_mark(c)).collect(),
                    false => cleaned,
                };
                let cleaned = match lowercase {
                    true => cleaned.to_lowercase(),
                    false => cleaned,
                };
                for word in cleaned.split_whitespace() {
                    // Each punctuation mark is a word of its own.
                    let mut rest = word;
                    while !rest.is_empty() {
                        let cut = match rest.char_indices().find(|&(_, c)| is_punctuation(c)) {
                            Some((0, c)) => c.len_utf8(),
                            Some((at, _)) => at,
                            None => rest.len(),
                        };
                        wordpiece(&rest[..cut], vocab, *unk, prefix, *max_chars, out);
                        rest = &rest[cut..];
                    }
                }
            }
            Pieces::Unigram {
                pieces,
                unk,
                unk_score,
                max_chars,
            } => {
                // SentencePiece's own normalization (a table of its own) is close to NFKC with
                // control characters dropped.
                let normal: String = text
                    .nfkc()
                    .filter(|&c| !(c.is_control() && !c.is_whitespace()) && !is_format(c))
                    .collect();
                for word in normal.split_whitespace() {
                    let word = format!("\u{2581}{word}");
                    unigram(&word, pieces, *unk, *unk_score, *max_chars, out);
                }
            }
        }
    }
}

fn wordpiece(
    word: &str,
    vocab: &HashMap<String, u32>,
    unk: u32,
    prefix: &str,
    max_chars: usize,
    out: &mut Vec<u32>,
) {
    let bounds: Vec<usize> = (word.char_indices().map(|(i, _)| i))
        .chain([word.len()])
        .collect();
    if bounds.len() - 1 > max_chars {
        return out.push(unk);
    }
    let first = out.len();
    let mut start = 0;
    while start + 1 < bounds.len() {
        let found = (start + 1..bounds.len()).rev().find_map(|end| {
            let piece = &word[bounds[start]..bounds[end]];
            let id = match start {
                0 => vocab.get(piece),
                _ => vocab.get(&format!("{prefix}{piece}")),
            };
            id.map(|&id| (end, id))
        });
        match found {
            Some((end, id)) => {
                out.push(id);
                start = end;
            }
            // A word with a part that isn't in the vocabulary is unknown as a whole.
            None => {
                out.truncate(first);
                return out.push(unk);
            }
        }
    }
}

fn unigram(
    word: &str,
    pieces: &HashMap<String, (u32, f64)>,
    unk: u32,
    unk_score: f64,
    max_chars: usize,
    out: &mut Vec<u32>,
) {
    let bounds: Vec<usize> = (word.char_indices().map(|(i, _)| i))
        .chain([word.len()])
        .collect();
    let n = bounds.len() - 1;
    // The best score of the first `i` characters, and the piece it ends with.
    let mut best = vec![(f64::NEG_INFINITY, 0usize, unk); n + 1];
    best[0].0 = 0.0;
    for end in 1..=n {
        for start in end.saturating_sub(max_chars)..end {
            let known = pieces.get(&word[bounds[start]..bounds[end]]);
            let (id, score) = match known {
                Some(&(id, score)) => (id, score),
                None if start + 1 == end => (unk, unk_score),
                None => continue,
            };
            let total = best[start].0 + score;
            if total > best[end].0 {
                best[end] = (total, start, id);
            }
        }
    }
    let mut ids = Vec::new();
    let mut at = n;
    while at > 0 {
        ids.push(best[at].2);
        at = best[at].1;
    }
    // Unknown characters in a row are one unknown token.
    for id in ids.into_iter().rev() {
        if !(id == unk && out.last() == Some(&unk)) {
            out.push(id);
        }
    }
}

impl PairTokenizer {
    fn load(dir: &Path, roberta: bool) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let json: Value = serde_json::from_str(&text)?;
        let pieces = Pieces::from_json(&json)?;
        let id = |token: &str| -> Result<u32> {
            let found = match &pieces {
                Pieces::WordPiece { vocab, .. } => vocab.get(token).copied(),
                Pieces::Unigram { pieces, .. } => pieces.get(token).map(|&(id, _)| id),
            };
            found.with_context(|| format!("the tokenizer has no {token}"))
        };
        Ok(match roberta {
            // <s> query </s></s> document </s>
            true => Self {
                start: vec![id("<s>")?],
                middle: vec![id("</s>")?, id("</s>")?],
                end: vec![id("</s>")?],
                second_type: 0,
                pieces,
            },
            // [CLS] query [SEP] document [SEP]
            false => Self {
                start: vec![id("[CLS]")?],
                middle: vec![id("[SEP]")?],
                end: vec![id("[SEP]")?],
                second_type: 1,
                pieces,
            },
        })
    }

    /// A pair's tokens and their types, the document cut short (then the query) to fit `limit`.
    fn pair(&self, query: &str, document: &str, limit: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut q, mut d) = (Vec::new(), Vec::new());
        self.pieces.encode(query, &mut q);
        self.pieces.encode(document, &mut d);
        let around = self.start.len() + self.middle.len() + self.end.len();
        let room = limit.saturating_sub(around);
        // As `transformers` truncates: one token at a time off whichever is longer.
        while q.len() + d.len() > room {
            match d.len() >= q.len() {
                true => d.pop(),
                false => q.pop(),
            };
        }
        let mut ids = self.start.clone();
        ids.extend(&q);
        // BERT's first separator belongs to the query's segment.
        let first_len = ids.len()
            + if self.second_type == 1 {
                self.middle.len()
            } else {
                0
            };
        ids.extend(&self.middle);
        ids.extend(&d);
        ids.extend(&self.end);
        let types = (0..ids.len())
            .map(|i| if i < first_len { 0 } else { self.second_type })
            .collect();
        (ids, types)
    }

    /// A text's tokens on its own, between the opening and closing tokens.
    fn single(&self, text: &str, limit: usize) -> Vec<u32> {
        let mut pieces = Vec::new();
        self.pieces.encode(text, &mut pieces);
        pieces.truncate(limit.saturating_sub(self.start.len() + self.end.len()));
        let mut ids = self.start.clone();
        ids.extend(&pieces);
        ids.extend(&self.end);
        ids
    }
}

/// How a sentence-transformers model pools and whether it normalizes: from `1_Pooling/config.json`
/// and `modules.json`, or the first token, unnormalized, without them.
fn sentence_transformers_pooling(dir: &Path) -> Result<(Pooling, bool)> {
    let read = |name: &str| -> Value {
        std::fs::read_to_string(dir.join(name))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or(Value::Null)
    };
    let config = read("1_Pooling/config.json");
    let on = |key: &str| config[key].as_bool().unwrap_or(false);
    let pooling = match (on("pooling_mode_cls_token"), on("pooling_mode_mean_tokens")) {
        (_, true) => Pooling::Mean,
        (true, false) | (false, false) => Pooling::First,
    };
    if [
        "pooling_mode_max_tokens",
        "pooling_mode_mean_sqrt_len_tokens",
        "pooling_mode_lasttoken",
    ]
    .iter()
    .any(|key| on(key))
    {
        bail!("only first-token and mean pooling are supported");
    }
    let normalize = (read("modules.json").as_array().into_iter().flatten()).any(|module| {
        module["type"]
            .as_str()
            .is_some_and(|t| t.ends_with("Normalize"))
    });
    Ok((pooling, normalize))
}

// ---------------------------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------------------------

struct Dense {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Dense {
    fn load(st: &SafeTensors, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let weight = st.load(&format!("{name}.weight"), &[rows, cols])?;
        Ok(Self {
            weight: Matrix::from_rows(&weight, rows, cols),
            bias: st.load(&format!("{name}.bias"), &[rows])?,
        })
    }

    /// `out[b] = W x[b] + bias` for each row of `x`.
    fn apply(&self, pool: &Pool, scratch: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let batch = x.len() / self.weight.cols();
        let mut out = vec![0.0; batch * self.weight.rows()];
        ops::matmul(pool, &mut out, scratch, &self.weight, x);
        for row in out.chunks_exact_mut(self.bias.len()) {
            for (value, bias) in row.iter_mut().zip(&self.bias) {
                *value += bias;
            }
        }
        out
    }
}

struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    fn load(st: &SafeTensors, name: &str, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: st.load(&format!("{name}.weight"), &[dim])?,
            bias: st.load(&format!("{name}.bias"), &[dim])?,
            eps,
        })
    }

    /// Each row of `x` to mean 0 and variance 1, then scaled and shifted.
    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.weight.len()) {
            let n = row.len() as f32;
            let mean = row.iter().sum::<f32>() / n;
            let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let scale = 1.0 / (variance + self.eps).sqrt();
            for ((value, weight), bias) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *value = (*value - mean) * scale * weight + bias;
            }
        }
    }
}

struct Block {
    query: Dense,
    key: Dense,
    value: Dense,
    attention_out: Dense,
    attention_norm: LayerNorm,
    up: Dense,
    down: Dense,
    norm: LayerNorm,
}

enum Head {
    /// BERT: the first token through the pooler and a tanh, then the classifier.
    Pooled { pooler: Dense, classifier: Dense },
    /// RoBERTa: the first token through a layer and a tanh, then the output projection.
    Roberta { dense: Dense, out: Dense },
}

/// The error function, to about 1e-7 (Numerical Recipes' erfc).
fn erf(x: f32) -> f32 {
    let z = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806
                        + t * (0.27886807
                            + t * (-1.13520398
                                + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    let erfc = t * poly.exp();
    (if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }) as f32
}

/// How an embedding model makes one vector of a text's final hidden states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The first token's (`[CLS]`).
    First,
    /// The mean of every token's, the special ones included.
    Mean,
}

/// An encoder: a cross-encoder ([`Reranker::score`] reads a query and a document together) if it
/// has a classification head, otherwise an embedding model ([`Reranker::embed`]).
pub struct Reranker {
    tokenizer: PairTokenizer,
    word: Vec<f32>,
    position: Vec<f32>,
    kind: Vec<f32>,
    embedding_norm: LayerNorm,
    blocks: Vec<Block>,
    /// A cross-encoder's head; an embedding model has none.
    head: Option<Head>,
    pooling: Pooling,
    normalize: bool,
    dim: usize,
    heads: usize,
    /// The position of a pair's first token (RoBERTa's start after its padding token's).
    first_position: usize,
    /// The most tokens a pair can have.
    limit: usize,
    /// The most tokens a text to embed can have: sentence-transformers' `max_seq_length`, if
    /// `sentence_bert_config.json` gives one.
    embed_limit: usize,
    labels: usize,
    pool: Pool,
    pub num_params: usize,
}

impl Reranker {
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let config: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let field = |name: &str| -> Result<usize> {
            (config[name].as_u64().map(|v| v as usize))
                .with_context(|| format!("config.json has no {name}"))
        };
        let roberta = config["model_type"].as_str() != Some("bert");
        let st = SafeTensors::open(dir)?;
        // An embedding model is often saved without the head's model around it, so without the
        // `bert.` or `roberta.` in front of its tensors' names.
        let prefix = match (roberta, st.contains("embeddings.word_embeddings.weight")) {
            (_, true) => "",
            (true, false) => "roberta.",
            (false, false) => "bert.",
        };
        let (dim, layers, heads) = (
            field("hidden_size")?,
            field("num_hidden_layers")?,
            field("num_attention_heads")?,
        );
        let (inner, positions, vocab) = (
            field("intermediate_size")?,
            field("max_position_embeddings")?,
            field("vocab_size")?,
        );
        let kinds = config["type_vocab_size"].as_u64().unwrap_or(2) as usize;
        let eps = config["layer_norm_eps"].as_f64().unwrap_or(1e-12) as f32;
        ensure!(
            matches!(config["hidden_act"].as_str(), None | Some("gelu")),
            "only encoders with GELU are supported"
        );
        ensure!(
            matches!(
                config["position_embedding_type"].as_str(),
                None | Some("absolute")
            ),
            "only encoders with absolute positions are supported"
        );
        ensure!(
            dim.is_multiple_of(heads),
            "the heads don't divide the width"
        );
        let embeddings = format!("{prefix}embeddings");
        let mut blocks = Vec::with_capacity(layers);
        for l in 0..layers {
            let p = format!("{prefix}encoder.layer.{l}");
            blocks.push(Block {
                query: Dense::load(&st, &format!("{p}.attention.self.query"), dim, dim)?,
                key: Dense::load(&st, &format!("{p}.attention.self.key"), dim, dim)?,
                value: Dense::load(&st, &format!("{p}.attention.self.value"), dim, dim)?,
                attention_out: Dense::load(&st, &format!("{p}.attention.output.dense"), dim, dim)?,
                attention_norm: LayerNorm::load(
                    &st,
                    &format!("{p}.attention.output.LayerNorm"),
                    dim,
                    eps,
                )?,
                up: Dense::load(&st, &format!("{p}.intermediate.dense"), inner, dim)?,
                down: Dense::load(&st, &format!("{p}.output.dense"), dim, inner)?,
                norm: LayerNorm::load(&st, &format!("{p}.output.LayerNorm"), dim, eps)?,
            });
        }
        // Without a classification head it's an embedding model.
        let labels = match roberta {
            true => st.shape("classifier.out_proj.weight"),
            false => st.shape("classifier.weight"),
        }
        .and_then(|shape| shape.first().copied())
        .unwrap_or(0);
        let head = match (labels, roberta) {
            (0, _) => None,
            (_, true) => Some(Head::Roberta {
                dense: Dense::load(&st, "classifier.dense", dim, dim)?,
                out: Dense::load(&st, "classifier.out_proj", labels, dim)?,
            }),
            (_, false) => Some(Head::Pooled {
                pooler: Dense::load(&st, "bert.pooler.dense", dim, dim)?,
                classifier: Dense::load(&st, "classifier", labels, dim)?,
            }),
        };
        let (pooling, normalize) = sentence_transformers_pooling(dir)?;
        // RoBERTa counts positions from just past its padding token's.
        let first_position = match roberta {
            true => config["pad_token_id"].as_u64().unwrap_or(1) as usize + 1,
            false => 0,
        };
        let per_block = 4 * (dim * dim + dim) + 2 * dim * inner + inner + dim + 4 * dim;
        Ok(Self {
            tokenizer: PairTokenizer::load(dir, roberta)?,
            word: st.load(
                &format!("{embeddings}.word_embeddings.weight"),
                &[vocab, dim],
            )?,
            position: st.load(
                &format!("{embeddings}.position_embeddings.weight"),
                &[positions, dim],
            )?,
            kind: st.load(
                &format!("{embeddings}.token_type_embeddings.weight"),
                &[kinds, dim],
            )?,
            embedding_norm: LayerNorm::load(&st, &format!("{embeddings}.LayerNorm"), dim, eps)?,
            blocks,
            head,
            pooling,
            normalize,
            dim,
            heads,
            first_position,
            limit: (positions - first_position).min(512),
            embed_limit: (std::fs::read_to_string(dir.join("sentence_bert_config.json")).ok())
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|config| config["max_seq_length"].as_u64())
                .map_or(usize::MAX, |n| n as usize)
                .min((positions - first_position).min(512)),
            labels,
            pool: Pool::new(threads),
            num_params: (vocab + positions + kinds) * dim + layers * per_block,
        })
    }

    /// Whether this is an embedding model (no classification head) rather than a cross-encoder.
    pub fn embeds(&self) -> bool {
        self.head.is_none()
    }

    /// The width of an embedding model's vectors.
    pub fn width(&self) -> usize {
        self.dim
    }

    /// An embedding model's vector for `text` (see the module's documentation), and how many
    /// tokens it took.
    pub fn embed(&self, text: &str) -> (Vec<f32>, usize) {
        let ids = self.tokenizer.single(text, self.embed_limit);
        let types = vec![0; ids.len()];
        let hidden = self.hidden(&ids, &types);
        let dim = self.dim;
        let mut vector = match self.pooling {
            Pooling::First => hidden[..dim].to_vec(),
            Pooling::Mean => {
                let mut sum = vec![0.0f32; dim];
                for row in hidden.chunks_exact(dim) {
                    sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
                }
                sum.iter_mut().for_each(|s| *s /= ids.len() as f32);
                sum
            }
        };
        if self.normalize {
            let length = vector.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            vector.iter_mut().for_each(|v| *v /= length);
        }
        (vector, ids.len())
    }

    /// How relevant `document` is to `query`, from 0 to 1 (the sigmoid of the model's score;
    /// with several labels, the last one's probability), and how many tokens the pair was.
    pub fn score(&self, query: &str, document: &str) -> (f32, usize) {
        let (ids, types) = self.tokenizer.pair(query, document, self.limit);
        let logits = self.logits(&ids, &types);
        let score = match self.labels {
            1 => 1.0 / (1.0 + (-logits[0]).exp()),
            _ => {
                let max = logits.iter().copied().fold(f32::MIN, f32::max);
                let total: f32 = logits.iter().map(|l| (l - max).exp()).sum();
                (logits[logits.len() - 1] - max).exp() / total
            }
        };
        (score, ids.len())
    }

    /// The pair's tokens, for checking the tokenizer.
    pub fn tokens(&self, query: &str, document: &str) -> Vec<u32> {
        self.tokenizer.pair(query, document, self.limit).0
    }

    /// The head's raw scores for a pair.
    pub fn pair_logits(&self, query: &str, document: &str) -> Vec<f32> {
        let (ids, types) = self.tokenizer.pair(query, document, self.limit);
        self.logits(&ids, &types)
    }

    fn logits(&self, ids: &[u32], types: &[u32]) -> Vec<f32> {
        let x = self.hidden(ids, types);
        let pool = &self.pool;
        let mut scratch = Vec::new();
        let first = &x[..self.dim];
        let (hidden, last) = match self.head.as_ref().expect("a cross-encoder has a head") {
            Head::Pooled { pooler, classifier } => (pooler, classifier),
            Head::Roberta { dense, out } => (dense, out),
        };
        let mut pooled = hidden.apply(pool, &mut scratch, first);
        pooled.iter_mut().for_each(|value| *value = value.tanh());
        last.apply(pool, &mut scratch, &pooled)
    }

    /// Every token's final hidden state, `[tokens, dim]`.
    fn hidden(&self, ids: &[u32], types: &[u32]) -> Vec<f32> {
        let (dim, heads, n) = (self.dim, self.heads, ids.len());
        let head_dim = dim / heads;
        let pool = &self.pool;
        let mut scratch = Vec::new();
        let mut x = vec![0.0f32; n * dim];
        for (i, row) in x.chunks_exact_mut(dim).enumerate() {
            let word = &self.word[ids[i] as usize * dim..][..dim];
            let position = &self.position[(self.first_position + i) * dim..][..dim];
            let kind = &self.kind[types[i] as usize * dim..][..dim];
            for d in 0..dim {
                row[d] = word[d] + position[d] + kind[d];
            }
        }
        self.embedding_norm.apply(&mut x);
        let scale = 1.0 / (head_dim as f32).sqrt();
        for block in &self.blocks {
            let q = block.query.apply(pool, &mut scratch, &x);
            let k = block.key.apply(pool, &mut scratch, &x);
            let v = block.value.apply(pool, &mut scratch, &x);
            // Each token's each head: how much it takes from every token, then that blend.
            let mut mixed = vec![0.0f32; n * dim];
            pool.for_chunks(&mut mixed, head_dim, 4, |chunk, out| {
                let (i, head) = (chunk / heads, chunk % heads);
                let at = head * head_dim;
                let query = &q[i * dim + at..][..head_dim];
                let mut weights: Vec<f32> = (0..n)
                    .map(|j| ops::dot(query, &k[j * dim + at..][..head_dim]) * scale)
                    .collect();
                ops::softmax(&mut weights);
                for (j, &weight) in weights.iter().enumerate() {
                    ops::add_scaled(out, weight, &v[j * dim + at..][..head_dim]);
                }
            });
            let attended = block.attention_out.apply(pool, &mut scratch, &mixed);
            for (value, add) in x.iter_mut().zip(&attended) {
                *value += add;
            }
            block.attention_norm.apply(&mut x);
            let mut inner = block.up.apply(pool, &mut scratch, &x);
            for value in &mut inner {
                *value = 0.5 * *value * (1.0 + erf(*value * std::f32::consts::FRAC_1_SQRT_2));
            }
            let out = block.down.apply(pool, &mut scratch, &inner);
            for (value, add) in x.iter_mut().zip(&out) {
                *value += add;
            }
            block.norm.apply(&mut x);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_takes_the_longest_pieces() {
        let vocab: HashMap<String, u32> = ["[UNK]", "un", "##aff", "##able", "aff", ",", "hello"]
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), id as u32))
            .collect();
        let pieces = Pieces::WordPiece {
            vocab,
            unk: 0,
            prefix: "##".to_string(),
            max_chars: 100,
            lowercase: true,
            strip_accents: true,
            chinese: true,
            clean: true,
        };
        let mut out = Vec::new();
        pieces.encode("Unaffable, héllo xyz", &mut out);
        assert_eq!(out, [1, 2, 3, 5, 6, 0]);
    }

    #[test]
    fn unigram_takes_the_likeliest_pieces() {
        let list = [
            ("<unk>", 0.0),
            ("\u{2581}", -3.0),
            ("\u{2581}a", -1.0),
            ("b", -2.0),
            ("ab", -1.5),
            ("\u{2581}ab", -4.0),
        ];
        let pieces = Pieces::Unigram {
            pieces: (list.iter().enumerate())
                .map(|(id, &(piece, score))| (piece.to_string(), (id as u32, score)))
                .collect(),
            unk: 0,
            unk_score: -14.0,
            max_chars: 3,
        };
        let mut out = Vec::new();
        // "▁a" + "b" (-3) beats "▁ab" (-4) and "▁" + "ab" (-4.5); "z" isn't known.
        pieces.encode("ab zz", &mut out);
        assert_eq!(out, [2, 3, 1, 0]);
    }
}
