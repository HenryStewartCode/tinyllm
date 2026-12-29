//! The serving loop: many requests at once on one model, one batch at a time.
//!
//! This is *continuous batching*. Each step runs one batch containing the next token of every
//! sequence that's generating, plus as many prompt tokens as fit. Requests join and leave
//! between steps, so a short request is never stuck behind a long one, and every step does as
//! much useful work as it can.
//!
//! A sequence is just its tokens and the KV slots of the ones computed so far. Whatever is
//! `tokens[slots.len()..]` still has to go through the model, whether that's a long prompt or
//! the single token that was just generated, so both go through the same code path.

use crate::backend::{Backend, Logits};
use crate::cache::{NodeId, PrefixCache};
use crate::grammar::{Constraint, Grammar, TokenSet};
use crate::model::{LogitUse, Row};
use crate::sampler::{Sampler, SamplingParams};
use crate::speculative::NgramIndex;
use crate::tokenizer::Tokenizer;
use std::collections::{HashSet, VecDeque};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::Instant;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// Every step gets at least this many prompt tokens, however many sequences are generating, so
/// waiting prompts always make progress.
const MIN_PREFILL_ROWS: usize = 8;

/// Don't hold up a new request for an in-flight prompt unless that saves at least this many
/// tokens of work.
const MIN_SHARED_PREFIX: usize = 32;

/// Stack for the threads that run grammars, whose automaton is recursive.
pub const STACK_BYTES: usize = 8 << 20;

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub threads: usize,
    /// How many sequences can be in progress at once.
    pub max_parallel: usize,
    /// How many tokens go through the model in each step.
    pub max_batch: usize,
    /// KV slots, i.e. how many tokens of context can be held in memory across all requests.
    pub cache_tokens: usize,
    /// The longest a single sequence can get.
    pub ctx_size: usize,
    /// Guess tokens ahead and check them together (see [`crate::speculative`]), if set.
    pub speculative: Option<Speculative>,
    /// Which waiting requests start first.
    pub schedule: SchedulePolicy,
}

/// The order waiting requests start in, as SGLang's `--schedule-policy` chooses it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchedulePolicy {
    /// First come, first served.
    #[default]
    Fcfs,
    /// Longest prefix match: the requests with the most of their prompt already cached go
    /// first, so that shared prefixes are used while they're still in the cache. (With a long
    /// queue, finding that out costs too much, so it's first come, first served again.)
    Lpm,
}

/// Past this many waiting requests, `Lpm` scheduling falls back to first come, first served.
const LPM_MAX_QUEUE: usize = 128;

/// What a prompt with images needs besides its tokens. Each image's tokens in the prompt are
/// stand-ins that tell images apart (so the prefix cache only reuses work for the same image),
/// and the model reads the vision encoder's output for them instead of embeddings; every token
/// has a 3D position for multimodal RoPE.
pub struct Multimodal {
    pub images: Vec<ImagePart>,
    /// Each prompt token's position: time, height and width.
    pub positions: Vec<[u32; 3]>,
    /// How far a generated token's position is past its index in the sequence.
    pub delta: i64,
}

/// An image in a prompt (or a video, or for Qwen3-VL one frame of a video).
pub struct ImagePart {
    /// Where its tokens start in the prompt.
    pub start: usize,
    pub tokens: usize,
    pub patches: crate::vision::Patches,
    /// How far apart in time position its frames are (for a video: one step of its grid).
    pub time_step: f32,
}

impl Multimodal {
    /// Put each image's and video's tokens where a chat template marked it, with one image or
    /// video token for each in `tokens`, in the order of `media`. For Qwen3-VL, each of a
    /// video's frames goes in on its own, after its time as text (`timestamp` tokenizes that).
    /// Returns the whole prompt.
    pub fn expand(
        tokens: &[u32],
        input: &crate::vision::ImageInput,
        media: Vec<crate::vision::Patches>,
        timestamp: &dyn Fn(&str) -> Vec<u32>,
    ) -> anyhow::Result<(Vec<u32>, Self)> {
        let is_video = |t: u32| input.video_token == Some(t);
        let marked = (tokens.iter())
            .filter(|&&t| t == input.image_token || is_video(t))
            .count();
        anyhow::ensure!(
            marked == media.len(),
            "the prompt has places for {marked} images and videos, but {} came with it",
            media.len()
        );
        let merge = input.merge;
        let (mut prompt, mut images) = (Vec::with_capacity(tokens.len()), Vec::new());
        let mut media = media.into_iter();
        let mut skip_end = false;
        for (i, &token) in tokens.iter().enumerate() {
            if skip_end {
                skip_end = false;
                continue;
            }
            if token != input.image_token && !is_video(token) {
                prompt.push(token);
                continue;
            }
            let patches = media.next().expect("counted above");
            anyhow::ensure!(
                is_video(token) == patches.video.is_some(),
                "the prompt has a place for {} where {} came",
                if is_video(token) {
                    "a video"
                } else {
                    "an image"
                },
                if is_video(token) {
                    "an image"
                } else {
                    "a video"
                },
            );
            let mut place = |prompt: &mut Vec<u32>, patches: crate::vision::Patches, step: f32| {
                if let Some((open, _)) = input.wrap {
                    prompt.push(open);
                }
                let (start, count) = (prompt.len(), patches.tokens(merge));
                prompt.extend((0..count).map(|i| Self::stand_in(patches.hash, i)));
                if let Some((_, close)) = input.wrap {
                    prompt.push(close);
                }
                images.push(ImagePart {
                    start,
                    tokens: count,
                    patches,
                    time_step: step,
                });
            };
            let seconds = patches.video.as_ref().map_or(0.0, |v| v.seconds_per_patch);
            match input.kind {
                crate::config::VisionKind::Qwen3 if patches.video.is_some() => {
                    // The template's own markers around the video give way to each frame's.
                    let (start, end) = (input.vision_start, input.vision_end);
                    if start.is_some()
                        && prompt.last().copied() == start
                        && tokens.get(i + 1).copied() == end
                    {
                        prompt.pop();
                        skip_end = true;
                    }
                    for (frame, time) in patches.split_frames() {
                        prompt.extend(timestamp(&format!("<{time:.1} seconds>")));
                        prompt.extend(start);
                        place(&mut prompt, frame, 1.0);
                        prompt.extend(end);
                    }
                }
                crate::config::VisionKind::Qwen25 => {
                    place(&mut prompt, patches, input.tokens_per_second * seconds)
                }
                _ => place(&mut prompt, patches, 1.0),
            }
        }
        let mut multimodal = Self::new(prompt.len(), images, merge);
        if input.plain_positions {
            // Every token one on from the last, pictures' too.
            multimodal.positions = (0..prompt.len() as u32).map(|p| [p; 3]).collect();
            multimodal.delta = 0;
        }
        Ok((prompt, multimodal))
    }

    /// The stand-in for token `i` of an image, from the image's hash: never a real token.
    pub fn stand_in(hash: u64, i: usize) -> u32 {
        let offset = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        0x8000_0000 | (hash.wrapping_add(offset) >> 33) as u32
    }

    /// Work out every token's position, given the prompt with each image's tokens in place, as
    /// transformers' Qwen2.5-VL does: text counts up one a token; an image's tokens take its
    /// grid's rows and columns (and its time), all starting from where the text had got to,
    /// after which the text carries on from past the image's larger side.
    pub fn new(prompt_len: usize, images: Vec<ImagePart>, merge: usize) -> Self {
        let mut positions = Vec::with_capacity(prompt_len);
        let mut current = 0u32;
        let mut next_image = images.iter().peekable();
        let mut i = 0;
        while i < prompt_len {
            match next_image.peek() {
                Some(image) if image.start == i => {
                    let [t, h, w] = image.patches.grid;
                    let (h, w) = (h / merge, w / merge);
                    for frame in 0..t {
                        // A video's frames are `time_step` apart, rounded down.
                        let time = (frame as f32 * image.time_step) as u32;
                        for row in 0..h {
                            for col in 0..w {
                                positions.push([
                                    current + time,
                                    current + row as u32,
                                    current + col as u32,
                                ]);
                            }
                        }
                    }
                    current += h.max(w) as u32;
                    i += image.tokens;
                    next_image.next();
                }
                _ => {
                    positions.push([current; 3]);
                    current += 1;
                    i += 1;
                }
            }
        }
        let delta = current as i64 - prompt_len as i64;
        Self {
            images,
            positions,
            delta,
        }
    }
}

/// Settings for speculative decoding.
#[derive(Clone, Copy, Debug)]
pub struct Speculative {
    /// The most tokens to guess ahead for one sequence.
    pub draft_tokens: usize,
    /// The most guessed tokens to check in one step, over all sequences. Once a batch is big
    /// enough, checking guesses that turn out wrong costs real time.
    pub max_draft_rows: usize,
    /// The draft model is an EAGLE-3 head, which guesses from the model's own hidden states
    /// (kept for it with [`Backend::capture_layers`]) rather than from the tokens alone.
    pub eagle: bool,
    /// For an EAGLE head: how many other runs of guesses to check alongside the main one, each
    /// splitting off it where the head's second choice looked likely (see [`Branch`]).
    pub branches: usize,
}

#[derive(Clone)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_tokens: HashSet<u32>,
    pub stop_strings: Vec<String>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    /// Tokenizers that mark a word boundary with a leading space add one to the start of a
    /// reply. Set this to remove it, when the text isn't a continuation of earlier text.
    pub strip_leading_space: bool,
    /// Report the log-probability of each token, along with this many alternatives.
    pub logprobs: Option<usize>,
    pub grammar: Option<Arc<Grammar>>,
    /// If not empty, the reply is free until one of these turns up in it. The grammar applies
    /// from there on, and has to be able to start with the text that set it off.
    pub grammar_triggers: Vec<GrammarTrigger>,
    /// Special tokens to write out even with `skip_special_tokens` on.
    pub keep_tokens: Vec<u32>,
    /// If the reply may think out loud before it answers, how to tell when it is.
    pub thinking: Option<Thinking>,
    /// Instead of generating, send the final hidden state of the prompt's last token (see
    /// [`Event::Embedding`]), as embedding models with last-token pooling use it.
    pub embed: bool,
    /// The LoRA adapter to run the model with (see [`crate::lora`]): 0 for none, or the number
    /// it was loaded as.
    pub adapter: u16,
    /// Instead of generating, send the scores (logits) of these tokens for what follows the
    /// prompt (see [`Event::Scores`]), as a reranker judging "yes" or "no" uses them.
    pub score_tokens: Vec<u32>,
    /// With `score_tokens`: send their log-probabilities (the scores less the log of the sum of
    /// every token's exponential), not the scores themselves.
    pub score_logprobs: bool,
    /// For a prompt with images: what goes with its tokens (see [`Multimodal`]).
    pub multimodal: Option<Arc<Multimodal>>,
}

impl GenerateParams {
    /// Whether the request reads something off the prompt rather than generating.
    fn reads_prompt(&self) -> bool {
        self.embed || !self.score_tokens.is_empty()
    }
}

/// How a reply thinks out loud before it answers (see [`crate::reasoning`]). While it thinks,
/// its grammar and the triggers for it wait, so that only the answer is held to them.
#[derive(Clone, Debug)]
pub struct Thinking {
    /// The prompt left a block of thinking open, so the reply starts inside it.
    pub open: bool,
    /// The token that opens a block, so that a reply can open one itself.
    pub start_token: Option<u32>,
    /// What closes the block.
    pub end: String,
    /// The token that closes it, for a budget to force.
    pub end_token: Option<u32>,
    /// A newline token, to put a forced end on a line of its own.
    pub newline_token: Option<u32>,
    /// The most tokens to spend thinking, after which the block is closed for the model.
    pub budget: Option<usize>,
}

/// Where a reply is, as far as thinking goes.
enum Phase {
    /// Answering, or never going to think: the grammar applies.
    Answering,
    /// Nothing generated yet, and the first token may open a block of thinking.
    MayThink,
    /// In a block of thinking. `recent` is the end of it, as much as the end marker could be
    /// spread across.
    Thinking { recent: Vec<u8>, spent: usize },
}

/// Text in a reply that sets off its grammar.
#[derive(Clone, Debug)]
pub struct GrammarTrigger {
    pub text: String,
    /// It only counts as the first thing in the reply, apart from whitespace.
    pub at_start: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            sampling: SamplingParams::default(),
            stop_tokens: HashSet::new(),
            stop_strings: Vec::new(),
            ignore_eos: false,
            skip_special_tokens: true,
            strip_leading_space: false,
            adapter: 0,
            score_tokens: Vec::new(),
            score_logprobs: false,
            multimodal: None,
            logprobs: None,
            grammar: None,
            grammar_triggers: Vec::new(),
            keep_tokens: Vec::new(),
            thinking: None,
            embed: false,
        }
    }
}

impl GenerateParams {
    /// How the grammar starts: either right away, or watching for what sets it off.
    fn start_grammar(
        &self,
        strip_leading_space: bool,
    ) -> (Option<Constraint>, Option<TriggerWatch>) {
        match &self.grammar {
            Some(_) if !self.grammar_triggers.is_empty() => (None, Some(TriggerWatch::new())),
            Some(grammar) => {
                let stop_tokens = self.stop_tokens.iter().copied().collect();
                (Some(grammar.start(strip_leading_space, stop_tokens)), None)
            }
            None => (None, None),
        }
    }
}

pub struct Request {
    pub tokens: Vec<u32>,
    pub params: GenerateParams,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token or stop string.
    Stop,
    /// Hit `max_tokens` or the end of the context.
    Length,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// How much of the prompt was already in the cache.
    pub cached_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Debug)]
pub enum Event {
    /// More of the reply. The logprobs are for tokens that finished since the last one.
    Text {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
    Done {
        reason: FinishReason,
        usage: Usage,
        /// The stop string that ended the reply, if one did.
        stop_string: Option<String>,
    },
    /// For a request with [`GenerateParams::embed`]: the final hidden state of the prompt's last
    /// token, after the model's last norm. `Done` follows.
    Embedding(Vec<f32>),
    /// For a request with [`GenerateParams::score_tokens`]: their scores, in that order. `Done`
    /// follows.
    Scores(Vec<f32>),
    Error(String),
}

/// Counters that can be read while the engine runs.
#[derive(Default)]
pub struct Stats {
    pub requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_prompt_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    pub steps: AtomicU64,
    pub step_micros: AtomicU64,
    /// The part of `step_micros` spent in the backend's forward pass; the rest is the CPU's
    /// scheduling, sampling and streaming.
    pub forward_micros: AtomicU64,
    pub rows: AtomicU64,
    pub running: AtomicU64,
    pub waiting: AtomicU64,
    pub cache_used: AtomicU64,
    pub cache_capacity: AtomicU64,
    pub retractions: AtomicU64,
    /// Tokens guessed ahead by speculative decoding, and how many of those turned out right.
    pub drafted_tokens: AtomicU64,
    pub accepted_tokens: AtomicU64,
}

enum Command {
    Submit {
        request: Box<Request>,
        events: UnboundedSender<Event>,
    },
    FlushCache,
    /// Give the backend another LoRA adapter, between steps.
    AddAdapter {
        adapter: Box<crate::lora::LoraAdapter>,
        done: mpsc::Sender<Result<(), String>>,
    },
    /// Free LoRA adapter `number` once no request is using it, and take no new ones for it.
    RemoveAdapter(u16),
}

/// A connection to a running engine. Dropping every handle shuts the engine down.
#[derive(Clone)]
pub struct EngineHandle {
    commands: mpsc::Sender<Command>,
    stats: Arc<Stats>,
    config: Arc<EngineConfig>,
}

impl EngineHandle {
    /// Queue a request. Results arrive on the returned channel; dropping it cancels the request.
    pub fn submit(&self, request: Request) -> UnboundedReceiver<Event> {
        let (events, receiver) = unbounded_channel();
        let command = Command::Submit {
            request: Box::new(request),
            events,
        };
        if let Err(mpsc::SendError(Command::Submit { events, .. })) = self.commands.send(command) {
            let _ = events.send(Event::Error("the engine has stopped".to_string()));
        }
        receiver
    }

    /// Throw away everything in the prefix cache that isn't in use.
    pub fn flush_cache(&self) {
        let _ = self.commands.send(Command::FlushCache);
    }

    /// Give the backend another LoRA adapter (it becomes the next number), waiting until it has.
    pub fn add_adapter(&self, adapter: crate::lora::LoraAdapter) -> Result<(), String> {
        let (done, wait) = mpsc::channel();
        let command = Command::AddAdapter {
            adapter: Box::new(adapter),
            done,
        };
        self.commands
            .send(command)
            .map_err(|_| "the engine has stopped".to_string())?;
        wait.recv()
            .map_err(|_| "the engine has stopped".to_string())?
    }

    /// Have the backend free LoRA adapter `number` once the requests using it have finished.
    /// Requests that ask for it from now on fail.
    pub fn remove_adapter(&self, number: u16) {
        let _ = self.commands.send(Command::RemoveAdapter(number));
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }
}

/// Start an engine on its own thread.
pub fn start(
    backend: Box<dyn Backend>,
    draft: Option<Box<dyn Backend>>,
    tokenizer: Arc<Tokenizer>,
    config: EngineConfig,
    vocab_size: usize,
) -> EngineHandle {
    let (commands, receiver) = mpsc::channel();
    let stats = Arc::new(Stats::default());
    stats
        .cache_capacity
        .store(config.cache_tokens as u64, Relaxed);
    let handle = EngineHandle {
        commands,
        stats: stats.clone(),
        config: Arc::new(config.clone()),
    };
    std::thread::Builder::new()
        .name("tinyllm-engine".to_string())
        .stack_size(STACK_BYTES)
        .spawn(move || {
            Engine::new(backend, draft, tokenizer, config, stats, vocab_size).run(receiver)
        })
        .expect("couldn't start the engine thread");
    handle
}

/// Guesses that split off a sequence's main ones (its last `draft` tokens): the first `split` are
/// the same, then the head's next choice at that point, then the head's guesses after that. The
/// model checks them in the same step as the main ones, in rows of their own from the page where
/// they split off, which has to be the branch's own: KV slots in a page hold consecutive tokens.
/// Their keys and values from the start of that page are copied over, and the rows from there are
/// worked out again, which gives exactly the same results. So a branch's guesses are checked just
/// as the main ones would be, and replies stay the same.
///
/// A branch can also split off another branch. It's kept flat: it starts from its parent's own
/// page, with the parent's keys and values for the head copied over, so its slots before
/// `own_from` are still the main guesses', and the model works out all its rows from there.
struct Branch {
    tokens: Vec<u32>,
    split: usize,
    /// The first position with slots of the branch's own (the start of a page): `pages`.
    own_from: usize,
    pages: Vec<u32>,
    /// The head's output after the latest guess, which the next guess starts from.
    hidden: Vec<f32>,
    /// The model's first logits row for the branch in this step: the one checking `tokens[split]`.
    logits_row: usize,
    /// The model's features for the branch's rows, for the head, if the branch is taken.
    features: Vec<f32>,
    /// How likely the head thinks the branch's guesses are, as a log probability.
    score: f32,
}

impl Branch {
    /// The positions of the model's rows for the branch, for a sequence with `real` real tokens:
    /// from the newest real token or the branch's own page, whichever comes later.
    fn rows(&self, real: usize) -> std::ops::Range<usize> {
        self.own_from.max(real - 1)..real + self.tokens.len()
    }

    /// The slot for `position`, from `own_from` on.
    fn slot(&self, position: usize, page_size: usize) -> u32 {
        let offset = position - self.own_from;
        self.pages[offset / page_size] * page_size as u32 + (offset % page_size) as u32
    }

    /// Slots for positions `..end`: `shared`'s up to `own_from`, then the branch's own.
    fn slots(&self, shared: &[u32], end: usize, page_size: usize) -> Vec<u32> {
        let mut slots = shared[..self.own_from].to_vec();
        slots.extend((self.own_from..end).map(|p| self.slot(p, page_size)));
        slots
    }
}

/// One request's progress.
struct Sequence {
    /// The prompt plus everything generated so far.
    tokens: Vec<u32>,
    /// KV slots for `tokens[..slots.len()]`. The rest haven't been through the model yet.
    slots: Vec<u32>,
    /// How many of those the draft model has been through too (at most `slots.len()`). For an
    /// EAGLE head, position `p` is the model's features there and the token at `p + 1`.
    draft_len: usize,
    /// For a prompt with images, each image's tokens' embeddings from the vision encoder, once
    /// it's been through them.
    image_embeddings: Vec<Option<Vec<f32>>>,
    /// For an EAGLE head: the model's features for each position from `draft_len` on that it
    /// hasn't been through yet, `feature_width` a position.
    features: Vec<f32>,
    feature_width: usize,
    /// The sequence's place in the prefix cache, which keeps its shared slots from being evicted.
    pinned: Option<NodeId>,
    /// How many of `tokens` the prefix cache has been told about.
    prompt_len: usize,
    prompt_committed: bool,
    cached_tokens: Option<usize>,
    generated: usize,
    /// Rows this sequence has in the current step.
    take: usize,
    /// Which logits row belongs to this sequence in the current step, if any.
    logits_row: Option<usize>,
    /// Result of sampling in the current step.
    sampled: u32,
    token_logprob: Option<TokenLogprob>,
    params: GenerateParams,
    sampler: Sampler,
    constraint: Option<Constraint>,
    /// Looks out for what sets off the grammar, until it starts.
    watch: Option<TriggerWatch>,
    phase: Phase,
    /// For guessing ahead from the sequence's own text.
    ngrams: Option<NgramIndex>,
    /// How many of the last `tokens` are guesses, still to be checked.
    draft: usize,
    /// How many of the guesses turned out right, once they've been checked.
    accepted: usize,
    /// Other runs of guesses checked in the same step, for an EAGLE head.
    branches: Vec<Branch>,
    /// Which of `branches` did better than the main guesses, once they've been checked.
    winner: Option<usize>,
    allowed: Option<Arc<TokenSet>>,
    text: TextStream,
    pending_logprobs: Vec<TokenLogprob>,
    events: UnboundedSender<Event>,
}

impl Sequence {
    /// Where RoPE puts token `pos`, for a prompt with images.
    fn position(&self, pos: usize) -> Option<[u32; 3]> {
        let m = self.params.multimodal.as_ref()?;
        Some(match m.positions.get(pos) {
            Some(&p) => p,
            None => [(pos as i64 + m.delta) as u32; 3],
        })
    }

    /// The embedding to use for token `pos` of a sequence with these settings and image
    /// embeddings, if it's part of an image. (Not a method, so that it only borrows those.)
    fn embedding<'a>(
        params: &GenerateParams,
        image_embeddings: &'a [Option<Vec<f32>>],
        pos: usize,
    ) -> Option<&'a [f32]> {
        let m = params.multimodal.as_ref()?;
        let (k, image) = (m.images.iter().enumerate())
            .find(|(_, image)| (image.start..image.start + image.tokens).contains(&pos))?;
        let embeddings = image_embeddings[k].as_ref()?;
        let dim = embeddings.len() / image.tokens;
        let at = (pos - image.start) * dim;
        embeddings.get(at..at + dim)
    }

    fn pending(&self) -> usize {
        self.tokens.len() - self.slots.len()
    }

    /// Whether the sequence is generating: everything but its newest token and any guesses after
    /// it has been through the model.
    fn is_decoding(&self) -> bool {
        self.pending() <= 1 + self.draft
    }

    /// Whether guessing ahead could work for this sequence: nothing about its next token depends
    /// on more than its scores.
    fn can_speculate(&self) -> bool {
        self.prompt_committed
            && self.constraint.is_none()
            && self.watch.is_none()
            && self.params.logprobs.is_none()
            && !self.params.reads_prompt()
            && self.params.multimodal.is_none()
            && match &self.phase {
                Phase::Answering => true,
                Phase::Thinking { .. } => self
                    .params
                    .thinking
                    .as_ref()
                    .is_none_or(|t| t.budget.is_none()),
                Phase::MayThink => false,
            }
    }

    fn is_prefilling(&self) -> bool {
        !self.prompt_committed
    }

    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_len,
            completion_tokens: self.generated,
            cached_tokens: self.cached_tokens.unwrap_or(0),
        }
    }

    /// The token the thinking budget forces next, if it's been used up.
    fn forced(&self) -> Option<u32> {
        let Phase::Thinking { recent, spent } = &self.phase else {
            return None;
        };
        let thinking = self.params.thinking.as_ref()?;
        let end = thinking.end_token?;
        if *spent < thinking.budget? {
            return None;
        }
        match thinking.newline_token {
            Some(newline) if recent.last() != Some(&b'\n') => Some(newline),
            _ => Some(end),
        }
    }

    /// Whether choosing the next token needs every token's score, rather than a shortlist.
    fn needs_all_logits(&self) -> bool {
        self.constraint.is_some()
            || self.params.logprobs.is_some()
            || self.forced().is_some()
            || !self.params.score_tokens.is_empty()
    }

    /// The tokens that may come next, if they're limited.
    fn allowed_tokens(&mut self, vocab_size: usize) -> Option<Arc<TokenSet>> {
        if let Some(token) = self.forced() {
            let mut only = TokenSet::new(vocab_size);
            only.insert(token);
            return Some(Arc::new(only));
        }
        let allowed = self.constraint.as_mut()?.allowed_tokens();
        match (&self.phase, &self.params.thinking) {
            // The answer has to follow the grammar, but it can think first.
            (
                Phase::MayThink,
                Some(Thinking {
                    start_token: Some(start),
                    ..
                }),
            ) => {
                let mut allowed = (*allowed).clone();
                allowed.insert(*start);
                Some(Arc::new(allowed))
            }
            _ => Some(allowed),
        }
    }
}

struct Engine {
    backend: Box<dyn Backend>,
    /// A small model that guesses tokens ahead for speculative decoding, if there is one. It
    /// keeps its keys and values in the same slots of its own pool as the model does in its.
    draft: Option<Box<dyn Backend>>,
    tokenizer: Arc<Tokenizer>,
    config: EngineConfig,
    stats: Arc<Stats>,
    vocab_size: usize,
    cache: PrefixCache,
    waiting: VecDeque<Sequence>,
    /// Oldest first.
    active: Vec<Sequence>,
    new_pages: Vec<u32>,
    /// LoRA adapters unloaded: those still to be freed once no request uses them, and all of
    /// them, which new requests can't ask for.
    retiring: Vec<u16>,
    removed: Vec<u16>,
}

impl Engine {
    fn new(
        backend: Box<dyn Backend>,
        draft: Option<Box<dyn Backend>>,
        tokenizer: Arc<Tokenizer>,
        config: EngineConfig,
        stats: Arc<Stats>,
        vocab_size: usize,
    ) -> Self {
        Self {
            cache: PrefixCache::new(config.cache_tokens, backend.page_size()),
            backend,
            draft,
            tokenizer,
            config,
            stats,
            vocab_size,
            waiting: VecDeque::new(),
            active: Vec::new(),
            new_pages: Vec::new(),
            retiring: Vec::new(),
            removed: Vec::new(),
        }
    }

    fn run(mut self, commands: mpsc::Receiver<Command>) {
        self.backend.attach();
        if let Some(draft) = &mut self.draft {
            draft.attach();
        }
        loop {
            if self.active.is_empty() && self.waiting.is_empty() {
                // Nothing to do: wait for something to arrive.
                match commands.recv() {
                    Ok(command) => self.handle(command),
                    Err(_) => return,
                }
            }
            while let Ok(command) = commands.try_recv() {
                self.handle(command);
            }
            self.free_adapters();
            // A bug shouldn't take the whole server down with it.
            let step = panic::catch_unwind(AssertUnwindSafe(|| self.step()));
            if step.is_err() {
                self.recover();
            }
        }
    }

    /// After a panic, nothing about the requests in progress can be trusted. Fail them and
    /// start again with an empty cache.
    fn recover(&mut self) {
        for seq in self.active.drain(..).chain(self.waiting.drain(..)) {
            let _ = seq
                .events
                .send(Event::Error("internal error while generating".to_string()));
        }
        self.cache = PrefixCache::new(self.config.cache_tokens, self.backend.page_size());
        self.update_gauges();
    }

    fn handle(&mut self, command: Command) {
        match command {
            Command::Submit { request, events } => self.enqueue(*request, events),
            Command::FlushCache => self.cache.clear(),
            Command::AddAdapter { adapter, done } => {
                let added = self.backend.add_adapter(&adapter);
                let _ = done.send(added.map_err(|err| format!("{err:#}")));
            }
            Command::RemoveAdapter(number) => {
                if !self.removed.contains(&number) {
                    self.removed.push(number);
                    self.retiring.push(number);
                }
            }
        }
    }

    /// Free the unloaded adapters that no request is using any more.
    fn free_adapters(&mut self) {
        let (active, waiting) = (&self.active, &self.waiting);
        let in_use = |number: u16| {
            (active.iter().chain(waiting.iter())).any(|seq| seq.params.adapter == number)
        };
        let free: Vec<u16> = (self.retiring.iter().copied())
            .filter(|&n| !in_use(n))
            .collect();
        for number in free {
            self.retiring.retain(|&n| n != number);
            if let Err(err) = self.backend.remove_adapter(number) {
                eprintln!("couldn't free LoRA adapter {number}: {err:#}");
            }
        }
    }

    fn enqueue(&mut self, request: Request, events: UnboundedSender<Event>) {
        let Request { tokens, params } = request;
        let prompt_len = tokens.len();
        let limit = self.config.ctx_size.min(self.config.cache_tokens);
        if tokens.is_empty() {
            let _ = events.send(Event::Error("the prompt is empty".to_string()));
            return;
        }
        if prompt_len >= limit {
            let _ = events.send(Event::Error(format!(
                "the prompt is {prompt_len} tokens but the context limit is {limit}"
            )));
            return;
        }
        if self.removed.contains(&params.adapter) {
            let _ = events.send(Event::Error("that LoRA adapter was unloaded".to_string()));
            return;
        }
        // An image's tokens are stand-ins, outside the vocabulary.
        let in_image = |pos: usize| {
            (params.multimodal.iter().flat_map(|m| &m.images))
                .any(|image| (image.start..image.start + image.tokens).contains(&pos))
        };
        if let Some((_, &bad)) = (tokens.iter().enumerate())
            .find(|&(pos, &t)| t as usize >= self.vocab_size && !in_image(pos))
        {
            let _ = events.send(Event::Error(format!(
                "token id {bad} is outside the vocabulary"
            )));
            return;
        }
        self.stats.requests.fetch_add(1, Relaxed);
        self.stats
            .prompt_tokens
            .fetch_add(prompt_len as u64, Relaxed);
        let strip = if params.strip_leading_space {
            self.tokenizer.leading_spaces_to_strip()
        } else {
            0
        };
        let phase = match &params.thinking {
            Some(thinking) if thinking.open => Phase::Thinking {
                recent: Vec::new(),
                spent: 0,
            },
            Some(thinking) if thinking.start_token.is_some() => Phase::MayThink,
            _ => Phase::Answering,
        };
        let (constraint, watch) = match phase {
            Phase::Thinking { .. } => (None, None),
            _ => params.start_grammar(strip > 0),
        };
        self.waiting.push_back(Sequence {
            tokens,
            slots: Vec::new(),
            draft_len: 0,
            image_embeddings: (params.multimodal.as_ref())
                .map_or(Vec::new(), |m| m.images.iter().map(|_| None).collect()),
            features: Vec::new(),
            feature_width: 0,
            pinned: None,
            prompt_len,
            prompt_committed: false,
            cached_tokens: None,
            generated: 0,
            take: 0,
            logits_row: None,
            sampled: 0,
            token_logprob: None,
            sampler: Sampler::new(params.sampling.clone(), self.vocab_size),
            constraint,
            watch,
            phase,
            ngrams: None,
            draft: 0,
            accepted: 0,
            branches: Vec::new(),
            winner: None,
            allowed: None,
            text: TextStream::new(params.stop_strings.clone(), strip),
            pending_logprobs: Vec::new(),
            params,
            events,
        });
    }

    /// One trip through the model.
    fn step(&mut self) {
        let start = Instant::now();
        self.drop_cancelled();
        self.admit();
        self.update_gauges();
        if self.active.is_empty() {
            return;
        }
        self.propose();
        if !self.plan_rows() {
            return;
        }

        // Images go through the vision encoder before the batch that first needs them.
        let mut failed = Vec::new();
        for (i, seq) in self.active.iter_mut().enumerate() {
            let Some(m) = seq.params.multimodal.clone() else {
                continue;
            };
            let end = seq.slots.len();
            for (k, image) in m.images.iter().enumerate() {
                let needed = image.start < end && end - seq.take < image.start + image.tokens;
                if needed && seq.image_embeddings[k].is_none() {
                    match self.backend.encode_image(&image.patches) {
                        Ok(embeddings) => seq.image_embeddings[k] = Some(embeddings),
                        Err(error) => {
                            failed.push((i, format!("{error:#}")));
                            break;
                        }
                    }
                }
            }
        }
        for (i, error) in failed.into_iter().rev() {
            let mut seq = self.active.remove(i);
            let _ = seq.events.send(Event::Error(error));
            self.retire(&mut seq);
        }
        if self.active.is_empty() {
            return;
        }

        // Branches are checked along with their main guesses, if those are in this step and
        // there's room.
        let page_size = self.cache.page_size();
        let mut room = self.config.max_batch;
        for seq in &mut self.active {
            room = room.saturating_sub(seq.take);
        }
        for seq in &mut self.active {
            let real = seq.tokens.len() - seq.draft;
            let rows: usize = seq.branches.iter().map(|b| b.rows(real).len()).sum();
            if seq.draft == 0 || seq.take != 1 + seq.draft || rows > room {
                Self::drop_branches(&mut self.cache, seq);
            }
            room = room.saturating_sub(rows);
        }
        let branch_lists: Vec<Vec<Vec<u32>>> = (self.active.iter())
            .map(|seq| {
                let real = seq.tokens.len() - seq.draft;
                (seq.branches.iter())
                    .map(|b| b.slots(&seq.slots, real + b.tokens.len(), page_size))
                    .collect()
            })
            .collect();

        // Run the batch.
        let mut rows = Vec::new();
        let mut logits_rows = 0;
        for (i, seq) in self.active.iter_mut().enumerate() {
            seq.logits_row = None;
            let end = seq.slots.len();
            // Scores for the newest real token, and after each guess.
            let first_scored = seq.tokens.len() - 1 - seq.draft;
            for pos in end - seq.take..end {
                let want_logits = pos >= first_scored;
                if want_logits && seq.logits_row.is_none() {
                    seq.logits_row = Some(logits_rows);
                }
                logits_rows += want_logits as usize;
                let all_logits = seq.needs_all_logits();
                let generated = seq.generated + pos.saturating_sub(first_scored);
                rows.push(Row {
                    adapter: seq.params.adapter,
                    token: seq.tokens[pos],
                    slots: &seq.slots[..=pos],
                    want_logits,
                    sampling: match (seq.params.embed, all_logits) {
                        (true, _) => LogitUse::Hidden,
                        (false, true) => LogitUse::All,
                        (false, false) => seq.sampler.logit_use(generated),
                    },
                    position: seq.position(pos),
                    embedding: Sequence::embedding(&seq.params, &seq.image_embeddings, pos),
                });
            }
            let real = seq.tokens.len() - seq.draft;
            for (b, branch) in seq.branches.iter_mut().enumerate() {
                let list = &branch_lists[i][b];
                for pos in branch.rows(real) {
                    let want_logits = pos >= real - 1 + branch.split;
                    if want_logits && pos == real - 1 + branch.split {
                        branch.logits_row = logits_rows;
                    }
                    logits_rows += want_logits as usize;
                    rows.push(Row {
                        adapter: seq.params.adapter,
                        token: match pos.checked_sub(real) {
                            None => seq.tokens[pos],
                            Some(offset) => branch.tokens[offset],
                        },
                        slots: &list[..=pos],
                        want_logits,
                        sampling: seq.sampler.logit_use(seq.generated + pos + 1 - real),
                        position: None,
                        embedding: None,
                    });
                }
            }
        }
        let forward_start = Instant::now();
        self.backend.forward(&rows);
        self.stats
            .forward_micros
            .fetch_add(forward_start.elapsed().as_micros() as u64, Relaxed);
        let row_count = rows.len();
        drop(rows);
        // An image's embeddings aren't needed once all its tokens are through the model.
        for seq in &mut self.active {
            let end = seq.slots.len();
            for (k, image) in (seq.params.multimodal.iter().flat_map(|m| &m.images)).enumerate() {
                if image.start + image.tokens <= end {
                    seq.image_embeddings[k] = None;
                }
            }
        }
        if self.eagle() {
            self.keep_features();
        }

        self.sample();
        self.advance();

        self.stats.steps.fetch_add(1, Relaxed);
        self.stats.rows.fetch_add(row_count as u64, Relaxed);
        self.stats
            .step_micros
            .fetch_add(start.elapsed().as_micros() as u64, Relaxed);
        self.update_gauges();
    }

    /// Whether the draft model is an EAGLE head.
    fn eagle(&self) -> bool {
        self.draft.is_some() && self.config.speculative.is_some_and(|s| s.eagle)
    }

    /// For an EAGLE head: keep the model's features from this step's rows, for the head to go
    /// through when it next guesses. They line up with positions from `draft_len`; if they
    /// wouldn't (the head missed some), it starts again from here.
    fn keep_features(&mut self) {
        let width = self.backend.features(0).len();
        if width == 0 {
            return;
        }
        let mut row = 0;
        for seq in &mut self.active {
            let first = seq.slots.len() - seq.take;
            let held = seq.features.len() / width;
            if seq.feature_width != width || seq.draft_len + held != first {
                seq.features.clear();
                seq.feature_width = width;
                seq.draft_len = first;
            }
            for _ in 0..seq.take {
                seq.features.extend_from_slice(self.backend.features(row));
                row += 1;
            }
            let real = seq.tokens.len() - seq.draft;
            for branch in &mut seq.branches {
                branch.features.clear();
                for _ in branch.rows(real) {
                    branch
                        .features
                        .extend_from_slice(self.backend.features(row));
                    row += 1;
                }
            }
        }
    }

    fn update_gauges(&self) {
        self.stats.running.store(self.active.len() as u64, Relaxed);
        self.stats.waiting.store(self.waiting.len() as u64, Relaxed);
        self.stats
            .cache_used
            .store(self.cache.cached() as u64, Relaxed);
    }

    /// Requests whose client has gone away don't need finishing.
    fn drop_cancelled(&mut self) {
        self.waiting.retain(|seq| !seq.events.is_closed());
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].events.is_closed() {
                let mut seq = self.active.remove(i);
                self.retire(&mut seq);
            } else {
                i += 1;
            }
        }
    }

    /// Start as many waiting requests as there's room for.
    fn admit(&mut self) {
        if self.config.schedule == SchedulePolicy::Lpm
            && (2..=LPM_MAX_QUEUE).contains(&self.waiting.len())
        {
            // Most of its prompt cached first; ties stay in the order they came in.
            let cache = &self.cache;
            let mut order: Vec<(usize, Sequence)> = self
                .waiting
                .drain(..)
                .map(|seq| {
                    let cacheable = seq.tokens.len() - 1;
                    let cached = cache.match_len(seq.params.adapter, &seq.tokens[..cacheable]);
                    (cached, seq)
                })
                .collect();
            order.sort_by_key(|(cached, _)| std::cmp::Reverse(*cached));
            self.waiting.extend(order.into_iter().map(|(_, seq)| seq));
        }
        let mut i = 0;
        while i < self.waiting.len() && self.active.len() < self.config.max_parallel {
            let seq = &self.waiting[i];
            // The last token is always run, so that there are logits to sample from. A model
            // with a state per sequence can't start part way along (see `Backend::recurrent`).
            let recurrent = self.backend.recurrent();
            let cacheable = match recurrent {
                true => 0,
                false => seq.tokens.len() - 1,
            };
            let adapter = seq.params.adapter;
            let cached = self.cache.match_len(adapter, &seq.tokens[..cacheable]);

            // If a prompt in progress shares a long beginning with this one, wait for it to
            // finish and reuse its work, instead of computing the same thing twice.
            let wait = !recurrent
                && self.active.iter().any(|other| {
                    other.is_prefilling()
                        && other.params.adapter == adapter
                        && common_prefix_len(&other.tokens, &seq.tokens)
                            >= cached + MIN_SHARED_PREFIX
                });
            if wait {
                i += 1;
                continue;
            }

            // Leave some room for the requests already running to grow.
            let needed = seq.tokens.len() - cached;
            let headroom = 16 * (self.active.len() + 1);
            if !self.active.is_empty() && needed + headroom > self.cache.available() {
                break; // out of memory for now, and it's first come, first served
            }
            let mut seq = self.waiting.remove(i).expect("index is in range");
            let pinned = self
                .cache
                .acquire(adapter, &seq.tokens[..cacheable], &mut seq.slots);
            seq.pinned = Some(pinned);
            // An EAGLE head can't go back over a cached prefix, which needs the model's
            // features, but it went through those same slots when they were computed.
            if self.config.speculative.is_some_and(|s| s.eagle) {
                seq.draft_len = seq.slots.len();
                seq.features.clear();
            }
            if seq.cached_tokens.is_none() {
                seq.cached_tokens = Some(seq.slots.len());
                self.stats
                    .cached_prompt_tokens
                    .fetch_add(seq.slots.len() as u64, Relaxed);
            }
            self.active.push(seq);
        }
    }

    /// Decide how many tokens each sequence runs this step and allocate their KV slots.
    /// Returns false if there's nothing to run.
    fn plan_rows(&mut self) -> bool {
        loop {
            let generating: usize = self
                .active
                .iter()
                .filter(|s| s.is_decoding())
                .map(Sequence::pending)
                .sum();
            let budget = self
                .config
                .max_batch
                .saturating_sub(generating)
                .max(MIN_PREFILL_ROWS);
            let mut prefill_left = budget;
            let mut needed = 0;
            let mut new_pages = 0;
            let page_size = self.cache.page_size();
            for seq in &mut self.active {
                let pending = seq.pending();
                seq.take = if seq.is_decoding() {
                    pending
                } else {
                    let take = pending.min(prefill_left);
                    prefill_left -= take;
                    take
                };
                needed += seq.take;
                let first = seq.slots.len();
                new_pages += (first + seq.take).div_ceil(page_size) - first.div_ceil(page_size);
            }
            if needed == 0 {
                return false;
            }

            self.new_pages.clear();
            if self.cache.allocate(new_pages, &mut self.new_pages) {
                let mut new_pages = self.new_pages.drain(..);
                for seq in &mut self.active {
                    let first = seq.slots.len();
                    for position in first..first + seq.take {
                        let page = match position % page_size {
                            0 => new_pages.next().expect("counted above"),
                            _ => seq.slots[position - 1] / page_size as u32,
                        };
                        seq.slots
                            .push(page * page_size as u32 + (position % page_size) as u32);
                    }
                }
                return true;
            }

            // The pool is full of slots that running sequences need. Put the newest one back in
            // the queue. Its work stays in the prefix cache, so unless that gets evicted, it
            // picks up where it left off.
            if self.active.len() <= 1 {
                let Some(mut seq) = self.active.pop() else {
                    return false;
                };
                Self::drop_branches(&mut self.cache, &mut seq);
                if seq.draft > 0 {
                    // Try again without the guesses, which may be what didn't fit.
                    let real = seq.tokens.len() - seq.draft;
                    seq.tokens.truncate(real);
                    seq.draft = 0;
                    self.active.push(seq);
                    continue;
                }
                let _ = seq.events.send(Event::Error(
                    "the KV cache is too small for this request".to_string(),
                ));
                self.retire(&mut seq);
                return false;
            }
            let mut seq = self.active.pop().expect("more than one is active");
            Self::drop_branches(&mut self.cache, &mut seq);
            let real = seq.tokens.len() - seq.draft;
            seq.tokens.truncate(real);
            seq.draft = 0;
            self.retire(&mut seq);
            seq.slots.clear();
            seq.draft_len = 0;
            seq.features.clear();
            seq.prompt_committed = false;
            self.stats.retractions.fetch_add(1, Relaxed);
            self.waiting.push_front(seq);
        }
    }

    /// Choose the next token for every sequence that has logits from this step.
    fn sample(&mut self) {
        // Working out which tokens a grammar allows can touch shared state, so it happens here.
        for seq in &mut self.active {
            if seq.logits_row.is_some() {
                seq.allowed = seq.allowed_tokens(self.vocab_size);
            }
        }
        let views: Vec<Vec<Logits>> = self
            .active
            .iter()
            .map(|seq| match (seq.params.reads_prompt(), seq.logits_row) {
                (false, Some(first)) => (first..first + 1 + seq.draft)
                    .map(|row| self.backend.logits(row))
                    .collect(),
                _ => Vec::new(),
            })
            .collect();
        // For each branch, the logits from its first row that checks a guess on.
        let branch_views: Vec<Vec<Vec<Logits>>> = (self.active.iter())
            .map(|seq| {
                (seq.branches.iter())
                    .map(|b| {
                        (b.logits_row..b.logits_row + b.tokens.len() - b.split + 1)
                            .map(|row| self.backend.logits(row))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let pool = self.backend.pool();
        pool.for_chunks(&mut self.active, 1, 2, |i, seq| {
            let seq = &mut seq[0];
            let Some(&logits) = views[i].first() else {
                return;
            };
            if seq.draft > 0 {
                // Sample each position as if the guesses before it were right, and keep the
                // guesses for as long as they're what came out.
                let real = seq.tokens.len() - seq.draft;
                seq.accepted = 0;
                for (offset, &logits) in views[i].iter().enumerate() {
                    let history = &seq.tokens[..real + offset];
                    let generated = seq.generated + offset;
                    seq.sampled = seq.sampler.sample(logits, history, generated, None);
                    if offset == seq.draft || seq.sampled != seq.tokens[real + offset] {
                        break;
                    }
                    seq.accepted += 1;
                }
                // A branch that splits off where the guesses taken so far went wrong, with what
                // came out there, may go further; and so on, for branches off branches.
                seq.winner = None;
                let mut path: Vec<u32> = seq.tokens[real..].to_vec();
                let mut tried = vec![false; branch_views[i].len()];
                loop {
                    let next = (0..tried.len()).find(|&k| {
                        let b = &seq.branches[k];
                        !tried[k]
                            && seq.accepted == b.split
                            && seq.sampled == b.tokens[b.split]
                            && path.len() >= b.split
                            && path[..b.split] == b.tokens[..b.split]
                    });
                    let Some(k) = next else {
                        break;
                    };
                    tried[k] = true;
                    let views = &branch_views[i][k];
                    let split = seq.branches[k].split;
                    let mut history = seq.tokens[..real].to_vec();
                    history.extend_from_slice(&seq.branches[k].tokens);
                    let length = seq.branches[k].tokens.len();
                    let mut accepted = split + 1;
                    let sampled = loop {
                        let generated = seq.generated + accepted;
                        let logits = views[accepted - split];
                        let sampled = (seq.sampler).sample(
                            logits,
                            &history[..real + accepted],
                            generated,
                            None,
                        );
                        if accepted == length || sampled != seq.branches[k].tokens[accepted] {
                            break sampled;
                        }
                        accepted += 1;
                    };
                    seq.winner = Some(k);
                    seq.accepted = accepted;
                    seq.sampled = sampled;
                    path = seq.branches[k].tokens.clone();
                }
                seq.token_logprob = None;
                return;
            }
            let allowed = seq.allowed.as_deref();
            seq.sampled = seq
                .sampler
                .sample(logits, &seq.tokens, seq.generated, allowed);
            seq.token_logprob = match (seq.params.logprobs, logits) {
                (Some(top), Logits::All(scores)) => Some(logprobs(scores, seq.sampled, top)),
                _ => None,
            };
        });
    }

    /// Act on the sampled tokens: stream them out, and finish sequences that are done.
    fn advance(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            let seq = &mut self.active[i];
            let mut finished = None;
            if seq.logits_row.is_some() {
                if !seq.prompt_committed {
                    // The prompt is done, so other requests can start using it. (Not with a
                    // state per sequence, which nothing else can use, and which is kept by the
                    // sequence's first slot, which committing could swap for a shared one.)
                    seq.prompt_committed = true;
                    let eagle = self.config.speculative.is_some_and(|s| s.eagle);
                    if !self.backend.recurrent() {
                        Self::commit_into(&mut self.cache, seq, eagle);
                    }
                }
                finished = match (seq.params.embed, seq.draft) {
                    (true, _) => {
                        let row = seq.logits_row.expect("checked above");
                        let hidden = self.backend.hidden(row).to_vec();
                        let _ = seq.events.send(Event::Embedding(hidden));
                        Some(FinishReason::Stop)
                    }
                    (false, _) if !seq.params.score_tokens.is_empty() => {
                        let row = seq.logits_row.expect("checked above");
                        let scores = match self.backend.logits(row) {
                            Logits::All(all) => {
                                // The log of the sum of the exponentials, less the largest
                                // score first so that nothing overflows.
                                let shift = match seq.params.score_logprobs {
                                    true => {
                                        let max = all.iter().copied().fold(f32::MIN, f32::max);
                                        let sum: f64 =
                                            all.iter().map(|&l| ((l - max) as f64).exp()).sum();
                                        max as f64 + sum.ln()
                                    }
                                    false => 0.0,
                                };
                                (seq.params.score_tokens.iter())
                                    .map(|&t| (all[t as usize] as f64 - shift) as f32)
                                    .collect()
                            }
                            Logits::Candidates(_) => unreachable!("scores need all the logits"),
                        };
                        let _ = seq.events.send(Event::Scores(scores));
                        Some(FinishReason::Stop)
                    }
                    (false, 0) => self.accept_token(i),
                    (false, _) => self.accept_guesses(i),
                };
            }
            match finished {
                Some(reason) => {
                    let mut seq = self.active.remove(i);
                    self.finish(&mut seq, reason);
                }
                None => i += 1,
            }
        }
    }

    /// Guess what comes next for the sequences that are generating, and add the guesses to their
    /// tokens to be checked in this step.
    fn propose(&mut self) {
        let Some(speculative) = self.config.speculative else {
            return;
        };
        let decoding = self.active.iter().filter(|s| s.is_decoding()).count();
        let per_sequence = speculative
            .draft_tokens
            .min(speculative.max_draft_rows / decoding.max(1));
        if self.eagle() {
            // Branches while there's room: each takes up to a row per guess and one more. Only
            // for a sequence decoding alone: a branch's rows are worked out again from where its
            // page starts, and with two to eight requests at once that cost more than branches
            // gained (Qwen3-4B on an RTX PRO 4000, greedy: 3 ahead with 6 runs against 4 ahead
            // with one, 177 against 200 tok/s at 2 requests, 340 against 388 at 5; alone, 115
            // against 108).
            let room = speculative.max_draft_rows / decoding.max(1) / (per_sequence + 1).max(1);
            let branches = match decoding <= 1 {
                true => speculative.branches.min(room.saturating_sub(1)),
                false => 0,
            };
            return self.propose_with_eagle(per_sequence * (decoding > 0) as usize, branches);
        }
        if decoding == 0 || per_sequence == 0 {
            return;
        }
        if self.draft.is_some() {
            return self.propose_with_draft(per_sequence);
        }
        let limit = self.config.ctx_size.min(self.config.cache_tokens);
        for seq in &mut self.active {
            if seq.draft > 0 || seq.pending() != 1 || !seq.can_speculate() {
                continue;
            }
            // The newest token counts against the length already; guesses past the end of what
            // the request allows would be wasted.
            let room = (seq.params.max_tokens.saturating_sub(seq.generated + 1))
                .min(limit.saturating_sub(seq.tokens.len() + 1));
            let index = seq.ngrams.get_or_insert_with(NgramIndex::default);
            index.update(&seq.tokens);
            let guesses = index.propose(&seq.tokens, per_sequence.min(room)).to_vec();
            seq.draft = guesses.len();
            seq.tokens.extend(guesses);
        }
    }

    /// Guess up to `per_sequence` tokens ahead for each sequence that's generating, with the draft
    /// model. It first catches up on the sequence's tokens that the model has been through
    /// since it last ran (in their own slots), then runs the newest token and each guess in turn
    /// in slots borrowed for the purpose. Each guess is sampled exactly as the model will sample
    /// that position (the same settings, and the same random draw), so the better the draft
    /// model, the more often the guesses turn out right.
    fn propose_with_draft(&mut self, per_sequence: usize) {
        let limit = self.config.ctx_size.min(self.config.cache_tokens);
        let chosen: Vec<usize> = (0..self.active.len())
            .filter(|&i| {
                let seq = &self.active[i];
                seq.draft == 0 && seq.pending() == 1 && seq.can_speculate()
            })
            .collect();
        if chosen.is_empty() {
            return;
        }
        let page_size = self.cache.page_size();
        let draft = self.draft.as_mut().expect("checked by the caller");

        // Catch up, a batch at a time.
        let budget = self.config.max_batch.max(1);
        loop {
            let mut rows = Vec::new();
            let mut taken = Vec::new();
            for &i in &chosen {
                let seq = &self.active[i];
                let start = seq.draft_len;
                let end = seq
                    .slots
                    .len()
                    .min(start + budget.saturating_sub(rows.len()));
                for pos in start..end {
                    // The model's adapters aren't the draft model's.
                    rows.push(Row {
                        token: seq.tokens[pos],
                        slots: &seq.slots[..=pos],
                        want_logits: false,
                        sampling: LogitUse::All,
                        adapter: 0,
                        position: None,
                        embedding: None,
                    });
                }
                taken.push((i, end));
            }
            if rows.is_empty() {
                break;
            }
            draft.forward(&rows);
            drop(rows);
            for (i, end) in taken {
                self.active[i].draft_len = end;
            }
        }

        // Borrow slots for the newest token and the guesses after it, page by page as the
        // sequence would use them.
        let mut borrowed: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut new_pages = Vec::new();
        for &i in &chosen {
            let seq = &self.active[i];
            let room = (seq.params.max_tokens.saturating_sub(seq.generated + 1))
                .min(limit.saturating_sub(seq.tokens.len() + 1))
                .min(per_sequence);
            if room == 0 {
                continue;
            }
            let first = seq.slots.len();
            let pages = (first + room).div_ceil(page_size) - first.div_ceil(page_size);
            new_pages.clear();
            if !self.cache.allocate(pages, &mut new_pages) {
                continue;
            }
            let mut fresh = new_pages.iter().copied();
            let mut slots = Vec::with_capacity(room);
            for position in first..first + room {
                let page = match position % page_size {
                    0 => fresh.next().expect("counted above"),
                    _ => match slots.last() {
                        Some(&slot) => slot / page_size as u32,
                        None => seq.slots[position - 1] / page_size as u32,
                    },
                };
                slots.push(page * page_size as u32 + (position % page_size) as u32);
            }
            borrowed.push((i, slots));
        }

        // The newest token, then each guess in turn.
        let longest = borrowed
            .iter()
            .map(|(_, slots)| slots.len())
            .max()
            .unwrap_or(0);
        let mut lists: Vec<Vec<u32>> = Vec::new();
        for round in 0..longest {
            lists.clear();
            let going: Vec<usize> = (0..borrowed.len())
                .filter(|&b| round < borrowed[b].1.len())
                .collect();
            for &b in &going {
                let (i, slots) = &borrowed[b];
                let seq = &self.active[*i];
                let mut list = seq.slots.clone();
                list.extend_from_slice(&slots[..=round]);
                lists.push(list);
            }
            let rows: Vec<Row> = (going.iter().zip(&lists))
                .map(|(&b, list)| {
                    let seq = &self.active[borrowed[b].0];
                    Row {
                        token: *seq.tokens.last().expect("a sequence has tokens"),
                        slots: list,
                        want_logits: true,
                        sampling: seq.sampler.logit_use(seq.generated + round),
                        adapter: 0,
                        position: None,
                        embedding: None,
                    }
                })
                .collect();
            draft.forward(&rows);
            drop(rows);
            for (row, &b) in going.iter().enumerate() {
                let seq = &mut self.active[borrowed[b].0];
                let logits = draft.logits(row);
                let guess = seq
                    .sampler
                    .sample(logits, &seq.tokens, seq.generated + round, None);
                seq.tokens.push(guess);
                seq.draft += 1;
            }
        }

        // Give the borrowed slots back: the model gets its own when it checks the guesses.
        for (i, slots) in borrowed {
            let first = self.active[i].slots.len();
            for (offset, slot) in slots.iter().enumerate() {
                if (first + offset).is_multiple_of(page_size) {
                    self.cache.free_page(slot / page_size as u32);
                }
            }
        }
    }

    /// Guess up to `per_sequence` tokens ahead for each sequence that's generating, with an EAGLE
    /// head. First the head goes through the positions the model has been through since it last
    /// ran, every sequence's, each with the model's features there and the token after it; for
    /// a sequence that's to guess, the last of those (its newest token) gives the first guess.
    /// Then each further guess comes from the head's own output for the guess before, in slots
    /// borrowed for the purpose, as with a draft model, and is sampled exactly as the model
    /// will sample that position.
    fn propose_with_eagle(&mut self, per_sequence: usize, branches: usize) {
        let limit = self.config.ctx_size.min(self.config.cache_tokens);
        // How many guesses each sequence makes.
        let wants: Vec<usize> = (self.active.iter())
            .map(|seq| {
                let ready = seq.draft == 0
                    && seq.pending() == 1
                    && seq.can_speculate()
                    && seq.draft_len + seq.features.len() / seq.feature_width.max(1)
                        == seq.slots.len()
                    && !seq.features.is_empty();
                match ready {
                    false => 0,
                    true => (seq.params.max_tokens.saturating_sub(seq.generated + 1))
                        .min(limit.saturating_sub(seq.tokens.len() + 1))
                        .min(per_sequence),
                }
            })
            .collect();
        let draft = self.draft.as_mut().expect("checked by the caller");
        let dim = self
            .active
            .iter()
            .map(|s| s.feature_width)
            .max()
            .unwrap_or(0)
            / 3;
        // The head's output for each guessing sequence's last row, for its next guess.
        let mut outputs: Vec<Vec<f32>> = vec![Vec::new(); self.active.len()];
        // For branches: the other choices for each sequence's newest guess, and how likely the
        // main guesses so far are.
        let mut forks: Vec<(Vec<(f32, u32)>, f32)> = vec![(Vec::new(), 0.0); self.active.len()];
        let mut scores = vec![0.0f32; self.active.len()];
        // Branches' other choices for their newest guesses: (branch, choices) for each sequence.
        let mut branch_forks: Vec<Vec<(usize, Vec<(f32, u32)>)>> =
            vec![Vec::new(); self.active.len()];

        // Go through what's new, a batch at a time.
        let budget = self.config.max_batch.max(1);
        let mut hidden = Vec::new();
        loop {
            let mut rows = Vec::new();
            let mut taken = Vec::new();
            hidden.clear();
            for (i, seq) in self.active.iter().enumerate() {
                let width = seq.feature_width;
                if width == 0 || seq.features.is_empty() {
                    continue;
                }
                let held = seq.features.len() / width;
                // A position's pair needs the token after it.
                let usable = held.min((seq.tokens.len() - 1).saturating_sub(seq.draft_len));
                let count = usable.min(budget.saturating_sub(rows.len()));
                if count == 0 {
                    continue;
                }
                for offset in 0..count {
                    let position = seq.draft_len + offset;
                    let last = wants[i] > 0 && position + 1 == seq.slots.len();
                    rows.push(Row {
                        token: seq.tokens[position + 1],
                        slots: &seq.slots[..=position],
                        want_logits: last,
                        sampling: head_use(seq.sampler.logit_use(seq.generated), branches),
                        adapter: 0,
                        position: None,
                        embedding: None,
                    });
                }
                hidden.extend_from_slice(&seq.features[..count * width]);
                taken.push((i, count, rows.len() - 1));
            }
            if rows.is_empty() {
                break;
            }
            let width = 3 * dim;
            let ran = draft.set_hidden_inputs(width, &hidden).is_ok();
            if ran {
                draft.forward(&rows);
            }
            drop(rows);
            let mut logit_row = 0;
            for (i, count, last_row) in taken {
                let seq = &mut self.active[i];
                let width = seq.feature_width;
                seq.features.drain(..count * width);
                seq.draft_len += count;
                if ran && wants[i] > 0 && seq.draft_len == seq.slots.len() {
                    let logits = draft.logits(logit_row);
                    logit_row += 1;
                    let guess = seq.sampler.sample(logits, &seq.tokens, seq.generated, None);
                    seq.tokens.push(guess);
                    seq.draft += 1;
                    outputs[i] = draft.features(last_row).to_vec();
                    if branches > 0 {
                        forks[i] = alternatives(logits, guess, 0.0, branches);
                        scores[i] = forks[i].1;
                    }
                }
            }
            if !ran {
                return;
            }
        }

        // Borrow slots for the guesses after the first, page by page as the sequence would use
        // them: the head's guess from its output at position p is for position p + 2.
        let page_size = self.cache.page_size();
        let mut borrowed: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut new_pages = Vec::new();
        for (i, seq) in self.active.iter().enumerate() {
            let more = wants[i].saturating_sub(1);
            if seq.draft == 0 || more == 0 || outputs[i].is_empty() {
                continue;
            }
            let first = seq.slots.len();
            let pages = (first + more).div_ceil(page_size) - first.div_ceil(page_size);
            new_pages.clear();
            if !self.cache.allocate(pages, &mut new_pages) {
                continue;
            }
            let mut fresh = new_pages.iter().copied();
            let mut slots = Vec::with_capacity(more);
            for position in first..first + more {
                let page = match position % page_size {
                    0 => fresh.next().expect("counted above"),
                    _ => match slots.last() {
                        Some(&slot) => slot / page_size as u32,
                        None => seq.slots[position - 1] / page_size as u32,
                    },
                };
                slots.push(page * page_size as u32 + (position % page_size) as u32);
            }
            borrowed.push((i, slots));
        }

        // Each further guess in turn, for the main guesses and their branches.
        let longest = borrowed.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
        let main_backend = &mut self.backend;
        let mut lists: Vec<Vec<u32>> = Vec::new();
        for round in 0..=longest {
            // Branches off the guesses just made, the main ones' and the branches', most likely
            // first.
            if branches > 0 {
                for &(i, ref slots) in &borrowed {
                    let seq = &mut self.active[i];
                    let mut candidates: Vec<(f32, u32, Option<usize>)> = Vec::new();
                    let (choices, _) = std::mem::take(&mut forks[i]);
                    if seq.draft - 1 == round && seq.draft == round + 1 {
                        candidates.extend(choices.into_iter().map(|(p, t)| (p, t, None)));
                    }
                    for (k, choices) in std::mem::take(&mut branch_forks[i]) {
                        candidates.extend(choices.into_iter().map(|(p, t)| (p, t, Some(k))));
                    }
                    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let first = seq.slots.len();
                    let head_list: Vec<u32> = seq.slots.iter().chain(slots).copied().collect();
                    let real = seq.tokens.len() - seq.draft;
                    for (score, token, parent) in candidates {
                        if seq.branches.len() >= branches {
                            break;
                        }
                        let split = round;
                        let (mut tokens, head_source, own_from, hidden) = match parent {
                            None => (
                                seq.tokens[real..real + split].to_vec(),
                                head_list.clone(),
                                None,
                                outputs[i].clone(),
                            ),
                            Some(k) => {
                                let parent = &seq.branches[k];
                                (
                                    parent.tokens[..split].to_vec(),
                                    parent.slots(&head_list, first + split, page_size),
                                    Some(parent.own_from),
                                    parent.hidden.clone(),
                                )
                            }
                        };
                        tokens.push(token);
                        let Some(branch) = new_branch(
                            &mut self.cache,
                            [main_backend.as_mut(), draft.as_mut()],
                            [&seq.slots, &head_source],
                            first,
                            tokens,
                            wants[i],
                            hidden,
                            own_from,
                            score,
                        ) else {
                            break;
                        };
                        seq.branches.push(branch);
                    }
                }
            }
            if round == longest {
                break;
            }
            lists.clear();
            hidden.clear();
            // (sequence, branch or main) for each row.
            let mut going: Vec<(usize, Option<usize>)> = Vec::new();
            for (i, slots) in &borrowed {
                if round >= slots.len() {
                    continue;
                }
                let seq = &self.active[*i];
                let mut list = seq.slots.clone();
                list.extend_from_slice(&slots[..=round]);
                lists.push(list);
                hidden.extend_from_slice(&outputs[*i]);
                going.push((*i, None));
                let head_list: Vec<u32> = seq.slots.iter().chain(slots).copied().collect();
                for (k, branch) in seq.branches.iter().enumerate() {
                    if branch.split <= round {
                        let end = seq.slots.len() + round + 1;
                        lists.push(branch.slots(&head_list, end, page_size));
                        hidden.extend_from_slice(&branch.hidden);
                        going.push((*i, Some(k)));
                    }
                }
            }
            let rows: Vec<Row> = (going.iter().zip(&lists))
                .map(|(&(i, branch), list)| {
                    let seq = &self.active[i];
                    let token = match branch {
                        None => *seq.tokens.last().expect("a sequence has tokens"),
                        Some(k) => seq.branches[k].tokens[round],
                    };
                    Row {
                        token,
                        slots: list,
                        want_logits: true,
                        sampling: head_use(
                            seq.sampler.logit_use(seq.generated + round + 1),
                            branches,
                        ),
                        adapter: 0,
                        position: None,
                        embedding: None,
                    }
                })
                .collect();
            if draft.set_hidden_inputs(dim, &hidden).is_err() {
                break;
            }
            draft.forward(&rows);
            drop(rows);
            for (row, &(i, branch)) in going.iter().enumerate() {
                let seq = &mut self.active[i];
                let logits = draft.logits(row);
                let generated = seq.generated + round + 1;
                match branch {
                    None => {
                        let guess = (seq.sampler).sample(logits, &seq.tokens, generated, None);
                        seq.tokens.push(guess);
                        seq.draft += 1;
                        outputs[i] = draft.features(row).to_vec();
                        if branches > seq.branches.len() {
                            forks[i] = alternatives(logits, guess, scores[i], branches);
                            scores[i] = forks[i].1;
                        }
                    }
                    Some(k) => {
                        let real = seq.tokens.len() - seq.draft;
                        let mut history = seq.tokens[..real].to_vec();
                        history.extend_from_slice(&seq.branches[k].tokens);
                        let guess = (seq.sampler).sample(logits, &history, generated, None);
                        let room = branches.saturating_sub(seq.branches.len());
                        let branch = &mut seq.branches[k];
                        branch.tokens.push(guess);
                        branch.hidden = draft.features(row).to_vec();
                        if room > 0 {
                            let (choices, with_guess) =
                                alternatives(logits, guess, branch.score, room);
                            branch.score = with_guess;
                            if !choices.is_empty() {
                                branch_forks[i].push((k, choices));
                            }
                        }
                    }
                }
            }
        }

        // Give the borrowed slots back: the model gets its own when it checks the guesses.
        for (i, slots) in borrowed {
            let first = self.active[i].slots.len();
            for (offset, slot) in slots.iter().enumerate() {
                if (first + offset).is_multiple_of(page_size) {
                    self.cache.free_page(slot / page_size as u32);
                }
            }
        }
    }

    /// Take the guesses that were right, then the token sampled after them, and forget the rest.
    fn accept_guesses(&mut self, index: usize) -> Option<FinishReason> {
        let seq = &mut self.active[index];
        if let Some(k) = seq.winner.take() {
            Self::take_branch(&mut self.cache, seq, k);
        }
        Self::drop_branches(&mut self.cache, seq);
        let real = seq.tokens.len() - seq.draft;
        let accepted = seq.accepted;
        let mut taken: Vec<u32> = seq.tokens[real..real + accepted].to_vec();
        taken.push(seq.sampled);
        self.stats
            .drafted_tokens
            .fetch_add(seq.draft as u64, Relaxed);
        self.stats
            .accepted_tokens
            .fetch_add(accepted as u64, Relaxed);
        seq.tokens.truncate(real);
        seq.draft = 0;
        seq.accepted = 0;
        // The right guesses are through the model already; the rest leave their slots unused.
        Self::truncate_slots(&mut self.cache, seq, real + accepted);
        for token in taken {
            self.active[index].sampled = token;
            if let Some(reason) = self.accept_token(index) {
                let seq = &mut self.active[index];
                let keep = seq.tokens.len().min(seq.slots.len());
                Self::truncate_slots(&mut self.cache, seq, keep);
                return Some(reason);
            }
        }
        None
    }

    /// Forget a sequence's branches, giving back their pages.
    fn drop_branches(cache: &mut PrefixCache, seq: &mut Sequence) {
        for branch in seq.branches.drain(..) {
            for page in branch.pages {
                cache.free_page(page);
            }
        }
        seq.winner = None;
    }

    /// Make branch `k`'s guesses the sequence's own, with their slots and the model's features.
    fn take_branch(cache: &mut PrefixCache, seq: &mut Sequence, k: usize) {
        let page_size = cache.page_size();
        let branch = seq.branches.swap_remove(k);
        let real = seq.tokens.len() - seq.draft;
        seq.tokens.truncate(real);
        seq.tokens.extend_from_slice(&branch.tokens);
        seq.draft = branch.tokens.len();
        // Its own pages take over from the page where it split off.
        let own = branch.own_from;
        let mut position = own;
        while position < seq.slots.len() {
            cache.free_page(seq.slots[position] / page_size as u32);
            position += page_size;
        }
        seq.slots.truncate(own);
        let end = real + branch.tokens.len();
        seq.slots
            .extend((own..end).map(|p| branch.slot(p, page_size)));
        let start = branch.rows(real).start;
        if seq.feature_width > 0 && seq.draft_len <= start {
            let kept = (start - seq.draft_len) * seq.feature_width;
            if seq.features.len() >= kept {
                seq.features.truncate(kept);
                seq.features.extend_from_slice(&branch.features);
            }
        }
    }

    /// Shorten a sequence's KV slots to `keep`, giving back pages that held only what's gone.
    fn truncate_slots(cache: &mut PrefixCache, seq: &mut Sequence, keep: usize) {
        if seq.slots.len() <= keep {
            return;
        }
        let page_size = cache.page_size();
        let mut position = keep.div_ceil(page_size) * page_size;
        while position < seq.slots.len() {
            cache.free_page(seq.slots[position] / page_size as u32);
            position += page_size;
        }
        seq.slots.truncate(keep);
        seq.draft_len = seq.draft_len.min(keep);
        let kept = keep - seq.draft_len;
        seq.features.truncate(kept * seq.feature_width);
    }

    /// Add the sampled token to its sequence. Returns why the sequence ended, if it has.
    fn accept_token(&mut self, index: usize) -> Option<FinishReason> {
        let seq = &mut self.active[index];
        let token = seq.sampled;
        seq.generated += 1;
        self.stats.generated_tokens.fetch_add(1, Relaxed);
        if let Some(logprob) = seq.token_logprob.take() {
            seq.pending_logprobs.push(logprob);
        }
        if !seq.params.ignore_eos && seq.params.stop_tokens.contains(&token) {
            return Some(FinishReason::Stop);
        }
        seq.tokens.push(token);
        let mut answering = true;
        let mut finished_thinking = false;
        match &mut seq.phase {
            Phase::MayThink => {
                let start = seq.params.thinking.as_ref().and_then(|t| t.start_token);
                if start == Some(token) {
                    // The grammar waits until the thinking is done, and then starts afresh.
                    seq.phase = Phase::Thinking {
                        recent: Vec::new(),
                        spent: 0,
                    };
                    seq.constraint = None;
                    seq.watch = None;
                    answering = false;
                } else {
                    seq.phase = Phase::Answering;
                }
            }
            Phase::Thinking { recent, spent } => {
                answering = false;
                *spent += 1;
                recent.extend_from_slice(&self.tokenizer.token_bytes(token));
                let end = seq.params.thinking.as_ref().map_or("", |t| t.end.as_str());
                let end = end.as_bytes();
                if !end.is_empty() && recent.windows(end.len()).any(|w| w == end) {
                    finished_thinking = true;
                } else {
                    let excess = recent.len().saturating_sub(end.len().max(2) - 1);
                    recent.drain(..excess);
                }
            }
            Phase::Answering => {}
        }
        if finished_thinking {
            seq.phase = Phase::Answering;
            (seq.constraint, seq.watch) = seq.params.start_grammar(false);
        }
        if !answering {
            // Thinking isn't held to the grammar.
        } else if let Some(constraint) = &mut seq.constraint {
            constraint.advance(token);
        } else if let Some(watch) = &mut seq.watch
            && let Some(written) = watch.push(
                &self.tokenizer.token_bytes(token),
                &seq.params.grammar_triggers,
            )
        {
            seq.watch = None;
            let grammar = seq.params.grammar.as_ref().expect("it has a trigger");
            let stop_tokens = seq.params.stop_tokens.iter().copied().collect();
            let mut constraint = grammar.start(false, stop_tokens);
            // If it can't fit, this wasn't what the trigger looked for after all.
            if constraint.feed(&written) {
                seq.constraint = Some(constraint);
            }
        }

        let hidden = seq.params.skip_special_tokens
            && self.tokenizer.is_special(token)
            && !seq.params.keep_tokens.contains(&token);
        let piece = match hidden {
            true => Vec::new(),
            false => self.tokenizer.token_bytes(token),
        };
        let (text, stopped) = seq.text.push(&piece);
        if !text.is_empty() {
            let logprobs = std::mem::take(&mut seq.pending_logprobs);
            let _ = seq.events.send(Event::Text { text, logprobs });
        }
        let limit = self.config.ctx_size.min(self.config.cache_tokens);
        if stopped {
            Some(FinishReason::Stop)
        } else if seq.generated >= seq.params.max_tokens || seq.tokens.len() >= limit {
            Some(FinishReason::Length)
        } else {
            None
        }
    }

    fn finish(&mut self, seq: &mut Sequence, reason: FinishReason) {
        let text = seq.text.finish();
        let logprobs = std::mem::take(&mut seq.pending_logprobs);
        if !text.is_empty() || !logprobs.is_empty() {
            let _ = seq.events.send(Event::Text { text, logprobs });
        }
        let _ = seq.events.send(Event::Done {
            reason,
            usage: seq.usage(),
            stop_string: seq.text.matched.take(),
        });
        self.retire(seq);
    }

    /// Hand what a sequence has computed to the prefix cache, and let go of what it held.
    fn retire(&mut self, seq: &mut Sequence) {
        Self::drop_branches(&mut self.cache, seq);
        Self::commit_into(&mut self.cache, seq, false);
        if let Some(pinned) = seq.pinned.take() {
            self.cache.release(pinned);
        }
        // Only whole pages go in the cache, so a page still being filled is simply given back.
        let page_size = self.cache.page_size();
        if !seq.slots.len().is_multiple_of(page_size) {
            let last = seq.slots[seq.slots.len() - 1];
            self.cache.free_page(last / page_size as u32);
        }
    }

    /// Give the sequence's computed tokens to the prefix cache, as far as whole pages go.
    fn commit_into(cache: &mut PrefixCache, seq: &mut Sequence, eagle: bool) {
        // Committing can swap the sequence's slots for shared ones, which the draft model may
        // not have been through, so it starts again (going over the same tokens is harmless).
        // An EAGLE head can't, without the model's features, but it went through the shared
        // slots when they were computed, for the same tokens.
        if !eagle {
            seq.draft_len = 0;
        }
        if let Some(pinned) = seq.pinned {
            let whole = seq.slots.len() - seq.slots.len() % cache.page_size();
            let adapter = seq.params.adapter;
            seq.pinned = Some(cache.commit(
                adapter,
                pinned,
                &seq.tokens[..whole],
                &mut seq.slots[..whole],
            ));
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The log-probability of `token`, plus the `top` most likely tokens and theirs.
fn logprobs(logits: &[f32], token: u32, top: usize) -> TokenLogprob {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
    let mut best: Vec<(u32, f32)> = Vec::new();
    if top > 0 {
        let mut all: Vec<(u32, f32)> = (0..logits.len() as u32)
            .zip(logits.iter().copied())
            .collect();
        let by_logit_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
        if top < all.len() {
            all.select_nth_unstable_by(top - 1, by_logit_desc);
            all.truncate(top);
        }
        all.sort_unstable_by(by_logit_desc);
        best = all.into_iter().map(|(t, l)| (t, l - log_sum)).collect();
    }
    TokenLogprob {
        token,
        logprob: logits[token as usize] - log_sum,
        top: best,
    }
}

/// Watches a reply for the text that sets off its grammar.
struct TriggerWatch {
    /// The end of the reply so far, as much as a trigger could still be spread across.
    recent: Vec<u8>,
    /// Nothing but whitespace has been written so far.
    at_start: bool,
}

impl TriggerWatch {
    fn new() -> Self {
        Self {
            recent: Vec::new(),
            at_start: true,
        }
    }

    /// Add the next token. If a trigger has appeared, returns everything from there on.
    fn push(&mut self, bytes: &[u8], triggers: &[GrammarTrigger]) -> Option<Vec<u8>> {
        self.recent.extend_from_slice(bytes);
        let first_text = self.recent.iter().position(|b| !b.is_ascii_whitespace());
        let found = triggers
            .iter()
            .filter_map(|trigger| {
                let text = trigger.text.as_bytes();
                if trigger.at_start {
                    let start = first_text.filter(|_| self.at_start)?;
                    self.recent[start..].starts_with(text).then_some(start)
                } else {
                    self.recent.windows(text.len()).position(|w| w == text)
                }
            })
            .min();
        if let Some(start) = found {
            return Some(self.recent[start..].to_vec());
        }
        self.at_start &= first_text.is_none();
        let longest = triggers.iter().map(|t| t.text.len()).max().unwrap_or(1);
        let excess = self.recent.len().saturating_sub(longest - 1);
        self.recent.drain(..excess);
        None
    }
}

/// Turns token bytes into text for the client: holds back incomplete UTF-8 characters, and any
/// text that might turn out to be the start of a stop string.
struct TextStream {
    utf8: Vec<u8>,
    held: String,
    stops: Vec<String>,
    /// Leading spaces still to remove from the start of the reply.
    strip: usize,
    /// Everything has been decided; ignore further input.
    stopped: bool,
    /// The stop string that was found.
    matched: Option<String>,
}

impl TextStream {
    fn new(stops: Vec<String>, strip: usize) -> Self {
        Self {
            utf8: Vec::new(),
            held: String::new(),
            stops,
            strip,
            stopped: false,
            matched: None,
        }
    }

    /// Add bytes. Returns the text that's safe to send, and whether a stop string was found.
    fn push(&mut self, bytes: &[u8]) -> (String, bool) {
        let decoded = self.decode(bytes);
        self.hold_back(decoded)
    }

    fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        let rest = String::from_utf8_lossy(&std::mem::take(&mut self.utf8)).into_owned();
        let (mut text, _) = self.hold_back(rest);
        text.push_str(&std::mem::take(&mut self.held));
        text
    }

    fn decode(&mut self, bytes: &[u8]) -> String {
        self.utf8.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.utf8) {
                Ok(text) => {
                    out.push_str(text);
                    self.utf8.clear();
                    return out;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.utf8[..valid]).expect("just checked"));
                    match err.error_len() {
                        None => {
                            // An incomplete character at the end: wait for the rest.
                            self.utf8.drain(..valid);
                            return out;
                        }
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.utf8.drain(..valid + bad);
                        }
                    }
                }
            }
        }
    }

    fn hold_back(&mut self, mut decoded: String) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        while self.strip > 0 && !decoded.is_empty() {
            if decoded.starts_with(' ') {
                decoded.remove(0);
                self.strip -= 1;
            } else {
                self.strip = 0;
            }
        }
        self.held.push_str(&decoded);
        let found = self
            .stops
            .iter()
            .filter_map(|stop| self.held.find(stop.as_str()).map(|at| (at, stop)))
            .min_by_key(|&(at, _)| at);
        if let Some((at, stop)) = found {
            self.stopped = true;
            self.matched = Some(stop.clone());
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let keep = self
            .stops
            .iter()
            .map(|stop| partial_match_len(&self.held, stop))
            .max()
            .unwrap_or(0);
        let tail = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, tail), false)
    }
}

/// The length of the longest end of `text` that's the beginning of `stop`.
pub(crate) fn partial_match_len(text: &str, stop: &str) -> usize {
    (1..stop.len().min(text.len() + 1))
        .rev()
        .find(|&n| stop.is_char_boundary(n) && text.ends_with(&stop[..n]))
        .unwrap_or(0)
}

/// For an EAGLE head's rows with `branches`: candidates wide enough to show the head's other
/// likely choices too. Ones further behind than the best could never change which token is drawn,
/// so the guesses stay the same.
fn head_use(use_: LogitUse, branches: usize) -> LogitUse {
    match use_ {
        LogitUse::Candidates { gap, limit } if branches > 0 => LogitUse::Candidates {
            gap: gap.max(-MIN_BRANCH_PROBABILITY.ln() + 1.0),
            limit: if limit == 0 {
                0
            } else {
                limit.max(branches + 1)
            },
        },
        other => other,
    }
}

/// The least likely a branch's guesses can look to the head for it to be checked.
const MIN_BRANCH_PROBABILITY: f32 = 0.05;

/// The head's other choices for a guess, after `guess`: up to `n` of them as likely as
/// MIN_BRANCH_PROBABILITY with the guesses before (whose log probability is `before`), best
/// first, as `(log probability with the guesses before, token)`. Also the log probability of the
/// guesses with `guess`.
fn alternatives(logits: Logits, guess: u32, before: f32, n: usize) -> (Vec<(f32, u32)>, f32) {
    let mut scored: Vec<(f32, u32)> = match logits {
        Logits::All(all) => all
            .iter()
            .enumerate()
            .map(|(t, &x)| (x, t as u32))
            .collect(),
        Logits::Candidates(candidates) => candidates.to_vec(),
    };
    let best = scored.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = scored.iter().map(|c| (c.0 - best).exp()).sum();
    let log_total = best + total.ln();
    let with_guess = scored
        .iter()
        .find(|c| c.1 == guess)
        .map_or(f32::NEG_INFINITY, |c| before + c.0 - log_total);
    let floor = MIN_BRANCH_PROBABILITY.ln();
    scored.retain(|c| c.1 != guess && before + c.0 - log_total >= floor);
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(n);
    let choices = scored
        .into_iter()
        .map(|(x, t)| (before + x - log_total, t))
        .collect();
    (choices, with_guess)
}

/// A branch with `tokens` (the last one where it splits off), its pages allocated and the
/// keys and values from the start of the page where it splits off copied in, for the model and
/// the head: `backends` and `slots` are each's, the model's for the sequence's real tokens, the
/// head's for those and the main guesses. `first` is the position of the sequence's newest real
/// token, and the model's rows for the branch go up to position `first + length`.
#[allow(clippy::too_many_arguments)]
fn new_branch(
    cache: &mut PrefixCache,
    backends: [&mut dyn Backend; 2],
    slots: [&[u32]; 2],
    first: usize,
    tokens: Vec<u32>,
    length: usize,
    hidden: Vec<f32>,
    own_from: Option<usize>,
    score: f32,
) -> Option<Branch> {
    let page_size = cache.page_size();
    let split = tokens.len() - 1;
    // The head's first row for the branch.
    let start = first + split;
    let own_from = own_from.unwrap_or(start / page_size * page_size);
    let count = (first + length + 1).div_ceil(page_size) - own_from / page_size;
    let mut pages = Vec::new();
    if !cache.allocate(count, &mut pages) {
        return None;
    }
    let [model, head] = backends;
    // The head's keys and values from `own_from` to the split.
    let head_pages: Vec<(u32, u32)> = (own_from..start)
        .step_by(page_size)
        .zip(&pages)
        .map(|(position, &page)| (slots[1][position] / page_size as u32, page))
        .collect();
    let copied = own_from == start
        || (head.copy_pages(&head_pages).is_ok()
            && (own_from >= first
                || model
                    .copy_pages(&[(slots[0][own_from] / page_size as u32, pages[0])])
                    .is_ok()));
    if !copied {
        for page in pages {
            cache.free_page(page);
        }
        return None;
    }
    Some(Branch {
        tokens,
        split,
        own_from,
        pages,
        hidden,
        logits_row: 0,
        features: Vec::new(),
        score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn media_input(kind: crate::config::VisionKind) -> crate::vision::ImageInput {
        let preprocessor = crate::vision::Preprocessor {
            min_pixels: 0,
            max_pixels: 1 << 30,
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 2,
            mean: [0.0; 3],
            std: [1.0; 3],
            fixed: None,
            tiles: None,
        };
        crate::vision::ImageInput {
            preprocessor: preprocessor.clone(),
            video: preprocessor,
            kind,
            image_token: 10,
            video_token: Some(11),
            vision_start: Some(1),
            vision_end: Some(2),
            merge: 2,
            tokens_per_second: 2.0,
            wrap: None,
            plain_positions: false,
        }
    }

    fn video(frames: usize, fps: f64) -> crate::vision::Patches {
        let picture = crate::vision::Picture {
            width: 8,
            height: 4,
            rgb: vec![0; 8 * 4 * 3],
        };
        let input = media_input(crate::config::VisionKind::Qwen2);
        (input.video)
            .prepare_video(
                &vec![picture; frames],
                fps,
                crate::config::VisionKind::Qwen2,
            )
            .unwrap()
    }

    #[test]
    fn videos_take_positions_in_time() {
        // 4 frames at 1 fps: 2 groups of 2 x 1 tokens, 2 s apart.
        let tokens = [5, 1, 11, 2, 6];
        let input = media_input(crate::config::VisionKind::Qwen25);
        let (prompt, m) =
            Multimodal::expand(&tokens, &input, vec![video(4, 1.0)], &|_| vec![]).unwrap();
        assert_eq!(prompt.len(), 4 + 4);
        let positions: Vec<[u32; 3]> = m.positions.clone();
        // Qwen2.5-VL: 2 tokens a second, 2 s a group, so the second group is 4 on in time.
        assert_eq!(
            &positions[2..6],
            &[[2, 2, 2], [2, 2, 3], [6, 2, 2], [6, 2, 3]]
        );
        // The text after carries on past the larger side (2 tokens wide).
        assert_eq!(positions[6], [4; 3]);
        // Qwen2-VL steps one a group.
        let input = media_input(crate::config::VisionKind::Qwen2);
        let (_, m) = Multimodal::expand(&tokens, &input, vec![video(4, 1.0)], &|_| vec![]).unwrap();
        assert_eq!(m.positions[4], [3, 2, 2]);
        // An image where a video's place is, or the other way round, is refused.
        let picture = media_input(crate::config::VisionKind::Qwen2)
            .preprocessor
            .prepare(&crate::vision::Picture {
                width: 8,
                height: 4,
                rgb: vec![0; 96],
            })
            .unwrap();
        assert!(Multimodal::expand(&tokens, &input, vec![picture], &|_| vec![]).is_err());
    }

    #[test]
    fn wrapped_pictures_count_up_like_text() {
        // InternVL: the picture's tokens between `<img>` and `</img>`, positions one by one.
        let mut input = media_input(crate::config::VisionKind::InternVit);
        input.wrap = Some((20, 21));
        input.plain_positions = true;
        let picture = input
            .preprocessor
            .prepare(&crate::vision::Picture {
                width: 8,
                height: 4,
                rgb: vec![0; 96],
            })
            .unwrap();
        let (prompt, m) =
            Multimodal::expand(&[5, 10, 6], &input, vec![picture], &|_| vec![]).unwrap();
        assert_eq!(prompt.len(), 2 + 2 + 2);
        assert_eq!((prompt[1], prompt[4]), (20, 21));
        assert_eq!(m.images[0].start, 2);
        assert_eq!(m.positions, (0..6).map(|p| [p; 3]).collect::<Vec<_>>());
        assert_eq!(m.delta, 0);
    }

    #[test]
    fn qwen3_videos_go_in_frame_by_frame_with_times() {
        let tokens = [5, 1, 11, 2, 6];
        let input = media_input(crate::config::VisionKind::Qwen3);
        let timestamp = |text: &str| vec![100 + text.len() as u32];
        let (prompt, m) =
            Multimodal::expand(&tokens, &input, vec![video(4, 2.0)], &timestamp).unwrap();
        // "<0.2 seconds>" is 13 characters: the template's markers give way to each frame's.
        let s = |i: usize| Multimodal::stand_in(m.images[i].patches.hash, 0);
        let t = |i: usize| Multimodal::stand_in(m.images[i].patches.hash, 1);
        assert_eq!(
            prompt,
            vec![5, 113, 1, s(0), t(0), 2, 113, 1, s(1), t(1), 2, 6]
        );
        assert_eq!(m.images.len(), 2);
        // Each frame is an image of its own: no step in time.
        assert_eq!(m.positions[3], [3, 3, 3]);
        assert_eq!(m.positions[8], [8, 8, 8]);
    }

    #[test]
    fn triggers_are_found_across_tokens() {
        let triggers = [GrammarTrigger {
            text: "<call>".to_string(),
            at_start: false,
        }];
        let mut watch = TriggerWatch::new();
        assert_eq!(watch.push(b"some <ca", &triggers), None);
        assert_eq!(watch.push(b"ll>rest", &triggers).unwrap(), b"<call>rest");
    }

    #[test]
    fn triggers_at_the_start_only_count_there() {
        let triggers = [GrammarTrigger {
            text: "{".to_string(),
            at_start: true,
        }];
        let mut watch = TriggerWatch::new();
        assert_eq!(watch.push(b" \n", &triggers), None);
        assert_eq!(watch.push(b"{\"", &triggers).unwrap(), b"{\"");
        let mut watch = TriggerWatch::new();
        assert_eq!(watch.push(b"ok", &triggers), None);
        assert_eq!(watch.push(b"{", &triggers), None);
    }

    fn stream(stops: &[&str]) -> TextStream {
        TextStream::new(stops.iter().map(|s| s.to_string()).collect(), 0)
    }

    #[test]
    fn text_waits_for_whole_characters() {
        let mut s = stream(&[]);
        let euro = "€".as_bytes();
        assert_eq!(s.push(&euro[..1]), (String::new(), false));
        assert_eq!(s.push(&euro[1..]), ("€".to_string(), false));
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn stop_strings_end_the_text() {
        let mut s = stream(&["END"]);
        assert_eq!(s.push(b"hello E"), ("hello ".to_string(), false));
        assert_eq!(s.push(b"N"), (String::new(), false));
        assert_eq!(s.push(b"Dxyz"), (String::new(), true));
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn false_alarms_are_released() {
        let mut s = stream(&["END"]);
        assert_eq!(s.push(b"E"), (String::new(), false));
        assert_eq!(s.push(b"Nope"), ("ENope".to_string(), false));
        let mut s = stream(&["END"]);
        assert_eq!(s.push(b"EN"), (String::new(), false));
        assert_eq!(s.finish(), "EN");
    }

    #[test]
    fn earliest_stop_string_wins() {
        let mut s = stream(&["bb", "a"]);
        assert_eq!(s.push(b"xxbbyya"), ("xx".to_string(), true));
        assert_eq!(s.matched.as_deref(), Some("bb"));
    }

    #[test]
    fn leading_spaces_can_be_stripped() {
        let mut s = TextStream::new(Vec::new(), 1);
        assert_eq!(s.push(b" Hello"), ("Hello".to_string(), false));
        assert_eq!(s.push(b" world"), (" world".to_string(), false));
    }
}
