//! Images, for vision-language models (Qwen2.5-VL): decoding them, cutting them into the patches
//! the model's vision encoder takes (as transformers' image processor does), and the encoder
//! itself on the CPU.
//!
//! An image is resized so that both sides are a whole number of `patch_size * merge_size` pixels
//! (28), cut into `patch_size` (14) squares, and each square is repeated `temporal_patch_size` (2)
//! times, as a still frame of video would be. The encoder is a transformer over those patches,
//! with 2D RoPE (half of each head turns with the patch's row, half with its column); most of its
//! layers only attend within windows of `window_size` pixels, a few across the whole image. At
//! the end each `merge_size` × `merge_size` block of patches becomes one token for the language
//! model, which reads it in place of a placeholder token, at a 3D position (see
//! [`crate::config::Architecture::mrope`]).

use crate::config::{VisionConfig, VisionKind};
use crate::model::Linear;
use crate::ops::{add_rows, rmsnorm, rope, swiglu, with_scratch};
use crate::pool::Pool;
use crate::safetensors::SafeTensors;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::path::Path;

/// How images are prepared for the model, from `preprocessor_config.json`.
#[derive(Clone, Debug)]
pub struct Preprocessor {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Resize every picture to this height and width, whatever its shape (InternVL), instead
    /// of to the nearest whole number of blocks within the pixel limits.
    pub fixed: Option<(usize, usize)>,
    /// With `fixed`: cut a picture into between this many tiles of that size, in the grid
    /// closest to its shape, plus the whole picture as one more if there's more than one (as
    /// InternVL's processor does).
    pub tiles: Option<(usize, usize)>,
}

impl Preprocessor {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("preprocessor_config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&serde_json::from_str(&text)?)
    }

    /// How videos are prepared: from `video_preprocessor_config.json` if the model has one,
    /// otherwise as for pictures but with the pixel limits transformers' video processors
    /// default to.
    pub fn load_video(dir: &Path, kind: VisionKind) -> Result<Self> {
        let path = dir.join("video_preprocessor_config.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            return Self::from_json(&serde_json::from_str(&text)?);
        }
        let mut video = Self::load(dir)?;
        let block = video.patch_size * video.merge_size;
        (video.min_pixels, video.max_pixels) = match kind {
            VisionKind::Qwen3 => (128 * block * block, 768 * block * block),
            _ => (128 * block * block, 768 * block * block),
        };
        Ok(video)
    }

    fn from_json(json: &Value) -> Result<Self> {
        let number = |key: &str, default: usize| json[key].as_u64().map_or(default, |v| v as usize);
        let triple = |key: &str, default: [f32; 3]| -> [f32; 3] {
            match json[key].as_array() {
                Some(values) if values.len() == 3 => {
                    let get = |i: usize| values[i].as_f64().unwrap_or(default[i] as f64) as f32;
                    [get(0), get(1), get(2)]
                }
                _ => default,
            }
        };
        // Newer files say `size: {shortest_edge, longest_edge}` for the pixel limits.
        let size = &json["size"];
        Ok(Self {
            tiles: json["crop_to_patches"]
                .as_bool()
                .unwrap_or(false)
                .then(|| (number("min_patches", 1), number("max_patches", 12))),
            fixed: match (size["height"].as_u64(), size["width"].as_u64()) {
                (Some(h), Some(w)) => Some((h as usize, w as usize)),
                _ => None,
            },
            min_pixels: (json["min_pixels"].as_u64())
                .or(size["shortest_edge"].as_u64())
                .map_or(56 * 56, |v| v as usize),
            max_pixels: (json["max_pixels"].as_u64())
                .or(size["longest_edge"].as_u64())
                .map_or(28 * 28 * 1280, |v| v as usize),
            patch_size: number("patch_size", 14),
            temporal_patch_size: number("temporal_patch_size", 2),
            merge_size: number("merge_size", 2),
            mean: triple("image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]),
            std: triple("image_std", [0.268_629_54, 0.261_302_6, 0.275_777_1]),
        })
    }

    /// Turn an image into patches for the vision encoder.
    pub fn prepare(&self, picture: &Picture) -> Result<Patches> {
        if let (Some(size), Some(range)) = (self.fixed, self.tiles) {
            return Ok(self.prepare_tiles(picture, size, range));
        }
        let factor = self.patch_size * self.merge_size;
        let (height, width) = match self.fixed {
            Some(size) => size,
            None => smart_resize(
                picture.height,
                picture.width,
                factor,
                self.min_pixels,
                self.max_pixels,
            )?,
        };
        let resized;
        let picture = match (height, width) == (picture.height, picture.width) {
            true => picture,
            false => {
                resized = resize(picture, width, height);
                &resized
            }
        };
        Ok(self.patchify(picture))
    }

    /// Cut a picture into tiles (see [`Self::tiles`]): its patches tile by tile, as frames.
    fn prepare_tiles(
        &self,
        picture: &Picture,
        (height, width): (usize, usize),
        (min, max): (usize, usize),
    ) -> Patches {
        let (columns, rows) = tile_grid(picture.height, picture.width, height, width, min, max);
        let canvas = resize(picture, columns * width, rows * height);
        let mut tiles: Vec<Picture> = Vec::with_capacity(columns * rows + 1);
        for row in 0..rows {
            for column in 0..columns {
                let mut rgb = Vec::with_capacity(width * height * 3);
                for y in row * height..(row + 1) * height {
                    let at = (y * canvas.width + column * width) * 3;
                    rgb.extend_from_slice(&canvas.rgb[at..at + width * 3]);
                }
                tiles.push(Picture { width, height, rgb });
            }
        }
        if tiles.len() > 1 {
            tiles.push(resize(picture, width, height));
        }
        let frames: Vec<&Picture> = tiles.iter().collect();
        self.patchify_frames(&frames)
    }

    /// Normalize an image whose sides are whole numbers of blocks, and lay out its patches.
    fn patchify(&self, picture: &Picture) -> Patches {
        let frames = vec![picture; self.temporal_patch_size];
        self.patchify_frames(&frames)
    }

    /// Lay out the patches of frames of the same size (a whole number of blocks on each side,
    /// and of `temporal_patch_size` frames): `temporal_patch_size` frames at a time, blocks of
    /// `merge_size` × `merge_size` patches in rows, each block's patches in rows, each patch's
    /// values by channel, then frame, then pixel row and column.
    fn patchify_frames(&self, frames: &[&Picture]) -> Patches {
        let (p, m, t) = (self.patch_size, self.merge_size, self.temporal_patch_size);
        let (height, width) = (frames[0].height, frames[0].width);
        let (grid_h, grid_w) = (height / p, width / p);
        let value = |frame: &Picture, row: usize, col: usize, channel: usize| -> f32 {
            let byte = frame.rgb[(row * width + col) * 3 + channel];
            (byte as f32 / 255.0 - self.mean[channel]) / self.std[channel]
        };
        let patch_len = 3 * t * p * p;
        let grid_t = frames.len() / t;
        let mut values = Vec::with_capacity(grid_t * grid_h * grid_w * patch_len);
        for group in frames.chunks(t) {
            for block_row in 0..grid_h / m {
                for block_col in 0..grid_w / m {
                    for inner_row in 0..m {
                        for inner_col in 0..m {
                            let (row, col) = (block_row * m + inner_row, block_col * m + inner_col);
                            for channel in 0..3 {
                                for frame in group {
                                    for y in 0..p {
                                        for x in 0..p {
                                            values.push(value(
                                                frame,
                                                row * p + y,
                                                col * p + x,
                                                channel,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Patches::new(values, [grid_t, grid_h, grid_w])
    }

    /// Turn a video, given as its frames, into patches: every frame resized to the size the
    /// first one's resizes to (counting all the frames against the pixel limit, for Qwen3-VL, as
    /// its processor does), the last repeated to make a whole number of `temporal_patch_size`.
    /// `fps` is how many frames a second they were taken at.
    pub fn prepare_video(&self, frames: &[Picture], fps: f64, kind: VisionKind) -> Result<Patches> {
        ensure!(!frames.is_empty(), "a video needs at least one frame");
        ensure!(fps > 0.0, "a video's fps must be positive");
        let t = self.temporal_patch_size;
        let padded = frames.len().div_ceil(t) * t;
        let factor = self.patch_size * self.merge_size;
        let (height, width) = (frames[0].height, frames[0].width);
        let (height, width) = match kind {
            VisionKind::Qwen3 => smart_resize_frames(
                padded,
                height,
                width,
                factor,
                self.min_pixels,
                self.max_pixels,
            )?,
            _ => smart_resize(height, width, factor, self.min_pixels, self.max_pixels)?,
        };
        let resized: Vec<Picture> = (frames.iter())
            .map(
                |frame| match (frame.height, frame.width) == (height, width) {
                    true => frame.clone(),
                    false => resize(frame, width, height),
                },
            )
            .collect();
        let mut all: Vec<&Picture> = resized.iter().collect();
        all.resize(padded, &resized[resized.len() - 1]);
        let mut patches = self.patchify_frames(&all);
        // Each group's time: the middle of its first and last frames'.
        // In 64 bits, as the processors work them out, since they're printed for Qwen3-VL.
        let time = |i: usize| i.min(frames.len() - 1) as f64 / fps;
        patches.video = Some(Video {
            seconds_per_patch: (t as f64 / fps) as f32,
            times: (0..padded / t)
                .map(|g| (time(g * t) + time(g * t + t - 1)) / 2.0)
                .collect(),
        });
        Ok(patches)
    }
}

/// A picture or a video in a request, as it was sent.
#[derive(Clone, Debug)]
pub enum Media {
    /// A data URL, bare base64, or (with `--fetch-images`) a URL.
    Image(String),
    /// A video as a list of frames, each like an image, taken at `fps` frames a second.
    Video { frames: Vec<String>, fps: f64 },
}

/// How many frames a second a video's frames are taken to be, when a request doesn't say: the
/// rate the Qwen VL models' processors sample videos at.
pub const DEFAULT_FPS: f64 = 2.0;

/// What a server needs to take images and videos with a prompt: how to prepare them, and the
/// tokens a chat template puts where each one goes.
pub struct ImageInput {
    pub preprocessor: Preprocessor,
    pub video: Preprocessor,
    pub kind: VisionKind,
    pub image_token: u32,
    pub video_token: Option<u32>,
    pub vision_start: Option<u32>,
    pub vision_end: Option<u32>,
    /// How many patches a side of each of the language model's image tokens covers.
    pub merge: usize,
    /// Qwen2.5-VL: how far apart in time position two frames a second apart are.
    pub tokens_per_second: f32,
    /// The tokens around each picture's (InternVL's `<img>` and `</img>`), if the processor
    /// adds them rather than the chat template.
    pub wrap: Option<(u32, u32)>,
    /// The language model has plain positions, not multimodal RoPE (InternVL): a picture's
    /// tokens count up one at a time like text.
    pub plain_positions: bool,
}

impl ImageInput {
    /// For a vision-language model; `None` for any other.
    pub fn load(dir: &Path, config: &crate::config::Config) -> Result<Option<Self>> {
        let Some(vision) = &config.vision_config else {
            return Ok(None);
        };
        let mut preprocessor = Preprocessor::load(dir)?;
        let internvit = vision.kind == VisionKind::InternVit;
        let mut wrap = None;
        if internvit {
            // Its preprocessor's file says nothing about patches.
            preprocessor.patch_size = vision.patch_size;
            preprocessor.temporal_patch_size = vision.temporal_patch_size;
            preprocessor.merge_size = vision.spatial_merge_size;
            // Its processor cuts pictures into tiles whatever the file says.
            preprocessor.tiles.get_or_insert((1, 12));
            let tokenizer = crate::tokenizer::Tokenizer::load(dir)?;
            let id = |text: &str| -> Result<u32> {
                match tokenizer.encode(text, false)[..] {
                    [id] => Ok(id),
                    _ => bail!("the tokenizer has no {text} token"),
                }
            };
            wrap = Some((id("<img>")?, id("</img>")?));
        }
        Ok(Some(Self {
            wrap,
            plain_positions: internvit,
            video: match internvit {
                true => preprocessor.clone(),
                false => Preprocessor::load_video(dir, vision.kind)?,
            },
            preprocessor,
            kind: vision.kind,
            image_token: config
                .image_token_id
                .context("config.json has no image_token_id")?,
            video_token: config.video_token_id,
            vision_start: config.vision_start_token_id,
            vision_end: config.vision_end_token_id,
            merge: vision.spatial_merge_size,
            tokens_per_second: vision.tokens_per_second.unwrap_or(2.0),
        }))
    }

    /// Read an image a request sent, as a data URL or bare base64, and cut it into patches.
    pub fn prepare(&self, source: &str) -> Result<Patches> {
        self.preprocessor.prepare(&decode(&image_bytes(source)?)?)
    }

    /// Cut an image file's bytes into patches.
    pub fn prepare_bytes(&self, bytes: &[u8]) -> Result<Patches> {
        self.preprocessor.prepare(&decode(bytes)?)
    }

    /// Cut a video's frames (each an image file's bytes) into patches.
    pub fn prepare_video(&self, frames: &[Vec<u8>], fps: f64) -> Result<Patches> {
        ensure!(
            self.kind != VisionKind::InternVit,
            "this model reads pictures but not videos yet"
        );
        ensure!(
            self.video_token.is_some(),
            "this model's config.json has no video_token_id"
        );
        let pictures = (frames.iter().enumerate())
            .map(|(i, bytes)| {
                decode(bytes).with_context(|| {
                    format!(
                        "frame {}: video files aren't decoded; send a video as a list of its \
                         frames, each an image",
                        i + 1
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.video.prepare_video(&pictures, fps, self.kind)
    }
}

/// The bytes of an image a request sent: a data URL (`data:image/png;base64,...`) or bare base64.
pub fn image_bytes(source: &str) -> Result<Vec<u8>> {
    let source = source.trim();
    let data = match source.strip_prefix("data:") {
        Some(url) => {
            let (kind, data) = url.split_once(',').context("a data URL needs a comma")?;
            ensure!(
                kind.ends_with(";base64"),
                "an image's data URL must be base64"
            );
            data
        }
        None if is_url(source) => bail!(
            "this server doesn't fetch images from URLs (start it with --fetch-images): send \
             the image itself, as a data URL (data:image/png;base64,...)"
        ),
        None => source,
    };
    base64_decode(data).context("the image isn't valid base64")
}

/// Whether an image's source is a web address, not the image itself.
pub fn is_url(source: &str) -> bool {
    let source = source.trim();
    source.starts_with("http://") || source.starts_with("https://")
}

/// Decode base64 in either alphabet (standard or URL-safe), padded or not, ignoring whitespace.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut buffer, mut bits) = (0u32, 0);
    for (i, byte) in text.bytes().enumerate() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            // Padding ends the data.
            b'=' => {
                return text.as_bytes()[i..]
                    .iter()
                    .all(|b| b"= \t\r\n".contains(b))
                    .then_some(out);
            }
            _ => return None,
        };
        buffer = (buffer << 6 | value as u32) & 0xffff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
        }
    }
    Some(out)
}

/// An image, as 8-bit RGB, row by row.
#[derive(Clone)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Read a PNG, JPEG or WebP image.
pub fn decode(bytes: &[u8]) -> Result<Picture> {
    let image = image::load_from_memory(bytes).context("couldn't read the image")?;
    let rgb = image.to_rgb8();
    Ok(Picture {
        width: rgb.width() as usize,
        height: rgb.height() as usize,
        rgb: rgb.into_raw(),
    })
}

/// An image or a video cut into patches for the vision encoder.
pub struct Patches {
    /// `[patches, 3 * temporal_patch_size * patch_size^2]`, in the encoder's order (see
    /// [`Preprocessor::patchify_frames`]).
    pub values: Vec<f32>,
    /// How many patches the image is in time, height and width.
    pub grid: [usize; 3],
    /// Tells images apart, for the prefix cache.
    pub hash: u64,
    /// For a video, its timing.
    pub video: Option<Video>,
}

/// When a video's frames were taken.
#[derive(Clone, Debug)]
pub struct Video {
    /// How long each `temporal_patch_size` frames (one step of the grid's time) cover.
    pub seconds_per_patch: f32,
    /// When each of those groups of frames was taken, in seconds: the middle of its first and
    /// last frames' times.
    pub times: Vec<f64>,
}

impl Patches {
    pub fn new(values: Vec<f32>, grid: [usize; 3]) -> Self {
        let hash = fnv1a(
            (grid.iter().map(|&g| g as u32))
                .chain(values.iter().map(|v| v.to_bits()))
                .flat_map(u32::to_le_bytes),
        );
        Self {
            values,
            grid,
            hash,
            video: None,
        }
    }

    /// How many tokens the language model reads for the image: one per block of patches.
    pub fn tokens(&self, merge: usize) -> usize {
        self.grid.iter().product::<usize>() / (merge * merge)
    }

    /// A video's frames one group at a time (`temporal_patch_size` frames, one step of the
    /// grid's time), each as patches of its own, with its time. The encoder looks at each frame
    /// on its own, so encoding them apart gives the same as together.
    pub fn split_frames(self) -> Vec<(Patches, f64)> {
        let [t, h, w] = self.grid;
        let len = self.values.len() / t;
        let times = self.video.map(|v| v.times).unwrap_or_default();
        (self.values.chunks(len).enumerate())
            .map(|(i, values)| {
                let time = times.get(i).copied().unwrap_or(0.0);
                (Patches::new(values.to_vec(), [1, h, w]), time)
            })
            .collect()
    }
}

/// How many tiles across and down to cut a picture into, as transformers' GOT-OCR2 processor
/// (which InternVL's uses) chooses them: of the grids of `min` to `max` tiles, fewest first, the
/// one whose shape is closest to the picture's; on a tie, the later one while the picture's area
/// is more than half the grid's.
pub fn tile_grid(
    height: usize,
    width: usize,
    tile_height: usize,
    tile_width: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    let mut grids = Vec::new();
    for columns in 1..=max {
        for rows in 1..=max {
            if (min..=max).contains(&(columns * rows)) {
                grids.push((columns, rows));
            }
        }
    }
    grids.sort_by_key(|&(c, r)| c * r);
    let aspect = width as f64 / height as f64;
    let area = (width * height) as f64;
    let (mut best, mut best_diff) = ((1, 1), f64::INFINITY);
    for (c, r) in grids {
        let diff = (aspect - c as f64 / r as f64).abs();
        if diff < best_diff {
            (best, best_diff) = ((c, r), diff);
        } else if diff == best_diff && area > 0.5 * (tile_height * tile_width * c * r) as f64 {
            best = (c, r);
        }
    }
    best
}

/// The size to resize an image to, as transformers' Qwen2-VL processor works it out: both sides
/// a multiple of `factor`, the area between the limits, the shape as close as that allows.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    smart_resize_frames(1, height, width, factor, min_pixels, max_pixels)
}

/// [`smart_resize`] for `frames` frames, whose pixels all count towards the limits (as Qwen3-VL's
/// video processor works it out).
pub fn smart_resize_frames(
    frames: usize,
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    ensure!(height > 0 && width > 0, "the image is empty");
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let (max_pixels, min_pixels) = (
        max_pixels as f64 / frames as f64,
        min_pixels as f64 / frames as f64,
    );
    ensure!(
        h.max(w) / h.min(w) <= 200.0,
        "the image is too long and thin (more than 200 to 1)"
    );
    // Python rounds halves to even.
    let round = |x: f64| x.round_ties_even();
    let mut h_bar = (round(h / f) * f).max(f);
    let mut w_bar = (round(w / f) * f).max(f);
    if h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// Resize with antialiased bicubic interpolation, as PIL (and torchvision, which copies it) does
/// for 8-bit images: across the rows first, then down the columns, rounding to bytes after each.
fn resize(picture: &Picture, width: usize, height: usize) -> Picture {
    let across = resample(
        &picture.rgb,
        picture.width,
        picture.height,
        width,
        |x, y| (y * picture.width + x) * 3,
        |x, y| (y * width + x) * 3,
    );
    let down = resample(
        &across,
        picture.height,
        width,
        height,
        |y, x| (y * width + x) * 3,
        |y, x| (y * width + x) * 3,
    );
    Picture {
        width,
        height,
        rgb: down,
    }
}

/// One pass of [`resize`] along one axis of `from`, which has `lines` lines of `size` pixels,
/// into `new_size` pixels a line. `at(i, line)` and `to(i, line)` give where pixel `i` of a line is
/// in the input and output.
fn resample(
    from: &[u8],
    size: usize,
    lines: usize,
    new_size: usize,
    at: impl Fn(usize, usize) -> usize,
    to: impl Fn(usize, usize) -> usize,
) -> Vec<u8> {
    // PIL's bicubic filter (a = -0.5), widened by the scale when shrinking.
    let cubic = |x: f64| {
        let (a, x) = (-0.5, x.abs());
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    let scale = size as f64 / new_size as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let taps: Vec<(usize, Vec<f64>)> = (0..new_size)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as isize).max(0) as usize;
            let last = ((center + support + 0.5) as isize).min(size as isize) as usize;
            let mut weights: Vec<f64> = (first..last)
                .map(|j| cubic((j as f64 - center + 0.5) / filter_scale))
                .collect();
            let total: f64 = weights.iter().sum();
            if total != 0.0 {
                weights.iter_mut().for_each(|w| *w /= total);
            }
            (first, weights)
        })
        .collect();
    let mut out = vec![0u8; new_size * lines * 3];
    for line in 0..lines {
        for (i, (first, weights)) in taps.iter().enumerate() {
            for channel in 0..3 {
                let sum: f64 = (weights.iter().enumerate())
                    .map(|(k, w)| w * from[at(first + k, line) + channel] as f64)
                    .sum();
                out[to(i, line) + channel] = sum.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn fnv1a(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Where each window's blocks are once they're put window by window (each window's blocks in
/// rows, windows in rows), and where each window starts in patches, as transformers' Qwen2.5-VL
/// works them out: `order[i]` is the block that goes `i`-th.
pub fn window_order(
    grid: [usize; 3],
    merge: usize,
    window_blocks: usize,
) -> (Vec<usize>, Vec<usize>) {
    let [t, h, w] = grid;
    let (blocks_h, blocks_w) = (h / merge, w / merge);
    let windows_h = blocks_h.div_ceil(window_blocks);
    let windows_w = blocks_w.div_ceil(window_blocks);
    let unit = merge * merge;
    let (mut order, mut starts) = (Vec::new(), vec![0]);
    for frame in 0..t {
        for wy in 0..windows_h {
            for wx in 0..windows_w {
                let before = order.len();
                for by in wy * window_blocks..((wy + 1) * window_blocks).min(blocks_h) {
                    for bx in wx * window_blocks..((wx + 1) * window_blocks).min(blocks_w) {
                        order.push((frame * blocks_h + by) * blocks_w + bx);
                    }
                }
                if order.len() > before {
                    starts.push(order.len() * unit);
                }
            }
        }
    }
    (order, starts)
}

/// `0.5 x (1 + erf(x / sqrt 2))`: GELU without the tanh approximation.
fn gelu(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// The error function, to about 1e-7 (Numerical Recipes' Chebyshev fit to erfc).
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    match x >= 0.0 {
        true => 1.0 - erfc,
        false => erfc - 1.0,
    }
}

/// A norm in the vision encoder: RMS (Qwen2.5-VL) or LayerNorm with a bias (the others).
pub enum Norm {
    Rms(Vec<f32>),
    Layer {
        weight: Vec<f32>,
        bias: Vec<f32>,
        eps: f32,
    },
}

impl Norm {
    fn load(st: &SafeTensors, name: &str, len: usize, layer: bool) -> Result<Self> {
        Self::load_eps(st, name, len, layer, EPS)
    }

    fn load_eps(st: &SafeTensors, name: &str, len: usize, layer: bool, eps: f32) -> Result<Self> {
        let weight = st.load(&format!("{name}.weight"), &[len])?;
        Ok(match layer {
            true => Self::Layer {
                weight,
                bias: st.load(&format!("{name}.bias"), &[len])?,
                eps,
            },
            false => Self::Rms(weight),
        })
    }

    fn num_params(&self) -> usize {
        match self {
            Self::Rms(weight) => weight.len(),
            Self::Layer { weight, bias, .. } => weight.len() + bias.len(),
        }
    }

    fn apply(&self, pool: &Pool, out: &mut [f32], x: &[f32]) {
        match self {
            Self::Rms(weight) => rmsnorm(pool, out, x, weight, EPS),
            Self::Layer { weight, bias, eps } => layer_norm(pool, out, x, weight, bias, *eps),
        }
    }
}

/// LayerNorm of each row of `x`: to mean 0 and variance 1, then scaled and shifted.
pub fn layer_norm(pool: &Pool, out: &mut [f32], x: &[f32], weight: &[f32], bias: &[f32], eps: f32) {
    let dim = weight.len();
    pool.for_chunks(out, dim, 1, |r, out| {
        let x = &x[r * dim..(r + 1) * dim];
        let n = dim as f32;
        let mean = x.iter().sum::<f32>() / n;
        let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let scale = 1.0 / (variance + eps).sqrt();
        for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
            *o = (v - mean) * scale * w + b;
        }
    });
}

/// `x * sigmoid(1.702 x)`: Qwen2-VL's MLP activation.
fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// GELU with the tanh approximation: Qwen3-VL's MLP activation.
fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// A vision layer's MLP.
enum Mlp {
    /// `down(silu(gate(x)) * up(x))` (Qwen2.5-VL).
    Gated {
        gate: Linear,
        up: Linear,
        down: Linear,
    },
    /// `fc2(act(fc1(x)))`, with `act` QuickGELU (Qwen2-VL) or tanh-GELU (Qwen3-VL).
    Plain {
        fc1: Linear,
        fc2: Linear,
        quick: bool,
    },
}

/// One layer of the vision encoder. (InternViT's layer scales are folded into `proj` and the
/// MLP's second matrix.)
struct Block {
    norm1: Norm,
    qkv: Linear,
    proj: Linear,
    norm2: Norm,
    mlp: Mlp,
}

/// What turns each block of patches into a token for the language model: a norm, over each
/// patch or (Qwen3-VL's DeepStack mergers, InternVL's projector) over the whole block, then
/// `fc2(gelu(fc1(x)))`, `fc1` being `mid` wide.
struct Merger {
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
    mid: usize,
}

impl Merger {
    fn num_params(&self) -> usize {
        self.norm.num_params() + self.fc1.num_params() + self.fc2.num_params()
    }

    /// `[patches, d]` in, `[patches / unit, out]` out.
    fn apply(&self, pool: &Pool, x: &[f32], merged: usize, out_dim: usize) -> Vec<f32> {
        let mut scratch = Vec::new();
        let mut normed = vec![0.0; x.len()];
        self.norm.apply(pool, &mut normed, x);
        let tokens = x.len() / merged;
        let mut hidden = vec![0.0; tokens * self.mid];
        self.fc1.forward(pool, &mut hidden, &mut scratch, &normed);
        hidden.iter_mut().for_each(|v| *v = gelu(*v));
        let mut out = vec![0.0; tokens * out_dim];
        self.fc2.forward(pool, &mut out, &mut scratch, &hidden);
        out
    }
}

/// The names of a vision encoder's tensors, which differ between generations.
pub struct Names {
    /// The final merger: its norm, first and second matrices.
    pub merger: [&'static str; 3],
    /// Each layer's MLP: gate, up and down (Qwen2.5-VL) or the two matrices.
    pub mlp: &'static [&'static str],
}

impl VisionConfig {
    pub fn names(&self) -> Names {
        match self.kind {
            VisionKind::Qwen25 => Names {
                merger: ["merger.ln_q", "merger.mlp.0", "merger.mlp.2"],
                mlp: &["gate_proj", "up_proj", "down_proj"],
            },
            VisionKind::Qwen2 => Names {
                merger: ["merger.ln_q", "merger.mlp.0", "merger.mlp.2"],
                mlp: &["fc1", "fc2"],
            },
            VisionKind::Qwen3 => Names {
                merger: ["merger.norm", "merger.linear_fc1", "merger.linear_fc2"],
                mlp: &["linear_fc1", "linear_fc2"],
            },
            VisionKind::InternVit => Names {
                merger: [
                    "multi_modal_projector.layer_norm",
                    "multi_modal_projector.linear_1",
                    "multi_modal_projector.linear_2",
                ],
                mlp: &["fc1", "fc2"],
            },
        }
    }
}

/// A vision-language model's vision encoder, on the CPU (see the module's documentation).
pub struct VisionEncoder {
    config: VisionConfig,
    patch_embed: Linear,
    patch_bias: Option<Vec<f32>>,
    /// InternViT's class token, which goes before the patches (and is dropped at the end).
    cls: Option<Vec<f32>>,
    /// Qwen3-VL's learned position embeddings, a square grid of `[side * side, d]`.
    pos_embed: Option<Vec<f32>>,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<Merger>,
}

/// The vision encoder's norms' epsilon.
pub const EPS: f32 = 1e-6;

impl VisionEncoder {
    pub fn load(st: &SafeTensors, config: &VisionConfig) -> Result<Self> {
        if config.kind == VisionKind::InternVit {
            return Self::load_internvit(st, config);
        }
        let c = config;
        let (d, inner) = (c.hidden_size, c.intermediate_size);
        let patch_len = c.patch_len();
        let layer = c.layer_norms();
        // The patch embedding is a convolution with as many weights as a patch has values.
        let name = "visual.patch_embed.proj.weight";
        let shape = [
            d,
            c.in_channels,
            c.temporal_patch_size,
            c.patch_size,
            c.patch_size,
        ];
        let patch_embed = match st.dtype(name) {
            Some("BF16") => Linear::from_part(&[], &st.load_bf16(name, &shape)?, d, patch_len),
            _ => Linear::from_part(&st.load(name, &shape)?, &[], d, patch_len),
        };
        let patch_bias = match st.contains("visual.patch_embed.proj.bias") {
            true => Some(st.load("visual.patch_embed.proj.bias", &[d])?),
            false => None,
        };
        let pos_embed = match c.num_position_embeddings {
            0 => None,
            count => Some(st.load("visual.pos_embed.weight", &[count, d])?),
        };
        let names = c.names();
        let blocks = (0..c.depth)
            .map(|i| {
                let p = format!("visual.blocks.{i}");
                let mlp = |k: usize| format!("{p}.mlp.{}", names.mlp[k]);
                Ok(Block {
                    norm1: Norm::load(st, &format!("{p}.norm1"), d, layer)?,
                    qkv: Linear::load(st, &format!("{p}.attn.qkv"), 3 * d, d)?,
                    proj: Linear::load(st, &format!("{p}.attn.proj"), d, d)?,
                    norm2: Norm::load(st, &format!("{p}.norm2"), d, layer)?,
                    mlp: match c.kind {
                        VisionKind::Qwen25 => Mlp::Gated {
                            gate: Linear::load(st, &mlp(0), inner, d)?,
                            up: Linear::load(st, &mlp(1), inner, d)?,
                            down: Linear::load(st, &mlp(2), d, inner)?,
                        },
                        _ => Mlp::Plain {
                            fc1: Linear::load(st, &mlp(0), inner, d)?,
                            fc2: Linear::load(st, &mlp(1), d, inner)?,
                            quick: c.kind == VisionKind::Qwen2,
                        },
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = d * c.spatial_merge_size * c.spatial_merge_size;
        let merger = |[norm, fc1, fc2]: [String; 3], norm_len: usize| -> Result<Merger> {
            Ok(Merger {
                norm: Norm::load(st, &norm, norm_len, layer)?,
                fc1: Linear::load(st, &fc1, merged, merged)?,
                fc2: Linear::load(st, &fc2, c.out_hidden_size, merged)?,
                mid: merged,
            })
        };
        let deepstack = (0..c.deepstack_visual_indexes.len())
            .map(|j| {
                let p = format!("visual.deepstack_merger_list.{j}");
                merger(
                    [
                        format!("{p}.norm"),
                        format!("{p}.linear_fc1"),
                        format!("{p}.linear_fc2"),
                    ],
                    merged,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            config: config.clone(),
            patch_embed,
            patch_bias,
            cls: None,
            pos_embed,
            blocks,
            merger: merger(names.merger.map(|n| format!("visual.{n}")), d)?,
            deepstack,
        })
    }

    /// InternVL's InternViT and projector (see [`VisionKind::InternVit`]).
    fn load_internvit(st: &SafeTensors, c: &VisionConfig) -> Result<Self> {
        let (d, inner) = (c.hidden_size, c.intermediate_size);
        let patch_len = c.patch_len();
        let e = "vision_tower.embeddings";
        let name = format!("{e}.patch_embeddings.projection.weight");
        let patch_embed = Linear::from_part(
            &st.load(&name, &[d, c.in_channels, c.patch_size, c.patch_size])?,
            &[],
            d,
            patch_len,
        );
        let positions = st
            .shape(&format!("{e}.position_embeddings"))
            .context("InternViT has no position embeddings")?
            .iter()
            .product::<usize>()
            / d;
        let eps = c.norm_eps;
        let blocks = (0..c.depth)
            .map(|i| {
                let p = format!("vision_tower.encoder.layer.{i}");
                let attn = |n: &str| format!("{p}.attention.{n}");
                // The layer scales multiply what each block adds to the residual stream.
                let scale_1 = st.load(&format!("{p}.lambda_1"), &[d])?;
                let scale_2 = st.load(&format!("{p}.lambda_2"), &[d])?;
                Ok(Block {
                    norm1: Norm::load_eps(st, &format!("{p}.layernorm_before"), d, true, eps)?,
                    qkv: Linear::stacked(
                        st,
                        &[attn("q_proj"), attn("k_proj"), attn("v_proj")],
                        d,
                        d,
                        &[],
                    )?,
                    proj: Linear::stacked(st, &[attn("projection_layer")], d, d, &[&scale_1])?,
                    norm2: Norm::load_eps(st, &format!("{p}.layernorm_after"), d, true, eps)?,
                    mlp: Mlp::Plain {
                        fc1: Linear::load(st, &format!("{p}.mlp.fc1"), inner, d)?,
                        fc2: Linear::stacked(st, &[format!("{p}.mlp.fc2")], d, inner, &[&scale_2])?,
                        quick: false,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = d * c.spatial_merge_size * c.spatial_merge_size;
        let out = c.out_hidden_size;
        let [norm, fc1, fc2] = c.names().merger;
        Ok(Self {
            config: c.clone(),
            patch_embed,
            patch_bias: Some(st.load(&format!("{e}.patch_embeddings.projection.bias"), &[d])?),
            cls: Some(st.load(&format!("{e}.cls_token"), &[1, 1, d])?),
            pos_embed: Some(st.load(&format!("{e}.position_embeddings"), &[1, positions, d])?),
            blocks,
            // nn.LayerNorm's default epsilon.
            merger: Merger {
                norm: Norm::load_eps(st, norm, merged, true, 1e-5)?,
                fc1: Linear::load(st, fc1, out, merged)?,
                fc2: Linear::load(st, fc2, out, out)?,
                mid: out,
            },
            deepstack: Vec::new(),
        })
    }

    pub fn num_params(&self) -> usize {
        self.merger.num_params()
            + self.deepstack.iter().map(Merger::num_params).sum::<usize>()
            + self.patch_embed.num_params()
            + self.patch_bias.as_ref().map_or(0, Vec::len)
            + self.cls.as_ref().map_or(0, Vec::len)
            + self.pos_embed.as_ref().map_or(0, Vec::len)
            + (self.blocks.iter())
                .map(|b| {
                    b.qkv.num_params()
                        + b.proj.num_params()
                        + b.norm1.num_params()
                        + b.norm2.num_params()
                        + match &b.mlp {
                            Mlp::Gated { gate, up, down } => {
                                gate.num_params() + up.num_params() + down.num_params()
                            }
                            Mlp::Plain { fc1, fc2, .. } => fc1.num_params() + fc2.num_params(),
                        }
                })
                .sum::<usize>()
    }

    /// The image's tokens for the language model, `[tokens, token_width]` (each token's
    /// embedding, then its DeepStack features if any), in the order of its blocks of patches
    /// (rows of blocks, top to bottom, frame by frame).
    pub fn encode(&self, pool: &Pool, patches: &Patches) -> Result<Vec<f32>> {
        if self.config.kind == VisionKind::InternVit {
            return self.encode_internvit(pool, patches);
        }
        let c = &self.config;
        let (d, heads) = (c.hidden_size, c.num_heads);
        let head_dim = d / heads;
        let unit = c.spatial_merge_size * c.spatial_merge_size;
        let Layout {
            order,
            windows,
            frames,
            input,
            cos,
            sin,
        } = layout(c, patches)?;
        let n = input.len() / c.patch_len();
        let mut scratch = Vec::new();
        let mut x = vec![0.0; n * d];
        self.patch_embed.forward(pool, &mut x, &mut scratch, &input);
        if let Some(bias) = &self.patch_bias {
            crate::ops::add_bias(&mut x, bias);
        }
        if let Some(table) = &self.pos_embed {
            let added = position_embeddings(table, d, patches.grid, c.spatial_merge_size);
            add_rows(pool, &mut x, &reorder(&order, &added, unit * d), d);
        }

        let mut normed = vec![0.0; n * d];
        let mut qkv = vec![0.0; n * 3 * d];
        let (mut q, mut k, mut v) = (vec![0.0; n * d], vec![0.0; n * d], vec![0.0; n * d]);
        let mut attended = vec![0.0; n * d];
        let mut added = vec![0.0; n * d];
        let inner = c.intermediate_size;
        let (mut gate, mut up) = (vec![0.0; n * inner], vec![0.0; n * inner]);
        let merged = d * unit;
        let out_dim = c.out_hidden_size;
        let mut features = Vec::new();
        for (l, block) in self.blocks.iter().enumerate() {
            let segments: &[usize] = match c.windowed(l) {
                true => &windows,
                false => &frames,
            };
            block.norm1.apply(pool, &mut normed, &x);
            block.qkv.forward(pool, &mut qkv, &mut scratch, &normed);
            for i in 0..n {
                let row = &qkv[i * 3 * d..(i + 1) * 3 * d];
                q[i * d..(i + 1) * d].copy_from_slice(&row[..d]);
                k[i * d..(i + 1) * d].copy_from_slice(&row[d..2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&row[2 * d..]);
            }
            rope(pool, &mut q, d, head_dim, &cos, &sin);
            rope(pool, &mut k, d, head_dim, &cos, &sin);
            segment_attention(pool, &mut attended, (&q, &k, &v), heads, segments);
            block
                .proj
                .forward(pool, &mut added, &mut scratch, &attended);
            add_rows(pool, &mut x, &added, d);
            block.norm2.apply(pool, &mut normed, &x);
            match &block.mlp {
                Mlp::Gated {
                    gate: g,
                    up: u,
                    down,
                } => {
                    g.forward(pool, &mut gate, &mut scratch, &normed);
                    u.forward(pool, &mut up, &mut scratch, &normed);
                    swiglu(pool, &mut gate, &up, inner);
                    down.forward(pool, &mut added, &mut scratch, &gate);
                }
                Mlp::Plain { fc1, fc2, quick } => {
                    fc1.forward(pool, &mut gate, &mut scratch, &normed);
                    let act = match quick {
                        true => quick_gelu,
                        false => gelu_tanh,
                    };
                    pool.for_chunks(&mut gate, inner, 1, |_, row| {
                        row.iter_mut().for_each(|v| *v = act(*v));
                    });
                    fc2.forward(pool, &mut added, &mut scratch, &gate);
                }
            }
            add_rows(pool, &mut x, &added, d);
            if let Some(j) = c.deepstack_visual_indexes.iter().position(|&i| i == l) {
                features.push(self.deepstack[j].apply(pool, &x, merged, out_dim));
            }
        }

        // Each block of patches becomes one token.
        let out = self.merger.apply(pool, &x, merged, out_dim);
        let tokens = n / unit;
        let width = c.token_width();
        let mut joined = Vec::with_capacity(tokens * width);
        for t in 0..tokens {
            joined.extend_from_slice(&out[t * out_dim..(t + 1) * out_dim]);
            for feature in &features {
                joined.extend_from_slice(&feature[t * out_dim..(t + 1) * out_dim]);
            }
        }
        Ok(unorder(&order, &joined))
    }
}

impl VisionEncoder {
    /// InternViT: the class token and the patches, with their learned positions, through layers
    /// that look across all of them without RoPE; then the class token is dropped and each
    /// block of patches goes through the projector.
    fn encode_internvit(&self, pool: &Pool, patches: &Patches) -> Result<Vec<f32>> {
        // Each tile on its own.
        let [tiles, h, w] = patches.grid;
        if tiles > 1 {
            let len = patches.values.len() / tiles;
            let mut out = Vec::new();
            for values in patches.values.chunks(len) {
                let tile = Patches::new(values.to_vec(), [1, h, w]);
                out.extend(self.encode_internvit(pool, &tile)?);
            }
            return Ok(out);
        }
        let c = &self.config;
        let (d, heads) = (c.hidden_size, c.num_heads);
        let unit = c.spatial_merge_size * c.spatial_merge_size;
        let Layout { order, input, .. } = layout(c, patches)?;
        let n = input.len() / c.patch_len();
        let rows = n + 1;
        let mut scratch = Vec::new();
        let mut x = vec![0.0; rows * d];
        self.patch_embed
            .forward(pool, &mut x[d..], &mut scratch, &input);
        if let Some(bias) = &self.patch_bias {
            crate::ops::add_bias(&mut x[d..], bias);
        }
        x[..d].copy_from_slice(self.cls.as_ref().expect("loaded with InternViT"));
        let table = self.pos_embed.as_ref().expect("loaded with InternViT");
        add_rows(
            pool,
            &mut x,
            &internvit_positions(table, d, patches.grid, c.spatial_merge_size)?,
            d,
        );
        let mut normed = vec![0.0; rows * d];
        let mut qkv = vec![0.0; rows * 3 * d];
        let (mut q, mut k, mut v) = (
            vec![0.0; rows * d],
            vec![0.0; rows * d],
            vec![0.0; rows * d],
        );
        let mut attended = vec![0.0; rows * d];
        let mut added = vec![0.0; rows * d];
        let inner = c.intermediate_size;
        let mut hidden = vec![0.0; rows * inner];
        let whole = [0, rows];
        for block in &self.blocks {
            block.norm1.apply(pool, &mut normed, &x);
            block.qkv.forward(pool, &mut qkv, &mut scratch, &normed);
            for i in 0..rows {
                let row = &qkv[i * 3 * d..(i + 1) * 3 * d];
                q[i * d..(i + 1) * d].copy_from_slice(&row[..d]);
                k[i * d..(i + 1) * d].copy_from_slice(&row[d..2 * d]);
                v[i * d..(i + 1) * d].copy_from_slice(&row[2 * d..]);
            }
            segment_attention(pool, &mut attended, (&q, &k, &v), heads, &whole);
            block
                .proj
                .forward(pool, &mut added, &mut scratch, &attended);
            add_rows(pool, &mut x, &added, d);
            block.norm2.apply(pool, &mut normed, &x);
            let Mlp::Plain { fc1, fc2, .. } = &block.mlp else {
                unreachable!("InternViT's MLPs are plain")
            };
            fc1.forward(pool, &mut hidden, &mut scratch, &normed);
            pool.for_chunks(&mut hidden, inner, 1, |_, row| {
                row.iter_mut().for_each(|v| *v = gelu(*v));
            });
            fc2.forward(pool, &mut added, &mut scratch, &hidden);
            add_rows(pool, &mut x, &added, d);
        }
        let out = self
            .merger
            .apply(pool, &x[d..], d * unit, c.out_hidden_size);
        Ok(unorder(&order, &out))
    }
}

/// InternViT's learned position embeddings for the class token and then each patch of `grid`
/// in the order of its blocks of patches, `[1 + patches, d]`. The table is for one square grid,
/// which pictures are resized to fit.
pub fn internvit_positions(
    table: &[f32],
    d: usize,
    grid: [usize; 3],
    merge: usize,
) -> Result<Vec<f32>> {
    let side = (((table.len() / d) - 1) as f64).sqrt() as usize;
    let [frames, h, w] = grid;
    ensure!(
        frames == 1 && h == side && w == side,
        "InternViT takes {side} x {side} patches, not {h} x {w}"
    );
    let mut out = table[..d].to_vec();
    for by in 0..h / merge {
        for bx in 0..w / merge {
            for iy in 0..merge {
                for ix in 0..merge {
                    let (row, col) = (by * merge + iy, bx * merge + ix);
                    out.extend_from_slice(&table[(1 + row * side + col) * d..][..d]);
                }
            }
        }
    }
    Ok(out)
}

/// Qwen3-VL's learned position embeddings for each patch of a `grid`, in the order of its
/// blocks of patches, `[patches, d]`: the square table resampled bilinearly (corners aligned) to
/// the grid's height and width, as transformers does it.
pub fn position_embeddings(table: &[f32], d: usize, grid: [usize; 3], merge: usize) -> Vec<f32> {
    let side = ((table.len() / d) as f64).sqrt() as usize;
    let [frames, h, w] = grid;
    // Each output position's two taps and their weights along one axis.
    let taps = |size: usize| -> Vec<[(usize, f32); 2]> {
        (0..size)
            .map(|i| {
                let src = i as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
                let floor = src.floor();
                let at = |offset: usize| {
                    let tap = (floor as usize + offset).min(side - 1);
                    let distance = (src - floor - offset as f32).abs();
                    (tap, (1.0 - distance).max(0.0))
                };
                [at(0), at(1)]
            })
            .collect()
    };
    let (rows, cols) = (taps(h), taps(w));
    let mut out = Vec::with_capacity(frames * h * w * d);
    let mut value = vec![0.0f32; d];
    for _ in 0..frames {
        for by in 0..h / merge {
            for bx in 0..w / merge {
                for iy in 0..merge {
                    for ix in 0..merge {
                        let (row, col) = (by * merge + iy, bx * merge + ix);
                        value.fill(0.0);
                        for &(r, wr) in &rows[row] {
                            for &(c, wc) in &cols[col] {
                                let weight = wr * wc;
                                let from = &table[(r * side + c) * d..][..d];
                                for (v, &t) in value.iter_mut().zip(from) {
                                    *v += t * weight;
                                }
                            }
                        }
                        out.extend_from_slice(&value);
                    }
                }
            }
        }
    }
    out
}

/// Rows of `values`, `block` wide for each block of patches, put in `order`.
pub fn reorder(order: &[usize], values: &[f32], block: usize) -> Vec<f32> {
    (order.iter())
        .flat_map(|&b| &values[b * block..(b + 1) * block])
        .copied()
        .collect()
}

/// How the encoder goes through an image: block by block in `order` (window by window), with
/// each patch's 2D RoPE rotation. The same for the GPUs.
pub struct Layout {
    /// The image's blocks of patches, in the order the encoder takes them.
    pub order: Vec<usize>,
    /// Where each window starts, in patches, then where the last ends.
    pub windows: Vec<usize>,
    /// The same for each frame, which the layers that aren't windowed look across.
    pub frames: Vec<usize>,
    /// The patches' values in that order, `[patches, patch_len]`.
    pub input: Vec<f32>,
    /// Each patch's rotations, `[patches, head_dim / 2]`: the first quarter of each head's
    /// frequencies turn with the patch's row, the second with its column (then the same again,
    /// for the rotation's other half).
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl VisionConfig {
    /// How many values a patch has.
    pub fn patch_len(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

/// Work out how the encoder goes through `patches` (see [`Layout`]).
pub fn layout(c: &VisionConfig, patches: &Patches) -> Result<Layout> {
    let head_dim = c.hidden_size / c.num_heads;
    let m = c.spatial_merge_size;
    let unit = m * m;
    let patch_len = c.patch_len();
    let n = patches.grid.iter().product::<usize>();
    ensure!(
        patches.values.len() == n * patch_len && n % unit == 0,
        "the patches don't match the vision encoder"
    );
    ensure!(
        head_dim.is_multiple_of(4),
        "vision heads of {head_dim} don't split in four for 2D RoPE"
    );
    // Only Qwen2.5-VL has windows: the others keep the image's own order.
    let window_blocks = match c.kind {
        VisionKind::Qwen25 => c.window_size / m / c.patch_size,
        _ => usize::MAX / 2,
    };
    let (order, windows) = window_order(patches.grid, m, window_blocks.max(1));
    let frame_len = patches.grid[1] * patches.grid[2];
    let frame_starts = (0..=patches.grid[0]).map(|f| f * frame_len).collect();
    let reorder = |values: &[f32], width: usize| reorder(&order, values, unit * width);
    let quarter = head_dim / 4;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / 10000f64.powf((2 * k) as f64 / (head_dim / 2) as f64))
        .collect();
    let [frames, grid_h, grid_w] = patches.grid;
    let mut positions = Vec::with_capacity(n * 2);
    for _ in 0..frames {
        for by in 0..grid_h / m {
            for bx in 0..grid_w / m {
                for iy in 0..m {
                    for ix in 0..m {
                        positions.push((by * m + iy) as f32);
                        positions.push((bx * m + ix) as f32);
                    }
                }
            }
        }
    }
    let positions = reorder(&positions, 2);
    let half = head_dim / 2;
    let (mut cos, mut sin) = (vec![0.0; n * half], vec![0.0; n * half]);
    for i in 0..n {
        for j in 0..half {
            let (axis, k) = (j / quarter, j % quarter);
            let angle = positions[i * 2 + axis] as f64 * inv_freq[k];
            cos[i * half + j] = angle.cos() as f32;
            sin[i * half + j] = angle.sin() as f32;
        }
    }
    let input = reorder(&patches.values, patch_len);
    Ok(Layout {
        order,
        windows,
        frames: frame_starts,
        input,
        cos,
        sin,
    })
}

/// The encoder's output, one row a block in window order, put back in the image's order.
pub fn unorder(order: &[usize], out: &[f32]) -> Vec<f32> {
    let width = out.len() / order.len().max(1);
    let mut result = vec![0.0; out.len()];
    for (i, &b) in order.iter().enumerate() {
        result[b * width..(b + 1) * width].copy_from_slice(&out[i * width..(i + 1) * width]);
    }
    result
}

/// Attention with no causal mask, each row seeing the rows of its own segment: `segments` holds
/// where each starts, then where the last ends.
fn segment_attention(
    pool: &Pool,
    out: &mut [f32],
    (q, k, v): (&[f32], &[f32], &[f32]),
    heads: usize,
    segments: &[usize],
) {
    let d = q.len() / (segments[segments.len() - 1].max(1));
    let head_dim = d / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    pool.for_chunks(out, d, 1, |i, out| {
        let s = segments.partition_point(|&start| start <= i) - 1;
        let (first, last) = (segments[s], segments[s + 1]);
        with_scratch(last - first, |scores| {
            for h in 0..heads {
                let query = &q[i * d + h * head_dim..][..head_dim];
                let mut best = f32::NEG_INFINITY;
                for (j, score) in (first..last).zip(scores.iter_mut()) {
                    let key = &k[j * d + h * head_dim..][..head_dim];
                    *score = crate::ops::dot(query, key) * scale;
                    best = best.max(*score);
                }
                let mut total = 0.0;
                for score in scores.iter_mut() {
                    *score = (*score - best).exp();
                    total += *score;
                }
                let to = &mut out[h * head_dim..(h + 1) * head_dim];
                to.fill(0.0);
                for (j, &weight) in (first..last).zip(scores.iter()) {
                    let value = &v[j * d + h * head_dim..][..head_dim];
                    for (o, &x) in to.iter_mut().zip(value) {
                        *o += weight * x;
                    }
                }
                to.iter_mut().for_each(|o| *o /= total);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_follow_transformers() {
        // A size already in whole blocks stays; others round to the nearest block.
        assert_eq!(
            smart_resize(448, 336, 28, 3136, 12845056).unwrap(),
            (448, 336)
        );
        assert_eq!(
            smart_resize(500, 375, 28, 3136, 12845056).unwrap(),
            (504, 364)
        );
        // Too many pixels shrinks it, keeping its shape as far as blocks allow.
        assert_eq!(
            smart_resize(4000, 3000, 28, 3136, 1003520).unwrap(),
            (1148, 840)
        );
        // Too few grows it.
        assert_eq!(smart_resize(20, 20, 28, 3136, 12845056).unwrap(), (56, 56));
    }

    #[test]
    fn windows_cover_every_block_once() {
        let (order, starts) = window_order([1, 20, 12], 2, 4);
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, (0..60).collect::<Vec<_>>());
        // 10 x 6 blocks in windows of 4 x 4: 3 x 2 windows, the last row and column partial.
        assert_eq!(starts.len(), 7);
        assert_eq!(*starts.last().unwrap(), 240);
        assert_eq!(&order[..5], &[0, 1, 2, 3, 6]);
    }

    #[test]
    fn base64_reads_both_alphabets() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64_decode("-_8=").unwrap(), [0xfb, 0xff]);
        assert_eq!(base64_decode("+/8=").unwrap(), [0xfb, 0xff]);
        assert!(base64_decode("aGV*").is_none());
        assert!(base64_decode("aG=Vs").is_none());
        let url = "data:image/png;base64,aGVsbG8=";
        assert_eq!(image_bytes(url).unwrap(), b"hello");
        assert!(image_bytes("https://example.com/cat.png").is_err());
        assert!(image_bytes("data:image/png,hello").is_err());
    }

    fn preprocessor() -> Preprocessor {
        Preprocessor {
            min_pixels: 0,
            max_pixels: 1 << 30,
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 2,
            mean: [0.0; 3],
            std: [1.0; 3],
            fixed: None,
            tiles: None,
        }
    }

    fn flat(width: usize, height: usize, value: u8) -> Picture {
        Picture {
            width,
            height,
            rgb: vec![value; width * height * 3],
        }
    }

    #[test]
    fn videos_pair_up_frames() {
        let p = preprocessor();
        // Three frames: the last is repeated to make two groups of two.
        let frames: Vec<Picture> = (0..3).map(|i| flat(8, 4, i * 50)).collect();
        let patches = p.prepare_video(&frames, 2.0, VisionKind::Qwen2).unwrap();
        assert_eq!(patches.grid, [2, 2, 4]);
        let patch_len = 3 * 2 * 2 * 2;
        // The second group's first patch: frame 2's pixels, then frame 2's again.
        let second = &patches.values[8 * patch_len..9 * patch_len];
        assert!(second.iter().all(|&v| v == 100.0 / 255.0));
        // The first group's: frame 0's four values for each channel, then frame 1's.
        assert_eq!(patches.values[3], 0.0);
        assert_eq!(patches.values[4], 50.0 / 255.0);
        let video = patches.video.as_ref().unwrap();
        assert_eq!(video.seconds_per_patch, 1.0);
        // Frames 0 and 1 are at 0 and 0.5 s, frame 2 (twice) at 1 s.
        assert_eq!(video.times, vec![0.25, 1.0]);
        let split = patches.split_frames();
        assert_eq!(split.len(), 2);
        assert_eq!(split[1].0.grid, [1, 2, 4]);
        assert_eq!(split[1].1, 1.0);
        // A picture is a still frame, repeated.
        let picture = p.prepare(&flat(8, 4, 50)).unwrap();
        assert_eq!(picture.grid, [1, 2, 4]);
        assert!(picture.video.is_none());
    }

    #[test]
    fn position_embeddings_resample_with_corners_aligned() {
        // A 3 x 3 table of one value each, the row times 10 plus the column.
        let table: Vec<f32> = (0..9).map(|i| (i / 3 * 10 + i % 3) as f32).collect();
        // The same size: each patch gets its own, in the order of blocks of 2 x 2.
        let same = position_embeddings(&table, 1, [1, 3, 3], 1);
        assert_eq!(same, table);
        // Five across: halfway points in between.
        let wide = position_embeddings(&table, 1, [1, 1, 5], 1);
        assert_eq!(wide, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        let blocks = position_embeddings(&table, 1, [1, 2, 2], 2);
        assert_eq!(blocks, vec![0.0, 2.0, 20.0, 22.0]);
    }

    #[test]
    fn tiles_follow_the_pictures_shape() {
        // 4:3 is exactly 4 x 3 tiles of 12 at most.
        assert_eq!(tile_grid(336, 448, 448, 448, 1, 12), (4, 3));
        assert_eq!(tile_grid(448, 448, 448, 448, 1, 12), (1, 1));
        // A tie between 1 x 1, 2 x 2 and 3 x 3: more tiles while the picture is over half
        // their area.
        assert_eq!(tile_grid(1000, 1000, 448, 448, 1, 12), (3, 3));
        assert_eq!(tile_grid(2000, 1000, 448, 448, 1, 12), (2, 4));
        assert_eq!(tile_grid(600, 300, 448, 448, 1, 12), (1, 2));
    }

    #[test]
    fn erf_is_accurate() {
        for (x, expected) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (-2.0, -0.995_322_265),
        ] {
            assert!((erf(x) - expected).abs() < 2e-7, "erf({x}) = {}", erf(x));
        }
    }
}
