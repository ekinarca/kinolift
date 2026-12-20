//! The tools' arguments and results, with the JSON Schemas clients see.
//!
//! Arguments are read strictly: an argument a tool does not take is an
//! error that names the ones it does, so that a misspelt option is never
//! silently ignored. The options shared with `kinolift run` go through
//! [`crate::run_cmd::prepare`], exactly as the command line's do.

use crate::device::Device;
use crate::run_cmd::RunOptions;
use kinolift_engine::EngineError;
use kinolift_fast::{FitBox, PlanError};
use kinolift_media::encode::{Codec, Quality};
use kinolift_ncnn::Precision;
use rmcp::model::JsonObject;
use rmcp::schemars::{self, JsonSchema};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Read a tool's arguments as `T`, refusing names its schema does not list.
///
/// # Errors
///
/// `invalid_arguments`, naming what is wrong and what the tool takes.
pub fn parse<T: DeserializeOwned>(
    arguments: Option<JsonObject>,
    schema: &JsonObject,
) -> Result<T, EngineError> {
    let arguments = arguments.unwrap_or_default();
    let known: Vec<&str> = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let unknown: Vec<&str> = arguments
        .keys()
        .map(String::as_str)
        .filter(|k| !known.contains(k))
        .collect();
    let takes = if known.is_empty() {
        "no arguments".to_string()
    } else {
        known.join(", ")
    };
    if !unknown.is_empty() {
        return Err(EngineError::InvalidRequest {
            code: "invalid_arguments",
            message: format!("unknown argument {}", unknown.join(", ")),
            hint: format!("This tool takes: {takes}."),
        });
    }
    serde_json::from_value(serde_json::Value::Object(arguments)).map_err(|e| {
        EngineError::InvalidRequest {
            code: "invalid_arguments",
            message: format!("the arguments are not valid: {e}"),
            hint: format!("This tool takes: {takes}; its input schema gives each one's type."),
        }
    })
}

/// No arguments.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct NoArgs {}

/// Arguments of `probe_media`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ProbeArgs {
    /// The video file: an absolute path, or relative to the folder the
    /// server runs in.
    pub path: PathBuf,
    /// Describe the video stream with this index instead of the one
    /// Kinolift would restore.
    pub video_stream: Option<u32>,
}

/// Where the model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrecisionName {
    /// Chosen for the device.
    Auto,
    /// fp16 storage with fp32 arithmetic (the GPU default).
    Fp16Storage,
    /// fp16 throughout: faster on some GPUs, less accurate.
    Fp16,
    /// fp32 throughout (the CPU default).
    Fp32,
}

impl PrecisionName {
    fn precision(self) -> Option<Precision> {
        match self {
            PrecisionName::Auto => None,
            PrecisionName::Fp16Storage => Some(Precision::Fp16Storage),
            PrecisionName::Fp16 => Some(Precision::Fp16),
            PrecisionName::Fp32 => Some(Precision::Fp32),
        }
    }
}

/// The model options `start_job` and `preview_frame` share with
/// `kinolift run`.
#[derive(Debug, Default, Deserialize, JsonSchema)]
pub struct ModelArgs {
    /// The restoration model: a family (`general` for real footage, the
    /// default; `anime` for drawn content; `general-hq` and `anime-hq` for
    /// stills), a model name from `list_models`, or the path of a model's
    /// .json or .param file. `none` restores nothing: the video is
    /// re-encoded, resized only when `scale` or `to` asks.
    pub model: Option<String>,
    /// Make the picture this many times larger, 1 to 4 (1 restores at the
    /// original size; `kinolift run --scale`). Default: 2, kept within 4K
    /// (3840×2160) unless `scale` or `to` says otherwise.
    pub scale: Option<u32>,
    /// Make the picture as large as fits this size, keeping its shape:
    /// `720p`, `1080p`, `1440p`, `4k`, `8k` or `WxH` such as `1920x800`
    /// (`kinolift run --to`). Instead of `scale`.
    pub to: Option<String>,
    /// How much noise and grain to remove, 0 to 1: 0 keeps the most, 1
    /// removes the most (`kinolift run --denoise`). Only models with a
    /// weak-denoise twin take it (`general` does). Default: the model's
    /// own, 0.5 for `general`.
    pub denoise: Option<f64>,
    /// Where the model runs: `auto`, `gpu`, `cpu` or `gpu:N` (N as
    /// `system_info` lists the GPUs).
    pub device: Option<String>,
    /// Largest tile side in pixels, 48 to 8192. Default: from the device's
    /// memory.
    pub tile: Option<u32>,
    /// Tiles processed at the same time, 1 to 8.
    pub concurrency: Option<u8>,
    /// Number format inside the model.
    pub precision: Option<PrecisionName>,
}

impl ModelArgs {
    /// Fill in `options` from these arguments.
    fn apply(self, options: &mut RunOptions) -> Result<(), EngineError> {
        options.model = self.model;
        options.device = self.device.as_deref().map(device).transpose()?;
        options.tile = self.tile;
        options.concurrency = self.concurrency;
        options.precision = self.precision.and_then(PrecisionName::precision);
        options.scale = self.scale;
        options.to = self.to.as_deref().map(fit_box).transpose()?;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a strength from 0 to 1 (checked by run_cmd::prepare) fits an f32"
        )]
        {
            options.denoise = self.denoise.map(|d| d as f32);
        }
        Ok(())
    }
}

fn fit_box(text: &str) -> Result<FitBox, EngineError> {
    text.parse()
        .map_err(|e: PlanError| EngineError::InvalidRequest {
            code: "invalid_arguments",
            message: e.to_string(),
            hint: "Give to as 720p, 1080p, 1440p, 4k, 8k or a width and height such as 1920x800."
                .into(),
        })
}

fn device(text: &str) -> Result<Device, EngineError> {
    crate::parse_device(text).map_err(|message| EngineError::InvalidRequest {
        code: "invalid_arguments",
        message,
        hint: "Give auto, gpu, cpu, or gpu:N with N as system_info lists the GPUs.".into(),
    })
}

/// Arguments of `preview_frame`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct PreviewArgs {
    /// The video file: an absolute path, or relative to the folder the
    /// server runs in.
    pub path: PathBuf,
    /// The moment to show, in seconds after the first frame. Default: a
    /// tenth of the way in.
    pub time_s: Option<f64>,
    /// The frame to show, counted from 0 at the video's frame rate; instead
    /// of `time_s`.
    pub frame: Option<u64>,
    /// What the two images show: `whole` (the whole frame, fitted into
    /// 1280 pixels wide) or `detail` (the middle of the frame at full size,
    /// up to 1280×720, to judge sharpness). Default: whole.
    pub view: Option<View>,
    /// The video stream to preview, as `probe_media` numbers them.
    pub video_stream: Option<u32>,
    /// Deinterlace when the source is interlaced. Default: true.
    pub deinterlace: Option<bool>,
    #[serde(flatten)]
    #[allow(missing_docs, reason = "flattened; each field is documented")]
    pub model: ModelArgs,
}

/// What `preview_frame`'s images show.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum View {
    /// The whole frame, fitted into 1280 pixels wide.
    #[default]
    Whole,
    /// The middle of the frame at full size, up to 1280×720.
    Detail,
}

impl PreviewArgs {
    /// The run options the preview shares with a job.
    pub fn options(self, input: PathBuf) -> Result<(RunOptions, PreviewMoment), EngineError> {
        let moment = match (self.time_s, self.frame) {
            (Some(_), Some(_)) => {
                return Err(EngineError::InvalidRequest {
                    code: "invalid_arguments",
                    message: "time_s and frame both choose the frame".into(),
                    hint: "Give one of them, or neither for a frame a tenth of the way in.".into(),
                });
            }
            (Some(t), None) => PreviewMoment::Seconds(t),
            (None, Some(n)) => PreviewMoment::Frame(n),
            (None, None) => PreviewMoment::Default,
        };
        let mut options = RunOptions {
            video_stream: self.video_stream,
            no_deinterlace: !self.deinterlace.unwrap_or(true),
            ..RunOptions::new(input)
        };
        self.model.apply(&mut options)?;
        Ok((options, moment))
    }
}

/// Which frame to preview.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreviewMoment {
    /// A tenth of the way in.
    Default,
    /// Seconds after the first frame.
    Seconds(f64),
    /// A frame index.
    Frame(u64),
}

/// Video codecs, as `kinolift run --codec` takes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CodecName {
    /// HEVC (H.265).
    Hevc,
    /// H.264.
    H264,
    /// AV1.
    Av1,
    /// Apple ProRes.
    Prores,
    /// FFV1 (lossless).
    Ffv1,
}

impl From<CodecName> for Codec {
    fn from(c: CodecName) -> Self {
        match c {
            CodecName::Hevc => Codec::Hevc,
            CodecName::H264 => Codec::H264,
            CodecName::Av1 => Codec::Av1,
            CodecName::Prores => Codec::ProRes,
            CodecName::Ffv1 => Codec::Ffv1,
        }
    }
}

/// How hard to compress, as `kinolift run --quality` takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QualityName {
    /// Visually lossless; large files.
    Archival,
    /// Excellent quality at sensible sizes (the default).
    High,
    /// Smaller files, still clean.
    Compact,
}

impl From<QualityName> for Quality {
    fn from(q: QualityName) -> Self {
        match q {
            QualityName::Archival => Quality::Archival,
            QualityName::High => Quality::High,
            QualityName::Compact => Quality::Compact,
        }
    }
}

/// Arguments of `start_job`: the options of `kinolift run`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct StartJobArgs {
    /// The video to process: an absolute path, or relative to the folder
    /// the server runs in.
    pub input: PathBuf,
    /// The output file; its extension picks the container (.mkv, .mp4 or
    /// .mov). Default: <input name>.kinolift.mkv next to the input.
    pub output: Option<PathBuf>,
    /// Replace the output if it exists. An input is never replaced.
    pub overwrite: Option<bool>,
    /// Start over instead of resuming an interrupted job with the same
    /// output (`kinolift run --restart`).
    pub restart: Option<bool>,
    /// The video stream to restore, as `probe_media` numbers them.
    pub video_stream: Option<u32>,
    /// Video codec. Default: the best one that works here and keeps the
    /// source's bit depth and HDR.
    pub codec: Option<CodecName>,
    /// A specific FFmpeg encoder; `system_info` lists the ones that work.
    pub encoder: Option<String>,
    /// How hard to compress. Default: high.
    pub quality: Option<QualityName>,
    /// Deinterlace when the source is interlaced. Default: true.
    pub deinterlace: Option<bool>,
    #[serde(flatten)]
    #[allow(missing_docs, reason = "flattened; each field is documented")]
    pub model: ModelArgs,
}

impl StartJobArgs {
    /// The job's options, with `input` and `output` already resolved.
    pub fn options(
        self,
        input: PathBuf,
        output: Option<PathBuf>,
    ) -> Result<RunOptions, EngineError> {
        let mut options = RunOptions {
            output,
            codec: self.codec.map(Codec::from),
            encoder: self.encoder,
            quality: self.quality.map_or(Quality::High, Quality::from),
            no_deinterlace: !self.deinterlace.unwrap_or(true),
            overwrite: self.overwrite.unwrap_or(false),
            restart: self.restart.unwrap_or(false),
            video_stream: self.video_stream,
            ..RunOptions::new(input)
        };
        self.model.apply(&mut options)?;
        Ok(options)
    }
}

/// Arguments naming a job.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct JobArgs {
    /// The job's id, as `start_job` returned it.
    pub job_id: String,
}

/// Arguments of `wait_job`.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct WaitArgs {
    /// The job's id, as `start_job` returned it.
    pub job_id: String,
    /// Return after this many seconds even if the job is still running,
    /// 1 to 600. Default: 25. Keep it below the client's request timeout
    /// (often 60 s) and call again; longer waits suit clients that allow
    /// long requests.
    pub timeout_s: Option<f64>,
}

/// A model, as `list_models` reports it.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ModelEntry {
    /// The name `model` takes.
    pub name: String,
    /// Upscale factor.
    pub scale: u32,
    /// `fast` (made for video), `slow` (made for stills: several times
    /// slower per frame) or `unknown`, from the computation its network
    /// spends per pixel.
    pub speed: &'static str,
    /// It takes a denoise strength (`denoise`).
    pub denoise: bool,
    /// Size of the weights in bytes.
    pub weight_bytes: u64,
    /// SPDX licence of the weights, when recorded.
    pub license: Option<String>,
    /// The model's sidecar file.
    pub sidecar: PathBuf,
}

/// The result of `list_models`.
#[derive(Debug, Serialize, JsonSchema)]
pub struct ModelList {
    /// Every model found, by name.
    pub models: Vec<ModelEntry>,
    /// The model families `model` takes by name (`general`, the default;
    /// `anime`, `general-hq`, `anime-hq`): their models, smallest scale
    /// first, those installed, speed, use, licences and whether they take
    /// a denoise strength.
    #[schemars(with = "Vec<serde_json::Value>")]
    pub aliases: Vec<serde_json::Value>,
    /// The folders searched, in order.
    pub dirs: Vec<PathBuf>,
    /// Model files found that cannot be used, and why.
    #[schemars(with = "Vec<serde_json::Value>")]
    pub problems: Vec<serde_json::Value>,
}

/// The full-size images a preview wrote.
#[derive(Debug, Serialize, JsonSchema)]
pub struct PreviewFiles {
    /// The source frame, resized to the output's size, 16-bit PNG.
    pub source_png: PathBuf,
    /// The processed frame, 16-bit PNG.
    pub restored_png: PathBuf,
}

/// The result of `preview_frame` (the images come as image content).
#[derive(Debug, Serialize, JsonSchema)]
pub struct PreviewResult {
    /// The moment shown, seconds after the first frame.
    pub time_s: f64,
    /// The frame's index in the job's output.
    pub frame: u64,
    /// Whether `frame` is exact; when false the source's frame rate varies
    /// and `frame` is the time × the rate the file states.
    pub frame_exact: bool,
    /// The decoded frame's size, `[width, height]`.
    pub input_size: [u32; 2],
    /// The processed frame's size, `[width, height]`.
    pub output_size: [u32; 2],
    /// What the images show.
    pub view: View,
    /// What processed the frame (model, device, precision).
    pub processor: String,
    /// The deinterlacing filter, when one runs.
    pub deinterlace: Option<String>,
    /// How long each step took, seconds.
    #[schemars(with = "serde_json::Value")]
    pub timing: kinolift_engine::PreviewTiming,
    /// An estimate of the whole job's time, with `method` saying how it is
    /// computed; absent when the video's length is unknown.
    #[schemars(with = "Option<serde_json::Value>")]
    pub estimate: Option<kinolift_engine::JobEstimate>,
    /// What the user should know.
    #[schemars(with = "Vec<serde_json::Value>")]
    pub findings: Vec<kinolift_proto::Finding>,
    /// The full-size images: the files of the 8 most recent previews are
    /// kept, older ones are removed, and all of them when the server stops.
    pub files: PreviewFiles,
}

/// The result of `list_jobs`.
#[derive(Debug, Serialize, JsonSchema)]
pub struct JobList {
    /// Every job of this server, oldest first.
    pub jobs: Vec<super::jobs::JobSnapshot>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema<T: JsonSchema + 'static>() -> JsonObject {
        rmcp::model::Tool::new("t", "t", JsonObject::new())
            .with_input_schema::<T>()
            .input_schema
            .as_ref()
            .clone()
    }

    fn args(value: serde_json::Value) -> Option<JsonObject> {
        match value {
            serde_json::Value::Object(map) => Some(map),
            _ => None,
        }
    }

    #[test]
    fn unknown_arguments_are_named() {
        let err = parse::<ProbeArgs>(args(json!({"path": "a", "pth": 1})), &schema::<ProbeArgs>())
            .unwrap_err();
        assert_eq!(err.code(), "invalid_arguments");
        assert!(err.to_string().contains("pth"), "{err}");
        assert!(err.hint().unwrap().contains("path, video_stream"));
    }

    #[test]
    fn flattened_options_are_known_and_typed() {
        let schema = schema::<StartJobArgs>();
        let props = schema["properties"].as_object().unwrap();
        for name in [
            "input", "model", "scale", "to", "denoise", "restart", "device", "tile",
        ] {
            assert!(props.contains_key(name), "{name} in {props:?}");
        }
        let parsed: StartJobArgs = parse(
            args(json!({"input": "a.mkv", "model": "x", "tile": 256, "precision": "fp16_storage"})),
            &schema,
        )
        .unwrap();
        let options = parsed.options(PathBuf::from("a.mkv"), None).unwrap();
        assert_eq!(options.model.as_deref(), Some("x"));
        assert_eq!(options.tile, Some(256));
        assert_eq!(options.precision, Some(Precision::Fp16Storage));
        let err = parse::<StartJobArgs>(args(json!({"input": 3})), &schema).unwrap_err();
        assert_eq!(err.code(), "invalid_arguments");
        let err = parse::<StartJobArgs>(args(json!({"input": "a", "device": "tpu"})), &schema)
            .and_then(|a| a.options(PathBuf::from("a"), None))
            .unwrap_err();
        assert_eq!(err.code(), "invalid_arguments");
    }

    #[test]
    fn a_preview_takes_a_time_or_a_frame() {
        let schema = schema::<PreviewArgs>();
        let both: PreviewArgs = parse(
            args(json!({"path": "a", "time_s": 1.0, "frame": 3})),
            &schema,
        )
        .unwrap();
        assert_eq!(
            both.options(PathBuf::from("a")).unwrap_err().code(),
            "invalid_arguments"
        );
        let frame: PreviewArgs = parse(args(json!({"path": "a", "frame": 3})), &schema).unwrap();
        assert_eq!(
            frame.options(PathBuf::from("a")).unwrap().1,
            PreviewMoment::Frame(3)
        );
    }
}
