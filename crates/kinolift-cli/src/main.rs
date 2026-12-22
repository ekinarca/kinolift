//! The `kinolift` command.

mod device;
mod doctor;
mod fmt;
mod gpu_check;
mod hints;
mod interrupt;
mod log;
mod mcp;
mod models_cmd;
mod output;
mod preview_cmd;
mod probe_cmd;
mod redact;
mod run_cmd;
mod stream;
mod term;
mod ui;

use clap::{Parser, Subcommand, ValueEnum};
use device::Device;
use kinolift_engine::{Engine, EngineError};
use kinolift_fast::{Catalog, DEFAULT_ALIAS, FitBox, request};
use kinolift_media::encode::{Codec, Quality};
use kinolift_media::{CancelToken, FfmpegTools, LocateOptions};
use kinolift_ncnn::Precision;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use ui::Ui;

/// The exit codes, as `--help` lists them.
const EXIT_CODES: &str = "\
Exit codes:
  0    Done.
  1    Failed; the error says why.
  2    The command line is wrong.
  3    The output was written but failed verification; it is kept for inspection.
  130  Stopped by Ctrl-C, SIGTERM or SIGHUP. Finished segments are kept next to the
       output (in .<output name>.kinolift), and the same command run again
       resumes the job; an output already written in full is kept, unchecked.";

/// Restore and upscale video locally, on whatever GPU you have.
#[derive(Debug, Parser)]
#[command(name = "kinolift", version, long_about = None, after_help = EXIT_CODES)]
struct Cli {
    /// Folder that holds ffmpeg and ffprobe. Default: `KINOLIFT_FFMPEG_DIR`
    /// when it is set (it must hold both); otherwise ffmpeg and ffprobe next
    /// to the kinolift program, then the PATH. Kinolift does not include
    /// FFmpeg: install FFmpeg 7.1 or newer.
    #[arg(long, global = true, value_name = "DIR")]
    ffmpeg_dir: Option<PathBuf>,

    /// Extra folder to look for models in (repeatable). Searched first, then
    /// `KINOLIFT_MODELS`, then the models that came with Kinolift.
    #[arg(long = "models-dir", global = true, value_name = "DIR")]
    models_dirs: Vec<PathBuf>,

    /// Print Kinolift's log on stderr: -v for what it decides, -vv for
    /// details (ncnn's own messages too), -vvv for everything (FFmpeg's own
    /// messages too). Without it,
    /// `KINOLIFT_LOG` (off, error, warn, info, debug or trace) sets the level;
    /// warnings show by default.
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Show what a video contains and how Kinolift will treat it.
    Probe {
        /// The video to inspect.
        file: PathBuf,
        /// Describe the video stream with this index (the # before each
        /// stream) instead of the one Kinolift would restore.
        #[arg(long, value_name = "INDEX")]
        video_stream: Option<u32>,
        /// Print the full probe card as JSON (an error as {"error": {...}}).
        #[arg(long)]
        json: bool,
    },
    /// Check FFmpeg, the encoders, the GPUs and the models on this machine.
    ///
    /// Exits with 1 when no job could run here: FFmpeg is missing or too
    /// old, or none of its encoders works.
    Doctor {
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Leave out what identifies this machine (GPU UUIDs and other
        /// hardware IDs) and its folders, for sharing the report: the home
        /// folder is written as ~, every path keeps only its last name
        /// (…/ffmpeg), and models are named by file and SHA-256.
        #[arg(long)]
        redact: bool,
    },
    /// List the model families and the models Kinolift can find.
    Models {
        /// Print the list as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Restore a video: by default with the general model at twice the
    /// size, kept within 4K.
    #[command(after_help = EXIT_CODES)]
    Run(RunArgs),
    /// Render one frame as `run` would, write it as a PNG, and estimate the
    /// whole job's time.
    Preview(preview_cmd::PreviewArgs),
    /// Serve Kinolift to AI agents: a Model Context Protocol server on
    /// stdin and stdout.
    ///
    /// Add it to Claude Code with `claude mcp add kinolift -- kinolift mcp`.
    /// Only protocol messages go to stdout; logs go to stderr.
    Mcp,
    /// Open one GPU as a job would and exit: what `run` starts in a process
    /// of its own before it uses a GPU (see `gpu_check`).
    #[command(hide = true)]
    CheckGpu {
        /// The Vulkan driver's file; Kinolift's own search without it.
        #[arg(long, value_name = "FILE")]
        driver: Option<PathBuf>,
        /// ncnn's own search for the driver instead.
        #[arg(long, conflicts_with = "driver")]
        system_driver: bool,
        /// The device, as in `--device gpu:N`.
        #[arg(long)]
        index: u32,
    },
}

#[derive(Debug, clap::Args)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each is a command-line flag of its own, independent of the others"
)]
struct RunArgs {
    /// The video to process.
    input: PathBuf,
    /// Restore the video stream with this index (the # `kinolift probe`
    /// shows) when the file has several. Default: the one marked as the
    /// default, else the largest picture.
    #[arg(long, value_name = "INDEX")]
    video_stream: Option<u32>,
    /// Output file; its extension picks the container (.mkv, .mp4 or .mov).
    /// Default: <input name>.kinolift.mkv next to the input.
    #[arg(short, long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// Video codec. Default: the best one that works here and keeps the
    /// source's bit depth and HDR.
    #[arg(long, value_enum)]
    codec: Option<CodecArg>,
    /// A specific FFmpeg encoder (`libx265`, `hevc_videotoolbox`, ...);
    /// `kinolift doctor` lists the ones that work here.
    #[arg(long, value_name = "NAME")]
    encoder: Option<String>,
    /// How hard to compress.
    #[arg(long, value_enum, default_value_t = QualityArg::High)]
    quality: QualityArg,
    /// Never deinterlace, even when the source is interlaced.
    #[arg(long)]
    no_deinterlace: bool,
    #[command(flatten)]
    restore: ModelArgs,
    /// Replace the output file if it exists. An unfinished job for the
    /// output is still resumed.
    #[arg(long)]
    overwrite: bool,
    /// Start over: discard the unfinished job for this output (its
    /// finished segments, kept in `.<output name>.kinolift` next to it).
    /// Without it, a stopped job resumes where it stopped, and one started
    /// with other settings is refused.
    #[arg(long)]
    restart: bool,
    /// Print events as JSON lines on stdout instead of progress for people.
    /// The first line is a `hello` event with the protocol version, the last
    /// is `done` or `failed`.
    #[arg(long)]
    json: bool,
}

/// What a job does to the frames: the options `run` and `preview` share.
#[derive(Debug, Clone, PartialEq, clap::Args)]
pub(crate) struct ModelArgs {
    /// Restore with this model: a family (general for real footage, anime
    /// for drawn content, general-hq and anime-hq for stills; `kinolift
    /// models` lists them), a model name, or the path of a model's .json or
    /// .param file. `none` restores nothing: the frames are only
    /// deinterlaced when they need to be and resized with --scale or --to,
    /// and `run` re-encodes the video with its audio and subtitles.
    /// Default: general.
    #[arg(short, long, value_name = "NAME")]
    model: Option<String>,
    /// Make the picture N times larger, 1 to 4 (1 restores at the original
    /// size). Default: 2, kept within 4K (3840×2160) unless --scale or --to
    /// says otherwise.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=4), conflicts_with = "to")]
    scale: Option<u32>,
    /// Make the picture as large as fits SIZE, keeping its shape as it is
    /// shown: 720p, 1080p, 1440p, 4k, 8k, or a width and height such as
    /// 1920x800. The output has square pixels and even sides; 1080p and the
    /// like turn upright for a portrait video.
    #[arg(long, value_name = "SIZE", value_parser = parse_size)]
    to: Option<FitBox>,
    /// How much noise and grain to remove, 0 to 1: 0 keeps the most, 1
    /// removes the most. Only models that blend in a weak-denoise twin take
    /// it (general does). Default: the model's own, 0.5 for general.
    #[arg(long, value_name = "STRENGTH", value_parser = parse_denoise)]
    denoise: Option<f32>,
    /// Where the model runs: auto (the GPU `kinolift doctor` marks as the
    /// default; the CPU, with a warning, when no GPU can be used), gpu (that
    /// GPU, and an error without one), cpu, or gpu:N (N as `kinolift doctor`
    /// lists it). Default: auto.
    #[arg(long, value_name = "DEVICE", value_parser = parse_device)]
    device: Option<Device>,
    /// Largest tile side in pixels, 48 to 8192. Default: from the device's
    /// memory; tiles shrink by themselves if memory runs out.
    #[arg(long, value_name = "PIXELS", value_parser = clap::value_parser!(u32).range(48..=8192))]
    tile: Option<u32>,
    /// Tiles processed at the same time, 1 to 8. Default: up to 3 on a GPU,
    /// as many as its memory holds; 1 on the CPU (where one tile already
    /// keeps every core busy).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=8))]
    concurrency: Option<u8>,
    /// Number format inside the model. Default: auto.
    #[arg(long, value_enum)]
    precision: Option<PrecisionArg>,
}

impl ModelArgs {
    /// Fill in `options` from these flags.
    pub(crate) fn apply(self, options: &mut run_cmd::RunOptions) {
        options.model = self.model;
        options.scale = self.scale;
        options.to = self.to;
        options.denoise = self.denoise;
        options.device = self.device;
        options.tile = self.tile;
        options.concurrency = self.concurrency;
        options.precision = self.precision.and_then(PrecisionArg::precision);
    }

    /// The usage rules across these flags, worded for the command line:
    /// model settings with `--model none`, and `--denoise` for a model
    /// without a weak-denoise twin. [`run_cmd::prepare`] checks the same for
    /// the MCP server's arguments.
    pub(crate) fn check(&self, catalog: &Catalog) -> Result<(), String> {
        let model = self.model.as_deref().unwrap_or(DEFAULT_ALIAS);
        if model == run_cmd::NO_MODEL {
            let given = [
                ("--denoise", self.denoise.is_some()),
                ("--device", self.device.is_some()),
                ("--tile", self.tile.is_some()),
                ("--concurrency", self.concurrency.is_some()),
                ("--precision", self.precision.is_some()),
            ];
            let given: Vec<&str> = given.iter().filter(|g| g.1).map(|g| g.0).collect();
            if !given.is_empty() {
                return Err(format!(
                    "{} {} a model, and --model none restores nothing",
                    given.join(", "),
                    if given.len() == 1 {
                        "sets up"
                    } else {
                        "set up"
                    }
                ));
            }
            return Ok(());
        }
        if self.denoise.is_some() && request::takes_denoise(catalog, model) == Some(false) {
            return Err(format!(
                "--denoise needs a model that blends in a weak-denoise twin, and {model} has none; {}",
                run_cmd::denoise_models_text(catalog)
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CodecArg {
    Hevc,
    H264,
    Av1,
    Prores,
    Ffv1,
}

impl From<CodecArg> for Codec {
    fn from(c: CodecArg) -> Self {
        match c {
            CodecArg::Hevc => Codec::Hevc,
            CodecArg::H264 => Codec::H264,
            CodecArg::Av1 => Codec::Av1,
            CodecArg::Prores => Codec::ProRes,
            CodecArg::Ffv1 => Codec::Ffv1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum PrecisionArg {
    /// Chosen for the device: fp16 storage with fp32 arithmetic on a GPU,
    /// fp32 on the CPU.
    Auto,
    /// fp16 storage with fp32 arithmetic: the GPU default, what
    /// Real-ESRGAN-ncnn-vulkan runs.
    Fp16Storage,
    /// fp16 storage and arithmetic where the device supports it: faster on
    /// some GPUs, measurably less accurate.
    Fp16,
    /// fp32 throughout: the reference and the CPU default; slowest on GPUs.
    Fp32,
}

impl PrecisionArg {
    /// The fast tier's setting; `None` lets it choose.
    fn precision(self) -> Option<Precision> {
        match self {
            PrecisionArg::Auto => None,
            PrecisionArg::Fp16Storage => Some(Precision::Fp16Storage),
            PrecisionArg::Fp16 => Some(Precision::Fp16),
            PrecisionArg::Fp32 => Some(Precision::Fp32),
        }
    }
}

fn parse_size(text: &str) -> Result<FitBox, String> {
    text.parse()
        .map_err(|e: kinolift_fast::PlanError| e.to_string())
}

fn parse_denoise(text: &str) -> Result<f32, String> {
    match text.trim().parse::<f32>() {
        Ok(s) if (0.0..=1.0).contains(&s) => Ok(s),
        _ => Err(format!("{text:?} is not a strength from 0 to 1")),
    }
}

fn parse_device(text: &str) -> Result<Device, String> {
    match text {
        "auto" => Ok(Device::Auto),
        "cpu" => Ok(Device::Cpu),
        "gpu" => Ok(Device::DefaultGpu),
        other => other
            .strip_prefix("gpu:")
            .and_then(|n| n.parse().ok())
            .map(Device::Gpu)
            .ok_or_else(|| format!("{other:?} is not auto, cpu, gpu or gpu:N")),
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum QualityArg {
    /// Visually lossless; large files.
    Archival,
    /// Excellent quality at sensible sizes.
    High,
    /// Smaller files, still clean.
    Compact,
}

impl From<QualityArg> for Quality {
    fn from(q: QualityArg) -> Self {
        match q {
            QualityArg::Archival => Quality::Archival,
            QualityArg::High => Quality::High,
            QualityArg::Compact => Quality::Compact,
        }
    }
}

/// Process exit codes, stable for scripts (see [`EXIT_CODES`]; clap exits
/// with 2 for a wrong command line).
mod exit {
    /// Done.
    pub const OK: u8 = 0;
    /// The job or command failed.
    pub const FAILED: u8 = 1;
    /// The output was written but failed verification (it is kept).
    pub const VERIFY_FAILED: u8 = 3;
    /// Stopped by a signal (a complete output is kept, unchecked).
    pub const CANCELLED: u8 = 130;
}

/// `NAME.kinolift.mkv` next to the input `NAME.ext`. The name is kept as
/// it is, even when it is not valid Unicode.
fn default_output(input: &Path) -> PathBuf {
    let mut name = input
        .file_stem()
        .map_or_else(|| "output".into(), std::ffi::OsStr::to_os_string);
    name.push(".kinolift.mkv");
    input.with_file_name(name)
}

fn locate(dir: Option<PathBuf>) -> Result<FfmpegTools, EngineError> {
    locate_until(dir, None)
}

/// [`locate`], given up as cancelled when `cancel` fires: an FFmpeg that
/// hangs when asked for its version must not keep Ctrl-C from working.
fn locate_until(
    dir: Option<PathBuf>,
    cancel: Option<&CancelToken>,
) -> Result<FfmpegTools, EngineError> {
    let mut opts = LocateOptions::standard();
    if dir.is_some() {
        opts.explicit_dir = dir;
    }
    opts.cancel = cancel.cloned();
    Ok(FfmpegTools::locate(&opts)?)
}

fn failure_code(e: &EngineError) -> u8 {
    match e {
        EngineError::Cancelled | EngineError::VerifyInterrupted(_) => exit::CANCELLED,
        EngineError::VerifyFailed(_) => exit::VERIFY_FAILED,
        _ => exit::FAILED,
    }
}

/// On Windows, keep the current directory and the PATH out of the search
/// for every library this process loads from now on.
///
/// The standard search ends with them, so a DLL planted in the folder
/// Kinolift is started from could run inside it: as a dependency of the
/// Vulkan driver, which ncnn loads with `LoadLibraryW` (its UTF-8 path is
/// converted to UTF-16 by ncnn patch 0003; a plain `LoadLibrary` resolves a
/// driver's dependencies through the standard search even when the driver
/// is named by its full path), or as any library loaded by name. What is
/// left is the program's own folder, the system folder and the folders
/// added with `AddDllDirectory`. A driver's own folder still counts for
/// its dependencies: the driver check loads it first with
/// `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` and keeps it loaded, before anything
/// else loads it.
///
/// # Errors
///
/// When Windows refuses; the standard search then stays.
#[cfg(windows)]
fn keep_dll_search_safe() -> std::io::Result<()> {
    use windows_sys::Win32::Foundation::FALSE;
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, SetDefaultDllDirectories,
    };
    // SAFETY: takes a set of flags and changes this process's DLL search;
    // no pointers, nothing that could be in use.
    #[allow(
        unsafe_code,
        reason = "SetDefaultDllDirectories is the only way to keep the current directory out of every later LoadLibrary"
    )]
    let set = unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) };
    if set == FALSE {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Only Windows has a process-wide library search to restrict. On macOS,
/// where `dlopen` can look up a bare name in the current directory, the
/// Vulkan driver is always loaded by its full path; on Linux, `dlopen`
/// never looks there.
#[cfg(not(windows))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "the same signature as the Windows version"
)]
fn keep_dll_search_safe() -> std::io::Result<()> {
    Ok(())
}

/// `MoltenVK` (the Vulkan driver on macOS) prints its whole start-up on
/// stderr, through the progress display. Keep it to errors unless the user
/// asked for more.
fn quiet_driver_logs() {
    const MVK_LOG_LEVEL: &str = "MVK_CONFIG_LOG_LEVEL";
    if cfg!(target_os = "macos") && std::env::var_os(MVK_LOG_LEVEL).is_none() {
        // SAFETY: called first thing in `main`, before any thread exists, so
        // nothing can read the environment concurrently.
        #[allow(
            unsafe_code,
            reason = "set_var is unsafe in edition 2024; single-threaded here"
        )]
        unsafe {
            std::env::set_var(MVK_LOG_LEVEL, "1");
        }
    }
}

/// `kinolift run`; returns the exit code.
fn run(args: RunArgs, ffmpeg_dir: Option<PathBuf>, catalog: Catalog) -> u8 {
    let ui = Ui::stderr();
    // Before anything else, so that a signal at any point ends the job (and
    // its event stream) properly.
    let cancel = CancelToken::new();
    interrupt::install(&cancel, args.json, &ui);
    let tools = match locate_until(ffmpeg_dir, Some(&cancel)) {
        Ok(tools) => tools,
        Err(e) => {
            run_cmd::report_early(e.info(), args.json, &ui);
            return failure_code(&e);
        }
    };
    let mut options = run_cmd::RunOptions {
        video_stream: args.video_stream,
        output: args.output,
        codec: args.codec.map(Codec::from),
        encoder: args.encoder,
        quality: args.quality.into(),
        no_deinterlace: args.no_deinterlace,
        overwrite: args.overwrite,
        restart: args.restart,
        ..run_cmd::RunOptions::new(args.input)
    };
    args.restore.apply(&mut options);
    let run_cmd::Prepared { spec, frames } = match run_cmd::prepare(options, catalog) {
        Ok(prepared) => prepared,
        Err(e) => {
            run_cmd::report_early(e.info(), args.json, &ui);
            return failure_code(&e);
        }
    };
    let engine = Engine::new(tools);
    match run_cmd::run(&engine, &spec, frames, &cancel, args.json, &ui) {
        Ok(_) => exit::OK,
        // The view (or the event stream) has already reported it.
        Err(e) => failure_code(&e),
    }
}

/// Report a wrong `kinolift <subcommand>` command line as clap reports its
/// own, and exit with 2.
fn usage_error(subcommand: &str, message: &str) -> ! {
    use clap::CommandFactory;
    let mut cli = Cli::command();
    let found = cli.find_subcommand_mut(subcommand).map(std::mem::take);
    let mut command = found.map_or(cli, |c| c.bin_name(format!("kinolift {subcommand}")));
    command
        .error(clap::error::ErrorKind::ArgumentConflict, message)
        .exit()
}

fn main() -> ExitCode {
    // First, before anything can load a library.
    let dll_search = keep_dll_search_safe();
    quiet_driver_logs();
    let cli = Cli::parse();
    log::init(cli.verbose);
    log::route_ncnn_logs();
    if let Err(e) = dll_search {
        tracing::debug!("the DLL search still includes the current directory: {e}");
    }
    let catalog = Catalog::standard(&cli.models_dirs);
    let code = match cli.command {
        Command::Models { json } => models_cmd::run(&catalog, json),
        Command::Probe {
            file,
            video_stream,
            json,
        } => probe_cmd::run(locate(cli.ffmpeg_dir), &file, video_stream, json),
        Command::Doctor { json, redact } => doctor::run(
            &locate(cli.ffmpeg_dir),
            &catalog,
            doctor::Options { json, redact },
        ),
        Command::Run(args) => {
            if let Err(message) = args.restore.check(&catalog) {
                usage_error("run", &message);
            }
            run(args, cli.ffmpeg_dir, catalog)
        }
        Command::Preview(args) => {
            if let Err(message) = args.restore().check(&catalog) {
                usage_error("preview", &message);
            }
            preview_cmd::run(args, locate(cli.ffmpeg_dir), catalog)
        }
        Command::CheckGpu {
            driver,
            system_driver,
            index,
        } => gpu_check::child_main(driver, system_driver, index),
        Command::Mcp => mcp::run(
            mcp::Options {
                ffmpeg_dir: cli.ffmpeg_dir.clone(),
                models_dirs: cli.models_dirs.clone(),
            },
            locate(cli.ffmpeg_dir),
        ),
    };
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_output_sits_next_to_the_input() {
        assert_eq!(
            default_output(Path::new("/videos/holiday.mov")),
            PathBuf::from("/videos/holiday.kinolift.mkv")
        );
    }

    /// A name that is not valid Unicode (possible on Linux) keeps its bytes
    /// rather than gaining replacement characters.
    #[cfg(unix)]
    #[test]
    fn default_output_keeps_a_name_that_is_not_unicode() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let input = Path::new("/videos").join(OsStr::from_bytes(b"caf\xe9.mov"));
        assert_eq!(
            default_output(&input).file_name().unwrap().as_bytes(),
            b"caf\xe9.kinolift.mkv"
        );
    }

    #[test]
    fn the_command_line_parses() {
        use clap::CommandFactory;
        let cli = Cli::try_parse_from([
            "kinolift",
            "run",
            "in.mp4",
            "-o",
            "out.mp4",
            "--codec",
            "av1",
            "--quality",
            "archival",
            "--json",
            "-vv",
        ])
        .unwrap();
        assert_eq!(cli.verbose, 2);
        let Command::Run(args) = cli.command else {
            panic!()
        };
        assert!(matches!(args.codec, Some(CodecArg::Av1)));
        assert!(args.json);
        Cli::command().debug_assert();
    }

    fn run_args(args: &[&str]) -> Result<RunArgs, clap::Error> {
        let command_line = ["kinolift", "run"].into_iter().chain(args.iter().copied());
        Cli::try_parse_from(command_line).map(|cli| match cli.command {
            Command::Run(args) => args,
            _ => panic!("not a run"),
        })
    }

    #[test]
    fn model_options_parse() {
        let cli = Cli::try_parse_from([
            "kinolift",
            "run",
            "in.mp4",
            "--model",
            "realesr-animevideov3-x2",
            "--device",
            "gpu:1",
            "--tile",
            "256",
            "--concurrency",
            "3",
            "--precision",
            "fp16-storage",
            "--models-dir",
            "/m",
        ])
        .unwrap();
        assert_eq!(cli.models_dirs, [PathBuf::from("/m")]);
        let Command::Run(args) = cli.command else {
            panic!()
        };
        assert_eq!(args.restore.device, Some(Device::Gpu(1)));
        assert_eq!(args.restore.tile, Some(256));
        assert_eq!(args.restore.concurrency, Some(3));
        assert_eq!(
            args.restore.precision.and_then(PrecisionArg::precision),
            Some(Precision::Fp16Storage)
        );
        assert_eq!(PrecisionArg::Auto.precision(), None);
        // The model is the default family unless named, so its options
        // stand on their own.
        let args = run_args(&["in.mp4", "--device", "cpu", "--concurrency", "2"]).unwrap();
        assert_eq!(
            (args.restore.model, args.restore.device),
            (None, Some(Device::Cpu))
        );
        for wrong in [
            &["in.mp4", "-m", "x", "--device", "tpu"][..],
            &["in.mp4", "-m", "x", "--tile", "8"],
            &["in.mp4", "-m", "x", "--concurrency", "0"],
            &["in.mp4", "-m", "x", "--concurrency", "9"],
            &["in.mp4", "-m", "x", "--precision", "int8"],
        ] {
            assert!(run_args(wrong).is_err(), "{wrong:?}");
        }
        assert_eq!(parse_device("auto"), Ok(Device::Auto));
        assert_eq!(parse_device("gpu"), Ok(Device::DefaultGpu));
        assert_eq!(parse_device("gpu:0"), Ok(Device::Gpu(0)));
        assert!(parse_device("gpu:").is_err());
    }

    #[test]
    fn size_and_denoise_options_parse() {
        let args = run_args(&["in.mp4", "--scale", "4", "--denoise", "0.2"]).unwrap();
        assert_eq!(
            (args.restore.scale, args.restore.to, args.restore.denoise),
            (Some(4), None, Some(0.2))
        );
        let args = run_args(&["in.mp4", "--to", "1080p"]).unwrap();
        assert_eq!(args.restore.to, Some(FitBox::lines(1080)));
        let args = run_args(&["in.mp4", "--to", "1920x800"]).unwrap();
        assert_eq!(args.restore.to, Some(FitBox::exact(1920, 800)));
        for wrong in [
            &["in.mp4", "--scale", "0"][..],
            &["in.mp4", "--scale", "5"],
            &["in.mp4", "--scale", "1.5"],
            &["in.mp4", "--scale", "2", "--to", "4k"],
            &["in.mp4", "--to", "huge"],
            &["in.mp4", "--to", "0x0"],
            &["in.mp4", "--denoise", "1.5"],
            &["in.mp4", "--denoise", "-0.1"],
            &["in.mp4", "--denoise", "NaN"],
        ] {
            let err = run_args(wrong).unwrap_err();
            assert_eq!(err.exit_code(), 2, "{wrong:?}");
        }
    }

    /// Model options with `--model none` are a wrong command line, as is a
    /// denoise strength for a model without a weak-denoise twin.
    #[test]
    fn options_that_need_a_model_are_checked() {
        let catalog = Catalog::standard(&[]);
        let check = |args: &[&str]| run_args(args).unwrap().restore.check(&catalog);
        assert_eq!(check(&["in.mp4", "--model", "none"]), Ok(()));
        assert_eq!(
            check(&["in.mp4", "--model", "none", "--to", "720p"]),
            Ok(())
        );
        let err = check(&["in.mp4", "-m", "none", "--tile", "256"]).unwrap_err();
        assert!(err.contains("--tile sets up a model"), "{err}");
        let err = check(&[
            "in.mp4",
            "-m",
            "none",
            "--denoise",
            "0.1",
            "--device",
            "cpu",
        ])
        .unwrap_err();
        assert!(
            err.starts_with("--denoise, --device set up a model"),
            "{err}"
        );
        // A model that is not installed is left for the job to report.
        assert_eq!(
            check(&["in.mp4", "-m", "no-such-model", "--denoise", "0.3"]),
            Ok(())
        );
    }
}
