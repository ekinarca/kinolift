//! Advice that names the command-line options.
//!
//! The engine's advice is written for every interface ("allow
//! overwriting"). The CLI replaces it, by error code, with advice that
//! names its own options (`--overwrite`), in its human output and in the
//! NDJSON stream alike: whoever reads either is driving this command.

use kinolift_proto::ErrorInfo;

/// The CLI's advice for an error `code`, or `None` to keep the engine's.
pub fn for_code(code: &str) -> Option<&'static str> {
    Some(match code {
        "ffmpeg_not_found" => {
            "Install FFmpeg 7.1 or newer, or pass --ffmpeg-dir DIR (or set KINOLIFT_FFMPEG_DIR) naming the folder that holds ffmpeg and ffprobe."
        }
        "ffmpeg_too_old" => {
            "Install FFmpeg 7.1 or newer, or pass --ffmpeg-dir DIR to use a newer build."
        }
        "ffmpeg_unusable" => {
            "This FFmpeg is broken (a system update can leave it so). Reinstall FFmpeg 7.1 or newer, or pass --ffmpeg-dir DIR naming the folder of a working build."
        }
        "ffmpeg_incomplete" | "ffmpeg_mismatch" => {
            "Pass --ffmpeg-dir DIR (or set KINOLIFT_FFMPEG_DIR) naming a folder that holds ffmpeg and ffprobe from one complete FFmpeg 7.1 or newer build."
        }
        "video_stream_not_found" => {
            "List the file's streams with `kinolift probe FILE` and choose one with --video-stream N."
        }
        "output_exists" => {
            "Choose another name with -o FILE, or pass --overwrite to replace the file."
        }
        "output_busy" => "Wait for the other job to finish, or choose another name with -o FILE.",
        "output_folder_missing" => "Create the folder, or choose another output with -o FILE.",
        "output_disk_full" => {
            "Free space on that disk, or write the output to a disk with more room with -o FILE. A restored video is often several times the size of its source; --quality compact makes a smaller file."
        }
        "output_not_writable" => "Choose an output in a folder you can write to, with -o FILE.",
        "model_not_found" => {
            "`kinolift models` lists the models Kinolift can find; --model also takes the path of a model's .json or .param file."
        }
        "out_of_memory" => {
            "Try smaller tiles (--tile 256), one tile at a time (--concurrency 1) or --device cpu, and close other programs that use the graphics card."
        }
        "does_not_fit" => {
            "Choose a lighter --model, close other programs that use the graphics card, or run on the CPU with --device cpu."
        }
        "device_lost" => {
            "The graphics driver reset, also after Kinolift restarted the work on it. Update the driver, use smaller tiles (--tile 256), or run on the CPU with --device cpu."
        }
        "vulkan_unavailable" => VULKAN_UNAVAILABLE,
        "invalid_request" => {
            "Check --device (auto, cpu, gpu or gpu:N, with N from `kinolift doctor`), --tile, --concurrency and --precision."
        }
        "inference_failed" => "Try --device cpu, or smaller tiles with --tile 256.",
        _ => return None,
    })
}

/// Advice when no Vulkan driver can be used. Linux distributions package
/// the Vulkan loader apart from the drivers, and a desktop install does not
/// always include it.
#[cfg(target_os = "linux")]
const VULKAN_UNAVAILABLE: &str = "Install the Vulkan loader and your graphics card's Vulkan driver (Debian and Ubuntu: libvulkan1 and mesa-vulkan-drivers or NVIDIA's driver; Fedora: vulkan-loader and mesa-vulkan-drivers; Arch: vulkan-icd-loader and the driver's vulkan package), or run on the CPU with --device cpu; `kinolift doctor` shows what was found.";

/// Advice when no Vulkan driver can be used.
#[cfg(not(target_os = "linux"))]
const VULKAN_UNAVAILABLE: &str = "Install your graphics card's current driver, or run on the CPU with --device cpu; `kinolift doctor` shows what was found.";

/// The CLI's advice for a finding `code`, printed under the finding in the
/// human output, or `None` when the finding needs none. Findings are
/// written for every interface ("choose another with its stream index");
/// this says which option does it here. The NDJSON stream and the probe
/// card keep the findings as the engine wrote them.
pub fn for_finding(code: &str) -> Option<&'static str> {
    Some(match code {
        "video_stream_chosen" => {
            "Choose another with --video-stream N; `kinolift probe FILE` lists the streams."
        }
        _ => return None,
    })
}

/// The CLI's advice for an error `code` of `kinolift run`, or `None` to
/// keep the engine's. `named_encoder` says whether the job names its
/// encoder with `--encoder`: when no encoder can be used, the advice
/// depends on it.
pub fn for_job(code: &str, named_encoder: bool) -> Option<&'static str> {
    match (code, named_encoder) {
        ("no_encoder", true) => Some(
            "Name another encoder with --encoder (the message lists those of the codec that this FFmpeg has), or leave --encoder out to let Kinolift choose one that works; `kinolift doctor` lists the encoders that work here.",
        ),
        ("no_encoder", false) => Some(
            "Choose another codec with --codec, or another container with -o NAME.mkv; `kinolift doctor` lists the encoders that work here.",
        ),
        _ => for_code(code),
    }
}

/// `info` with the CLI's advice.
pub fn apply(info: ErrorInfo) -> ErrorInfo {
    let hint = for_code(&info.code);
    with_hint(info, hint)
}

/// `info` from `kinolift run` with the CLI's advice (see [`for_job`]).
pub fn apply_to_job(info: ErrorInfo, named_encoder: bool) -> ErrorInfo {
    let hint = for_job(&info.code, named_encoder);
    with_hint(info, hint)
}

fn with_hint(mut info: ErrorInfo, hint: Option<&str>) -> ErrorInfo {
    // A processor that gave advice for this very failure (which driver file
    // to fix) knows more than the advice for its code: keep it.
    let own = info
        .hint
        .as_deref()
        .zip(kinolift_engine::processor_advice(&info.code))
        .is_some_and(|(given, general)| given != general);
    if own {
        return info;
    }
    if let Some(hint) = hint {
        info.hint = Some(hint.to_string());
    }
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CLI's advice for a code replaces the general advice the engine
    /// gives every error with that code, but not advice the processor gave
    /// for this very failure.
    #[test]
    fn a_processors_own_advice_is_kept() {
        let info = |hint: Option<&str>| ErrorInfo {
            code: "vulkan_unavailable".into(),
            message: "no GPU".into(),
            hint: hint.map(str::to_string),
            report: None,
        };
        let general = kinolift_engine::processor_advice("vulkan_unavailable");
        let cli = for_code("vulkan_unavailable");
        assert_eq!(apply(info(general)).hint.as_deref(), cli);
        assert_eq!(apply(info(None)).hint.as_deref(), cli);
        let own = "Set KINOLIFT_VULKAN_DRIVER to an absolute path.";
        assert_eq!(apply(info(Some(own))).hint.as_deref(), Some(own));
        assert_eq!(
            apply_to_job(info(Some(own)), false).hint.as_deref(),
            Some(own)
        );
    }

    #[test]
    fn advice_names_the_options() {
        assert!(for_code("output_exists").unwrap().contains("--overwrite"));
        assert!(
            for_code("ffmpeg_not_found")
                .unwrap()
                .contains("--ffmpeg-dir")
        );
        let vulkan = for_code("vulkan_unavailable").unwrap();
        assert!(vulkan.contains("--device cpu"), "{vulkan}");
        // Linux packages the loader on its own; the advice names it.
        assert_eq!(
            vulkan.contains("libvulkan1"),
            cfg!(target_os = "linux"),
            "{vulkan}"
        );
        assert_eq!(for_code("verify_failed"), None, "the engine's advice stays");
        assert!(for_finding("video_stream_chosen").is_some_and(|a| a.contains("--video-stream")));
        assert_eq!(for_finding("interlaced"), None);
        let does_not_fit = for_code("does_not_fit").unwrap();
        assert!(does_not_fit.contains("--device cpu"), "{does_not_fit}");
        let lost = for_code("device_lost").unwrap();
        assert!(
            lost.contains("--tile 256") && lost.contains("--device cpu"),
            "{lost}"
        );
        let stream = for_code("video_stream_not_found").unwrap();
        assert!(stream.contains("--video-stream"), "{stream}");
        assert!(stream.contains("kinolift probe"), "{stream}");
        for code in ["ffmpeg_incomplete", "ffmpeg_mismatch"] {
            let advice = for_code(code).unwrap();
            assert!(advice.contains("--ffmpeg-dir DIR"), "{code}: {advice}");
            assert!(advice.contains("7.1"), "{code}: {advice}");
        }
    }

    /// With --encoder, no other codec or container helps until the encoder
    /// changes: the advice names --encoder. Without it, it names --codec.
    #[test]
    fn advice_for_a_missing_encoder_follows_the_request() {
        let named = for_job("no_encoder", true).unwrap();
        assert!(named.contains("--encoder"), "{named}");
        assert!(named.contains("kinolift doctor"), "{named}");
        let chosen = for_job("no_encoder", false).unwrap();
        assert!(chosen.contains("--codec") && !chosen.contains("--encoder"));
        assert_eq!(for_job("output_exists", true), for_code("output_exists"));
        let info = ErrorInfo {
            code: "no_encoder".into(),
            message: "this FFmpeg has no hevc_nvenc encoder".into(),
            hint: Some("the engine's advice".into()),
            report: None,
        };
        assert_eq!(apply(info.clone()).hint, info.hint, "only a job knows");
        let advised = apply_to_job(info, true).hint.unwrap();
        assert!(advised.contains("--encoder"), "{advised}");
    }
}
