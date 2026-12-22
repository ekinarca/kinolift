//! What a front end asks of a job's frames, worked out alike for every
//! front end (the command line, an MCP server, a preview): the shape of the
//! frames the decoder delivers, the output size and what to say about it,
//! the model a family runs for that size and whether it can make it, and
//! which models take a denoise strength.
//!
//! The functions run inside a job's prepare stage, with the probed source,
//! and report failures as [`ProcessorError`]s with advice of their own.
//! Advice names the `kinolift run` options (`--to`, `--scale`); another
//! front end can replace it with [`ProcessorError::with_hint`].

use crate::catalog::{ALIASES, Catalog, Choice, alias};
use crate::resample::Resize;
use kinolift_engine::ProcessorError;
use kinolift_media::probe::ProbeCard;
use kinolift_plan::{FitBox, FrameShape, OutputSize, SizeRequest, output_size};
use kinolift_proto::{Finding, Severity};
use std::fmt::Write as _;

/// Most a size may pass the model's own scale by, on either axis:
/// resampling further would be most of the picture.
pub const MAX_PAST_MODEL: u32 = 2;

/// The frames the decoder delivers for `card`'s video: upright (turned as
/// it is shown), with the pixel aspect ratio turned along.
pub fn frame_shape(card: &ProbeCard) -> FrameShape {
    let v = &card.video;
    let ratio = |num: i64, den: i64| {
        (
            u32::try_from(num).unwrap_or(0),
            u32::try_from(den).unwrap_or(0),
        )
    };
    if v.orientation.swaps_dimensions() {
        FrameShape::new(v.height, v.width, ratio(v.sar.den, v.sar.num))
    } else {
        FrameShape::new(v.width, v.height, ratio(v.sar.num, v.sar.den))
    }
}

/// An output size planned for a source's frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizePlan {
    /// The frames as the decoder delivers them.
    pub shape: FrameShape,
    /// What was asked for.
    pub request: SizeRequest,
    /// The size chosen, with its pixel aspect ratio.
    pub size: OutputSize,
}

impl SizePlan {
    /// The output size `request` gives frames of `shape`.
    ///
    /// # Errors
    ///
    /// `invalid_request` when the size cannot be made (a side too long).
    pub fn new(shape: FrameShape, request: SizeRequest) -> Result<Self, ProcessorError> {
        let size = output_size(shape, request).map_err(|e| {
            ProcessorError::new("invalid_request", e.to_string())
                .with_hint("Choose a smaller size with --scale N or --to SIZE.")
        })?;
        Ok(Self {
            shape,
            request,
            size,
        })
    }

    /// The output size `request` gives `card`'s video.
    ///
    /// # Errors
    ///
    /// As [`SizePlan::new`].
    pub fn for_card(card: &ProbeCard, request: SizeRequest) -> Result<Self, ProcessorError> {
        Self::new(frame_shape(card), request)
    }

    /// The source's frame size.
    pub fn from(&self) -> (u32, u32) {
        (self.shape.width, self.shape.height)
    }

    /// The output's frame size.
    pub fn to(&self) -> (u32, u32) {
        (self.size.width, self.size.height)
    }

    /// The frames stay as they are: the same size, and pixels of the same
    /// shape.
    pub fn is_unchanged(&self) -> bool {
        self.from() == self.to()
            && u64::from(self.size.sar.0) * u64::from(self.shape.sar.1)
                == u64::from(self.size.sar.1) * u64::from(self.shape.sar.0)
    }

    /// The resize a processor makes for this plan.
    pub fn resize(&self) -> Resize {
        Resize {
            from: self.from(),
            to: self.to(),
        }
    }

    /// What the user should know about a size they did not ask for: the
    /// default kept within 4K (Info, `kept_within_uhd`), or an output larger
    /// than 4K anyway (Notice, `output_past_uhd`). A size asked for says
    /// nothing.
    pub fn findings(&self) -> Vec<Finding> {
        if self.request != SizeRequest::Default {
            return Vec::new();
        }
        let out = &self.size;
        if out.exceeds(&self.shape, FitBox::UHD) {
            return vec![Finding {
                code: "output_past_uhd".into(),
                severity: Severity::Notice,
                message: format!(
                    "The output is {}×{}, larger than 4K; use --to 4k for UHD.",
                    out.width, out.height
                ),
            }];
        }
        if out.capped {
            return vec![Finding {
                code: "kept_within_uhd".into(),
                severity: Severity::Info,
                message: format!(
                    "Kept within 4K: the output is {}×{} rather than twice the size; pass \
                     --scale 2 to go beyond.",
                    out.width, out.height
                ),
            }];
        }
        Vec::new()
    }
}

/// The model to run for `model` (a family, a model name or a sidecar path)
/// to make `plan`'s size, checked against what a model and resampling can
/// make before anything loads.
///
/// # Errors
///
/// `model_not_found` (with the install advice for a family) when there is
/// no such model; `invalid_request` when the size is past
/// [`MAX_PAST_MODEL`] times the model's scale on either axis, with the
/// largest size that can be made.
pub fn choose_model(
    catalog: &Catalog,
    model: &str,
    plan: &SizePlan,
) -> Result<Choice, ProcessorError> {
    let choice = catalog.choose(model, plan.from(), plan.to()).map_err(|e| {
        let error = ProcessorError::new(e.code(), e.to_string());
        match e.hint() {
            Some(hint) => error.with_hint(hint),
            None => error,
        }
    })?;
    if let Some(scale) = choice.scale {
        check_reach(catalog, model, &choice, scale, plan)?;
    }
    Ok(choice)
}

/// Refuse a size past what `choice` (of `scale`) and resampling make.
fn check_reach(
    catalog: &Catalog,
    model: &str,
    choice: &Choice,
    scale: u32,
    plan: &SizePlan,
) -> Result<(), ProcessorError> {
    let most = u64::from(scale) * u64::from(MAX_PAST_MODEL);
    let ((w, h), (ow, oh)) = (plan.from(), plan.to());
    let past = |from: u32, to: u32| u64::from(to) > most * u64::from(from);
    if !past(w, ow) && !past(h, oh) {
        return Ok(());
    }
    let what = match choice.alias {
        Some(family) => format!("the {family} models make at most ×{scale}"),
        None => format!("{model} makes ×{scale}"),
    };
    let mut hint = String::new();
    // The largest size the source's shape fits within the reach: what a
    // fitted size can ask for.
    let side = |n: u32| u32::try_from(most * u64::from(n)).unwrap_or(u32::MAX);
    let fit = FitBox::exact(
        side(w).min(kinolift_plan::MAX_BOX_SIDE),
        side(h).min(kinolift_plan::MAX_BOX_SIDE),
    );
    if let Ok(largest) = output_size(plan.shape, SizeRequest::Fit(fit)) {
        hint = format!(
            "From {w}×{h} the largest output is about {}×{}: ask for at most that with --to.",
            largest.width, largest.height
        );
    }
    // A model with a larger scale helps only when one is installed and the
    // choice was not already a family's largest.
    let (models, _) = catalog.scan();
    let larger: Vec<&str> = models
        .iter()
        .filter(|m| m.scale > scale)
        .map(|m| m.name.as_str())
        .collect();
    if choice.alias.is_none() && !larger.is_empty() {
        let _ = write!(
            hint,
            " Or use a model with a larger scale: {}.",
            larger.join(", ")
        );
    }
    let error = ProcessorError::new(
        "invalid_request",
        format!(
            "{ow}×{oh} from {w}×{h} is more than ×{most} on an axis: {what}, and resampling adds \
             at most ×{MAX_PAST_MODEL} more"
        ),
    );
    Err(if hint.is_empty() {
        error
    } else {
        error.with_hint(hint.trim_start())
    })
}

/// Whether `model` (a family, a model name or a sidecar path) takes a
/// denoise strength: it blends in a weak-denoise twin. `None` when that
/// cannot be told because the model is not installed or cannot be read,
/// which the job reports when it looks for the model.
pub fn takes_denoise(catalog: &Catalog, model: &str) -> Option<bool> {
    if let Some(family) = alias(model) {
        let report = catalog.report();
        let installed: Vec<_> = report
            .models
            .iter()
            .filter(|m| family.models.contains(&m.name.as_str()))
            .collect();
        return (!installed.is_empty()).then(|| installed.iter().any(|m| m.denoise));
    }
    let sidecar = catalog.resolve(model).ok()?;
    kinolift_ncnn::ModelSpec::load(&sidecar)
        .ok()
        .map(|files| files.weak.is_some())
}

/// The families and models installed that take a denoise strength: the
/// families first, in [`ALIASES`] order, then the models by name.
pub fn denoise_models(catalog: &Catalog) -> Vec<String> {
    let report = catalog.report();
    let takes = |name: &str| report.models.iter().any(|m| m.name == name && m.denoise);
    let mut able: Vec<String> = ALIASES
        .iter()
        .filter(|a| a.models.iter().any(|n| takes(n)))
        .map(|a| a.name.to_string())
        .collect();
    able.extend(
        report
            .models
            .iter()
            .filter(|m| m.denoise)
            .map(|m| m.name.clone()),
    );
    able
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_media::probe::{Orientation, Rational, card_from_json};
    use std::path::Path;

    fn card(width: u32, height: u32, sar: (i64, i64)) -> ProbeCard {
        let json = format!(
            r#"{{"streams":[{{"index":0,"codec_name":"h264","codec_type":"video","width":{width},"height":{height},"pix_fmt":"yuv420p","time_base":"1/1000"}}],"format":{{"format_name":"matroska,webm"}}}}"#
        );
        let mut card = card_from_json(Path::new("in.mkv"), 0, &json, None).unwrap();
        card.video.sar = Rational::new(sar.0, sar.1);
        card
    }

    /// The frames are taken upright, as the decoder turns them, with the
    /// pixel aspect ratio turned along.
    #[test]
    fn frames_are_taken_upright() {
        let mut dvd = card(720, 480, (8, 9));
        assert_eq!(frame_shape(&dvd), FrameShape::new(720, 480, (8, 9)));
        dvd.video.orientation = Orientation::Clockwise;
        assert_eq!(frame_shape(&dvd), FrameShape::new(480, 720, (9, 8)));
        // A turned landscape source fits a named box upright, in square
        // pixels.
        let mut phone = card(640, 360, (1, 1));
        phone.video.orientation = Orientation::Clockwise;
        let plan = SizePlan::for_card(&phone, SizeRequest::Fit(FitBox::lines(1080))).unwrap();
        assert_eq!((plan.to(), plan.size.sar), ((1080, 1920), (1, 1)));
    }

    /// The default size says when it kept within 4K, and when the output is
    /// larger than 4K anyway; a size the user asked for says nothing.
    #[test]
    fn sizes_nobody_asked_for_are_explained() {
        let codes = |shape: FrameShape, size: SizeRequest| -> Vec<(String, Severity, String)> {
            SizePlan::new(shape, size)
                .unwrap()
                .findings()
                .into_iter()
                .map(|f| (f.code, f.severity, f.message))
                .collect()
        };
        let square = |w, h| FrameShape::new(w, h, (1, 1));
        assert!(codes(square(1280, 720), SizeRequest::Default).is_empty());
        assert!(codes(square(1920, 1080), SizeRequest::Default).is_empty());
        let kept = codes(square(2560, 1440), SizeRequest::Default);
        assert_eq!(kept.len(), 1);
        assert_eq!(
            (kept[0].0.as_str(), kept[0].1),
            ("kept_within_uhd", Severity::Info)
        );
        assert!(
            kept[0].2.contains("3840×2160") && kept[0].2.contains("--scale 2"),
            "{}",
            kept[0].2
        );
        let past = codes(square(7680, 4320), SizeRequest::Default);
        assert_eq!(
            (past[0].0.as_str(), past[0].1),
            ("output_past_uhd", Severity::Notice)
        );
        assert!(
            past[0].2.contains("7680×4320") && past[0].2.contains("--to 4k"),
            "{}",
            past[0].2
        );
        // Asked for: nothing to explain, however large.
        assert!(codes(square(2560, 1440), SizeRequest::Scale(2)).is_empty());
        assert!(codes(square(7680, 4320), SizeRequest::Fit(FitBox::lines(4320))).is_empty());
    }

    /// The SHA-256 of the fake models' `.param`.
    const PARAM_SHA256: &str = "dd2e10b22b36e5dc9d1dba77e3b36b5d35aef7119e006b7224343e567feea79c";

    /// A fake model: a sidecar, its files, and a twin when `twin` is set.
    fn model(dir: &Path, name: &str, scale: u32, twin: Option<&str>) {
        let denoise = twin.map_or_else(String::new, |t| {
            format!(r#", "denoise": {{"weak": "{t}", "default": 0.5}}"#)
        });
        std::fs::write(dir.join(format!("{name}.param")), b"7767517\n0 0\n").unwrap();
        std::fs::write(dir.join(format!("{name}.bin")), [0u8; 16]).unwrap();
        std::fs::write(
            dir.join(format!("{name}.json")),
            format!(
                r#"{{"schema": 1, "name": "{name}", "param": "{name}.param", "bin": "{name}.bin",
                   "param_sha256": "{PARAM_SHA256}",
                   "scale": {scale}, "input_blob": "data", "output_blob": "output",
                   "license": "MIT"{denoise}}}"#
            ),
        )
        .unwrap();
    }

    fn catalog() -> (tempfile::TempDir, Catalog) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        model(&dir, "realesr-animevideov3-x2", 2, None);
        model(&dir, "realesr-animevideov3-x4", 4, None);
        model(&dir, "realesr-general-wdn-x4v3", 4, None);
        model(
            &dir,
            "realesr-general-x4v3",
            4,
            Some("realesr-general-wdn-x4v3"),
        );
        let catalog = Catalog::with(&[dir], None, &[], None);
        let report = catalog.report();
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        (tmp, catalog)
    }

    /// A size past twice the model's scale is refused before anything
    /// loads, with the largest size that can be made, and a larger model
    /// only when one is installed and was not chosen already.
    #[test]
    fn sizes_past_the_reach_are_refused_with_what_can_be_made() {
        let (_tmp, catalog) = catalog();
        let shape = FrameShape::new(320, 180, (1, 1));
        let plan = |b: &str| SizePlan::new(shape, SizeRequest::Fit(b.parse().unwrap())).unwrap();
        // ×24: past every model.
        let err = choose_model(&catalog, "general", &plan("8k")).unwrap_err();
        assert_eq!(err.code, "invalid_request");
        assert!(
            err.message
                .contains("7680×4320 from 320×180 is more than ×8")
                && err.message.contains("the general models make at most ×4"),
            "{err:?}"
        );
        let hint = err.hint.unwrap();
        assert!(
            hint.contains("the largest output is about 2560×1440") && hint.contains("--to"),
            "{hint}"
        );
        assert!(!hint.contains("larger scale"), "{hint}");
        let err = choose_model(&catalog, "anime", &plan("4k")).unwrap_err();
        assert!(!err.hint.unwrap().contains("larger scale"));
        // Within ×8 a family takes its largest model.
        let choice = choose_model(&catalog, "anime", &plan("1440p")).unwrap();
        assert_eq!(choice.scale, Some(4));
        // A named ×2 model is told about the ×4 ones.
        let err = choose_model(&catalog, "realesr-animevideov3-x2", &plan("1440p")).unwrap_err();
        assert!(
            err.message.contains("realesr-animevideov3-x2 makes ×2"),
            "{err:?}"
        );
        let hint = err.hint.unwrap();
        assert!(
            hint.contains("about 1280×720") && hint.contains("realesr-animevideov3-x4"),
            "{hint}"
        );
        // A family that is not installed keeps its install advice.
        let empty = Catalog::with(&[], None, &[], None);
        let err = choose_model(&empty, "general", &plan("720p")).unwrap_err();
        assert_eq!(err.code, "model_not_found");
        assert!(err.hint.unwrap().contains("fetch-general.sh"));
    }

    /// Which models take a denoise strength, and which cannot be told.
    #[test]
    fn denoise_takers_are_known() {
        let (_tmp, catalog) = catalog();
        assert_eq!(takes_denoise(&catalog, "general"), Some(true));
        assert_eq!(takes_denoise(&catalog, "realesr-general-x4v3"), Some(true));
        assert_eq!(takes_denoise(&catalog, "anime"), Some(false));
        assert_eq!(
            takes_denoise(&catalog, "realesr-animevideov3-x2"),
            Some(false)
        );
        assert_eq!(takes_denoise(&catalog, "general-hq"), None);
        assert_eq!(takes_denoise(&catalog, "no-such-model"), None);
        assert_eq!(
            denoise_models(&catalog),
            ["general", "realesr-general-x4v3"]
        );
    }

    #[test]
    fn unchanged_frames_are_told_apart() {
        let square = FrameShape::new(64, 48, (1, 1));
        assert!(
            SizePlan::new(square, SizeRequest::Scale(1))
                .unwrap()
                .is_unchanged()
        );
        assert!(
            !SizePlan::new(square, SizeRequest::Scale(2))
                .unwrap()
                .is_unchanged()
        );
        let fit = SizeRequest::Fit(FitBox::exact(64, 48));
        assert!(SizePlan::new(square, fit).unwrap().is_unchanged());
        let plan = SizePlan::new(square, SizeRequest::Scale(3)).unwrap();
        assert_eq!(
            plan.resize(),
            Resize {
                from: (64, 48),
                to: (192, 144)
            }
        );
    }
}
