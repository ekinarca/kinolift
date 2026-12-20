//! Whole jobs through the engine: events, processors, failures, cancels.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use kinolift_engine::processor::{BYTES_PER_PIXEL, frame_bytes};
use kinolift_engine::{Engine, EngineError, FrameProcessor, JobSpec, ProcessorError};
use kinolift_media::encode::Codec;
use kinolift_media::{CancelToken, FfmpegTools, LocateOptions};
use kinolift_proto::{Event, Finding, Severity, Stage};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        Engine::new(FfmpegTools::locate(&LocateOptions::standard()).expect("FFmpeg 7.1+"))
    })
}

fn run(
    spec: &JobSpec,
    processor: Option<Box<dyn FrameProcessor>>,
    cancel: &CancelToken,
) -> (Result<kinolift_proto::JobReport, EngineError>, Vec<Event>) {
    let mut events = Vec::new();
    let result = match processor {
        Some(p) => engine().run_with(spec, p, cancel, &mut |e| events.push(e)),
        None => engine().run(spec, cancel, &mut |e| events.push(e)),
    };
    (result, events)
}

fn stages(events: &[Event]) -> Vec<Stage> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Stage { stage } => Some(*stage),
            _ => None,
        })
        .collect()
}

/// Files in `dir` other than the fixtures the test made.
fn leftovers(dir: &Path, keep: &[&str]) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| !keep.contains(&n.as_str()))
        .collect()
}

/// The files in the job folder a stopped job kept for `output` (named in
/// `dir`), checking that the folder holds nothing unfinished: no partial
/// segment, no temporary record.
fn kept_job_files(dir: &Path, output: &str) -> Vec<String> {
    let folder = dir.join(format!(".{output}.kinolift"));
    let mut names: Vec<String> = std::fs::read_dir(&folder)
        .unwrap_or_else(|e| panic!("{}: {e}", folder.display()))
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    for name in &names {
        assert!(
            !name.contains("partial") && Path::new(name).extension().is_none_or(|e| e != "tmp"),
            "an unfinished file was left: {name} in {names:?}"
        );
    }
    names
}

/// Doubles each pixel in both directions.
struct NearestX2;

impl FrameProcessor for NearestX2 {
    fn describe(&self) -> String {
        "nearest ×2 (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w * 2, h * 2)
    }
    fn process(
        &mut self,
        input: &[u8],
        w: u32,
        h: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        out.clear();
        out.reserve(frame_bytes(w * 2, h * 2));
        for row in input
            .chunks_exact(w as usize * BYTES_PER_PIXEL)
            .take(h as usize)
        {
            let start = out.len();
            for px in row.chunks_exact(BYTES_PER_PIXEL) {
                out.extend_from_slice(px);
                out.extend_from_slice(px);
            }
            out.extend_from_within(start..);
        }
        Ok(())
    }
}

/// Fails on frame `at`.
struct FailsAt(usize, usize);

impl FrameProcessor for FailsAt {
    fn describe(&self) -> String {
        "fails (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(
        &mut self,
        input: &[u8],
        _: u32,
        _: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        self.1 += 1;
        if self.1 > self.0 {
            return Err(ProcessorError::new(
                "out_of_memory",
                "the device ran out of memory",
            ));
        }
        out.clear();
        out.extend_from_slice(input);
        Ok(())
    }
}

/// Cancels the job on frame `at`.
struct CancelsAt(usize, usize, CancelToken);

impl FrameProcessor for CancelsAt {
    fn describe(&self) -> String {
        "cancels (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(
        &mut self,
        input: &[u8],
        _: u32,
        _: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        self.1 += 1;
        if self.1 == self.0 {
            self.2.cancel();
        }
        out.clear();
        out.extend_from_slice(input);
        Ok(())
    }
}

/// Produces one byte too few.
struct WrongSize;

impl FrameProcessor for WrongSize {
    fn describe(&self) -> String {
        "wrong size (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(
        &mut self,
        input: &[u8],
        _: u32,
        _: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        out.clear();
        out.extend_from_slice(&input[1..]);
        Ok(())
    }
}

#[test]
fn identity_job_reports_every_stage_and_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::vfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, events) = run(&spec, None, &CancelToken::new());
    let report = result.unwrap();
    assert_eq!(
        stages(&events),
        [
            Stage::Probe,
            Stage::Scan,
            Stage::Analyze,
            Stage::Encoder,
            Stage::Render,
            Stage::Mux,
            Stage::Verify
        ]
    );
    assert!(matches!(events.last(), Some(Event::Done(r)) if *r == report));
    let plan = events
        .iter()
        .find_map(|e| {
            if let Event::Plan(p) = e {
                Some(p)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!((plan.output_width, plan.output_height), (320, 240));
    assert_eq!(plan.frames, report.frames);
    assert_eq!(plan.audio.len(), 1, "{plan:?}");
    assert!(report.verify.ok, "{report:?}");
    assert_eq!(report.verify.frames, report.verify.expected_frames);
    assert!(report.size_bytes > 0);
    let render_progress: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Progress(p) if p.stage == Stage::Render => Some(p.done),
            _ => None,
        })
        .collect();
    assert_eq!(render_progress.last(), Some(&report.frames));
    assert!(leftovers(dir.path(), &["vfr.mp4", "out.mkv"]).is_empty());
}

#[test]
fn a_resizing_processor_changes_the_frame_size_only() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::interlaced_mpeg2(dir.path());
    let out = dir.path().join("x2.mkv");
    let mut spec = JobSpec::new(&src, &out);
    spec.codec = Some(Codec::H264);
    let (result, events) = run(&spec, Some(Box::new(NearestX2)), &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let plan = events
        .iter()
        .find_map(|e| {
            if let Event::Plan(p) = e {
                Some(p)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!((plan.input_width, plan.input_height), (720, 480));
    assert_eq!((plan.output_width, plan.output_height), (1440, 960));
    assert!(plan.deinterlace.is_some());
    let info = common::stream_info(&out, "v:0", "width,height,sample_aspect_ratio,field_order");
    assert!(
        info.contains("width=1440") && info.contains("height=960"),
        "{info}"
    );
    assert!(
        info.contains("sample_aspect_ratio=8:9"),
        "the display shape must not change: {info}"
    );
    assert!(report.verify.ok);
}

/// Doubles each pixel, and declares the pixel aspect ratio of its frames.
struct DeclaresSar((u32, u32));

impl FrameProcessor for DeclaresSar {
    fn describe(&self) -> String {
        "nearest ×2 with its own pixel aspect (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        NearestX2.output_size(w, h)
    }
    fn output_sar(&self) -> Option<(u32, u32)> {
        Some(self.0)
    }
    fn process(
        &mut self,
        input: &[u8],
        w: u32,
        h: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        NearestX2.process(input, w, h, out)
    }
}

/// A processor that planned its frames' pixel aspect ratio gets it in the
/// output, reduced, and the output verifies against it; one that did not
/// keeps the display shape (above).
#[test]
fn a_processor_may_choose_the_pixel_aspect_ratio() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::interlaced_mpeg2(dir.path());
    for (declared, want) in [((1, 1), "1:1"), ((32, 36), "8:9"), ((3, 2), "3:2")] {
        let out = dir
            .path()
            .join(format!("sar-{}-{}.mkv", declared.0, declared.1));
        let mut spec = JobSpec::new(&src, &out);
        spec.codec = Some(Codec::H264);
        let processor = Box::new(DeclaresSar(declared));
        let (result, events) = run(&spec, Some(processor), &CancelToken::new());
        let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
        assert!(report.verify.ok, "{:?}", report.verify);
        let info = common::stream_info(&out, "v:0", "width,height,sample_aspect_ratio");
        assert!(
            info.contains("width=1440") && info.contains(&format!("sample_aspect_ratio={want}")),
            "{declared:?}: {info}"
        );
    }
}

/// A file that appears at the output while the job runs (another program
/// saving there) is never replaced: the finished video is kept under
/// another name, and the job fails with `output_kept` and the report of
/// the kept file, so that every interface can say where it is.
#[test]
fn a_file_that_appears_at_the_output_keeps_the_video_under_another_name() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let spec = JobSpec::new(&src, &out);
    assert!(!spec.overwrite);
    let mut events = Vec::new();
    let mut intruded = false;
    let result = engine().run(&spec, &CancelToken::new(), &mut |e| {
        if !intruded && matches!(&e, Event::Progress(p) if p.stage == Stage::Render && p.done >= 1)
        {
            std::fs::write(&out, b"another program's file").unwrap();
            intruded = true;
        }
        events.push(e);
    });
    assert!(intruded, "the render reported progress: {events:#?}");
    let err = result.unwrap_err();
    assert_eq!(err.code(), "output_kept", "{err}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("the job ends with a failure: {events:#?}");
    };
    assert_eq!(info.code, "output_kept");
    assert!(
        info.hint
            .as_deref()
            .is_some_and(|h| h.contains("Nothing was deleted"))
    );
    let report = info.report.as_deref().expect("the kept file's report");
    assert_eq!(
        report.output,
        dir.path()
            .canonicalize()
            .unwrap()
            .join("out.kinolift-unfinished.mkv"),
        "{report:?}"
    );
    assert!(report.output.is_file());
    assert_eq!(
        report.size_bytes,
        std::fs::metadata(&report.output).unwrap().len()
    );
    assert_eq!(report.frames, 60);
    assert!(!report.verify.ok);
    assert_eq!(report.verify.problems, std::slice::from_ref(&info.message));
    assert_eq!(err.kept_report().map(|r| &r.output), Some(&report.output));
    // The kept video is complete.
    assert_eq!(common::decode_all(&report.output).frames.len(), 60);
    assert_eq!(std::fs::read(&out).unwrap(), b"another program's file");
    assert!(
        leftovers(
            dir.path(),
            &["cfr.mp4", "out.mkv", "out.kinolift-unfinished.mkv"]
        )
        .is_empty(),
        "{:?}",
        leftovers(dir.path(), &[])
    );
}

/// The findings of `code` among `events`.
fn findings<'e>(events: &'e [Event], code: &str) -> Vec<&'e Finding> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Finding(f) if f.code == code => Some(f),
            _ => None,
        })
        .collect()
}

/// A format that never signals a field order (MJPEG here, also PNG and
/// many AVIs) is not called interlaced, with or without the scan.
#[test]
fn an_unsignalled_field_order_is_not_called_interlaced() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("mjpeg.avi");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=10:duration=0.5",
        "-c:v",
        "mjpeg",
        src.to_str().unwrap(),
    ]);
    assert_eq!(
        common::stream_info(&src, "v:0", "field_order").trim(),
        "field_order=unknown",
        "the fixture must not signal a field order"
    );
    for (name, mode) in [
        ("off.mkv", kinolift_engine::DeinterlaceMode::Off),
        ("auto.mkv", kinolift_engine::DeinterlaceMode::Auto),
    ] {
        let mut spec = JobSpec::new(&src, dir.path().join(name));
        spec.deinterlace = mode;
        let (result, events) = run(&spec, None, &CancelToken::new());
        result.unwrap();
        for code in ["deinterlace_disabled", "interlace_flag_ignored"] {
            assert!(
                findings(&events, code).is_empty(),
                "{mode:?}: {code} for a progressive MJPEG: {events:?}"
            );
        }
    }
}

/// A download cut short is reported once, whichever part of the job
/// noticed it first.
#[test]
fn a_truncated_source_is_reported_once() {
    let dir = tempfile::tempdir().unwrap();
    let full = dir.path().join("full.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=8",
        "-c:v",
        "libx264",
        "-g",
        "25",
        "-movflags",
        "+faststart",
        full.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&full).unwrap();
    let cut = dir.path().join("cut.mp4");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let (result, events) = run(
        &JobSpec::new(&cut, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.frames < 200, "{report:?}");
    let truncated = findings(&events, "source_truncated");
    assert_eq!(truncated.len(), 1, "{events:#?}");
    assert_eq!(truncated[0].severity, Severity::Warning);
}

/// Two MPEG-2 elementary streams of 2 and 12 Mbit/s joined byte for byte,
/// 4 s of video in all, which ffprobe says last 13.4 s: it estimates a raw
/// stream's length from the first bit rate it reads.
fn joined_elementary_stream(dir: &Path) -> PathBuf {
    let part = |name: &str, rate: &str, bufsize: &str| {
        let out = dir.join(name);
        common::ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25:duration=2",
            "-c:v",
            "mpeg2video",
            "-b:v",
            rate,
            "-minrate",
            rate,
            "-maxrate",
            rate,
            "-bufsize",
            bufsize,
            "-f",
            "mpeg2video",
            out.to_str().unwrap(),
        ]);
        out
    };
    let slow = part("slow.m2v", "2M", "1M");
    let fast = part("fast.m2v", "12M", "4M");
    common::join_files(&[&slow, &fast], &dir.join("joined.m2v"))
}

/// The length ffprobe guesses for a raw elementary stream says nothing
/// about whether it is cut short.
#[test]
fn a_raw_stream_is_not_called_cut_short() {
    let dir = tempfile::tempdir().unwrap();
    let h264 = dir.path().join("raw.h264");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=2",
        "-c:v",
        "libx264",
        "-f",
        "h264",
        h264.to_str().unwrap(),
    ]);
    let joined = joined_elementary_stream(dir.path());
    for (src, frames) in [(&h264, 50), (&joined, 100)] {
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        let (result, events) = run(
            &JobSpec::new(src, dir.path().join(format!("{name}.mkv"))),
            None,
            &CancelToken::new(),
        );
        let report = result.unwrap_or_else(|e| panic!("{name}: {e}: {events:#?}"));
        assert_eq!(report.frames, frames, "{name}");
        assert!(report.verify.ok, "{name}: {report:?}");
        assert!(
            findings(&events, "source_truncated").is_empty(),
            "{name}: {events:#?}"
        );
        assert_eq!(report.source_duration_s, None, "{name}");
    }
}

/// Damage in the middle of a recording is reported: the job used to end
/// as verified without a word about it.
#[test]
fn decoding_errors_in_the_source_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::ts_segment(dir.path(), "damaged.ts", 0.0);
    common::damage_middle(&src, 64 * 1024);
    let (_, events) = run(
        &JobSpec::new(&src, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let errors = findings(&events, "decode_errors");
    assert_eq!(errors.len(), 1, "{events:#?}");
    assert!(
        errors[0].message.contains("decoding error"),
        "{}",
        errors[0].message
    );
    let analysed = events
        .iter()
        .position(|e| {
            matches!(
                e,
                Event::Stage {
                    stage: Stage::Encoder
                }
            )
        })
        .expect("the job got past the analysis");
    let reported = events
        .iter()
        .position(|e| matches!(e, Event::Finding(f) if f.code == "decode_errors"))
        .unwrap();
    assert!(reported < analysed, "reported with the analysis");
}

/// Run `spec` with a processor prepared once the source is probed, as a
/// model is loaded. Returns the result, the events, and whether the
/// preparation ran.
fn run_preparing(
    engine: &Engine,
    spec: &JobSpec,
) -> (
    Result<kinolift_proto::JobReport, EngineError>,
    Vec<Event>,
    bool,
) {
    let prepared = AtomicBool::new(false);
    let mut events = Vec::new();
    let result = engine.run_prepared(
        spec,
        Box::new(|_| {
            prepared.store(true, Ordering::SeqCst);
            Ok(Box::new(NearestX2) as Box<dyn FrameProcessor>)
        }),
        &CancelToken::new(),
        &mut |e| events.push(e),
    );
    (result, events, prepared.load(Ordering::SeqCst))
}

/// A broadcast recording that switches between a 4:3 programme and a 16:9
/// film cannot become one output: it is refused in seconds, before a model
/// is loaded for it, not after the analysis.
#[test]
fn a_source_whose_aspect_ratio_changes_is_refused_before_the_model_loads() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::aspect_switch_ts(dir.path(), "switch.ts");
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, events, prepared) = run_preparing(engine(), &spec);
    let err = result.unwrap_err();
    assert_eq!(err.code(), "stream_format_changes", "{err}");
    assert!(err.to_string().contains("16:15 to 64:45"), "{err}");
    assert!(!prepared, "no model is loaded for a source that is refused");
    assert_eq!(stages(&events), [Stage::Probe], "{events:#?}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}")
    };
    assert_eq!(info.code, "stream_format_changes");
    assert!(info.hint.is_some(), "{info:?}");
    assert!(
        leftovers(
            dir.path(),
            &[
                "switch.ts",
                "switch.ts-4x3.ts",
                "switch.ts-16x9.ts",
                "switch.ts.txt"
            ]
        )
        .is_empty(),
        "{:?}",
        leftovers(dir.path(), &[])
    );
}

/// An ffprobe that describes every file as a Dolby Vision profile 5
/// stream (`card_json`), and otherwise is the real one.
#[cfg(unix)]
fn ffprobe_describing(dir: &Path, card_json: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let json = dir.join("card.json");
    std::fs::write(&json, card_json).unwrap();
    let script = dir.join("ffprobe");
    let text = format!(
        "#!/bin/sh\ncase \"$*\" in\n  *-show_streams*) cat '{}'; exit 0 ;;\nesac\nexec '{}' \"$@\"\n",
        json.display(),
        common::tools().ffprobe.display()
    );
    std::fs::write(&script, text).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

/// Dolby Vision profile 5 has no picture that can be shown without its
/// metadata: it is refused before a model is loaded for it.
#[cfg(unix)]
#[test]
fn dolby_vision_without_a_base_layer_is_refused_before_the_model_loads() {
    const PROFILE_5: &str = r#"{"streams":[{"index":0,"codec_name":"hevc","codec_type":"video","width":320,"height":240,
      "pix_fmt":"yuv420p10le","r_frame_rate":"30/1","avg_frame_rate":"30/1","time_base":"1/15360","duration":"2.0",
      "side_data_list":[{"side_data_type":"DOVI configuration record","dv_version_major":1,"dv_version_minor":0,
      "dv_profile":5,"dv_level":6,"rpu_present_flag":1,"el_present_flag":0,"bl_present_flag":1,
      "dv_bl_signal_compatibility_id":0}]}],"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"2.0"}}"#;
    let dir = tempfile::tempdir().unwrap();
    let tools_dir = dir.path().join("tools");
    std::fs::create_dir(&tools_dir).unwrap();
    let ffprobe = ffprobe_describing(&tools_dir, PROFILE_5);
    let engine =
        Engine::new(FfmpegTools::from_paths(common::tools().ffmpeg.clone(), ffprobe).unwrap());
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, events, prepared) = run_preparing(&engine, &spec);
    let err = result.unwrap_err();
    assert_eq!(err.code(), "dolby_vision_no_base_layer", "{err}");
    assert!(err.to_string().contains("profile 5"), "{err}");
    assert!(!prepared, "no model is loaded for a source that is refused");
    assert_eq!(stages(&events), [Stage::Probe], "{events:#?}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}")
    };
    assert!(info.hint.is_some(), "{info:?}");
    assert!(leftovers(dir.path(), &["cfr.mp4", "tools"]).is_empty());
}

/// An untagged SD source restored to a frame 1280 wide is HD, as every
/// player judges an untagged file, though it has fewer than 577 lines:
/// its colour is tagged BT.709, not BT.601.
#[test]
fn a_restored_frame_1280_wide_is_tagged_as_hd() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("scope.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x272:rate=25:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let untagged = common::stream_info(&src, "v:0", "color_space,color_primaries,color_transfer");
    assert!(
        !untagged.contains("bt709"),
        "the source is untagged: {untagged}"
    );
    let out = dir.path().join("x2.mkv");
    let (result, events) = run(
        &JobSpec::new(&src, &out),
        Some(Box::new(NearestX2)),
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:?}");
    let info = common::stream_info(
        &out,
        "v:0",
        "width,height,color_space,color_primaries,color_transfer",
    );
    for tag in [
        "width=1280",
        "height=544",
        "color_space=bt709",
        "color_primaries=bt709",
        "color_transfer=bt709",
    ] {
        assert!(info.contains(tag), "{tag}: {info}");
    }
}

/// The render plan of `events`.
fn plan(events: &[Event]) -> &kinolift_proto::RenderPlan {
    events
        .iter()
        .find_map(|e| match e {
            Event::Plan(p) => Some(p),
            _ => None,
        })
        .expect("a render plan")
}

/// Blu-ray LPCM (big-endian, a codec MOV cannot store) reaches a MOV as
/// PCM players read, with its six channels, and the job verifies.
#[test]
fn blu_ray_audio_reaches_a_mov_as_pcm() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("avchd.m2ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1:sample_rate=48000",
        "-c:v",
        "mpeg2video",
        "-q:v",
        "4",
        "-c:a",
        "pcm_bluray",
        "-ac",
        "6",
        "-sample_fmt",
        "s32",
        "-f",
        "mpegts",
        "-mpegts_m2ts_mode",
        "1",
        src.to_str().unwrap(),
    ]);
    let out = dir.path().join("out.mov");
    let (result, events) = run(&JobSpec::new(&src, &out), None, &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:?}");
    let audio = &plan(&events).audio;
    assert_eq!(audio.len(), 1, "{audio:?}");
    assert!(audio[0].contains("pcm_s24le"), "{audio:?}");
    assert_eq!(
        common::stream_info(&out, "a:0", "codec_name,channels").trim(),
        "codec_name=pcm_s24le\nchannels=6"
    );
}

/// Audio that starts after the stretch FFmpeg reads when it opens an
/// MPEG-TS: the probe cannot tell its channels, so only the stream check,
/// which reads its first packets, gives AAC the rate for them (256 kb/s
/// for stereo, where FFmpeg's own would be 128).
#[test]
fn late_audio_is_encoded_at_the_rate_for_its_channels() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("late.ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=10:duration=14",
        "-itsoffset",
        "10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4:sample_rate=48000",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "mpeg2video",
        "-c:a",
        "ac3",
        "-ac",
        "2",
        "-f",
        "mpegts",
        src.to_str().unwrap(),
    ]);
    let out = dir.path().join("late.mov");
    let (result, events) = run(&JobSpec::new(&src, &out), None, &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:?}");
    let audio = &plan(&events).audio;
    assert!(
        audio.len() == 1 && audio[0].contains("aac at 256k"),
        "{audio:?}"
    );
    let info = common::stream_info(&out, "a:0", "codec_name,channels");
    assert_eq!(info.trim(), "codec_name=aac\nchannels=2");
}

/// An encoder the user named that cannot code the output's frames stops
/// the job before anything is rendered: SVT-AV1 codes at most 8704 rows,
/// and doubled, this source is 8800 rows high. (It used to pass its test
/// at a small size and fail at the first frame.)
#[cfg(unix)]
#[test]
fn a_named_encoder_that_cannot_code_the_output_size_stops_the_job_before_rendering() {
    let dir = tempfile::tempdir().unwrap();
    let tools_dir = dir.path().join("tools");
    std::fs::create_dir(&tools_dir).unwrap();
    // Listed whether or not this FFmpeg has it: its limit is known
    // without a test encode.
    let engine = Engine::new(common::tools_listing(&tools_dir, &["libsvtav1"], ""));
    let src = dir.path().join("tall.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x4400:rate=25:duration=0.2",
        "-c:v",
        "ffv1",
        src.to_str().unwrap(),
    ]);
    let mut spec = JobSpec::new(&src, dir.path().join("tall-out.mkv"));
    spec.encoder = Some("libsvtav1".into());
    let mut events = Vec::new();
    let result = engine.run_with(&spec, Box::new(NearestX2), &CancelToken::new(), &mut |e| {
        events.push(e);
    });
    let err = result.unwrap_err();
    assert_eq!(err.code(), "no_encoder", "{err}");
    assert!(
        err.to_string().contains("these frames are 128×8800"),
        "{err}"
    );
    let stages = stages(&events);
    assert!(stages.contains(&Stage::Encoder), "{stages:?}");
    assert!(!stages.contains(&Stage::Render), "{stages:?}");
    // The analysis is kept for a run with an encoder that works.
    assert_eq!(
        leftovers(dir.path(), &["tall.mkv", "tools"]),
        [".tall-out.mkv.kinolift"]
    );
    assert_eq!(
        kept_job_files(dir.path(), "tall-out.mkv"),
        ["timeline.json"]
    );
}

/// What the encoder notes about the output reaches people as findings:
/// odd sides are coded one pixel larger, which is said; the output
/// verifies.
#[test]
fn an_odd_frame_size_is_reported_as_rounded_up() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("odd.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        // In RGB: a YUV 4:2:0 graph would round the width down to even.
        "testsrc2=size=101x64:rate=25:duration=0.4,format=rgb24",
        "-c:v",
        "ffv1",
        src.to_str().unwrap(),
    ]);
    let mut spec = JobSpec::new(&src, dir.path().join("odd-out.mp4"));
    spec.codec = Some(Codec::H264);
    let (result, events) = run(&spec, None, &CancelToken::new());
    // The check knows the frames are coded one pixel wider.
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{:?}", report.verify);
    let rounded = findings(&events, "size_rounded_up");
    assert_eq!(rounded.len(), 1, "{events:#?}");
    assert_eq!(rounded[0].severity, Severity::Info);
    assert!(
        rounded[0]
            .message
            .contains("101×64 frames are coded as 102×64"),
        "{}",
        rounded[0].message
    );
    // Said once the encoder runs, before the frames.
    let at = |want: &dyn Fn(&Event) -> bool| events.iter().position(want).unwrap();
    let noted = at(&|e| matches!(e, Event::Finding(f) if f.code == "size_rounded_up"));
    assert!(
        at(&|e| matches!(
            e,
            Event::Stage {
                stage: Stage::Render
            }
        )) < noted
    );
}

/// The check of the output reports its progress like the other stages,
/// ending at every frame.
#[test]
fn the_check_of_the_output_reports_progress() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, events) = run(&spec, None, &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let checked: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Progress(p) if p.stage == Stage::Verify => Some(p),
            _ => None,
        })
        .collect();
    let last = checked.last().expect("progress of the check");
    let frames = report.verify.expected_frames;
    assert!(frames > 0);
    assert_eq!(
        (last.done, last.total),
        (frames, Some(frames)),
        "{checked:?}"
    );
}

/// A stop while the output is checked ends the check at once: the output
/// is complete and kept, and the job ends as interrupted. (The check used
/// to read the whole output whatever happened.)
#[cfg(unix)]
#[test]
fn a_stop_during_the_check_keeps_the_output_and_ends_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let tools_dir = dir.path().join("tools");
    std::fs::create_dir(&tools_dir).unwrap();
    // The check's decode of the output stalls.
    let engine = Engine::new(common::tools_listing(
        &tools_dir,
        &[],
        "  *'-enc_time_base:v demux'*) : > \"$0.stalled\"; exec sleep 60 ;;\n",
    ));
    let stalled = tools_dir.join("ffmpeg.stalled");
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("checked.mkv");
    let cancel = CancelToken::new();
    let stopper = {
        let cancel = cancel.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(120);
            while !stalled.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(300));
            let at = Instant::now();
            cancel.cancel();
            at
        })
    };
    let mut events = Vec::new();
    let result = engine.run(&JobSpec::new(&src, &out), &cancel, &mut |e| events.push(e));
    let ended = Instant::now();
    let stop_requested = stopper.join().unwrap();
    let err = result.unwrap_err();
    let EngineError::VerifyInterrupted(report) = &err else {
        panic!("the check was interrupted, not the job: {err:?}");
    };
    let waited = ended.saturating_duration_since(stop_requested);
    assert!(
        waited < Duration::from_millis(1500),
        "the job ended {waited:?} after the stop"
    );
    assert!(!report.verify.ok);
    assert_eq!(report.output.file_name(), out.file_name());
    assert!(out.is_file(), "the finished output is kept");
    assert!(stages(&events).contains(&Stage::Verify));
}

/// A processor that fails stops the job, which leaves no unfinished file:
/// only its job folder, with the work a later run can reuse, and its
/// advice says so.
#[test]
fn a_processor_failure_stops_the_job_and_keeps_only_finished_work() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut spec = JobSpec::new(&src, dir.path().join("out.mp4"));
    spec.segment_frames = Some(4);
    let (result, events) = run(&spec, Some(Box::new(FailsAt(5, 0))), &CancelToken::new());
    let err = result.unwrap_err();
    assert_eq!(err.code(), "out_of_memory");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}");
    };
    assert_eq!(info.code, "out_of_memory");
    assert!(
        info.hint
            .as_deref()
            .is_some_and(|h| h.ends_with("(1 of 15 segments done).")),
        "{info:?}"
    );
    assert_eq!(leftovers(dir.path(), &["cfr.mp4"]), [".out.mp4.kinolift"]);
    assert_eq!(
        kept_job_files(dir.path(), "out.mp4"),
        ["job.json", "seg-00000.nut", "timeline.json"]
    );
}

#[test]
fn cancelling_mid_render_keeps_only_finished_work() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let cancel = CancelToken::new();
    let (result, events) = run(
        &spec,
        Some(Box::new(CancelsAt(10, 0, cancel.clone()))),
        &cancel,
    );
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    assert!(matches!(events.last(), Some(Event::Failed(info)) if info.code == "cancelled"));
    // One segment of 60 frames, unfinished: the analysis is what is kept.
    assert_eq!(leftovers(dir.path(), &["cfr.mp4"]), [".out.mkv.kinolift"]);
    assert_eq!(
        kept_job_files(dir.path(), "out.mkv"),
        ["job.json", "timeline.json"]
    );
}

#[test]
fn a_processor_that_breaks_its_contract_is_caught() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, _) = run(&spec, Some(Box::new(WrongSize)), &CancelToken::new());
    assert_eq!(result.unwrap_err().code(), "processor_output_size");
    assert_eq!(leftovers(dir.path(), &["cfr.mp4"]), [".out.mkv.kinolift"]);
    assert_eq!(
        kept_job_files(dir.path(), "out.mkv"),
        ["job.json", "timeline.json"]
    );
}

#[test]
fn an_existing_output_is_refused_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("taken.mkv");
    std::fs::write(&out, b"keep me").unwrap();
    let (result, events) = run(&JobSpec::new(&src, &out), None, &CancelToken::new());
    assert_eq!(result.unwrap_err().code(), "output_exists");
    assert_eq!(events.len(), 1, "nothing may start: {events:?}");
    assert_eq!(std::fs::read(&out).unwrap(), b"keep me");
}

#[test]
fn a_codec_the_container_cannot_hold_is_refused_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut spec = JobSpec::new(&src, dir.path().join("out.mp4"));
    spec.codec = Some(Codec::Ffv1);
    let (result, events) = run(&spec, None, &CancelToken::new());
    let err = result.unwrap_err();
    assert_eq!(err.code(), "container_codec_mismatch", "{err}");
    assert_eq!(events.len(), 1, "nothing may start: {events:?}");
    let hint = err.hint().unwrap();
    assert!(
        hint.contains(".mkv"),
        "the advice names a container that works: {hint}"
    );
    assert!(leftovers(dir.path(), &["cfr.mp4"]).is_empty());
}

#[test]
fn encoder_typos_fail_in_a_second_with_advice() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    spec.encoder = Some("libx265x".into());
    let (result, events) = run(&spec, None, &CancelToken::new());
    let err = result.unwrap_err();
    assert_eq!(err.code(), "unknown_encoder", "{err}");
    assert_eq!(events.len(), 1, "nothing may start: {events:?}");
    assert!(err.hint().unwrap().contains("libx265"), "{:?}", err.hint());

    spec.encoder = Some("libx264".into());
    spec.codec = Some(Codec::Hevc);
    let (result, _) = run(&spec, None, &CancelToken::new());
    assert_eq!(result.unwrap_err().code(), "encoder_codec_mismatch");
}

#[test]
fn output_problems_are_found_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let missing = JobSpec::new(&src, dir.path().join("no-such-folder/out.mkv"));
    let (result, events) = run(&missing, None, &CancelToken::new());
    assert_eq!(result.unwrap_err().code(), "output_folder_missing");
    assert_eq!(events.len(), 1, "{events:?}");

    std::fs::create_dir(dir.path().join("taken.mkv")).unwrap();
    let mut folder = JobSpec::new(&src, dir.path().join("taken.mkv"));
    folder.overwrite = true;
    let (result, _) = run(&folder, None, &CancelToken::new());
    assert_eq!(result.unwrap_err().code(), "invalid_job");
    assert!(
        dir.path().join("taken.mkv").is_dir(),
        "a folder is never replaced"
    );
}

#[test]
fn files_that_are_not_videos_are_called_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let text = dir.path().join("notes.mp4");
    std::fs::write(&text, "this is not a video\n".repeat(100)).unwrap();
    let (result, events) = run(
        &JobSpec::new(&text, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let err = result.unwrap_err();
    assert_eq!(err.code(), "input_unreadable", "{err}");
    assert!(
        !err.to_string().contains(" @ 0x"),
        "FFmpeg's internal prefixes are removed: {err}"
    );
    assert_eq!(stages(&events), [Stage::Probe]);
    assert!(err.hint().unwrap().contains("incomplete"));

    let empty = dir.path().join("empty.mov");
    std::fs::write(&empty, b"").unwrap();
    let (result, _) = run(
        &JobSpec::new(&empty, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    assert_eq!(result.unwrap_err().code(), "input_unreadable");
    assert!(leftovers(dir.path(), &["notes.mp4", "empty.mov"]).is_empty());
}

/// 6 s of 160×120 H.264 in Matroska, cut to half its size: the header
/// still declares 6 s.
fn truncated_mkv(dir: &Path) -> PathBuf {
    let whole = dir.join("whole.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=6",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "25",
        whole.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&whole).unwrap();
    let cut = dir.join("cut.mkv");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    std::fs::remove_file(&whole).unwrap();
    cut
}

#[test]
fn a_source_that_ends_early_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let src = truncated_mkv(dir.path());
    let (result, events) = run(
        &JobSpec::new(&src, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let warning = events
        .iter()
        .find_map(|e| match e {
            Event::Finding(f) if f.code == "source_truncated" => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no warning: {events:#?}"));
    assert_eq!(warning.severity, Severity::Warning);
    let declared = report.source_duration_s.unwrap();
    let written = report.output_duration_s.unwrap();
    assert!((declared - 6.0).abs() < 0.1, "{declared}");
    assert!(written < 5.0, "{written}");
}

/// `video_s` of 160×120 H.264 and `audio_s` of AAC in Matroska, which
/// declares only the file's length (its longest stream's).
///
/// FFmpeg writes it as it writes a stream it cannot seek back into (as
/// recorders and many other muxers do): the length known in advance goes
/// into the header, and no stream states its own. A file FFmpeg can seek in
/// also gets a `DURATION` tag per stream, which gives the video its own
/// length; that case is `a_source_that_ends_early_is_reported`.
fn matroska_with_audio(dir: &Path, name: &str, video_s: u32, audio_s: u32) -> PathBuf {
    let path = dir.join(name);
    let longest = video_s.max(audio_s).to_string();
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size=160x120:rate=25:duration={video_s}"),
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency=440:sample_rate=48000:duration={audio_s}"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "25",
        "-c:a",
        "aac",
        "-seekable",
        "0",
        "-t",
        &longest,
        path.to_str().unwrap(),
    ]);
    let tags = common::ffprobe(&[
        "-show_entries",
        "stream=duration:stream_tags=DURATION",
        "-of",
        "csv=p=0",
        path.to_str().unwrap(),
    ]);
    assert!(
        !tags.contains(':') && !tags.chars().any(|c| c.is_ascii_digit()),
        "a stream states its own length, so this file cannot show the case: {tags}"
    );
    path
}

fn truncation_warnings(events: &[Event]) -> Vec<(usize, &Finding)> {
    events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Event::Finding(f) if f.code == "source_truncated" => Some((i, f)),
            _ => None,
        })
        .collect()
}

/// Audio that runs on after the picture ends makes the file longer than
/// its video; that is no sign of damage.
#[test]
fn audio_that_outlasts_the_video_is_not_a_damaged_file() {
    let dir = tempfile::tempdir().unwrap();
    let src = matroska_with_audio(dir.path(), "longaudio.mkv", 4, 6);
    let (result, events) = run(
        &JobSpec::new(&src, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(
        truncation_warnings(&events).is_empty(),
        "a false alarm: {events:#?}"
    );
    assert_eq!(
        report.source_duration_s, None,
        "the file's length is the audio's"
    );
    let written = report.output_duration_s.unwrap();
    assert!((written - 4.0).abs() < 0.1, "{written}");
}

/// A finished video that cannot be renamed at all (the folder turned
/// read-only once the segments were joined into the unfinished file) is
/// kept under the partial file's name and reported there. The next job for
/// the same output must not take it for an interrupted job's leftover and
/// delete it: it sets it aside under a visible name, says so, and the video
/// is still whole.
#[cfg(unix)]
#[test]
fn a_video_kept_under_the_partial_name_survives_the_next_job() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mode = |m| std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(m));
    let spec = JobSpec::new(&src, &out);
    let partial = dir.path().join("out.mkv.kinolift-partial");
    let mut locked = false;
    let mut events = Vec::new();
    // The join's last progress report comes after FFmpeg has written the
    // whole joined file and before it takes the output's name: turning the
    // folder read-only there leaves the finished video nowhere to go.
    let result = engine().run(&spec, &CancelToken::new(), &mut |e| {
        if let Event::Progress(p) = &e
            && p.stage == Stage::Mux
            && p.eta_s == Some(0.0)
            && partial.is_file()
        {
            mode(0o555).unwrap();
            locked = true;
        }
        events.push(e);
    });
    mode(0o755).unwrap();
    assert!(locked, "the folder turned read-only: {events:#?}");
    let err = result.unwrap_err();
    assert_eq!(err.code(), "output_kept", "{err}");
    let kept = err
        .kept_report()
        .expect("the kept file's report")
        .output
        .clone();
    assert_eq!(kept.file_name().unwrap(), "out.mkv.kinolift-partial");
    assert!(kept.is_file(), "reported where it is");

    let (result, events) = run(&spec, None, &CancelToken::new());
    result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let found = findings(&events, "stale_partial_kept");
    assert_eq!(found.len(), 1, "{events:#?}");
    assert!(
        found[0].message.contains("out.kinolift-unfinished.mkv"),
        "{}",
        found[0].message
    );
    let set_aside = dir.path().join("out.kinolift-unfinished.mkv");
    assert_eq!(common::decode_all(&set_aside).frames.len(), 60);
    assert_eq!(common::decode_all(&out).frames.len(), 60);
}

/// 4:2:2 colour written by a 4:2:0 encoder loses colour detail: the job
/// says so before it renders. ProRes keeps 4:2:2, and says nothing.
#[test]
fn colour_stored_more_coarsely_than_in_the_source_is_a_notice() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("master.mov");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=25:duration=1",
        "-c:v",
        "prores_ks",
        "-profile:v",
        "3",
        "-pix_fmt",
        "yuv422p10le",
        src.to_str().unwrap(),
    ]);
    let mut spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    spec.codec = Some(Codec::H264);
    let (result, events) = run(&spec, None, &CancelToken::new());
    result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let reduced = findings(&events, "chroma_reduced");
    assert_eq!(reduced.len(), 1, "{events:#?}");
    assert_eq!(reduced[0].severity, Severity::Notice);
    assert!(
        reduced[0].message.contains("4:2:2"),
        "{}",
        reduced[0].message
    );

    let mut spec = JobSpec::new(&src, dir.path().join("out.mov"));
    spec.codec = Some(Codec::ProRes);
    let (result, events) = run(&spec, None, &CancelToken::new());
    result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(
        findings(&events, "chroma_reduced").is_empty(),
        "{events:#?}"
    );
}

/// A source audio track with no packets (a recorder's unplugged second
/// input) is left out with a notice, in every container alike, and the
/// output verifies.
#[test]
fn an_empty_audio_track_is_left_out_and_the_output_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::empty_audio_mkv(dir.path());
    for name in ["out.mkv", "out.mp4", "out.mov"] {
        let out = dir.path().join(name);
        let (result, events) = run(&JobSpec::new(&src, &out), None, &CancelToken::new());
        let report = result.unwrap_or_else(|e| panic!("{name}: {e}: {events:#?}"));
        assert!(report.verify.problems.is_empty(), "{name}: {report:#?}");
        let dropped = findings(&events, "empty_stream_dropped");
        assert_eq!(dropped.len(), 1, "{name}: {events:#?}");
        assert!(
            dropped[0].message.starts_with("Stream #2"),
            "{}",
            dropped[0].message
        );
        assert!(findings(&events, "stream_dropped").is_empty(), "{name}");
        let audio = common::stream_info(&out, "a", "index");
        assert_eq!(audio.lines().count(), 1, "{name}: {audio}");
    }
}

/// FFmpeg's Matroska muxer writes where each stream ends as its length.
/// A file whose timestamps start at 5 s is not 6 s long, and is no sign
/// of damage.
#[test]
fn a_matroska_file_that_starts_late_is_not_called_cut_short() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("offset.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=1",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        "-output_ts_offset",
        "5",
        src.to_str().unwrap(),
    ]);
    let card = kinolift_media::probe::probe(common::tools(), &src).unwrap();
    let video = card.video.duration_s.unwrap();
    let file = card.container.duration_s.unwrap();
    assert!((video - 1.0).abs() < 0.05, "{video}");
    assert!((file - 1.0).abs() < 0.1, "{file}");

    let (result, events) = run(
        &JobSpec::new(&src, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(
        truncation_warnings(&events).is_empty(),
        "a false alarm: {events:#?}"
    );
    let declared = report.source_duration_s.unwrap_or(1.0);
    assert!((declared - 1.0).abs() < 0.1, "{declared}");
}

/// A Matroska file with audio that was cut short: its streams all end
/// early, which only the check's measurements show, so the warning comes
/// after the check.
#[test]
fn a_cut_file_with_audio_is_reported_once_its_streams_are_measured() {
    let dir = tempfile::tempdir().unwrap();
    let whole = matroska_with_audio(dir.path(), "whole.mkv", 6, 6);
    let bytes = std::fs::read(&whole).unwrap();
    let cut = dir.path().join("cut.mkv");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let (result, events) = run(
        &JobSpec::new(&cut, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    let warnings = truncation_warnings(&events);
    let [(at, warning)] = warnings[..] else {
        panic!("one warning: {events:#?}")
    };
    assert_eq!(warning.severity, Severity::Warning);
    let checked_from = events
        .iter()
        .position(|e| {
            matches!(
                e,
                Event::Stage {
                    stage: Stage::Verify
                }
            )
        })
        .unwrap();
    assert!(at > checked_from, "{events:#?}");
    let declared = report.source_duration_s.unwrap();
    assert!((declared - 6.0).abs() < 0.1, "{declared}");
    assert!(report.output_duration_s.unwrap() < 5.0);
}

/// Holds the first frame until the test says go, so a second job can be
/// started while this one is rendering.
struct Gate {
    started: Option<mpsc::Sender<()>>,
    go: mpsc::Receiver<()>,
}

impl FrameProcessor for Gate {
    fn describe(&self) -> String {
        "gate (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(
        &mut self,
        input: &[u8],
        _: u32,
        _: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        if let Some(started) = self.started.take() {
            let _ = started.send(());
            // Bounded: a broken test must not hang the suite.
            let _ = self.go.recv_timeout(Duration::from_secs(60));
        }
        out.clear();
        out.extend_from_slice(input);
        Ok(())
    }
}

#[test]
fn a_second_job_for_the_same_output_is_refused_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let first_source = common::cfr_mp4(dir.path());
    let second_source = common::vfr_mp4(dir.path());
    let out = dir.path().join("shared.mkv");
    let (started_tx, started_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let gate = Gate {
        started: Some(started_tx),
        go: go_rx,
    };
    let first_spec = JobSpec::new(&first_source, &out);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| run(&first_spec, Some(Box::new(gate)), &CancelToken::new()));
        started_rx
            .recv_timeout(Duration::from_secs(120))
            .expect("the first job reaches its render");

        let asked = Instant::now();
        let (second, events) = run(
            &JobSpec::new(&second_source, &out),
            None,
            &CancelToken::new(),
        );
        let err = second.unwrap_err();
        assert_eq!(err.code(), "output_busy", "{err}");
        assert_eq!(events.len(), 1, "nothing may start: {events:?}");
        assert!(asked.elapsed() < Duration::from_secs(5), "fails fast");
        // Overwriting does not get past a running job either.
        let mut forced = JobSpec::new(&second_source, &out);
        forced.overwrite = true;
        assert_eq!(
            run(&forced, None, &CancelToken::new())
                .0
                .unwrap_err()
                .code(),
            "output_busy"
        );

        go_tx.send(()).unwrap();
        let (result, _) = first.join().unwrap();
        let report = result.unwrap();
        assert!(report.verify.ok);
        assert_eq!(report.frames, 60, "the output is the first job's alone");
    });
    assert!(
        leftovers(dir.path(), &["cfr.mp4", "vfr.mp4", "shared.mkv"]).is_empty(),
        "{:?}",
        leftovers(dir.path(), &["cfr.mp4", "vfr.mp4", "shared.mkv"])
    );
    // The output is free again.
    let mut again = JobSpec::new(&second_source, &out);
    again.overwrite = true;
    assert!(run(&again, None, &CancelToken::new()).0.unwrap().verify.ok);
}

/// Hard-telecined film gets its film frames back, says so, and the
/// analysis' progress counts the frames it restores: it used to stop at
/// 80 % (the source's 29.97 frames a second, of which 23.976 come out).
#[test]
fn a_telecined_film_is_restored_and_its_analysis_completes() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::telecined_ts(dir.path(), "film.ts", 0.0, 5);
    let (result, events) = run(
        &JobSpec::new(&src, dir.path().join("film.mkv")),
        None,
        &CancelToken::new(),
    );
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:#?}");
    assert_eq!(report.frames, 120, "5 s of film");
    let film = findings(&events, "inverse_telecine");
    assert_eq!(film.len(), 1, "{events:#?}");
    assert!(
        film[0].message.contains("(29.97 to 23.976 fps)"),
        "{}",
        film[0].message
    );
    let analysed = events
        .iter()
        .filter_map(|e| match e {
            Event::Progress(p) if p.stage == Stage::Analyze => Some(p),
            _ => None,
        })
        .next_back()
        .expect("the analysis reports its progress");
    let total = analysed.total.expect("an estimate");
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame and packet counts are far below 2^53, where f64 is exact"
    )]
    let share = analysed.done as f64 / total as f64;
    assert!((0.99..=1.01).contains(&share), "{analysed:?}");
}

/// A recording of a film with a pause in it: the output announces the
/// film's rate, 23.976 frames per second, not the average over the pause
/// (17.4), which players, muxers and encoders would take as its rate.
#[test]
fn a_film_recording_with_a_pause_keeps_the_film_rate() {
    let dir = tempfile::tempdir().unwrap();
    let a = common::telecined_ts(dir.path(), "a.ts", 10.0, 4);
    let b = common::telecined_ts(dir.path(), "b.ts", 17.0, 4);
    let src = common::join_files(&[&a, &b], &dir.path().join("gap.ts"));
    let out = dir.path().join("film.mkv");
    let (result, events) = run(&JobSpec::new(&src, &out), None, &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:#?}");
    assert_eq!(report.frames, 192, "4 + 4 s of film");
    let plan = events
        .iter()
        .find_map(|e| match e {
            Event::Plan(p) => Some(p.clone()),
            _ => None,
        })
        .unwrap();
    let fps = plan.frame_rate.unwrap();
    assert!((fps - 24_000.0 / 1001.0).abs() < 1e-9, "{fps}");
    assert_eq!(
        common::stream_info(&out, "v:0", "r_frame_rate").trim(),
        "r_frame_rate=24000/1001"
    );
}

#[test]
fn a_stop_during_the_check_keeps_the_finished_output() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let cancel = CancelToken::new();
    let mut events = Vec::new();
    let result = engine().run(&JobSpec::new(&src, &out), &cancel, &mut |e| {
        if matches!(
            e,
            Event::Stage {
                stage: Stage::Verify
            }
        ) {
            cancel.cancel();
        }
        events.push(e);
    });
    let err = result.unwrap_err();
    assert!(matches!(err, EngineError::VerifyInterrupted(_)), "{err:?}");
    assert_eq!(err.code(), "cancelled");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:?}")
    };
    let kept = info.report.as_ref().expect("the kept output is described");
    assert_eq!(kept.output, out.canonicalize().unwrap());
    assert!(!kept.verify.ok);
    assert!(out.exists(), "a finished output is never deleted");
    assert!(leftovers(dir.path(), &["cfr.mp4", "out.mkv"]).is_empty());
}

/// Where a stalling FFmpeg stalls.
#[cfg(unix)]
#[derive(Debug, Clone, Copy)]
enum Stall {
    /// A segment's encoder, at once, reading nothing.
    Taking,
    /// A segment's encoder, once the real FFmpeg has written the whole
    /// segment (a slow index rewrite or close).
    Finishing,
    /// The join, at once.
    Joining,
}

/// An engine whose FFmpeg stalls where `stall` says. It creates
/// `ffmpeg.stalled` beside itself when it stalls; every other FFmpeg run
/// is the real one.
#[cfg(unix)]
fn engine_with_stalling_ffmpeg(dir: &Path, stall: Stall) -> (Engine, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let real = common::tools();
    let quoted = real.ffmpeg.to_string_lossy().replace('\'', r"'\''");
    let (pattern, command) = match stall {
        Stall::Taking => (
            "*.partial.nut*",
            ": > \"$0.stalled\"; exec sleep 60".to_string(),
        ),
        Stall::Finishing => (
            "*.partial.nut*",
            format!("'{quoted}' \"$@\" || exit $?; : > \"$0.stalled\"; exec sleep 60"),
        ),
        Stall::Joining => (
            "*kinolift-partial*",
            ": > \"$0.stalled\"; exec sleep 60".to_string(),
        ),
    };
    let script = dir.join("ffmpeg");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\ncase \"$*\" in\n  {pattern}) {command} ;;\nesac\nexec '{quoted}' \"$@\"\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let engine =
        Engine::new(FfmpegTools::from_paths(script.clone(), real.ffprobe.clone()).unwrap());
    (engine, script.with_file_name("ffmpeg.stalled"))
}

/// A stop reaches an FFmpeg that has stalled (a hung GPU session, an
/// unresponsive network drive): the job ends within about a second,
/// whether a segment's encoder stalls taking frames or finishing its file,
/// or the join stalls, and leaves nothing unfinished behind: only the
/// segments it finished, kept for the next run. It used to wait for
/// FFmpeg.
#[cfg(unix)]
#[test]
fn a_stop_ends_a_job_whose_encoder_stalls() {
    for stall in [Stall::Taking, Stall::Finishing, Stall::Joining] {
        let dir = tempfile::tempdir().unwrap();
        let tools_dir = dir.path().join("tools");
        std::fs::create_dir(&tools_dir).unwrap();
        let (engine, stalled) = engine_with_stalling_ffmpeg(&tools_dir, stall);
        let src = common::cfr_mp4(dir.path());
        let out = dir.path().join("out.mp4");
        let cancel = CancelToken::new();
        let stopper = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(120);
                while !stalled.exists() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                // Long enough for the render to block on the full pipe.
                std::thread::sleep(Duration::from_millis(300));
                let at = Instant::now();
                cancel.cancel();
                at
            })
        };
        let mut events = Vec::new();
        let result = engine.run(&JobSpec::new(&src, &out), &cancel, &mut |e| events.push(e));
        let ended = Instant::now();
        let stop_requested = stopper.join().unwrap();
        let err = result.unwrap_err();
        assert_eq!(err.code(), "cancelled", "{stall:?}: {err}");
        assert!(
            matches!(err, EngineError::Cancelled),
            "{stall:?}: nothing complete was written: {err:?}"
        );
        let waited = ended.saturating_duration_since(stop_requested);
        assert!(
            waited < Duration::from_millis(1500),
            "{stall:?}: the job ended {waited:?} after the stop"
        );
        assert_eq!(
            leftovers(dir.path(), &["cfr.mp4", "tools"]),
            [".out.mp4.kinolift"],
            "{stall:?}"
        );
        let kept: &[&str] = match stall {
            Stall::Taking | Stall::Finishing => &["job.json", "timeline.json"],
            Stall::Joining => &["job.json", "seg-00000.nut", "timeline.json"],
        };
        assert_eq!(kept_job_files(dir.path(), "out.mp4"), kept, "{stall:?}");
    }
}

/// An ffprobe that dies by `SIGINT` when it reads back an output named
/// `out.mkv`, as a stop signal sent to every process kills it, after
/// creating `marker`.
#[cfg(unix)]
fn ffprobe_killed_while_checking(dir: &Path, marker: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("ffprobe");
    let text = format!(
        "#!/bin/sh\nfor arg in \"$@\"; do\n  case \"$arg\" in\n    */out.mkv) : > '{}'; kill -INT $$ ;;\n  esac\ndone\nexec '{}' \"$@\"\n",
        marker.display(),
        common::tools().ffprobe.display()
    );
    std::fs::write(&script, text).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

/// A stop signal sent to every process (a service manager's; the terminal's
/// Ctrl-C reaches Kinolift alone) kills ffprobe as well as stopping
/// Kinolift, and ffprobe can die, and the check fail, before the signal
/// thread cancels the job. The output is complete, so it is kept,
/// unchecked, and the job is cancelled: not a failed verification.
#[cfg(unix)]
#[test]
fn a_check_killed_by_the_same_ctrl_c_keeps_the_output_unchecked() {
    let dir = tempfile::tempdir().unwrap();
    let tools_dir = dir.path().join("tools");
    std::fs::create_dir(&tools_dir).unwrap();
    let marker = dir.path().join("ffprobe-killed");
    let ffprobe = ffprobe_killed_while_checking(&tools_dir, &marker);
    let engine =
        Engine::new(FfmpegTools::from_paths(common::tools().ffmpeg.clone(), ffprobe).unwrap());
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");

    let cancel = CancelToken::new();
    let signal_thread = cancel.clone();
    let killed = marker.clone();
    let stopper = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !killed.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        // The signal thread runs a moment after ffprobe died.
        std::thread::sleep(Duration::from_millis(50));
        signal_thread.cancel();
    });
    let mut events = Vec::new();
    let result = engine.run(&JobSpec::new(&src, &out), &cancel, &mut |e| events.push(e));
    stopper.join().unwrap();
    assert!(marker.exists(), "the check ran: {events:#?}");
    let err = result.unwrap_err();
    assert!(matches!(err, EngineError::VerifyInterrupted(_)), "{err:?}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:?}")
    };
    assert_eq!(info.code, "cancelled");
    let kept = info.report.as_ref().expect("the kept output is described");
    assert_eq!(kept.output, out.canonicalize().unwrap());
    assert!(out.exists(), "a finished output is never deleted");
    assert!(
        leftovers(
            dir.path(),
            &["cfr.mp4", "out.mkv", "tools", "ffprobe-killed"]
        )
        .is_empty()
    );
}

/// Panics on the first frame.
struct Panics;

impl FrameProcessor for Panics {
    fn describe(&self) -> String {
        "panics (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(&mut self, _: &[u8], _: u32, _: u32, _: &mut Vec<u8>) -> Result<(), ProcessorError> {
        panic!("boom in the processor (test)")
    }
}

#[test]
fn a_panic_anywhere_still_ends_with_a_failed_event() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());

    let (result, events) = run(
        &JobSpec::new(&src, dir.path().join("worker.mkv")),
        Some(Box::new(Panics)),
        &CancelToken::new(),
    );
    let err = result.unwrap_err();
    assert_eq!(err.code(), "internal_error");
    assert!(err.to_string().contains("boom in the processor"), "{err}");
    assert!(matches!(events.last(), Some(Event::Failed(i)) if i.code == "internal_error"));

    let mut events = Vec::new();
    let err = engine()
        .run_prepared(
            &JobSpec::new(&src, dir.path().join("prepare.mkv")),
            Box::new(|_| panic!("boom while preparing (test)")),
            &CancelToken::new(),
            &mut |e| events.push(e),
        )
        .unwrap_err();
    assert_eq!(err.code(), "internal_error");
    assert!(err.to_string().contains("boom while preparing"), "{err}");
    assert!(matches!(events.last(), Some(Event::Failed(i)) if i.code == "internal_error"));
    // A panic in the render keeps the analysis; one before it, nothing.
    assert_eq!(
        leftovers(dir.path(), &["cfr.mp4"]),
        [".worker.mkv.kinolift"]
    );
    assert_eq!(
        kept_job_files(dir.path(), "worker.mkv"),
        ["job.json", "timeline.json"]
    );
}

/// A pipelined copy, as a GPU processor keeps several frames in flight,
/// that also reports how it was set up.
struct Pipelined {
    queue: VecDeque<Vec<u8>>,
    bound: bool,
    bound_early: &'static AtomicBool,
}

impl FrameProcessor for Pipelined {
    fn describe(&self) -> String {
        "pipelined copy (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(&mut self, _: &[u8], _: u32, _: u32, _: &mut Vec<u8>) -> Result<(), ProcessorError> {
        Err(ProcessorError::new("internal_error", "driven one by one"))
    }
    fn depth(&self) -> usize {
        3
    }
    fn submit(&mut self, input: Vec<u8>, _: u32, _: u32) -> Result<(), ProcessorError> {
        if self.queue.is_empty() && self.bound {
            self.bound_early.store(true, Ordering::SeqCst);
        }
        self.queue.push_back(input);
        Ok(())
    }
    fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
        let input = self
            .queue
            .pop_front()
            .ok_or_else(|| ProcessorError::new("internal_error", "nothing in flight"))?;
        output.clear();
        output.extend_from_slice(&input);
        Ok(input)
    }
    fn setup_findings(&mut self) -> Vec<Finding> {
        vec![Finding {
            code: "gpu_unavailable".into(),
            severity: Severity::Notice,
            message: "running on the CPU (test)".into(),
        }]
    }
    fn bind_cancel(&mut self, _: CancelToken) {
        self.bound = true;
    }
}

#[test]
fn a_pipelined_processor_renders_a_verified_output() {
    static BOUND_EARLY: AtomicBool = AtomicBool::new(false);
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut events = Vec::new();
    let report = engine()
        .run_prepared(
            &JobSpec::new(&src, dir.path().join("out.mkv")),
            Box::new(|_| {
                Ok(Box::new(Pipelined {
                    queue: VecDeque::new(),
                    bound: false,
                    bound_early: &BOUND_EARLY,
                }) as Box<dyn FrameProcessor>)
            }),
            &CancelToken::new(),
            &mut |e| events.push(e),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(report.verify.ok, "{report:?}");
    assert_eq!(report.frames, 60);
    assert!(
        BOUND_EARLY.load(Ordering::SeqCst),
        "the token is bound before the first frame"
    );
    let setup = events
        .iter()
        .position(|e| matches!(e, Event::Finding(f) if f.code == "gpu_unavailable"))
        .expect("setup findings are reported");
    let prepare = events
        .iter()
        .position(|e| {
            matches!(
                e,
                Event::Stage {
                    stage: Stage::Prepare
                }
            )
        })
        .unwrap();
    let scan = events
        .iter()
        .position(|e| matches!(e, Event::Stage { stage: Stage::Scan }))
        .unwrap();
    assert!(
        prepare < setup && setup < scan,
        "right after the prepare stage"
    );
    assert!(report.render_s > 0.0 && report.flush_s >= 0.0);
    assert!(report.steady_fps.is_some_and(|f| f > 0.0), "{report:?}");
}

/// Passes frames through and reports a finding when the stream ends.
struct Reports;

impl FrameProcessor for Reports {
    fn describe(&self) -> String {
        "copy with a report (test)".into()
    }
    fn identity(&self) -> String {
        self.describe()
    }
    fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        (w, h)
    }
    fn process(
        &mut self,
        input: &[u8],
        _w: u32,
        _h: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        out.clear();
        out.extend_from_slice(input);
        Ok(())
    }
    fn finish(&mut self) -> Vec<kinolift_proto::Finding> {
        vec![kinolift_proto::Finding {
            code: "tiles_shrank".into(),
            severity: kinolift_proto::Severity::Notice,
            message: "used smaller tiles (test)".into(),
        }]
    }
}

#[test]
fn a_prepared_processor_is_loaded_after_the_probe() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let mut events = Vec::new();
    let mut seen = None;
    let report = engine()
        .run_prepared(
            &spec,
            Box::new(|card| {
                seen = Some((card.video.width, card.video.height));
                Ok(Box::new(Reports) as Box<dyn FrameProcessor>)
            }),
            &CancelToken::new(),
            &mut |e| events.push(e),
        )
        .unwrap();
    assert_eq!(seen, Some((320, 240)), "the factory sees the probed source");
    assert_eq!(
        stages(&events),
        [
            Stage::Probe,
            Stage::Prepare,
            Stage::Scan,
            Stage::Analyze,
            Stage::Encoder,
            Stage::Render,
            Stage::Mux,
            Stage::Verify
        ]
    );
    let finding = events
        .iter()
        .position(|e| matches!(e, Event::Finding(f) if f.code == "tiles_shrank"))
        .expect("the processor's closing finding is reported");
    let verify = events
        .iter()
        .position(|e| {
            matches!(
                e,
                Event::Stage {
                    stage: Stage::Verify
                }
            )
        })
        .unwrap();
    assert!(finding < verify, "reported when the render ends");
    assert!(report.verify.ok);
}

#[test]
fn a_model_that_cannot_load_fails_before_the_analysis() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let mut events = Vec::new();
    let err = engine()
        .run_prepared(
            &spec,
            Box::new(|_| {
                Err(ProcessorError::new(
                    "vulkan_unavailable",
                    "no Vulkan driver (test)",
                ))
            }),
            &CancelToken::new(),
            &mut |e| events.push(e),
        )
        .unwrap_err();
    assert!(matches!(err, EngineError::ProcessorSetup(_)), "{err:?}");
    assert_eq!(stages(&events), [Stage::Probe, Stage::Prepare]);
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:?}")
    };
    assert_eq!(info.code, "vulkan_unavailable");
    assert!(
        info.hint.as_deref().is_some_and(|h| h.contains("driver")),
        "{info:?}"
    );
    assert!(leftovers(dir.path(), &["cfr.mp4"]).is_empty());
}

/// A source whose pixels are a hair from square (here 1001:1000) is
/// written to Matroska as well as Matroska can hold it: FFmpeg records no
/// shown size when it rounds to the frame's own, the output reads back
/// with square pixels, and it is shown exactly as the source is. It
/// verifies rather than failing over a difference no player can show.
#[test]
fn pixels_a_hair_from_square_verify_in_matroska() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("near-square.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=1",
        "-vf",
        "setsar=1001/1000:max=10000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let spec = JobSpec::new(&src, dir.path().join("out.mkv"));
    let (result, events) = run(&spec, None, &CancelToken::new());
    let report = result.unwrap_or_else(|e| panic!("{e}: {events:#?}"));
    assert!(report.verify.ok, "{report:?}");
}

/// An input that does not exist is named as such, with its own code, by a
/// job and by a probe alike; an input that exists but cannot be opened
/// keeps the general I/O code.
#[test]
fn a_missing_input_has_its_own_code() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nope.mkv");
    let (result, _) = run(
        &JobSpec::new(&missing, dir.path().join("out.mkv")),
        None,
        &CancelToken::new(),
    );
    let err = result.unwrap_err();
    assert_eq!(err.code(), "input_not_found", "{err}");
    assert!(err.to_string().contains("nope.mkv"), "{err}");
    assert!(err.hint().is_some());
    let probed = kinolift_engine::probe_source_with(
        engine().tools(),
        &missing,
        &kinolift_media::probe::ProbeOptions::default(),
    )
    .unwrap_err();
    assert_eq!(probed.code(), "input_not_found");
}
