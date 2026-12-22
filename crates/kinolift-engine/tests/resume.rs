//! Resumable jobs through the engine: a job rendered in segments makes
//! what a job rendered in one piece makes; a stopped job resumes from its
//! first unfinished segment and ends with the same file; a job with other
//! settings is refused until it is restarted; a failed join keeps the
//! segments; and every codec joins cleanly into every container that
//! holds it.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use kinolift_engine::{Engine, EngineError, FrameProcessor, JobSpec, ProcessorError};
use kinolift_media::encode::{Codec, Container, Quality};
use kinolift_media::{CancelToken, FfmpegTools, LocateOptions};
use kinolift_proto::{Event, Finding, JobReport, Stage};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        Engine::new(FfmpegTools::locate(&LocateOptions::standard()).expect("FFmpeg 7.1+"))
    })
}

/// Run `spec`, with `processor` when given, handing every event to
/// `on_event` (with the token, to stop the job) as well as collecting it.
fn run_watching(
    spec: &JobSpec,
    processor: Option<Box<dyn FrameProcessor>>,
    on_event: &mut dyn FnMut(&Event, &CancelToken),
) -> (Result<JobReport, EngineError>, Vec<Event>) {
    let cancel = CancelToken::new();
    let mut events = Vec::new();
    let mut sink = |e: Event| {
        on_event(&e, &cancel);
        events.push(e);
    };
    let result = match processor {
        Some(p) => engine().run_with(spec, p, &cancel, &mut sink),
        None => engine().run(spec, &cancel, &mut sink),
    };
    (result, events)
}

fn run(spec: &JobSpec) -> (Result<JobReport, EngineError>, Vec<Event>) {
    run_watching(spec, None, &mut |_, _| {})
}

/// The job folder of `output`.
fn job_dir(output: &Path) -> PathBuf {
    let name = output.file_name().unwrap().to_string_lossy();
    output.with_file_name(format!(".{name}.kinolift"))
}

/// The segments the record in `output`'s job folder marks done.
fn done_segments(output: &Path) -> usize {
    let Ok(bytes) = std::fs::read(job_dir(output).join("job.json")) else {
        return 0;
    };
    let Ok(record) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return 0;
    };
    record["segments"]
        .as_array()
        .map_or(0, |s| s.iter().filter(|s| s["done"] == true).count())
}

/// The files in `output`'s job folder, sorted.
fn job_files(output: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(job_dir(output))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The findings of `code` among `events`.
fn findings<'a>(events: &'a [Event], code: &str) -> Vec<&'a Finding> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Finding(f) if f.code == code => Some(f),
            _ => None,
        })
        .collect()
}

/// The frames done of every render progress report.
fn render_progress(events: &[Event]) -> Vec<u64> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Progress(p) if p.stage == Stage::Render => Some(p.done),
            _ => None,
        })
        .collect()
}

/// Wait (up to five minutes, for a busy machine) until the record of
/// `output` says `k` segments are done. Called from the event callback,
/// which holds the render up meanwhile: only once every frame of those
/// segments has been handed to their encoders, or the wait is in vain.
fn wait_for_segments(output: &Path, k: usize) {
    let deadline = Instant::now() + Duration::from_secs(300);
    while done_segments(output) < k && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Run `spec` and stop it from the event callback once the record says
/// `k` segments are done: the job is stopped with them finished and more
/// still to render.
fn stop_after_segments(spec: &JobSpec, k: usize) -> (Result<JobReport, EngineError>, Vec<Event>) {
    stop_processor_after_segments(spec, None, k)
}

/// [`stop_after_segments`] for a job that runs `processor`.
fn stop_processor_after_segments(
    spec: &JobSpec,
    processor: Option<Box<dyn FrameProcessor>>,
    k: usize,
) -> (Result<JobReport, EngineError>, Vec<Event>) {
    let output = spec.output.clone();
    let needed = k as u64 * u64::from(spec.segment_frames.expect("a job in small segments"));
    let mut stopped = false;
    run_watching(spec, processor, &mut |e, cancel| {
        let Event::Progress(p) = e else { return };
        if stopped || p.stage != Stage::Render {
            return;
        }
        if p.done < needed {
            // Too early to wait (see `wait_for_segments`). Progress is
            // reported every so often: held up for longer than that, the
            // render reports after its next frame again, so that it cannot
            // get to the end unseen.
            std::thread::sleep(Duration::from_millis(300));
            return;
        }
        // The segments are finished by a thread of their own, while the
        // render (which reports this progress) goes on.
        wait_for_segments(&output, k);
        if done_segments(&output) >= k {
            cancel.cancel();
            stopped = true;
        }
    })
}

/// The video of `path`: every decoded frame and every timestamp.
fn video_of(path: &Path) -> (Vec<Vec<u8>>, Vec<(i128, i128)>) {
    let decoded = common::decode_all(path);
    (decoded.frames, common::exact_times(path, "v"))
}

/// A job rendered in small segments makes the frames, at the timestamps,
/// that a job rendered in one segment makes, with the same audio: for a
/// constant and a variable frame rate, lossless and lossy.
#[test]
fn small_segments_render_what_one_segment_renders() {
    let dir = tempfile::tempdir().unwrap();
    let sources = [common::cfr_mp4(dir.path()), common::vfr_mp4(dir.path())];
    for src in &sources {
        for (encoder, ext) in [("ffv1", "mkv"), ("libx264", "mp4")] {
            if !common::tools().has_encoder(encoder) {
                eprintln!("skipped {encoder}: not in this FFmpeg");
                continue;
            }
            let stem = src.file_stem().unwrap().to_string_lossy();
            let mut whole = JobSpec::new(src, dir.path().join(format!("{stem}-whole.{ext}")));
            whole.encoder = Some(encoder.into());
            let mut parts = JobSpec::new(src, dir.path().join(format!("{stem}-parts.{ext}")));
            parts.encoder = Some(encoder.into());
            parts.segment_frames = Some(7);
            let (one, _) = run(&whole);
            let (many, events) = run(&parts);
            let (one, many) = (one.unwrap(), many.unwrap());
            assert!(many.verify.ok, "{encoder}: {many:?}");
            assert_eq!(one.frames, many.frames, "{encoder}");
            assert!(stagesof(&events).contains(&Stage::Mux), "{encoder}");
            let (one_frames, one_times) = video_of(&one.output);
            let (many_frames, many_times) = video_of(&many.output);
            assert_eq!(one_times, many_times, "{stem} {encoder}: video timestamps");
            assert_eq!(one_frames.len(), many_frames.len(), "{stem} {encoder}");
            if encoder == "ffv1" {
                assert!(one_frames == many_frames, "{stem}: lossless frames differ");
            }
            assert_eq!(
                common::exact_times(&one.output, "a"),
                common::exact_times(&many.output, "a"),
                "{stem} {encoder}: audio"
            );
            common::assert_decodes_cleanly(&many.output);
            assert!(!job_dir(&many.output).exists(), "the job folder is removed");
        }
    }
}

fn stagesof(events: &[Event]) -> Vec<Stage> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Stage { stage } => Some(*stage),
            _ => None,
        })
        .collect()
}

/// Render `src` with `encoder` into `name` in 8-frame segments, first
/// uninterrupted, then stopped after two segments and run again; returns
/// both files' bytes. Checks what the stopped job kept and that the second
/// run rendered only what was left.
fn uninterrupted_and_resumed(
    dir: &Path,
    src: &Path,
    encoder: &str,
    name: &str,
) -> (Vec<u8>, Vec<u8>) {
    let reference = dir.join(format!("reference-{name}"));
    let mut spec = JobSpec::new(src, &reference);
    spec.encoder = Some(encoder.into());
    spec.segment_frames = Some(8);
    run(&spec).0.unwrap();

    let out = dir.join(name);
    spec.output.clone_from(&out);
    let (result, events) = stop_after_segments(&spec, 2);
    assert!(
        matches!(result, Err(EngineError::Cancelled)),
        "{encoder}: {result:?}"
    );
    assert!(!out.exists(), "{encoder}: nothing is placed at the output");
    let done = done_segments(&out);
    assert!((2..8).contains(&done), "{encoder}: {done} segments done");
    let files = job_files(&out);
    assert!(files.contains(&"seg-00001.nut".to_string()), "{files:?}");
    assert!(files.iter().all(|f| !f.contains("partial")), "{files:?}");
    let kept = findings(&events, "resumable");
    assert_eq!(kept.len(), 1, "{encoder}: {events:#?}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}");
    };
    assert!(
        info.hint
            .as_deref()
            .is_some_and(|h| h.contains(&format!("{done} of 8 segments done"))),
        "{info:?}"
    );

    let (result, events) = run(&spec);
    let report = result.unwrap();
    assert!(report.verify.ok, "{encoder}: {report:?}");
    let resumed = findings(&events, "resumed");
    assert_eq!(resumed.len(), 1, "{encoder}: {events:#?}");
    assert!(
        resumed[0]
            .message
            .contains(&format!("{done} of 8 segments ({} of 60 frames)", done * 8)),
        "{}",
        resumed[0].message
    );
    let progress = render_progress(&events);
    assert!(
        progress.iter().all(|&d| d >= (done * 8) as u64),
        "{encoder}: the frames done before count from the start: {progress:?}"
    );
    assert_eq!(progress.last(), Some(&60), "{encoder}");
    assert!(
        !job_dir(&out).exists(),
        "{encoder}: the job folder is removed"
    );
    (
        std::fs::read(&reference).unwrap(),
        std::fs::read(&out).unwrap(),
    )
}

/// A job stopped after some of its segments, and run again, ends with the
/// same bytes as a job that was never stopped: for the deterministic
/// encoders, in every container they are written to.
#[test]
fn a_stopped_job_resumes_to_the_same_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    for (encoder, name) in [
        ("libx264", "x264.mkv"),
        ("libx264", "x264.mp4"),
        ("ffv1", "ffv1.mkv"),
    ] {
        if !common::tools().has_encoder(encoder) {
            eprintln!("skipped {encoder}: not in this FFmpeg");
            continue;
        }
        if !common::byte_exact(encoder) {
            eprintln!("skipped {encoder}: not held to the same bytes here");
            continue;
        }
        let (uninterrupted, resumed) = uninterrupted_and_resumed(dir.path(), &src, encoder, name);
        assert!(
            uninterrupted == resumed,
            "{name}: the resumed file differs from the uninterrupted one: {}",
            common::byte_difference(
                &dir.path().join(format!("reference-{name}")),
                &dir.path().join(name)
            )
        );
    }
}

/// x265 is deterministic for a given input and settings (its frame threads
/// and wavefronts do not change the output), so a resumed job matches an
/// uninterrupted one byte for byte, as with x264. Checked rather than
/// assumed: two uninterrupted runs must match first.
#[test]
fn a_stopped_x265_job_resumes_to_the_same_bytes() {
    if !common::tools().has_encoder("libx265") {
        return eprintln!("skipped: libx265 not in this FFmpeg");
    }
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut again = JobSpec::new(&src, dir.path().join("again.mkv"));
    again.encoder = Some("libx265".into());
    again.segment_frames = Some(8);
    let again = run(&again).0.unwrap();
    let (uninterrupted, resumed) =
        uninterrupted_and_resumed(dir.path(), &src, "libx265", "x265.mkv");
    assert!(
        std::fs::read(&again.output).unwrap() == uninterrupted,
        "libx265 is not deterministic here: two uninterrupted runs differ"
    );
    assert!(
        uninterrupted == resumed,
        "the resumed file differs from the uninterrupted one"
    );
}

/// Copies frames; its identity names a model, as a real processor's does.
struct Model(&'static str);

impl FrameProcessor for Model {
    fn describe(&self) -> String {
        format!("{} on some device (test)", self.0)
    }
    fn identity(&self) -> String {
        self.0.into()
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
        out.extend_from_slice(input);
        Ok(())
    }
}

/// A job run again with other settings (a quality, a model) is refused
/// while its folder holds finished segments, naming what differs, and the
/// folder is left as it was; restarting discards them and renders afresh.
#[test]
fn a_job_with_other_settings_is_refused_until_it_is_restarted() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mut spec = JobSpec::new(&src, &out);
    spec.encoder = Some("ffv1".into());
    spec.segment_frames = Some(8);
    let (result, _) = stop_after_segments(&spec, 1);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    let kept = job_files(&out);
    let done = done_segments(&out);
    assert!(done >= 1);

    let mut other_quality = spec.clone();
    other_quality.quality = Quality::Archival;
    let (result, events) = run(&other_quality);
    let err = result.unwrap_err();
    assert_eq!(err.code(), "job_mismatch", "{err}");
    let text = err.to_string();
    assert!(text.contains("quality"), "{text}");
    assert!(text.contains(&format!("{done} of 8 segments")), "{text}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}");
    };
    assert!(
        info.hint.as_deref().is_some_and(|h| h.contains("restart")),
        "{info:?}"
    );
    assert!(findings(&events, "resumable").is_empty(), "{events:#?}");
    assert_eq!(job_files(&out), kept, "the folder is untouched");
    assert!(!out.exists());

    // Another model: learnt once the processor is loaded.
    let (result, _) = run_watching(
        &spec,
        Some(Box::new(Model("another model"))),
        &mut |_, _| {},
    );
    let err = result.unwrap_err();
    assert_eq!(err.code(), "job_mismatch", "{err}");
    assert!(err.to_string().contains("model"), "{err}");
    assert_eq!(job_files(&out), kept, "the folder is untouched");

    let mut restarted = other_quality;
    restarted.restart = true;
    let (result, events) = run(&restarted);
    let report = result.unwrap();
    assert!(report.verify.ok);
    assert_eq!(findings(&events, "job_restarted").len(), 1, "{events:#?}");
    assert!(findings(&events, "resumed").is_empty(), "{events:#?}");
    assert!(!job_dir(&out).exists());
    assert_eq!(names(dir.path()), ["cfr.mp4", "out.mkv"]);
}

/// The same model, described differently (another device).
struct Elsewhere;
impl FrameProcessor for Elsewhere {
    fn describe(&self) -> String {
        "model on another device (test)".into()
    }
    fn identity(&self) -> String {
        "model".into()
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
        out.extend_from_slice(input);
        Ok(())
    }
}

/// A processor's identity, not its description, decides whether a job
/// resumes: the same model on another device continues the job.
#[test]
fn the_same_model_on_another_device_resumes() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mut spec = JobSpec::new(&src, &out);
    spec.encoder = Some("ffv1".into());
    spec.segment_frames = Some(8);
    let (result, _) = stop_processor_after_segments(&spec, Some(Box::new(Model("model"))), 1);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    assert!(done_segments(&out) >= 1);

    let (result, events) = run_watching(&spec, Some(Box::new(Elsewhere)), &mut |_, _| {});
    assert!(result.unwrap().verify.ok);
    assert_eq!(findings(&events, "resumed").len(), 1, "{events:#?}");
}

/// A job that stopped before finishing a segment kept nothing that binds
/// it: run again with other settings, it starts over without complaint,
/// reusing nothing it should not.
#[test]
fn a_job_that_finished_no_segment_is_simply_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mut spec = JobSpec::new(&src, &out);
    spec.encoder = Some("ffv1".into());
    // Stopped as the render starts: before its first frame is written, so
    // however fast the machine, no segment is finished.
    let (result, _) = run_watching(&spec, None, &mut |e, cancel| {
        if matches!(
            e,
            Event::Stage {
                stage: Stage::Render
            }
        ) {
            cancel.cancel();
        }
    });
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    assert_eq!(done_segments(&out), 0);
    assert!(job_files(&out).contains(&"timeline.json".to_string()));

    spec.quality = Quality::Archival;
    let (result, events) = run(&spec);
    assert!(result.unwrap().verify.ok);
    assert!(findings(&events, "job_mismatch").is_empty());
    // The analysis does not depend on the quality: it is reused.
    assert_eq!(findings(&events, "resumed").len(), 1, "{events:#?}");
    assert!(!stagesof(&events).contains(&Stage::Scan), "{events:#?}");
    assert!(!job_dir(&out).exists());
}

/// A join that fails (here: the output's folder became read-only) keeps
/// every finished segment; once the folder is writable again, the same job
/// only joins them, and the file matches an uninterrupted run.
#[cfg(unix)]
#[test]
fn a_failed_join_keeps_the_segments() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut reference = JobSpec::new(&src, dir.path().join("reference.mkv"));
    reference.encoder = Some("libx264".into());
    reference.segment_frames = Some(8);
    if !common::tools().has_encoder("libx264") {
        reference.encoder = Some("ffv1".into());
    }
    let reference = run(&reference).0.unwrap();

    let folder = dir.path().join("videos");
    std::fs::create_dir(&folder).unwrap();
    let out = folder.join("out.mkv");
    let mut spec = JobSpec::new(&src, &out);
    spec.encoder = Some(reference.encoder.clone());
    spec.segment_frames = Some(8);
    let read_only = |on: bool| {
        let mode = if on { 0o555 } else { 0o755 };
        std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    let (result, events) = run_watching(&spec, None, &mut |e, _| {
        if matches!(e, Event::Stage { stage: Stage::Mux }) {
            read_only(true);
        }
    });
    read_only(false);
    let err = result.unwrap_err();
    assert!(!matches!(err, EngineError::Cancelled), "{err:?}");
    assert_eq!(done_segments(&out), 8);
    let files = job_files(&out);
    assert_eq!(files.len(), 10, "{files:?}");
    assert!(files.iter().all(|f| !f.contains("partial")), "{files:?}");
    let kept = findings(&events, "resumable");
    assert_eq!(kept.len(), 1, "{events:#?}");
    assert!(
        kept[0].message.contains("Every segment"),
        "{}",
        kept[0].message
    );
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}");
    };
    assert!(
        info.hint.as_deref().is_some_and(|h| h.contains("join")),
        "{info:?}"
    );

    let (result, events) = run(&spec);
    let report = result.unwrap();
    assert!(report.verify.ok, "{report:?}");
    assert!(
        findings(&events, "resumed")[0]
            .message
            .contains("8 of 8 segments"),
        "{events:#?}"
    );
    assert!(
        render_progress(&events).iter().all(|&d| d == 60),
        "nothing is rendered again: {:?}",
        render_progress(&events)
    );
    assert!(
        std::fs::read(&out).unwrap() == std::fs::read(&reference.output).unwrap(),
        "the joined file differs from an uninterrupted run"
    );
    assert_eq!(names(&folder), ["out.mkv"]);
}

/// Every codec family, with every encoder of it this FFmpeg has
/// (VideoToolbox included), joins cleanly into every container that holds
/// it: the file decodes without a complaint, with every frame at the
/// timestamps a one-segment job writes.
#[test]
fn every_codec_joins_cleanly_into_every_container_that_holds_it() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let mut tried = Vec::new();
    for codec in [
        Codec::H264,
        Codec::Hevc,
        Codec::Av1,
        Codec::ProRes,
        Codec::Ffv1,
    ] {
        for encoder in codec.candidates() {
            if !common::tools().has_encoder(encoder) {
                continue;
            }
            for container in [Container::Matroska, Container::Mp4, Container::Mov] {
                if !container.holds_video(codec) {
                    continue;
                }
                let ext = container.extension();
                let label = format!("{encoder} in {ext}");
                let mut whole = JobSpec::new(&src, dir.path().join(format!("{encoder}-1.{ext}")));
                whole.encoder = Some((*encoder).into());
                let (one, _) = run(&whole);
                let one = match one {
                    Ok(one) => one,
                    // A hardware encoder this machine cannot open.
                    Err(e) if e.code() == "no_encoder" || e.code() == "encoder_failed" => {
                        eprintln!("skipped {label}: {e}");
                        continue;
                    }
                    Err(e) => panic!("{label}: {e}"),
                };
                let mut parts = whole.clone();
                parts.output = dir.path().join(format!("{encoder}-n.{ext}"));
                parts.segment_frames = Some(13);
                let many = run(&parts).0.unwrap_or_else(|e| panic!("{label}: {e}"));
                assert!(many.verify.ok, "{label}: {many:?}");
                assert_eq!(many.encoder, *encoder, "{label}");
                common::assert_decodes_cleanly(&many.output);
                assert_eq!(common::decode_all(&many.output).frames.len(), 60, "{label}");
                assert_eq!(
                    common::exact_times(&many.output, "v"),
                    common::exact_times(&one.output, "v"),
                    "{label}: video timestamps"
                );
                assert_eq!(
                    common::exact_times(&many.output, "a"),
                    common::exact_times(&one.output, "a"),
                    "{label}: audio timestamps"
                );
                tried.push(label);
            }
        }
    }
    eprintln!("joined: {tried:?}");
    assert!(tried.iter().any(|t| t.starts_with("ffv1")), "{tried:?}");
}

/// Read the record in `output`'s job folder, change it with `edit`, and
/// write it back.
fn edit_record(output: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    let path = job_dir(output).join("job.json");
    let mut record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    edit(&mut record);
    std::fs::write(&path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
}

/// XOR 4 KiB in the middle of `path`, leaving its size as it was.
fn damage(path: &Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let middle = bytes.len() / 2;
    let end = (middle + 4096).min(bytes.len());
    for b in &mut bytes[middle..end] {
        *b ^= 0x5A;
    }
    std::fs::write(path, &bytes).unwrap();
}

/// An x264 job of `src` into `out` in 8-frame segments (FFV1 where x264 is
/// missing or not held to the same bytes).
fn x264_job(src: &Path, out: &Path) -> JobSpec {
    let mut spec = JobSpec::new(src, out);
    spec.encoder = Some(common::byte_exact_lossy_or_ffv1().into());
    spec.segment_frames = Some(8);
    spec
}

/// A kept segment changed on the disk after it was stored, its size the
/// same (as when a file is damaged in place), is rendered again on resume,
/// and the job still ends with the bytes of an uninterrupted run.
#[test]
fn a_kept_segment_that_changed_is_rendered_again() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let reference = run(&x264_job(&src, &dir.path().join("reference.mkv")))
        .0
        .unwrap();
    let out = dir.path().join("out.mkv");
    let spec = x264_job(&src, &out);
    let (result, _) = stop_after_segments(&spec, 2);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    let segment = job_dir(&out).join("seg-00001.nut");
    let size = std::fs::metadata(&segment).unwrap().len();
    damage(&segment);
    assert_eq!(std::fs::metadata(&segment).unwrap().len(), size);

    let (result, events) = run(&spec);
    let report = result.unwrap();
    assert!(report.verify.ok, "{report:?}");
    let redone = findings(&events, "segment_redone");
    assert_eq!(redone.len(), 1, "{events:#?}");
    assert!(redone[0].message.contains("seg-00001.nut"), "{redone:?}");
    assert!(
        std::fs::read(&out).unwrap() == std::fs::read(&reference.output).unwrap(),
        "the resumed file differs from an uninterrupted run: {}",
        common::byte_difference(&reference.output, &out)
    );
    assert!(!job_dir(&out).exists());
}

/// A segment damaged so that nothing on the disk shows it (its size and
/// time as they were, like a failing drive) is joined, and the output fails
/// its check. The segments are not thrown away with it: each is decoded,
/// the damaged one is marked to be rendered again, and the same job run
/// again replaces the output that failed with the file an uninterrupted
/// run makes.
#[test]
fn a_failed_check_keeps_the_segments_and_finds_the_damaged_one() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let reference = run(&x264_job(&src, &dir.path().join("reference.mkv")))
        .0
        .unwrap();
    let out = dir.path().join("out.mkv");
    let spec = x264_job(&src, &out);
    let (result, _) = stop_after_segments(&spec, 3);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    let segment = job_dir(&out).join("seg-00001.nut");
    let modified = std::fs::metadata(&segment).unwrap().modified().unwrap();
    damage(&segment);
    std::fs::File::options()
        .write(true)
        .open(&segment)
        .unwrap()
        .set_modified(modified)
        .unwrap();

    let (result, events) = run(&spec);
    let Err(EngineError::VerifyFailed(report)) = result else {
        panic!("{result:?}");
    };
    assert!(!report.verify.ok);
    assert!(out.exists(), "the output that failed is kept");
    let kept = findings(&events, "resumable");
    assert_eq!(kept.len(), 1, "{events:#?}");
    assert!(kept[0].message.contains("1 of the 8 segments"), "{kept:?}");
    let Some(Event::Failed(info)) = events.last() else {
        panic!("{events:#?}");
    };
    assert!(
        info.hint
            .as_deref()
            .is_some_and(|h| h.contains("Run the same job again")),
        "{info:?}"
    );
    assert_eq!(done_segments(&out), 7);

    // The same job again: no overwrite needed for its own failed output.
    let (result, events) = run(&spec);
    let report = result.unwrap();
    assert!(report.verify.ok, "{report:?}");
    assert!(
        findings(&events, "resumed")[0]
            .message
            .contains("7 of 8 segments"),
        "{events:#?}"
    );
    assert!(
        std::fs::read(&out).unwrap() == std::fs::read(&reference.output).unwrap(),
        "the resumed file differs from an uninterrupted run: {}",
        common::byte_difference(&reference.output, &out)
    );
    assert!(!job_dir(&out).exists());

    // Any other file at the output is still never replaced.
    let (result, _) = run(&spec);
    assert_eq!(result.unwrap_err().code(), "output_exists");
}

/// The Kinolift and FFmpeg versions are not part of what a job is: a job
/// stopped before FFmpeg was updated resumes with the new one, says that
/// its segments were made with another, and keeps them.
#[test]
fn a_job_resumes_after_an_ffmpeg_update() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let spec = x264_job(&src, &out);
    let (result, _) = stop_after_segments(&spec, 2);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    let done = done_segments(&out);
    edit_record(&out, |r| {
        r["ffmpeg_version"] = "6.0.1".into();
        for s in r["segments"].as_array_mut().unwrap() {
            if s["done"] == true {
                s["ffmpeg"] = "6.0.1".into();
            }
        }
    });

    let (result, events) = run(&spec);
    let report = result.unwrap();
    assert!(report.verify.ok, "{report:?}");
    let changed = findings(&events, "job_tools_changed");
    assert_eq!(changed.len(), 1, "{events:#?}");
    assert!(changed[0].message.contains("6.0.1"), "{changed:?}");
    assert!(
        findings(&events, "resumed")[0]
            .message
            .contains(&format!("{done} of 8 segments")),
        "{events:#?}"
    );
}

/// A job a Kinolift that renders differently started, or a newer one, is
/// not mixed with this one's segments: each is refused with a code of its
/// own, and the folder left as it was.
#[test]
fn jobs_of_other_kinolift_versions_are_refused_with_their_own_codes() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let spec = x264_job(&src, &out);
    let (result, _) = stop_after_segments(&spec, 1);
    assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
    let kept = job_files(&out);

    edit_record(&out, |r| {
        r["identity"]["pipeline"] = 0.into();
        r["kinolift_version"] = "0.0.9".into();
    });
    let (result, events) = run(&spec);
    let err = result.unwrap_err();
    assert_eq!(err.code(), "job_version_changed", "{err}");
    assert!(err.to_string().contains("0.0.9"), "{err}");
    assert!(findings(&events, "resumable").is_empty(), "{events:#?}");
    assert_eq!(job_files(&out), kept);

    edit_record(&out, |r| r["format"] = 99.into());
    let err = run(&spec).0.unwrap_err();
    assert_eq!(err.code(), "job_newer", "{err}");
    assert_eq!(job_files(&out), kept);

    let mut restarted = spec;
    restarted.restart = true;
    assert!(run(&restarted).0.unwrap().verify.ok);
}

/// A job killed during its check leaves its output in place and its
/// folder behind, recorded as finished. A later run that replaces the
/// output, with other settings, starts afresh instead of calling the
/// finished job unfinished.
#[test]
fn a_finished_jobs_folder_does_not_hold_up_a_new_job() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let spec = x264_job(&src, &out);
    // A finished job whose folder was left: its output in place, and the
    // record saying so, as a kill during the check leaves them.
    let (result, _) = run_watching(&spec, None, &mut |e, _| {
        if matches!(
            e,
            Event::Stage {
                stage: Stage::Verify
            }
        ) {
            let folder = job_dir(&spec.output);
            let copy = folder.with_file_name("left");
            std::fs::create_dir_all(&copy).unwrap();
            for name in names(&folder) {
                std::fs::copy(folder.join(&name), copy.join(&name)).unwrap();
            }
        }
    });
    assert!(result.unwrap().verify.ok);
    let folder = job_dir(&out);
    std::fs::rename(folder.with_file_name("left"), &folder).unwrap();
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("job.json")).unwrap()).unwrap();
    assert!(record["muxed"].is_object(), "{record:#}");

    let mut other = spec;
    other.overwrite = true;
    other.quality = Quality::Archival;
    let (result, events) = run(&other);
    assert!(result.unwrap().verify.ok);
    assert!(findings(&events, "resumed").is_empty(), "{events:#?}");
    assert!(!job_dir(&out).exists());
}

/// Passes frames through as the engine's identity does, slowly enough
/// that a job is stopped where its progress says.
struct Slow;

impl FrameProcessor for Slow {
    fn describe(&self) -> String {
        kinolift_engine::Identity.describe()
    }
    fn identity(&self) -> String {
        kinolift_engine::Identity.identity()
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
        std::thread::sleep(Duration::from_millis(15));
        out.clear();
        out.extend_from_slice(input);
        Ok(())
    }
}

/// Raw elementary streams (H.264 and MPEG-2 video without a container)
/// have no timestamps to seek by: a decoder asked to start at a later frame
/// of one finds it by guessing. A job of one, stopped halfway and run
/// again, still renders exactly the frames a job that was never stopped
/// renders, and ends with its bytes.
#[test]
fn a_stopped_job_of_a_raw_stream_resumes_to_the_same_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let encoder = common::byte_exact_lossy_or_ffv1();
    for (name, codec) in [("raw.h264", "libx264"), ("dvd.m2v", "mpeg2video")] {
        if !common::tools().has_encoder(codec) {
            eprintln!("skipped {name}: no {codec} in this FFmpeg");
            continue;
        }
        let src = dir.path().join(name);
        common::ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=30:duration=10",
            "-c:v",
            codec,
            "-pix_fmt",
            "yuv420p",
            "-g",
            "15",
            src.to_str().unwrap(),
        ]);
        let job = |out: &str| {
            let mut spec = JobSpec::new(&src, dir.path().join(out));
            spec.encoder = Some(encoder.into());
            spec.segment_frames = Some(30);
            spec
        };
        let reference = job(&format!("reference-{name}.mkv"));
        run(&reference).0.unwrap();
        let spec = job(&format!("{name}.mkv"));
        // Stopped past the middle, with the first five segments stored:
        // the run again starts its decoder at a later frame of the stream.
        // Frames 0 to 149 have been handed to their segments' encoders
        // once frame 160 is done, but a thread of its own finishes and
        // checks those segments, behind the render on a slow machine; the
        // stop waits for it (the render waits meanwhile).
        let output = spec.output.clone();
        let (result, _) = run_watching(&spec, Some(Box::new(Slow)), &mut |e, cancel| {
            if let Event::Progress(p) = e
                && p.stage == Stage::Render
                && p.done >= 160
                && !cancel.is_cancelled()
            {
                wait_for_segments(&output, 5);
                cancel.cancel();
            }
        });
        assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
        let done = done_segments(&spec.output);
        assert!((5..10).contains(&done), "{name}: {done} segments done");
        let (result, events) = run(&spec);
        let report = result.unwrap_or_else(|e| panic!("{name}: {e}: {events:#?}"));
        assert!(report.verify.ok, "{name}: {report:?}");
        assert_eq!(findings(&events, "resumed").len(), 1, "{name}");
        assert!(
            std::fs::read(&spec.output).unwrap() == std::fs::read(&reference.output).unwrap(),
            "{name}: the resumed file differs from the uninterrupted one"
        );
    }
}
