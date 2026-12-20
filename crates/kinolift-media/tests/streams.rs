//! Audio from discs, camcorders and old QuickTime files reaches every
//! output container as a track players decode, with its channels and
//! sample rate, or is dropped with a reason before rendering starts.

mod common;

use common::{Decoded, assert_decodes_cleanly, decode_all, encode_all, encode_job, encoder};
use kinolift_media::encode::{
    AudioPlan, Container, Quality, StreamPlan, VideoEncoder, plan_streams, plan_streams_checked,
};
use std::path::{Path, PathBuf};

fn x264() -> Option<VideoEncoder> {
    let e = encoder("libx264", Quality::High);
    if e.is_none() {
        eprintln!("skipped: libx264 not in this FFmpeg");
    }
    e
}

/// A one-second source: MPEG-2 video and the given audio, written by
/// `muxer`. `audio` holds the lavfi source and codec arguments of each
/// audio stream.
fn source(dir: &Path, name: &str, muxer: &[&str], audio: &[(&str, &[&str])]) -> PathBuf {
    let out = common::fixture(dir, name);
    let mut args: Vec<&str> = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=1",
    ];
    for (input, _) in audio {
        args.extend(["-f", "lavfi", "-i", input]);
    }
    args.extend(["-map", "0:v"]);
    let maps: Vec<String> = (1..=audio.len()).map(|i| format!("{i}:a")).collect();
    for m in &maps {
        args.extend(["-map", m.as_str()]);
    }
    args.extend(["-c:v", "mpeg2video", "-q:v", "4"]);
    let selectors: Vec<String> = (0..audio.len()).map(|i| format!("-c:a:{i}")).collect();
    for (i, (_, codec_args)) in audio.iter().enumerate() {
        args.extend([selectors[i].as_str(), codec_args[0]]);
        args.extend(&codec_args[1..]);
    }
    args.extend(muxer);
    args.push(out.to_str().unwrap());
    common::ffmpeg(&args);
    out
}

/// What players will find: codec, sample rate and channels of every audio
/// stream of `path`.
fn audio_streams(path: &Path) -> Vec<(String, u32, u32)> {
    let text = common::ffprobe(&[
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_name,channels,sample_rate",
        "-of",
        "default",
        path.to_str().unwrap(),
    ]);
    let mut out = Vec::new();
    let mut current = (String::new(), 0, 0);
    for line in text.lines().map(str::trim) {
        match line.split_once('=') {
            Some(("codec_name", v)) => current.0 = v.to_string(),
            Some(("sample_rate", v)) => current.1 = v.parse().unwrap(),
            Some(("channels", v)) => current.2 = v.parse().unwrap(),
            _ if line == "[/STREAM]" => out.push(std::mem::take(&mut current)),
            _ => {}
        }
    }
    out
}

fn codecs(plan: &StreamPlan) -> Vec<String> {
    plan.audio
        .iter()
        .map(|a| match a {
            AudioPlan::Copy { .. } => "copy".to_string(),
            AudioPlan::Encode { codec, .. } => codec.clone(),
        })
        .collect()
}

/// Encode `d` into `out` with the checked stream plan and return the plan.
fn encode_checked(d: &Decoded, out: &Path, enc: &VideoEncoder, work: &Path) -> StreamPlan {
    let container = Container::from_path(out).unwrap();
    let mut job = encode_job(d, out, enc);
    job.streams = plan_streams_checked(common::tools(), &d.card, container, work, None).unwrap();
    encode_all(d, &job);
    job.streams
}

/// Blu-ray and AVCHD LPCM, DVD LPCM, big-endian float PCM and QuickTime
/// IMA ADPCM: every container gets a track FFmpeg (and so players) can
/// decode, with the source's channels and sample rate. Lossless stays
/// lossless (FLAC in MP4), except float PCM in MP4, which has no format
/// for it and gets AAC, as does the lossy ADPCM.
#[test]
fn disc_and_camera_audio_reaches_every_container_playable() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let sine = |rate: u32| format!("sine=frequency=440:duration=1:sample_rate={rate}");
    let (s48, s44) = (sine(48_000), sine(44_100));
    let sources = [
        (
            source(
                dir.path(),
                "avchd.m2ts",
                &["-f", "mpegts", "-mpegts_m2ts_mode", "1"],
                &[(&s48, &["pcm_bluray", "-ac", "6", "-sample_fmt", "s32"])],
            ),
            [["flac"], ["flac"], ["pcm_s24le"]].map(|c| c.map(String::from).to_vec()),
        ),
        (
            source(
                dir.path(),
                "dvd.vob",
                &["-f", "vob"],
                &[(&s48, &["pcm_dvd", "-ac", "2"])],
            ),
            [["flac"], ["flac"], ["pcm_s24le"]].map(|c| c.map(String::from).to_vec()),
        ),
        (
            source(
                dir.path(),
                "camera.mov",
                &["-f", "mov"],
                &[
                    (&s48, &["pcm_f32be", "-ac", "2"]),
                    (&s44, &["adpcm_ima_qt", "-ac", "1"]),
                ],
            ),
            [
                vec!["pcm_f32le".to_string(), "flac".to_string()],
                vec!["aac".to_string(), "aac".to_string()],
                vec!["copy".to_string(), "aac".to_string()],
            ],
        ),
    ];
    for (src, expected) in &sources {
        let d = decode_all(src);
        let want: Vec<(u32, u32)> = d
            .card
            .audio
            .iter()
            .map(|a| (a.channels.unwrap(), a.sample_rate.unwrap()))
            .collect();
        for (ext, plan_codecs) in ["mkv", "mp4", "mov"].iter().zip(expected) {
            let label = format!("{} to {ext}", src.file_name().unwrap().to_string_lossy());
            let out = dir
                .path()
                .join(format!("out-{label}.{ext}").replace(' ', "-"));
            let plan = encode_checked(&d, &out, &enc, dir.path());
            assert_eq!(&codecs(&plan), plan_codecs, "{label}: {plan:?}");
            assert!(plan.dropped.is_empty(), "{label}: {plan:?}");
            let got = audio_streams(&out);
            assert_eq!(got.len(), want.len(), "{label}: {got:?}");
            for ((codec, rate, channels), (want_channels, want_rate)) in got.iter().zip(&want) {
                assert!(
                    !codec.is_empty() && codec != "unknown",
                    "{label}: unplayable {codec}"
                );
                assert_eq!(
                    (*channels, *rate),
                    (*want_channels, *want_rate),
                    "{label}: {codec}"
                );
            }
            assert_decodes_cleanly(&out);
        }
    }
}

/// Lossless audio in MP4 becomes FLAC, which keeps 24-bit 192 kHz PCM as
/// it is (AAC would silently resample it to 96 kHz, and lose it). Ten
/// channels fit no format MP4 players read (AAC and FLAC refuse them, ALAC
/// would silently downmix to 5.1), so MP4 drops the stream with a reason
/// that says what keeps it, while MKV and MOV keep it as it is.
#[test]
fn mp4_keeps_lossless_audio_lossless_or_says_why_not() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let hi_res = source(
        dir.path(),
        "hires.mkv",
        &["-f", "matroska"],
        &[(
            "sine=frequency=440:duration=1:sample_rate=192000",
            &["pcm_s24le", "-ac", "2"],
        )],
    );
    let d = decode_all(&hi_res);
    let unchecked = plan_streams(&d.card, Container::Mp4);
    assert_eq!(codecs(&unchecked), ["flac"]);
    let out = dir.path().join("hires.mp4");
    let plan = encode_checked(&d, &out, &enc, dir.path());
    assert_eq!(codecs(&plan), ["flac"], "{plan:?}");
    assert_eq!(
        audio_streams(&out),
        [("flac".to_string(), 192_000, 2)],
        "the sample rate is kept"
    );
    let bits = common::ffprobe(&[
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=bits_per_raw_sample",
        "-of",
        "csv=p=0",
        out.to_str().unwrap(),
    ]);
    assert_eq!(bits.trim(), "24", "the bit depth is kept");
    assert_decodes_cleanly(&out);

    let ten = source(
        dir.path(),
        "ten.mkv",
        &["-f", "matroska"],
        &[(
            "aevalsrc=sin(440*2*PI*t)|0|0|0|0|0|0|0|0|0:s=48000:d=1",
            &["pcm_s16le"],
        )],
    );
    let d = decode_all(&ten);
    assert_eq!(d.card.audio[0].channels, Some(10));
    let out = dir.path().join("ten.mp4");
    let plan = encode_checked(&d, &out, &enc, dir.path());
    assert!(plan.audio.is_empty(), "{plan:?}");
    let reason = &plan.dropped[0].reason;
    assert!(
        reason.contains("10 channels") && reason.contains("choose MKV or MOV"),
        "{reason}"
    );
    assert!(audio_streams(&out).is_empty());
    assert_decodes_cleanly(&out);
    for ext in ["mkv", "mov"] {
        let out = dir.path().join(format!("ten-out.{ext}"));
        let plan = encode_checked(&d, &out, &enc, dir.path());
        assert_eq!(codecs(&plan), ["copy"], "{ext}: {plan:?}");
        assert_eq!(
            audio_streams(&out),
            [("pcm_s16le".to_string(), 48_000, 10)],
            "{ext}"
        );
        assert_decodes_cleanly(&out);
    }
}

/// MPEG-TS audio whose first packet comes after the stretch FFmpeg reads
/// when it opens the file: FFmpeg knows neither its channels nor its
/// sample rate then, so no muxer writes the header of a copy of it (a
/// trial that seeks to its first packets would wrongly pass one). It is
/// converted instead, in every container, reaches the output whole, and
/// the encoder says why; AAC gets the rate for the channels the stream
/// check found.
#[test]
fn audio_ffmpeg_cannot_see_at_open_is_converted() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = common::fixture(dir.path(), "late.ts");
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
    let d = decode_all(&src);
    let a = &d.card.audio[0];
    assert_eq!(
        (a.channels, a.sample_rate),
        (None, None),
        "the probe must report what it did not find out as unknown (if it found the late \
         stream's channels, the encoder must open the source as widely to copy it): {a:?}"
    );
    for (ext, codec) in [("mkv", "flac"), ("mp4", "aac"), ("mov", "aac")] {
        let out = dir.path().join(format!("late.{ext}"));
        let container = Container::from_path(&out).unwrap();
        assert_eq!(codecs(&plan_streams(&d.card, container)), [codec], "{ext}");
        let mut job = encode_job(&d, &out, &enc);
        job.streams =
            plan_streams_checked(common::tools(), &d.card, container, dir.path(), None).unwrap();
        let plan = &job.streams;
        assert_eq!(codecs(plan), [codec], "{ext}: {plan:?}");
        if codec == "aac" {
            assert!(
                matches!(&plan.audio[0], AudioPlan::Encode { bitrate: Some(b), .. } if b == "256k"),
                "{ext}: {plan:?}"
            );
        }
        let notes = encode_all(&d, &job);
        assert!(
            notes.iter().any(|n| n.code == "audio_not_copied"
                && n.message.contains(&codec.to_uppercase())
                && n.message.contains("starts late")),
            "{ext}: {notes:?}"
        );
        assert_eq!(
            audio_streams(&out),
            [(codec.to_string(), 48_000, 2)],
            "{ext}"
        );
        assert_decodes_cleanly(&out);
    }
}

/// Floating-point PCM in MP4 becomes AAC, and the encoder says so.
#[test]
fn float_pcm_made_aac_in_mp4_is_noted() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = source(
        dir.path(),
        "float.mov",
        &["-f", "mov"],
        &[(
            "sine=frequency=440:duration=1:sample_rate=48000",
            &["pcm_f32le", "-ac", "2"],
        )],
    );
    let d = decode_all(&src);
    let out = dir.path().join("float.mp4");
    let job = encode_job(&d, &out, &enc);
    assert_eq!(codecs(&job.streams), ["aac"]);
    let notes = encode_all(&d, &job);
    let note = notes.iter().find(|n| n.code == "audio_made_lossy");
    assert!(
        note.is_some_and(|n| n.message.contains("MP4") && n.message.contains("MKV or MOV")),
        "{notes:?}"
    );
}

/// The check does not leave files in the work folder, and refuses a work
/// folder it cannot write to instead of dropping every stream.
#[test]
fn the_stream_check_cleans_up_and_needs_a_work_folder() {
    let dir = tempfile::tempdir().unwrap();
    let src = source(
        dir.path(),
        "dvd.vob",
        &["-f", "vob"],
        &[(
            "sine=frequency=440:duration=1:sample_rate=48000",
            &["pcm_dvd", "-ac", "2"],
        )],
    );
    let card = kinolift_media::probe(common::tools(), &src).unwrap();
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let plan =
        plan_streams_checked(common::tools(), &card, Container::Matroska, &work, None).unwrap();
    assert_eq!(codecs(&plan), ["flac"]);
    assert_eq!(std::fs::read_dir(&work).unwrap().count(), 0);
    let missing = dir.path().join("missing");
    let err = plan_streams_checked(common::tools(), &card, Container::Matroska, &missing, None)
        .unwrap_err();
    assert_eq!(err.code(), "io_error", "{err}");
}

/// The subtitles every late source carries: a cue at 10 s and one at 11 s.
fn late_cues(dir: &Path) -> PathBuf {
    let srt = dir.join("late.srt");
    std::fs::write(
        &srt,
        "1\n00:00:10,000 --> 00:00:10,800\nFirst cue, ten seconds in.\n\n\
         2\n00:00:11,000 --> 00:00:11,800\nSecond cue.\n",
    )
    .unwrap();
    srt
}

/// 12 s of video whose audio starts 3 s in and whose subtitles start 10 s
/// in: PCM, AC-3 and (when this FFmpeg has libopus) Opus audio with SRT
/// and ASS subtitles in Matroska, or AAC audio with `mov_text` subtitles
/// in MP4.
fn late_source(dir: &Path, ext: &str) -> PathBuf {
    let out = common::fixture(dir, &format!("late.{ext}"));
    let cues = late_cues(dir);
    let mut args: Vec<&str> = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x96:rate=25:duration=12",
        "-itsoffset",
        "3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=9:sample_rate=48000",
        "-i",
        cues.to_str().unwrap(),
        "-map",
        "0:v",
        "-c:v",
        "mpeg2video",
        "-q:v",
        "4",
    ];
    if ext == "mkv" {
        args.extend(["-map", "1:a", "-map", "1:a", "-map", "2:s", "-map", "2:s"]);
        args.extend(["-c:a:0", "pcm_s16le", "-c:a:1", "ac3"]);
        args.extend(["-c:s:0", "srt", "-c:s:1", "ass"]);
        if common::tools().has_encoder("libopus") {
            args.extend(["-map", "1:a", "-c:a:2", "libopus"]);
        }
    } else {
        args.extend([
            "-map", "1:a", "-map", "2:s", "-c:a", "aac", "-c:s", "mov_text",
        ]);
    }
    args.push(out.to_str().unwrap());
    common::ffmpeg(&args);
    out
}

/// Codecs of the subtitle streams of `path`.
fn subtitle_codecs(path: &Path) -> Vec<String> {
    common::ffprobe(&[
        "-select_streams",
        "s",
        "-show_entries",
        "stream=codec_name",
        "-of",
        "csv=p=0",
        path.to_str().unwrap(),
    ])
    .lines()
    .map(|l| l.trim().to_string())
    .filter(|l| !l.is_empty())
    .collect()
}

/// Audio that starts 3 s in and subtitles whose first cue comes 10 s in
/// give a trial of the first half second nothing to write. Matroska then
/// writes a file that cannot be read back, and MP4 and MOV leave the
/// empty track out: the check must still find them carried as planned,
/// and the encode must carry them.
#[test]
fn streams_that_start_late_are_checked_with_their_first_packets() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    for src in [
        late_source(dir.path(), "mkv"),
        late_source(dir.path(), "mp4"),
    ] {
        let d = decode_all(&src);
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        assert!(!d.card.subtitles.is_empty(), "{name}");
        for container in [Container::Matroska, Container::Mp4, Container::Mov] {
            let label = format!("{name} to {container:?}");
            let unchecked = plan_streams(&d.card, container);
            let work = tempfile::tempdir().unwrap();
            let checked =
                plan_streams_checked(common::tools(), &d.card, container, work.path(), None)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(checked.audio, unchecked.audio, "{label}: {checked:?}");
            assert_eq!(checked.subtitles, unchecked.subtitles, "{label}");
            assert_eq!(checked.dropped, unchecked.dropped, "{label}");
            assert_eq!(checked.audio.len(), d.card.audio.len(), "{label}");
            assert_eq!(checked.subtitles.len(), d.card.subtitles.len(), "{label}");
            let out = dir
                .path()
                .join(format!("out-{name}.{}", container.extension()));
            let mut job = encode_job(&d, &out, &enc);
            job.streams = checked;
            encode_all(&d, &job);
            assert_eq!(audio_streams(&out).len(), d.card.audio.len(), "{label}");
            assert_eq!(
                subtitle_codecs(&out).len(),
                d.card.subtitles.len(),
                "{label}"
            );
            assert_decodes_cleanly(&out);
        }
    }
}

/// A subtitle track without a single cue (the film was cut before its
/// first one) holds nothing to carry: Matroska would keep an empty track and
/// MP4 leave it out, so it is left out everywhere, marked as empty, and the
/// encode runs without it.
#[test]
fn an_empty_subtitle_track_is_left_out_as_empty() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = common::fixture(dir.path(), "cut.mkv");
    let cues = late_cues(dir.path());
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x96:rate=25:duration=4",
        "-i",
        cues.to_str().unwrap(),
        "-map",
        "0:v",
        "-map",
        "1:s",
        "-c:v",
        "mpeg2video",
        "-c:s",
        "srt",
        "-t",
        "4",
        src.to_str().unwrap(),
    ]);
    let d = decode_all(&src);
    assert_eq!(d.card.subtitles.len(), 1);
    for container in [Container::Matroska, Container::Mp4] {
        let work = tempfile::tempdir().unwrap();
        let checked =
            plan_streams_checked(common::tools(), &d.card, container, work.path(), None).unwrap();
        assert!(checked.subtitles.is_empty(), "{container:?}: {checked:?}");
        let index = d.card.subtitles[0].index;
        assert!(
            checked.dropped.iter().any(|x| x.index == index && x.empty),
            "{container:?}: {checked:?}"
        );
        let out = dir
            .path()
            .join(format!("cut-out.{}", container.extension()));
        let mut job = encode_job(&d, &out, &enc);
        job.streams = checked;
        encode_all(&d, &job);
        assert_decodes_cleanly(&out);
    }
}

/// An FFmpeg that hangs in every stream trial (as on a stalled source
/// drive) after creating `marker`, and is the real one otherwise.
#[cfg(unix)]
fn ffmpeg_hanging_in_trials(dir: &Path, marker: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("ffmpeg");
    let text = format!(
        "#!/bin/sh\ncase \"$*\" in\n  *kinolift-stream-check*) : > '{}'; exec sleep 60 ;;\nesac\nexec '{}' \"$@\"\n",
        marker.display(),
        common::tools().ffmpeg.display()
    );
    std::fs::write(&script, text).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

/// A stop during the stream check ends it at once, even while a trial
/// hangs: the check used to run every trial to its end (a minute each on
/// a stalled drive) before the job could stop.
#[cfg(unix)]
#[test]
fn a_stop_ends_the_stream_check_at_once() {
    use kinolift_media::{CancelToken, FfmpegTools, MediaError, probe};
    use std::time::{Duration, Instant};
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let tools_dir = dir.path().join("tools");
    std::fs::create_dir(&tools_dir).unwrap();
    let marker = dir.path().join("trial-started");
    let tools = FfmpegTools::from_paths(
        ffmpeg_hanging_in_trials(&tools_dir, &marker),
        common::tools().ffprobe.clone(),
    )
    .unwrap();
    let card = probe(&tools, &src).unwrap();
    let work = tempfile::tempdir().unwrap();

    let cancel = CancelToken::new();
    let stopper = {
        let cancel = cancel.clone();
        let marker = marker.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(30);
            while !marker.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(100));
            let at = Instant::now();
            cancel.cancel();
            at
        })
    };
    let result = plan_streams_checked(&tools, &card, Container::Mov, work.path(), Some(&cancel));
    let ended = Instant::now();
    let stop_requested = stopper.join().unwrap();
    assert!(marker.exists(), "a trial ran");
    assert!(matches!(result, Err(MediaError::Cancelled)), "{result:?}");
    let waited = ended.saturating_duration_since(stop_requested);
    assert!(
        waited < Duration::from_secs(1),
        "the check ended {waited:?} after the stop"
    );
    // The trial file is gone with the check.
    assert_eq!(std::fs::read_dir(work.path()).unwrap().count(), 0);
}
