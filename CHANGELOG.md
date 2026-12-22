# Changelog

All notable changes to Kinolift are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is 0.x,
any release may change the command line, the JSON output and the library APIs.

## [Unreleased]

## [0.1.0] - 2026-12-20

The first public release: a pre-release of the command-line program and its fast tier.

### Added

- `kinolift run`: restores and upscales one video with a Real-ESRGAN-class model, writes an MKV,
  MP4 or MOV file and verifies it against the source. Options for the model (`--model`), the codec
  (`--codec`: HEVC, H.264, AV1, ProRes, FFV1), a specific FFmpeg encoder (`--encoder`), the quality
  (`--quality archival|high|compact`), the video stream (`--video-stream`), deinterlacing
  (`--no-deinterlace`), the device (`--device auto|gpu|gpu:N|cpu`), tiles (`--tile`,
  `--concurrency`), precision (`--precision`) and overwriting (`--overwrite`).
- Model aliases `general` (the default), `anime`, `general-hq` and `anime-hq`; `--scale 1` to `4`
  and `--to 1080p|4k|WxH` for the output size, reached by the model variant with the smallest
  native scale that suffices and an antialiased Lanczos resampler; `--denoise 0..1` for the
  general model; `--model none` to re-encode without a model. Without options, a job runs the
  `general` model at ×2 and stays within 4K.
- Resumable jobs: a job renders in segments of about ten seconds and continues from the last
  finished segment when the same command runs again, after Ctrl-C, a crash, `kill -9` or a reboot,
  with the same result as an uninterrupted run (the same bytes with `libx264`, `libx265` and FFV1;
  `libx264` on Windows excepted, see below). Another device or tile size may finish it. A job whose
  settings changed stops with `job_mismatch`; `--restart` starts over. A failed check keeps the
  segments, and the next run renders only the damaged ones again.
- `kinolift preview`: restores one frame, writes it as a PNG (side by side or split with the
  source) with the same model and size options as `run`, and estimates the time for the whole
  video.
- `kinolift mcp`: an MCP server over stdio with the tools `system_info`, `list_models`,
  `probe_media`, `preview_frame`, `start_job`, `get_job`, `wait_job`, `cancel_job` and
  `list_jobs`, and an Agent Skill in `skills/kinolift/SKILL.md`.
- `kinolift probe`: streams, frame rate (variable frame rate included), interlacing, colour (tagged
  or inferred), HDR10, HLG and Dolby Vision, rotation, pixel aspect ratio, and findings about what
  the job will do.
- `kinolift doctor`: the FFmpeg build and the encoders that work with it, the machine, the Vulkan
  driver, every device that can run models, and the models; `--json`, and `--redact` for sharing
  in bug reports.
- `kinolift models`: the models Kinolift finds, where it looked, and models hidden by another of
  the same name.
- `--json` on every command: `run` prints its events as NDJSON (`hello`, `stage`, `source`,
  `finding`, `plan`, `progress`, then `done` or `failed`), protocol version 1.
- The fast tier: seven Real-ESRGAN models on ncnn 20261020 (statically linked, with four Kinolift
  patches), on any Vulkan GPU (Apple GPUs through the bundled MoltenVK 1.4.2) or the CPU. Frames are
  cut into tiles that see their real neighbourhood, blended with raised-cosine weights in fp32, and
  give the same bytes for the same settings. Tiles shrink and the frame is redone when the GPU runs
  out of memory; a lost device is recreated once.
- A GPU is opened in a separate process before a job uses it, so a Vulkan driver that crashes
  while opening the device cannot take the job down: `--device auto` then runs on the CPU and says
  why, and `--device gpu` or `gpu:N` fails with `gpu_unusable`.
- Fidelity: frames travel between FFmpeg and Kinolift as 16-bit RGB over NUT with their source
  timestamps, so variable frame rate, offset starts and audio sync survive. Deinterlacing with
  `bwdif` (field rate), inverse telecine for 3:2 pulldown, rotation applied, pixel aspect ratio kept,
  explicit colour matrices and full colour tags, HDR10 mastering and light-level metadata kept with
  `libx265` and `libsvtav1`. Audio, subtitles, chapters, attachments and metadata are copied, or
  converted when the output container cannot hold them.
- Verification of every output: frame count, every frame's timestamp (within half a frame), video
  and audio duration, audio sync, a clean decode, picture size, pixel aspect ratio and colour tags.
  A failed check keeps the file and exits with code 3.
- Safety for your files: the input is never written, an existing output is replaced only with
  `--overwrite` and only by a complete file, a job holds a lock on its output, and a finished
  output that cannot be put in place is kept under another name (`output_kept`). Ctrl-C, `SIGTERM`
  and `SIGHUP` stop a job within a fraction of a second; a second signal quits at once.
- Errors with stable snake_case codes and advice that names the option to change; exit codes 0, 1,
  2, 3 and 130.
- Release archives for macOS (Apple silicon and Intel), Windows x64 and Linux (x86_64 and arm64)
  with the models, MoltenVK (macOS), the Visual C++ runtime (Windows) and every licence, with
  `SHA256SUMS` and a build-provenance attestation. Build scripts for development
  (`tools/bootstrap.sh`, `tools/bootstrap.ps1`) and for release archives.

### Known issues

- Tested on real hardware only on an Apple M3 Ultra with MoltenVK. NVIDIA, AMD and Intel GPUs on
  Windows and Linux use the same Vulkan path, which CI tests on Mesa's lavapipe without a GPU;
  nobody has run this release on such a GPU yet. The Intel macOS build was run only under Rosetta
  2. Reports are welcome.
- Tile sizes are planned from a memory model calibrated on MoltenVK. On discrete GPUs the first
  frames may run out of memory and be redone with smaller tiles (the `tiles_shrank_memory` notice
  says so), or tiles may be smaller than they could be.
- Recovery from running out of GPU memory relies on the driver reporting the failed allocation.
  Where the system pages GPU memory (Windows) or the GPU shares the computer's memory (Apple
  silicon), running short may show up as slowness instead. Recovery from a lost device has been
  tested only with injected faults, not with a real driver reset.
- The macOS builds are not signed or notarized: remove the quarantine attribute once after
  unpacking (see the README).
- FFmpeg is not included: FFmpeg 7.1 or newer must be installed. Ubuntu 24.04, Debian 12 and older
  distributions ship older versions.
- Only `libx265` and `libsvtav1` write HDR10 mastering and light-level metadata; hardware encoders
  such as `hevc_videotoolbox` cannot. When another encoder is used for an HDR10 source, Kinolift
  warns (`hdr_metadata_dropped`). The automatic choice prefers an encoder that keeps it.
- Dolby Vision metadata is dropped (the base layer is restored); Dolby Vision without a base layer
  that plays without Dolby Vision processing (profile 5) is refused (`dolby_vision_no_base_layer`).
- Inverse telecine assumes a steady 3:2 cadence. Hybrid material (film with video sections, or
  cadence breaks at edits) may be deinterlaced instead of matched, or lose frames in its video
  sections.
- A source whose picture size or format changes partway is refused (`stream_format_changes`). This
  includes some broadcast recordings that change only their colour tags between programmes.
- A resumed job ends with the same bytes as an uninterrupted one only with deterministic software
  encoders (checked for `libx264`, `libx265` and FFV1). On Windows, two `libx264` encodes of the
  same frames have been seen to differ in Kinolift's tests, for a reason not yet found, so there a
  resumed `libx264` job is a cleanly joined file whose resumed part may differ slightly from an
  uninterrupted run. With a hardware encoder such as
  `hevc_videotoolbox` it is a cleanly joined file with the same frames at the same times, not the
  same bytes.
- A stopped job keeps its finished segments in a hidden folder next to the output,
  `.<output name>.kinolift`, until it is resumed or restarted. For a long job, or with ProRes or
  FFV1, that can be many gigabytes; delete the folder to discard the work. Joining the segments at
  the end needs about twice the output's size in free space for a moment (`disk_space_low` warns).
- The default ×2 runs the general model at its own ×4 and resamples the result on the CPU, so it
  takes about as long on the GPU as `--scale 4`.
- `kinolift preview`'s estimate counts the model's time per frame and the analysis, not encoding
  or verification: with a slow software encoder (AV1, or `libx265` at 4K and above) the job takes
  longer. For a source with a variable frame rate it is an upper bound.
- The MCP server's preview images are 8-bit PNGs; for an HDR source they are not tone-mapped and
  can look flat (the full-size 16-bit PNGs it also writes keep the colour tags). The server has been
  run on macOS only; on Windows its handling of the standard streams is built and type-checked but
  not yet run.
- The quality tier (diffusion restoration) is not part of this release; `kinolift doctor` lists it
  as planned.

[Unreleased]: https://github.com/ekinarca/kinolift/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ekinarca/kinolift/releases/tag/v0.1.0
