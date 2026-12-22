# Kinolift architecture

This document describes how Kinolift 0.1.0 is built: what each crate does, what happens to a
video during a job, and the rules the code keeps. Sections 1 to 11 describe code that exists.
Plans are kept apart, in [section 12](#12-planned-not-built), so this document can be trusted as a
description of the program. Where it and the code disagree, the code is right and this document
has a bug.

## 1. Principles

- **The user's files come first.** The input is only ever read. A job writes nothing under the
  output's name until the output is complete; an existing file is replaced only on request; a
  finished output is never deleted because a later step failed.
- **Prove it, don't assume it.** Every frame's timestamp is checked as it is decoded, and every
  output is verified against the source before the job reports success.
- **Fail loudly, with advice.** Every failure has a stable code and a hint that says what to do.
  Anything Kinolift changed or gave up is reported as a finding, never silently.
- **Every GPU, one code path.** Models run on ncnn's Vulkan backend on every GPU, or on ncnn's CPU
  backend. There is no vendor-specific inference code.
- **Local only.** No network code: models ship with the program, FFmpeg is a program on the user's
  machine.
- **Deterministic.** The same input, settings and device give the same frames.

## 2. Crates

The workspace has nine crates. The `kinolift` program is AGPL-3.0-only; every library crate is
Apache-2.0, so other programs can use them.

```text
kinolift-cli ──┬── kinolift-engine ──┬── kinolift-media
 (bin kinolift)│                     └── kinolift-proto
               ├── kinolift-fast ────┬── kinolift-engine
               │                     ├── kinolift-media
               │                     ├── kinolift-ncnn ── kinolift-ncnn-sys ── ncnn (C++, static)
               │                     ├── kinolift-plan
               │                     └── kinolift-proto
               ├── kinolift-hw
               ├── kinolift-media
               ├── kinolift-ncnn
               └── kinolift-proto
```

| Crate | Licence | What it does |
|---|---|---|
| `kinolift-cli` | AGPL-3.0-only | The `kinolift` program: `probe`, `doctor`, `models`, `run`; device choice, Ctrl-C handling, terminal and NDJSON output, option-naming hints. |
| `kinolift-engine` | Apache-2.0 | One job from start to end: checks the paths, locks the output, probes, analyses, chooses the encoder, runs the render loop through a `FrameProcessor`, verifies, and reports events. Knows nothing about models or GPUs. |
| `kinolift-media` | Apache-2.0 | Everything that touches FFmpeg: finding and checking the build, probing, the analysis pass, decoding to `rgb48le` over NUT, colour, encoder choice and encoding, segments and the final mux, verification. |
| `kinolift-fast` | Apache-2.0 | The fast tier: a `FrameProcessor` that runs a Real-ESRGAN-class model on ncnn, in tiles, on a Vulkan device or the CPU; the model catalog and the Vulkan driver search. |
| `kinolift-ncnn` | Apache-2.0 | A safe wrapper around ncnn: GPU instances and devices, models with hash-checked sidecars, tile inference, weight blending (`dni`), and ncnn's log. |
| `kinolift-ncnn-sys` | Apache-2.0 | Raw bindings to a pinned, statically linked ncnn plus a small C++ shim; its build script finds or refuses the ncnn install. |
| `kinolift-plan` | Apache-2.0 | Pure planning: tile grids with context and blend weights, memory budgets and shrinking, scene-aligned temporal chunks. No I/O. |
| `kinolift-hw` | Apache-2.0 | The hardware probe (Metal and IORegistry, DXGI, sysfs, DRM and KFD, NVML, Vulkan), merged into one record per GPU, and the device recommendation (section 7). |
| `kinolift-proto` | Apache-2.0 | The event, finding and report types, and the NDJSON protocol (section 8). |

Rules that hold across crates:

- `unsafe` code is denied everywhere except the FFI modules of `kinolift-ncnn-sys`,
  `kinolift-ncnn` and `kinolift-hw`'s hardware sources.
- FFmpeg is always a child process, started with an argument list (never a shell), with its
  output read through pipes and every wait bounded by a timeout.
- The engine is generic over `FrameProcessor` (`kinolift-engine/src/processor.rs`): it hands over
  `rgb48le` frames and gets back frames of the size the processor declared. The fast tier is one
  implementation; "no model" (re-encode only) is another.

## 3. A job, step by step

`kinolift_engine::execute` runs one job. Each numbered step reports a `stage` event (the stage
names are in section 8).

1. **Check the paths** before anything is read. The output must not be the input, however the
   path is spelled (`output_is_input`); it must not exist unless `--overwrite` was given
   (`output_exists`); its folder must exist and be writable.
2. **Lock the output.** An exclusive lock on `.<name>.kinolift-lock` next to the output keeps two
   jobs from writing it at once (`output_busy`). Where the file system cannot lock, the job goes
   on and says so (`output_unlocked`). A partial file left by an earlier job is never deleted: it
   may be a finished video that could not take the output's name, so it is moved aside to
   `<stem>.kinolift-unfinished.<ext>` (`stale_partial_kept`); it is removed only when it is a
   second name of another file (`stale_partial_removed`). The job folder of a stopped job
   (section 9) is opened, or, when its job finished, cleared.
3. **Probe** (`probe`): `ffprobe` describes every stream. The probe card records the colour (tagged,
   or inferred and marked as such), HDR10 and HLG metadata, Dolby Vision, rotation, pixel aspect
   ratio, variable frame rate and interlacing flags, and refuses what cannot be converted faithfully
   (`dolby_vision_no_base_layer`, `unsupported_color_matrix`).
4. **Prepare** (`prepare`): the processor loads its model and chooses its device and tiles.
5. **Scan** (`scan`): FFmpeg's `idet` reads the interlacing. Interlaced video is deinterlaced with
   `bwdif` at field rate (`deinterlaced`); a steady 3:2 pulldown is matched back to the film frames
   with `fieldmatch`, `bwdif` and `decimate` (`inverse_telecine`); video interlaced only in parts
   has only those frames deinterlaced (`mixed_scan`). `--no-deinterlace` turns this off.
6. **Analyse** (`analyze`): one full decode through the same filters records every frame's
   timestamp (the timeline) and checks that the stream decodes, keeps its size and format, and has
   no timestamp jumps (`input_unreadable`, `stream_format_changes`, `timestamp_discontinuity`).
   A resumed job reads the stored analysis instead.
7. **Choose the encoder** (`encoder`): the first encoder in the codec's preference list that
   works with this FFmpeg build and this picture size, proved by a short trial encode (HEVC, then
   AV1, then H.264, then ProRes and FFV1 when nothing else works; `--codec` and `--encoder` narrow
   the list). Audio, subtitle and attachment streams are planned for the output container the same
   way, with trial runs. Encoders passed over are reported (`encoder_passed_over`).
8. **Plan**: a `plan` event says what will happen: model, device, sizes, encoder, deinterlacing,
   streams kept, converted and dropped.
9. **Render** (`render`, section 4): decode, process and encode on three threads.
10. **Mux** (`mux`): the finished segments are joined, without re-encoding, with the source's
    audio, subtitles, chapters, attachments and metadata into `<output>.kinolift-partial`.
11. **Place**: the complete partial file is renamed to the output's name (a file that appeared
    there meanwhile is never replaced: the video is kept under another name, `output_kept`).
    It is placed before its check so that a stop during the check, which reads the whole file,
    keeps the user's result.
12. **Verify** (`verify`, section 3.1). A failed check keeps the output for inspection (exit code
    3) and keeps the job's segments, each decoded again to find the damaged ones (section 9).

Every stage reports `progress` events with frames (or seconds) done, the total, the rate and an
estimate of the time left. Cancellation (Ctrl-C, `SIGTERM`, `SIGHUP`, a closed console on Windows)
is checked at least every tenth of a second; a stopped job removes what it had not finished, keeps
its finished work for a resume (section 9) and reports `cancelled` (exit code 130). A second signal
quits at once after removing the unfinished files every running job registered.

### 3.1 Verification

`kinolift_media::verify` checks the output against the timeline and the source:

- one video frame for every frame of the timeline, each within half a frame of its source time
  (`max_pts_error_ms` against `tolerance_ms` in the report);
- the video's duration within a frame of the source's;
- each audio stream readable, placed against the video where it was in the source (within half a
  frame), and as long as the source's;
- a full decode of the video, and of every audio stream the job encoded, without a single error
  (`decoded_frames`);
- the picture size, pixel aspect ratio and colour tags the job meant to write, and no rotation
  flag.

The cost is bounded: the output is demuxed and decoded once, and only the first and last seconds
of the source's audio are read.

A check that could not run is listed under `incomplete`, never passed silently. A failed check
lists each problem, keeps the file, and ends the job with `verify_failed` (exit code 3). If the
output cannot be put in place after it was written in full, it is kept under a visible name and
the job fails with `output_kept`, naming the file.

## 4. Frames between FFmpeg and the models

**Transport.** The decoder runs `ffmpeg ... -c:v rawvideo -pix_fmt rgb48le -f nut pipe:1`; the
encoder reads `-f nut -i pipe:0`. NUT carries each frame's exact timestamp in the stream's own time
base, so variable frame rate, offset starts and audio sync survive without a second muxing tool or
a libav binding. `kinolift-media/src/nut.rs` implements the part of NUT this needs and checks its
checksums. Each decoded frame's timestamp is compared with the timeline, so a dropped, duplicated
or reordered frame stops the job at that frame (`timeline_mismatch`).

**Pixels.** Every frame is full-range 16-bit RGB (`rgb48le`), converted by FFmpeg's `scale` filter
with an explicit matrix: the source's tags when it has them, else inferred (PQ or HLG: BT.2020;
HD, at least 1280 wide or more than 576 lines: BT.709; SD: BT.601 with PAL or NTSC primaries by
frame rate; RGB sources: sRGB). The encoder converts back with the same explicit matrix and tags the
output fully. HDR stays HDR: 10-bit output, PQ or HLG transfer, and HDR10 mastering and
light-level metadata written by `libx265` and `libsvtav1` (other encoders get the
`hdr_metadata_dropped` warning). Rotation is applied before processing; pixel aspect ratio is kept.

**Render loop** (`kinolift-engine/src/render.rs`). Three threads, joined by bounded queues two
frames deep:

```text
FFmpeg decoder ──NUT──▶ [decode] ──▶ [process] ──▶ [encode] ──NUT──▶ FFmpeg encoder
                           ▲           (model)         │
                           └──── used buffers return ───┘
```

FFmpeg keeps decoding while a frame is restored and the previous one is encoded. Used buffers
travel back upstream, so a long job allocates a handful of frames and then none. A pipelined
processor (`FrameProcessor::depth` above 1, as the fast tier is on a GPU) has several frames in
flight through `submit` and `receive`, so the GPU starts the next frame while the CPU blends and
packs the last one.

## 5. Tiles and memory (fast tier)

**Tiles** (`kinolift-plan/src/spatial.rs`, `kinolift-fast/src/tiles.rs`). A frame that does not fit
the device in one piece is cut into equal, overlapping tiles. Each tile is fed to the model with a
margin of real neighbouring pixels (the model's receptive field: 18 pixels for
`realesr-animevideov3`, 34 for `realesr-general-x4v3`, 48 and 64 for the RRDB models); mirror
padding is used only at the frame's edges. Neighbouring tiles overlap by an eighth of a tile, at
least 8 and at most 32 pixels, and are blended with raised-cosine weights that sum to exactly one,
accumulated in fp32 in a fixed tile order. Seams do not show, and the output does not depend on
timing or thread count.

**Choosing the tile** (`kinolift-fast/src/cost.rs`). The cost model reads the model's `.param` file
and counts its multiply-accumulates and the memory each tile needs per pixel, calibrated by
measurements through MoltenVK on an Apple M3 Ultra. The tile is the largest size on a ladder from
48 to 2560 pixels (a whole frame up to 2560) that meets two limits:

- **Memory.** All the tiles running at once may take half of a discrete GPU's memory, or a quarter
  of the RAM when the GPU works in the computer's memory (Apple and integrated GPUs, software
  renderers), and never more than 24 GiB.
- **Time.** No tile may take more than about 5·10¹² multiply-accumulates (one to one and a half
  seconds on an M3 Ultra), so a dispatch never runs long enough for a GPU watchdog to reset the
  device. A tile that still takes longer than 1.5 s is reported (`tiles_slow`).

A GPU runs up to three tiles at once, fewer when that many would have to be smaller than twice
the model's context; the CPU runs one tile at a time, 256 pixels (192 for the RRDB models), with
every core. This choice depends only on the hardware, never on what is free at the moment, so the
same machine, model and settings always cut frames alike. `--tile` and `--concurrency` override
it.

**Work in flight.** What is free when the job starts bounds how many frames and tiles are out at
once, which never changes the output. 1 GiB is set aside for the rest of the system, and the job
may take 85 % of what remains free, of the GPU's live budget and of RAM; on Apple GPUs no more
than 70 % of Metal's recommended working set. A frame cut into tiles holds an fp32 accumulator the
size of its output (about 1.6 GB for a 4K source at ×4). A unified-memory machine without enough
free memory for even one tile gets the `memory_short` warning, because it would swap instead of
failing an allocation.

**Precision.** `auto` uses fp16 storage with fp32 arithmetic on a GPU and fp32 on the CPU;
`--precision` can force `fp16-storage`, `fp16` or `fp32`.

**Recovery.** ncnn is patched to report failed GPU allocations instead of computing with missing
buffers. An out-of-memory error makes the frame start again with the next smaller tile
(`tiles_shrank_memory`), down to 48 pixels. A lost device recreates the Vulkan instance once and
continues with tiles two steps smaller (`device_restarted`). Both paths are tested by fault
injection (the `fault-injection` feature, never enabled in releases).

## 6. Devices, drivers and models

**Vulkan driver search** (`kinolift-fast/src/catalog.rs`). Kinolift loads exactly one Vulkan driver
or loader, from an absolute path, and never by a bare name that the current directory could
satisfy (ncnn patch 0003):

| System | Search order |
|---|---|
| any | `KINOLIFT_VULKAN_DRIVER` (must be absolute; when set, the only candidate) |
| macOS | `libMoltenVK.dylib` next to the program, in `<prefix>/lib`, or in the app bundle's `Frameworks`; in debug builds, the MoltenVK fetched into `third_party/moltenvk`; then the Vulkan SDK and Homebrew. A file in a folder every user can write to is refused unless it belongs to root, the current user or the program's owner. |
| Windows | `vulkan-1.dll` next to the program, then in the system folder |
| Linux | the system's Vulkan loader (`libvulkan.so.1`) |

`kinolift doctor` lists every candidate it tried and why each was used or refused.

**Device choice** (`kinolift-cli/src/device.rs`). `--device auto` takes the GPU ncnn marks as the
default, unless it is a software renderer (lavapipe, llvmpipe, SwiftShader) or a virtual GPU:
then the CPU, which is faster than those, with the `gpu_unavailable` notice saying why.
`--device gpu` and `gpu:N` insist on a GPU and fail without one (`vulkan_unavailable`), and say
when the chosen GPU is one `auto` would not use (`gpu_not_recommended`). `--device cpu` loads no
Vulkan driver at all. Before a job uses a GPU, a hidden `kinolift check-gpu` child opens it the
same way (`kinolift-cli/src/gpu_check.rs`), once per process: some drivers crash the process that
opens a device they cannot drive (MoltenVK on a macOS virtual machine's paravirtual GPU). If the
child dies of a signal or hangs, `auto` runs on the CPU (`gpu_unavailable`) and `gpu` or `gpu:N`
fails with `gpu_unusable`; an ordinary error is left to the job, which reports it as before. On Apple GPUs ncnn's pending-dispatch threshold is raised (ncnn patch 0001),
so a tile is no longer cut into dozens of submit-and-wait round trips; results are bit-identical
and `realesr-animevideov3-x2` ran about 1.2 to 2.7 times faster on an M3 Ultra.

**Models** (`kinolift-fast/src/catalog.rs`, `kinolift-ncnn/src/spec.rs`). A model is an ncnn
`.param` and `.bin` pair with a JSON sidecar: name, scale, input and output layout, receptive
field, licence, source, and the SHA-256 of each file. The hashes are checked before ncnn parses
anything; every sidecar Kinolift ships records them, and a sidecar written without them is loaded
unchecked. Models are found in `--models-dir`, then `KINOLIFT_MODELS`, then `models/` next to the
program (following a symbolic link back to the real program), `<prefix>/share/kinolift/models` or
the app bundle's `Resources/models`, and in debug builds `third_party/models`. A model name found
twice is taken from the first place and the other is reported as hidden.

The aliases `general`, `anime`, `general-hq` and `anime-hq` name a family of models. A job runs the
family's variant with the smallest native scale that reaches the requested size (`--scale` or
`--to`; by default ×2 with the `general` model, reduced to stay within 3840×2160). Kinolift then
resamples each tile's model output to the exact output size before blending, with a separable
Lanczos-3 kernel in f32, widened when it scales down so that it antialiases, and mapped in global
output coordinates so tiles agree. No frame at the model's full scale is held. For `general`,
`--denoise` blends the weights of `realesr-general-x4v3` and `realesr-general-wdn-x4v3`
elementwise before loading (`kinolift-ncnn/src/dni.rs`), as Real-ESRGAN's `--denoise_strength`
does. A size past twice the chosen model's native scale is refused before the model loads.

**Hardware probe** (`kinolift-hw`). `kinolift_hw::probe` finds the CPU, RAM and every GPU through
the APIs each system offers (Metal and IORegistry on macOS; DXGI on Windows; sysfs, DRM and KFD on
Linux; NVML and `nvidia-smi` for NVIDIA; Vulkan everywhere), and merges the records into one per
physical GPU, matched by PCI bus address or Windows LUID. It never fails: each problem is
a coded warning. `kinolift doctor` shows the result; `--redact` removes hardware identifiers, writes
the home folder as `~`, shortens paths to their last name and replaces the user name.

`kinolift_hw::recommend` maps each GPU to a row of the support matrix (section 7) and derives its
fast-tier backend. It also derives the runtime of the planned quality tier: a torch stack (one
acceleration pack: `mps`, `mps-legacy`, `cu13`, `cu126-legacy`, `rocm-linux`, `rocm-win`, `xpu`
or `cpu`), precision, model size and weight format, or a coded reason why it is not offered. This
version does not use it; `doctor` shows the quality tier as planned (section 12).

## 7. Support matrix as code

`kinolift-hw/src/recommend.rs` classifies every GPU into one row of this matrix, and
`kinolift-hw/tests/matrix.rs` has a test per row. The status is a **design classification** that
says how Kinolift treats the hardware; it is not a claim that the hardware has been tested. What
has been tested is in the README's support matrix. In version 0.1.0 only the fast tier exists,
and every row runs it through ncnn on Vulkan (or the CPU); the quality-tier column describes the
runtime `recommend` would choose for the planned diffusion tier (section 12).

| Row | Fast tier | Quality tier (planned) | Status |
|---|---|---|---|
| Apple silicon, macOS 15 or later | ncnn on Vulkan (MoltenVK) | torch MPS (`mps`) | Supported |
| Apple silicon, macOS 14 | ncnn on Vulkan (MoltenVK) | torch 2.14 MPS (`mps-legacy`) | Experimental |
| Apple silicon with 8 GB | ncnn on Vulkan (MoltenVK) | not offered | Fast only |
| Intel Mac | ncnn on Vulkan (MoltenVK) or CPU | none | Fast only |
| NVIDIA, compute capability 7.5 to 12.0 | ncnn on Vulkan | torch CUDA 13 (`cu13`), driver 580 or newer | Supported |
| NVIDIA, compute capability 5.0 to 7.0 | ncnn on Vulkan | torch 2.14.1 CUDA 12.6 (`cu126-legacy`), driver 525 or newer | Experimental |
| NVIDIA, compute capability newer than any known | ncnn on Vulkan | `cu13` after a self-test | Experimental |
| NVIDIA Kepler and older | ncnn on Vulkan or CPU | none | Fast only |
| AMD RDNA 3 and 4, Linux | ncnn on Vulkan | ROCm torch (`rocm-linux`) | Supported |
| AMD RDNA 1 and 2, Linux | ncnn on Vulkan | ROCm torch, fp16 | Experimental |
| AMD RDNA 3 and 4, Windows 11 | ncnn on Vulkan | TheRock ROCm torch (`rocm-win`) | Beta |
| AMD RDNA 1 and 2 and APUs, Windows | ncnn on Vulkan | TheRock ROCm torch | Experimental |
| AMD GCN and Polaris | ncnn on Vulkan | none | Fast only |
| Intel Arc B and Core Ultra | ncnn on Vulkan | torch XPU (`xpu`) | Supported |
| Intel Arc A | ncnn on Vulkan | torch XPU | Experimental |
| Intel Iris Xe and UHD | ncnn on Vulkan or CPU | none | Fast only |
| Windows on Arm | ncnn on Vulkan or CPU | none | Fast only |
| Software renderer (llvmpipe, WARP, SwiftShader) | ncnn on the CPU | none | Fast only |
| CPU only, or a virtual machine | ncnn on the CPU | torch on the CPU, on request | Last resort |
| Hardware the matrix does not list | ncnn on Vulkan | none | Experimental |

Quality-tier sizing (planned) uses nominal memory sizes with 0.5 GiB of slack: discrete GPUs below
4 GB get no quality tier, 4 to 12 GB quantised 3B weights, 12 to 24 GB fp16 3B, 24 GB and more allow
7B; unified and integrated GPUs with 8 GB or less get none, below 24 GB quantised 3B, 24 GB and
more fp16, 64 GB and more allow 7B.

## 8. Errors, findings and events

**Errors.** Every failure carries a stable snake_case `code`, a `message` that says what happened,
and usually a `hint` that says what to do. The engine's hints name no command-line options, so
other front ends can use them; the CLI replaces them by code with hints that name its options
(`kinolift-cli/src/hints.rs`). The codes come from:

| Source | Codes |
|---|---|
| Job and paths | `invalid_job`, `unknown_encoder`, `encoder_codec_mismatch`, `container_codec_mismatch`, `input_not_found`, `input_unreadable`, `output_exists`, `output_is_input`, `output_busy`, `output_folder_missing`, `output_not_writable`, `work_dir_unavailable`, `no_encoder`, `verify_failed`, `output_kept`, `cancelled`, `internal_error`, `path_not_unicode` |
| Resumable jobs | `job_mismatch`, `job_newer`, `job_version_changed`, `job_encoder_gone`, `job_folder_unsafe` |
| FFmpeg and media | `ffmpeg_not_found`, `ffmpeg_too_old`, `ffmpeg_incomplete`, `ffmpeg_mismatch`, `ffmpeg_unusable`, `ffmpeg_spawn_failed`, `ffmpeg_failed`, `ffmpeg_timeout`, `ffmpeg_output_unreadable`, `output_disk_full`, `io_error`, `no_video_stream`, `video_stream_not_found`, `truncated_frame`, `frame_transport_failed`, `timeline_mismatch`, `timestamp_discontinuity`, `stream_format_changes`, `dolby_vision_no_base_layer`, `unsupported_color_matrix`, `unsupported`, `segment_invalid` |
| Model and device | `model_not_found`, `bad_model`, `vulkan_unavailable`, `gpu_unusable`, `out_of_memory`, `does_not_fit`, `device_lost`, `inference_failed`, `invalid_request` |
| Options (shared by `run`, `preview` and the MCP server) | `invalid_option`, `option_needs_model`, `time_out_of_range` (preview) |
| MCP server | `invalid_arguments`, `invalid_path`, `input_not_a_file`, `output_is_folder`, `output_in_use`, `unknown_tool`, `unknown_job`, `doctor_timeout`, `server_stopping` |

**Findings** are things the user should know that do not stop the job, each with a `code`, a
`severity` (`info`, `notice` or `warning`) and a message. They cover the source
(`color_inferred`, `variable_frame_rate`, `anamorphic`, `rotation`, `hdr`, `dolby_vision`,
`timestamps_repaired`, `source_truncated`, `video_stream_chosen`), deinterlacing (`deinterlaced`,
`inverse_telecine`, `mixed_scan`, `deinterlace_disabled`), what the output cannot keep
(`stream_dropped`, `bitmap_subtitles`, `audio_made_lossy`, `alpha_dropped`, `timecode_dropped`,
`bit_depth_reduced`, `hdr_8bit`, `hdr_metadata_dropped`, `hdr10plus_dropped`,
`encoder_passed_over`), the device (`gpu_unavailable`, `gpu_not_recommended`, `memory_short`,
`tiles_shrank_memory`, `tiles_slow`, `device_restarted`), the size (`kept_within_uhd`,
`output_past_uhd`, `upscale_past_model`), the streams (`empty_stream_dropped`, `chroma_reduced`), the files
(`output_unlocked`, `disk_space_low`, `stale_partial_kept`, `stale_partial_removed`) and resumable
jobs (`resumable`, `resumed`, `job_restarted`, `job_replanned`, `segment_redone`,
`job_tools_changed`, `job_record_unreadable`, `job_folder_left`).

**Exit codes** of `kinolift run`: 0 done and verified; 1 failed; 2 bad command line; 3 written but
failed verification (the file is kept); 130 stopped by Ctrl-C, `SIGTERM` or `SIGHUP`.

**NDJSON protocol** (`kinolift-proto`). `kinolift run --json` writes one JSON object per line on
stdout, tagged by `"event"`; human-readable logs go to stderr. Protocol version 1:

| Event | Fields |
|---|---|
| `hello` | `protocol` (1), `kinolift` (the version). Always first. |
| `stage` | `stage`: `probe`, `prepare`, `scan`, `analyze`, `encoder`, `render`, `mux`, `verify`; a reader may also meet stages it does not know, which `kinolift-proto` reads as `unknown` |
| `source` | The source: path, size, container, codec, coded and display size, bit depth, frame rate, duration, HDR, audio and subtitle stream counts |
| `finding` | `code`, `severity`, `message` |
| `plan` | Output path, container, encoder, codec, hardware encoder or not, bit depth, processor, frames, frame rate, input and output size, deinterlacing, audio and subtitles kept, streams dropped |
| `progress` | `stage`, `done`, `total`, `rate`, `eta_s` |
| `done` | The report: output, size, frames, elapsed, render and flush times, steady frame rate, source and output durations, encoder, and `verify` (`ok`, `frames`, `expected_frames`, `max_pts_error_ms`, `tolerance_ms`, `problems`, `incomplete`, `decoded_frames`). Last. |
| `failed` | `code`, `message`, `hint`, and `report` when an output was written (verification failed, or it was kept). Last. |

Readers must skip events and fields they do not know: adding a field or an event is compatible;
renaming or removing one bumps the protocol version. Numbers that are not
finite are written as `null`, and paths that are not valid Unicode are written lossily.
`kinolift probe --json`, `doctor --json` and `models --json` print one JSON document each.

## 9. Resumable jobs

A job renders in segments of about ten seconds of source time (48 to 600 frames), planned once
from the timeline when the job starts. Each segment is encoded by its own encoder process, so it
starts with a keyframe, into a video-only NUT file (`kinolift-media/src/segment.rs`). For
deterministic encoders the same frames give the same bytes, so a resumed job's output is identical
to an uninterrupted one; the tests hold `libx264`, `libx265` and FFV1 to that (on Windows not
`libx264`, whose encodes of the same frames have been seen to differ there, for a reason not yet
found: `byte_exact` in `kinolift-media/tests/common/mod.rs`). Hardware encoders
are not deterministic: a resumed output is a cleanly joined file with the same frames at the same
timestamps, not the same bytes. A segment is written under an unfinished name of the run's own
(`seg-00000.<run>.partial.nut`, so that an FFmpeg left over from a killed run cannot write into
it) and renamed only after its encoder exits cleanly and the file holds every frame; it is flushed
to the disk before the record calls it done.

The job's state lives in a hidden folder next to the output, `.<output name>.kinolift/`: the
segment files, the analysed timeline (so a resumed job skips the scan and the analysis pass), and
`job.json`, written atomically after every finished segment. `job.json` records the job's identity:
the input (its path, size, modification time, and a hash of its first and last MiB), the output,
the encoder and its settings, the quality, the deinterlacing, the processor's identity (the model
with a hash of its network and of its weights as loaded, so the denoise strength is in it, and the
size it resamples to), the output's size, pixel aspect ratio and colour, and the revision of
Kinolift's rendering. The device, tile and precision are recorded with each segment but are not
part of the identity, so a job that ran out of GPU memory can be resumed with `--device cpu`. The
Kinolift and FFmpeg versions are recorded too, and are not part of it either: a segment the join
cannot take with the others is rendered again.

When the same command runs again, a job whose identity matches continues with the first
unfinished segment, decoding from its first frame and proving by its timestamp that it starts
there (a source that cannot seek to it, a raw elementary stream or an inverse-telecined film, is
decoded from its start, and the frames before are passed over). A kept segment is trusted when its
size and modification time are those recorded; another is rendered again (`segment_redone`). When
the old job has finished segments, a mismatch stops the job before any work with `job_mismatch`
(`job_newer`, `job_version_changed` or `job_encoder_gone` for a job of a newer Kinolift, of another
rendering revision, or whose encoder no longer works), whose hint names `--restart`, which discards
the old job and starts over; an old job with nothing finished is simply replaced. A stopped job's
`resumable` finding names its folder and size, and how to discard it.

When every segment is done, `kinolift-media/src/mux.rs` joins them with FFmpeg's concat demuxer,
copying packets without re-encoding, and adds the source's audio, subtitles, chapters, attachments
and metadata, so every packet lands at exactly the timestamp a single-pass encode gives it. The
result takes the output's name and is verified there (section 3.1). The job folder is then removed
file by file, by known names only, never by a recursive delete. If the check fails, the folder
stays: every segment is decoded, the damaged ones are marked to be rendered again, and the same
command may replace the output that failed (and only that file, recognised by its size and time).


## 10. The MCP server and previews

`kinolift mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server over stdio,
built into the `kinolift` program (a module of `kinolift-cli`). It opens no network port and runs
with the permissions of the user whose client started it. Its tools call the same code as the
command line (`run_cmd::prepare` turns the options of `run`, `preview`, `start_job` and
`preview_frame` into a job the same way):

| Tool | Does |
|---|---|
| `system_info` | `doctor`'s report (run as a child process, so that a hanging driver cannot block the server) |
| `list_models` | The model families and installed models |
| `probe_media` | `probe`'s report for a file |
| `preview_frame` | Restores one frame and returns it before and after, with timing and an estimate for the whole video |
| `start_job` | Checks the request and starts a job in the background; returns its ID |
| `get_job` | State, stage, progress, findings, report or error |
| `wait_job` | Waits for a job to end or for a timeout, with progress notifications |
| `cancel_job` | Stops a job, keeping its finished work |
| `list_jobs` | The jobs this server started |

Long work never blocks a tool call: jobs render on a worker thread, one at a time (the others
queue), and the client waits with `wait_job` or polls `get_job`. Stdout carries only protocol
messages: at start the server keeps its own copies of stdin and stdout and points the process's
standard output at stderr, so that a library that prints cannot break the protocol. The safety
rules of the command line apply unchanged: the input is never written, and an existing output is
replaced only when the request says `overwrite: true`. When the client leaves, the server stops
its jobs and previews and removes its temporary files.

`kinolift preview` restores a single frame (`--at` a time in seconds) with the same model,
size and device options as `run`, writes it as a PNG, alone or with the source frame
(`--side-by-side` or `--split`), and estimates the time for the whole video from the frame's cost.
It copies a short window of the source around the moment and analyses only that window, as a job
analyses the whole file, so the previewed frame is the frame the job renders, bit for bit.

The Agent Skill in `skills/kinolift/SKILL.md` teaches an agent the workflow.

## 11. Repository layout

```text
crates/            the nine crates of section 2
docs/              this document; research/ holds historical research notes
tools/bootstrap.*  development setup: prerequisites, ncnn, models, MoltenVK
tools/ncnn/        ncnn build scripts, pins and Kinolift's four patches
tools/models/      model fetch and conversion scripts, sidecars
tools/moltenvk/    MoltenVK fetch script (macOS)
tools/ci/          scripts CI runs: release notes, tracked-path checks, FFmpeg and Mesa downloads
tools/*release*, tools/package.*, tools/smoke-test.*
                   release builds, archives and their smoke tests
third_party/       fetched and built dependencies; nothing committed but its README
.github/workflows/ ci.yml (pushes and pull requests), release.yml (version tags)
```

The notes in `docs/research/` record the research that led to this design. They describe options
considered, many of them not built; this document describes what was.

## 12. Planned, not built

None of this exists in version 0.1.0. It is listed so that the code's references to it make sense.

- **A desktop app** with Tauri, using the engine through `kinolift-proto` events.
- **A quality tier**: diffusion-based video restoration such as SeedVR2, run by a separate worker
  in a Python runtime per torch stack (section 7), installed on request as an acceleration pack and
  self-tested before use. `kinolift-hw` already chooses the stack, precision and model size;
  nothing runs them yet.
- **Scene-aware chunking**: `kinolift-plan/src/temporal.rs` already splits a video into
  scene-aligned chunks with blendable overlaps, and the analysis pass already records scene-change
  scores; no job uses them yet.
- **More models**, and other model formats.
- **Signed and notarized macOS builds**, and testing on real NVIDIA, AMD and Intel GPUs.
