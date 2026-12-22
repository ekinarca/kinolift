# Kinolift

Kinolift restores and upscales video on your own computer, with Real-ESRGAN-class models.
It is a command-line program for macOS, Windows and Linux, and runs on whatever GPU you have.

- **Local and private.** Your video never leaves your machine: Kinolift makes no network
  connections, and the models ship in the download.
- **Every GPU, through Vulkan.** The models run on [ncnn](https://github.com/Tencent/ncnn)'s
  Vulkan path: NVIDIA, AMD and Intel GPUs on Windows and Linux, Apple GPUs on macOS through
  MoltenVK. Without a usable GPU, the same models run on the CPU.
- **Checked before it is yours.** Every output is verified against its source (every frame, its
  timestamp, audio sync and duration, a clean decode) before Kinolift reports success; an output
  that fails the check is reported problem by problem, never as a success.
- **Your files are safe.** The input is never modified or replaced, an existing file is never
  overwritten unless you ask, and a finished output is never deleted because a later step failed.
- **Resumable.** A job stopped by Ctrl-C, a crash or a reboot continues where it stopped when you
  run the same command again.

Version 0.1.0 is the first public release: a pre-release. It covers the fast tier (convolutional
models, frame by frame). See [what it guarantees](#what-kinolift-guarantees-about-your-files),
[where it has been tested](#support-matrix) and the [roadmap](#roadmap).

## Install

### 1. Download Kinolift

Download the archive for your system from
[GitHub Releases](https://github.com/ekinarca/kinolift/releases) and unpack it anywhere:

| System | Archive |
|---|---|
| macOS, Apple silicon | `kinolift-0.1.0-aarch64-apple-darwin.tar.gz` |
| macOS, Intel | `kinolift-0.1.0-x86_64-apple-darwin.tar.gz` |
| Windows x64 | `kinolift-0.1.0-x86_64-pc-windows-msvc.zip` |
| Linux x86_64 (glibc 2.35 or newer: Ubuntu 22.04, Debian 12, Fedora 36 and later) | `kinolift-0.1.0-x86_64-unknown-linux-gnu.tar.gz` |
| Linux arm64 (glibc 2.35 or newer) | `kinolift-0.1.0-aarch64-unknown-linux-gnu.tar.gz` |

Each archive unpacks to one folder, `kinolift-0.1.0-<target>/`, holding the `kinolift` program
(`kinolift.exe` on Windows), the models in `models/`, the licences of everything in it in
`LICENSES/`, this README, the changelog and `BUILDINFO.txt`. The macOS archives also hold MoltenVK
(`libMoltenVK.dylib`), the Vulkan driver for Apple GPUs; the Windows archive holds the Visual C++
runtime DLLs the program needs. Keep the folder together: Kinolift finds its models and MoltenVK
next to itself. You may link the program into a folder on your `PATH` (for example
`ln -s "$PWD/kinolift" ~/.local/bin/kinolift`); it follows the link back to its folder.

To check a download, compare it with `SHA256SUMS` from the same release
(`sha256sum -c SHA256SUMS --ignore-missing`; on macOS `shasum -a 256 -c SHA256SUMS --ignore-missing`),
and its build provenance with `gh attestation verify <archive> --repo ekinarca/kinolift`.

**macOS: the first run.** These builds are not signed with an Apple Developer ID or notarized yet.
A browser marks downloaded files with the `com.apple.quarantine` attribute, unpacking usually
passes the mark on to every file, and macOS then refuses to open the program and to load
`libMoltenVK.dylib`. Remove the mark from the unpacked folder once:

```sh
xattr -dr com.apple.quarantine kinolift-0.1.0-aarch64-apple-darwin
```

(`kinolift-0.1.0-x86_64-apple-darwin` for the Intel build.) This changes only that folder. Do it
only for an archive whose checksum matches the release's `SHA256SUMS`.

### 2. Install FFmpeg

Kinolift does not include FFmpeg. It runs the `ffmpeg` and `ffprobe` programs installed on your
system, and needs **FFmpeg 7.1 or newer**, with `ffmpeg` and `ffprobe` from the same build.

| System | How |
|---|---|
| macOS | `brew install ffmpeg` ([Homebrew](https://brew.sh)) |
| Windows | `winget install Gyan.FFmpeg`, or a build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/); open a new terminal afterwards so the `PATH` is updated |
| Linux | Your distribution's `ffmpeg` package where it is 7.1 or newer: Debian 13, Ubuntu 25.04, Fedora 41 (from RPM Fusion), Arch Linux and later |
| Older Linux | Ubuntu 24.04, Debian 12 and older ship an FFmpeg below 7.1. Use a static Linux build linked from [ffmpeg.org/download.html](https://ffmpeg.org/download.html) and pass its folder with `--ffmpeg-dir DIR` (or set `KINOLIFT_FFMPEG_DIR`) |

Kinolift looks for FFmpeg in `--ffmpeg-dir`, else in `KINOLIFT_FFMPEG_DIR` (and only there when it
is set), else next to the `kinolift` program, else on the `PATH`. Before every job it checks the
build's version and that it has every filter Kinolift relies on.

### 3. A Vulkan driver (GPU only)

- **macOS:** nothing to do; MoltenVK is in the archive.
- **Windows:** the Vulkan driver comes with current AMD, Intel and NVIDIA graphics drivers.
- **Linux:** the Vulkan loader and your GPU's Vulkan driver, for example
  `sudo apt install libvulkan1 mesa-vulkan-drivers` on Debian and Ubuntu (AMD and Intel;
  NVIDIA's proprietary driver brings its own), `sudo dnf install vulkan-loader mesa-vulkan-drivers`
  on Fedora.

Without one, Kinolift runs the models on the CPU, which is much slower.

### 4. Check the setup

```sh
kinolift doctor
```

`doctor` lists the FFmpeg it found and the encoders that work with it, the machine, the Vulkan
driver and every device that can run models (`gpu:0`, `gpu:1`, ..., `cpu`), and the models.
It exits with 1 when no job could run (FFmpeg missing or too old, or no working encoder).
`kinolift doctor --json --redact` prints the same as JSON without hardware IDs, your user name or
your folders, for a bug report.

## Quick start

Look at a video first: its streams, frame rate, interlacing, colour and HDR, and what Kinolift
will do about them.

```sh
kinolift probe old.mp4
```

Restore and upscale it. The result goes to `old.kinolift.mkv` next to the input unless you name
another file with `-o`:

```sh
kinolift run old.mp4
```

With no options, Kinolift uses the `general` model at ×2, and never past 4K (3840×2160) unless you
ask for a size.

Common options:

```sh
kinolift run old.mp4 --scale 4                 # ×4 (1 to 4; --scale 1 restores at the original size)
kinolift run old.mp4 --to 1080p                # fit a 1080-line output, keeping the picture's shape
kinolift run old.mp4 --to 3840x2160            # fit inside a box
kinolift run anime.mkv --model anime           # the model for animation and drawn content
kinolift run old.mp4 --denoise 0.2             # keep more grain (0 keeps the most, 1 removes the most)
kinolift run old.mp4 --model none              # re-encode only, without a model
```

```sh
kinolift run old.mp4 -o restored.mp4                    # MP4 output (.mkv, .mp4 or .mov)
kinolift run old.mp4 -m realesr-general-x4v3            # an exact model name from `kinolift models`
kinolift run old.mp4 --codec av1 --quality archival     # codec: hevc, h264, av1, prores, ffv1
kinolift run old.mp4 --device cpu                       # where the model runs: auto, gpu, gpu:N, cpu
kinolift run old.mp4 --json                             # NDJSON events on stdout, for scripts
```

Without `--codec`, Kinolift picks the best encoder that works on your machine and keeps the
source's bit depth and HDR; `--encoder` names a specific FFmpeg encoder (`kinolift doctor` lists
them). `--quality` is `archival`, `high` (the default) or `compact`. Interlaced sources are
deinterlaced automatically (`--no-deinterlace` turns that off). `kinolift run --help` lists every
option, and `kinolift --help` the exit codes.

Look at one frame before you commit to a long job. `preview` restores a single frame with the same
model options as `run`, writes it as a PNG, and estimates how long the whole video would take:

```sh
kinolift preview old.mp4 --at 12.5 -o preview.png --side-by-side
```

If a job stops (Ctrl-C, a crash, a power cut), run the same command again: it continues from the
last finished segment, and the result is the same as an uninterrupted run (byte for byte with the
software encoders `libx264`, `libx265` and FFV1, except `libx264` on Windows; with a hardware
encoder, the same frames at the same times). The finished work waits in a hidden folder next to the
output, `.<output name>.kinolift`; delete that folder to discard it, or pass `--restart` to discard
it and start over. A stopped job may be finished on another device (`--device cpu`, for example) or
with other tile settings.

```sh
kinolift run old.mp4 --scale 4          # stopped at 40 %
kinolift run old.mp4 --scale 4          # continues at 40 %
kinolift run old.mp4 --scale 4 --restart
```

## Models

Kinolift ships seven Real-ESRGAN models (`kinolift models` lists the ones it finds). Choose by the
kind of footage:

| Alias | Models | For | Native scales | Speed | Licence |
|---|---|---|---|---|---|
| `general` (default) | `realesr-general-x4v3`, blended with `realesr-general-wdn-x4v3` for `--denoise` | Real footage: film, TV, home video, phone video | ×4 | fast | BSD-3-Clause |
| `anime` | `realesr-animevideov3-x2`, `-x3`, `-x4` | Animation and drawn content | ×2, ×3, ×4 | fast | BSD-3-Clause |
| `general-hq` | `realesrgan-x4plus` | Stills and photographs; slow on video | ×4 | slow | BSD-3-Clause |
| `anime-hq` | `realesrgan-x4plus-anime` | Anime stills | ×4 | slow | BSD-3-Clause |

Kinolift runs the model variant with the smallest native scale that reaches the size you ask for,
then resamples to the exact size itself (Lanczos-3 in 32-bit floating point, antialiased when it
scales down). A size past twice the model's native scale (×8 on an axis for the ×4 models) is
refused before the model loads, with the largest size that can be made.

`--denoise` sets the strength of `general`'s noise removal from 0 to 1 (default 0.5) by blending the
weights of the two general models, as Real-ESRGAN's `--denoise_strength` does. Only `general` takes
it.

`--model` also takes an exact model name, or the path of a model's `.json` or `.param` file.

"Fast" models are small SRVGGNetCompact networks (1.2 to 4.9 MB of weights). "Slow" ones are RRDB
networks (8.9 and 33 MB of weights): per output pixel, `realesrgan-x4plus-anime` takes about 5
times and `realesrgan-x4plus` about 15 times the computation of `realesr-general-x4v3`.

Where they come from:

- The weights are [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)'s, by Xintao Wang et al.,
  under the BSD-3-Clause licence.
- `realesr-animevideov3-*`, `realesrgan-x4plus` and `realesrgan-x4plus-anime` are the official ncnn
  conversions from [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan)
  (MIT), taken from the portable bundle of Real-ESRGAN release v0.2.5.0.
- `realesr-general-x4v3` and `realesr-general-wdn-x4v3` have no official ncnn version;
  `tools/models/fetch-general.sh` converts the published PyTorch checkpoints with
  `tools/models/convert_srvgg.py`, reproducibly.

Every model comes with a JSON sidecar (Kinolift's own format) that pins the SHA-256 of its files;
Kinolift checks them before it loads the model. The licences and notices are in each archive's
`LICENSES/models/` and `models/<bundle>/`.

## What Kinolift guarantees about your files

- **The input is never modified.** FFmpeg only reads it. An output path that names the input, even
  spelled differently and even with `--overwrite`, is refused (`output_is_input`).
- **No file is overwritten unless you ask.** An existing output stops the job before any work
  (`output_exists`) unless you pass `--overwrite`, and even then the old file is replaced only
  by a complete new one. Two Kinolift jobs never write the same output at once (`output_busy`;
  on a file system that cannot lock files, such as some network shares, Kinolift warns that it
  cannot guard against this: `output_unlocked`).
- **Unfinished work never looks finished.** While a job runs, the video is written to
  `<output>.kinolift-partial` next to the output; it gets the output's name only when it is
  complete.
- **Every output is verified.** Kinolift checks the output against the source: one video frame
  for every source frame, each within half a frame of its source time, the video's duration within
  a frame, every audio stream in sync (within half a frame) and as long as the source's, a decode
  of the video without a single error, and the picture size, pixel aspect ratio and colour tags it
  meant to write. A complete video takes the output's name first and is checked there, so that
  stopping during the check keeps it. A failed check is reported problem by problem, the file is
  kept for inspection, and the exit code is 3; the job's segments are kept and checked one by one,
  and running the same command again renders the damaged ones again and replaces that output.
- **A finished output is kept.** If the video was written in full but cannot be put in place
  (a file appeared there meanwhile, the move failed, or FFmpeg failed to close it after writing
  every frame), it is kept under a visible name and the error says where (`output_kept`). Stopping a job while it checks a
  finished output keeps the output, unchecked.
- **Finished work is not lost.** A job renders in segments of about ten seconds; finished segments
  are kept when the job stops, fails or crashes, and the same command continues from them.
  A segment is reused only when the input, the output and every setting that affects the result are
  unchanged (the device and tile settings may change); otherwise the job stops with
  `job_mismatch` before any work, says what differs, and `--restart` starts it over. An update of
  FFmpeg or Kinolift does not throw a stopped job away.
- **Timing, sound and the rest come along.** Frames keep their source timestamps, variable frame
  rate included. Audio, subtitles, chapters, attachments and metadata are copied (or converted
  when the output container cannot hold them, and the plan says so). Rotation and pixel aspect
  ratio are applied or kept, colour is converted with explicit matrices and tagged, and HDR10 and
  HLG stay HDR.

## Support matrix

| Platform | GPU path | Status |
|---|---|---|
| macOS, Apple silicon | Vulkan through MoltenVK (shipped) | Tested by the maintainer on an Apple M3 Ultra with MoltenVK 1.4.2; CI builds and tests on GitHub's macOS runners |
| macOS, Intel | Vulkan through MoltenVK (shipped) | Built and smoke-tested by the release workflow, under Rosetta 2 on Apple silicon; not tested on Intel hardware |
| Windows x64: NVIDIA, AMD, Intel GPUs | Vulkan (the graphics driver's `vulkan-1.dll`) | Built and tested in CI without a GPU, on Mesa's lavapipe (a Vulkan driver that runs on the CPU); not yet tested on real GPUs |
| Linux x86_64 and arm64: NVIDIA, AMD, Intel GPUs | Vulkan (the system's Vulkan loader) | Built and tested in CI without a GPU, on Mesa's lavapipe; not yet tested on real GPUs |
| Any machine without a usable GPU | ncnn on the CPU | Works everywhere; slow (see below) |

On Windows and Linux every GPU uses the same Vulkan code path through ncnn that runs on macOS, but
nobody has run this release on real NVIDIA, AMD or Intel hardware yet. If you do, please
[report how it went](https://github.com/ekinarca/kinolift/issues), with
`kinolift doctor --json --redact`, whether it works or not.

`--device auto` (the default) runs models on the GPU `kinolift doctor` marks as the default, and
never on a software renderer such as lavapipe, llvmpipe or SwiftShader: ncnn's own CPU code is
faster than those. With no usable GPU it runs on the CPU and says why (`gpu_unavailable`), also
when the GPU's driver crashes as it opens the device, as MoltenVK can in a macOS virtual machine:
Kinolift opens the GPU in a separate process first.

### Speed

Measured on an Apple M3 Ultra (MoltenVK 1.4.2, FFmpeg 8.1, a release build of this version) on a
machine shared with other heavy work (load average 20 to 60 on 32 cores), so these are not best
cases. Automatic tiles and precision (fp16 storage on the GPU). "Whole job" covers everything from
start to the verified file: probe, analysis, rendering, joining and verification. Rows marked
"median" are the median of three runs; the others are single runs.

| Source | Command | Output | Encoder | Whole job | Frames per second (whole job) |
|---|---|---|---|---|---|
| 1280×720, 25 fps, 10 s (250 frames), AAC and subtitles | `kinolift run a.mkv` (general, ×2) | 2560×1440 HEVC | `hevc_videotoolbox` | 57.1 s (median) | 4.4 |
| same | same | same | `libx265` | 57.0 s (median) | 4.4 |
| same | `--scale 4` | 5120×2880 HEVC | `hevc_videotoolbox` | 54.3 s (median) | 4.6 |
| same | `--scale 4` | same | `libx265` | 75.0 s (median) | 3.3 |
| same | `--model anime` (×2 model) | 2560×1440 HEVC | automatic (`libx265`) | 29.2 s | 8.6 |
| 720×480 interlaced MPEG-2, 6 s, deinterlaced to 59.94 fps (360 frames) | general, ×2 | 1440×960 HEVC | `hevc_videotoolbox` | 23.9 s | 15.2 |
| 1920×1080 HDR10, 3 s (72 frames) | general, ×2 | 3840×2160 HEVC 10-bit, HDR10 metadata kept | `libx265` | 29.0 s | 2.5 |
| 27 frames of the 1280×720 clip, `--device cpu` | general, ×2 | 2560×1440 HEVC | `libx265` | 102.1 s | 0.26 |

The default ×2 runs the general model at its own ×4 and resamples the result down, so it takes
about as long as `--scale 4` on the GPU; it saves time where encoding the larger picture is slow.
On the same machine and clip, the pre-release build before tiling, fp16 storage and the pipelined
render (commit 95b006a) took 99.6 s with `hevc_videotoolbox` and 181.0 s with `libx265` for the
×4 output (median of three, measured alongside the rows above).

Rendering alone (no decoding or encoding, Kinolift's frame benchmark) of 1280×720 frames on the
same machine ran at 13.1 frames per second with `realesr-animevideov3-x2` and 5.3 with
`realesr-general-x4v3` (×4). These numbers say nothing yet about other GPUs.

## Using Kinolift from AI agents

Kinolift includes an [MCP](https://modelcontextprotocol.io) server, so an AI agent can inspect
videos, preview a restored frame, run jobs and follow their progress. It runs locally over stdio,
as the program `kinolift mcp`, with your user's permissions.

| Tool | What it does |
|---|---|
| `system_info` | What `kinolift doctor --json` reports: FFmpeg, encoders, GPUs, models |
| `list_models` | The model families and installed models, with scale, licence and speed class |
| `probe_media` | What `kinolift probe --json` reports for a file |
| `preview_frame` | One frame before and after restoration, as images, with the time it took and an estimate for the whole video |
| `start_job` | Starts a job with the options of `kinolift run` and returns a job ID at once |
| `get_job` | A job's state, stage, progress, findings, and its report or error |
| `wait_job` | Waits for a job to end, or for a timeout, sending progress notifications meanwhile |
| `cancel_job` | Stops a job, keeping its finished work |
| `list_jobs` | The jobs of this server |

Jobs run one at a time in the background; the agent waits with `wait_job` or polls `get_job`.
A stopped job resumes when `start_job` is called again with the same arguments (`restart: true`
starts over). The server never overwrites the input, and replaces an existing output only when
the agent passes `overwrite: true`.

**Claude Code:**

```sh
claude mcp add kinolift -- kinolift mcp
```

**Other MCP clients** (Claude Desktop, Cursor and others that read an `mcpServers` list): add

```json
{
  "mcpServers": {
    "kinolift": { "command": "kinolift", "args": ["mcp"] }
  }
}
```

Use the full path of the `kinolift` program as `command` when it is not on the `PATH` the client
sees.

The repository also has an [Agent Skill](skills/kinolift/SKILL.md) that teaches an agent the
workflow (probe, preview, estimate, ask before long jobs, run, check the report), which model
suits which footage, and what to do about each error code. To use it in Claude Code, copy the
`skills/kinolift` folder into `~/.claude/skills/` (for you) or `.claude/skills/` in a project.

For scripts and other programs, `kinolift run --json` prints the job's events as NDJSON (one
JSON object per line): `hello` first, with the protocol version, then `stage`, `source`,
`finding`, `plan` and `progress` events, and `done` or `failed` last. `probe`, `doctor` and
`models` take `--json` too. The event format is described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#8-errors-findings-and-events).

## Building from source

Kinolift is a Rust workspace (Rust 1.89 or newer). It links a pinned ncnn built from source with
four small Kinolift patches. One script checks the prerequisites and fetches or builds everything
the build needs into `third_party/`:

```sh
git clone https://github.com/ekinarca/kinolift.git
cd kinolift
tools/bootstrap.sh           # macOS and Linux
pwsh tools/bootstrap.ps1     # Windows (PowerShell 7, Visual Studio 2022 or newer with C++ tools)
cargo run -p kinolift-cli -- doctor
```

It needs Rust, git, CMake, curl, a C++ compiler, Python 3.9 or newer and FFmpeg 7.1 or newer, and
says how to install whatever is missing (`tools/bootstrap.sh --check` only checks). Nothing is
installed system-wide. A debug build finds the models (and on macOS MoltenVK) in `third_party/` by
itself. Release archives are made with `tools/build-release.sh` and `tools/package.sh` (`.ps1` on
Windows). [CONTRIBUTING.md](CONTRIBUTING.md) has the details, including the tests.

## Roadmap

Planned, not in this version:

- A desktop app, built with [Tauri](https://tauri.app).
- A quality tier: diffusion-based video restoration such as
  [SeedVR2](https://github.com/ByteDance-Seed/SeedVR), on GPUs that can run it.
- Scene-aware chunking, so that work is split at cuts.
- More models.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes how Kinolift works today and what is
planned. Ideas and reports are welcome in the [issues](https://github.com/ekinarca/kinolift/issues).

## Licensing

- The `kinolift` program (the `kinolift-cli` crate), and the apps to come, are licensed under the
  [GNU Affero General Public License 3.0 only](LICENSE-AGPL).
- The library crates (`kinolift-engine`, `kinolift-media`, `kinolift-fast`, `kinolift-ncnn`,
  `kinolift-ncnn-sys`, `kinolift-hw`, `kinolift-plan`, `kinolift-proto`) are licensed under the
  [Apache License 2.0](LICENSE-APACHE).
- Each model has its own licence: the Real-ESRGAN weights BSD-3-Clause, the Real-ESRGAN-ncnn-vulkan
  conversions MIT. Kinolift's model sidecars are Apache-2.0.
- Each release archive lists the licence of everything in it in `LICENSES/README.txt`, with the
  notices of ncnn, glslang, MoltenVK, the models and every Rust crate compiled into the program,
  and the commit its source code is at.
- FFmpeg is not part of Kinolift; it runs as a separate program under its own licence.

Contributions are licensed under the licence of the code they change; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Kinolift is built on the work of others:

- [ncnn](https://github.com/Tencent/ncnn) by Tencent, which runs the models on Vulkan and the CPU.
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and
  [Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) by Xintao Wang et
  al., the models and their ncnn conversions.
- [FFmpeg](https://ffmpeg.org), which decodes, filters and encodes every frame.
- [MoltenVK](https://github.com/KhronosGroup/MoltenVK), Vulkan on Apple GPUs.
- [Upscayl](https://github.com/upscayl/upscayl), whose free, local image upscaling inspired this
  project: Kinolift aims to be that for video.

Security problems: see [SECURITY.md](SECURITY.md). Conduct in this project:
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
