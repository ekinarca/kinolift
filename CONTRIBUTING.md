# Contributing to Kinolift

Thank you for helping. Kinolift is used on footage people cannot replace, so every change is held
to one standard: it does what it says, it is tested, and it fails loudly rather than quietly
producing a wrong file.

Ways to help:

- **Run it on your hardware and report.** This release has been tested on real hardware only on
  an Apple M3 Ultra. A report from an NVIDIA, AMD or Intel GPU on Windows or Linux, or from an
  Intel Mac, is valuable whether it works or not: open an issue with the command, Kinolift's
  output (`--json` if you can) and `kinolift doctor --json --redact`.
- **Report bugs** with the [bug report form](https://github.com/ekinarca/kinolift/issues/new/choose).
  Security problems go to a [private advisory](SECURITY.md), not an issue.
- **Send pull requests.** For anything larger than a fix, open an issue first so we can agree on
  the approach. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the code fits together.

## Development setup

### Prerequisites and bootstrap

One script checks the prerequisites, says how to install any that are missing, and fetches or
builds everything else into `third_party/`. Every step is idempotent, nothing is installed
system-wide, and nothing is deleted.

```sh
tools/bootstrap.sh --check     # macOS and Linux: check the prerequisites only
tools/bootstrap.sh             # check, then build and fetch everything
tools/bootstrap.sh --jobs 8    # limit the parallel C++ jobs of the ncnn build
```

```powershell
pwsh tools/bootstrap.ps1 -Check    # Windows (PowerShell 7)
pwsh tools/bootstrap.ps1
```

You need:

- Rust 1.89 or newer (the workspace's `rust-version`; CI builds with Rust 1.96.0). On Windows,
  the MSVC toolchain (`rustup default stable-msvc`).
- git, CMake (3.21 or newer on Windows), curl, unzip, tar, and SHA-256 tools (`shasum` or
  `sha256sum`).
- A C++ compiler: the Xcode Command Line Tools on macOS, GCC or Clang on Linux, Visual Studio 2022
  or newer with the "Desktop development with C++" workload on Windows. Ninja is optional and
  makes the ncnn build faster.
- Python 3.9 or newer (it converts the general model and lists crate licences when packaging).
- FFmpeg 7.1 or newer, `ffmpeg` and `ffprobe` from one build: Kinolift runs them, and the tests
  need them.
- On Windows, Git for Windows: its bash runs the model scripts (WSL's bash is never used).
- For the GPU tests, a Vulkan driver: on Linux the Vulkan loader (`libvulkan.so.1`) and your GPU's
  driver; on Windows `vulkan-1.dll`, which current graphics drivers install. On macOS the bootstrap
  fetches MoltenVK.

### What `third_party/` holds

Nothing in `third_party/` is committed except its README and `.gitignore`. Every file in it comes
from a script that pins its version and verifies it (a commit for sources, a SHA-256 for archives);
[third_party/README.md](third_party/README.md) lists them all.

| Path | Made by | What |
|---|---|---|
| `ncnn/<tag>/` | `tools/ncnn/build.sh` (`build.ps1` on Windows) | The ncnn 20261020 source with Kinolift's four patches, and the static library `kinolift-ncnn-sys` links. [tools/ncnn/README.md](tools/ncnn/README.md) describes the pins and the patches. |
| `models/realesrgan-ncnn-vulkan-20220424/` | `tools/models/fetch-dev-ncnn.sh` | Real-ESRGAN's official ncnn models (`realesr-animevideov3-x2/x3/x4`, `realesrgan-x4plus`, `realesrgan-x4plus-anime`) and their sidecars |
| `models/realesr-general-x4v3/` | `tools/models/fetch-general.sh` | `realesr-general-x4v3` and `realesr-general-wdn-x4v3`, converted from Real-ESRGAN's PyTorch checkpoints by `tools/models/convert_srvgg.py` |
| `moltenvk/<version>/` | `tools/moltenvk/fetch.sh` | MoltenVK, the Vulkan driver for Apple GPUs (macOS only) |

Downloads are treated as untrusted data: each is hash-checked before it is opened, only named files
are extracted into a new directory, and nothing from an archive is executed. Replaced installs are
kept as `<dir>.previous`, never deleted.

`kinolift-ncnn-sys` finds the ncnn install by itself; `KINOLIFT_NCNN_DIR` names another one.
To type-check or lint for another target without an ncnn built for it, set
`KINOLIFT_NCNN_SKIP_LINK=1` (the build script then skips linking and says so).

### Building and running

```sh
cargo build -p kinolift-cli
cargo run -p kinolift-cli -- doctor
cargo run -p kinolift-cli -- models
cargo run -p kinolift-cli -- run input.mp4 -o output.mkv -m realesr-general-x4v3
```

A debug build finds the models in `third_party/models/` and, on macOS, MoltenVK in
`third_party/moltenvk/` by itself. A release build, like an installed program, contains no path
from the machine that built it and looks only next to itself and in system places, so name the
models (and on macOS the Vulkan driver):

```sh
cargo run --release -p kinolift-cli -- run input.mp4 -o output.mkv -m realesr-general-x4v3 \
    --models-dir third_party/models
# macOS:
KINOLIFT_VULKAN_DRIVER="$(tools/moltenvk/fetch.sh --print-path)" \
    cargo run --release -p kinolift-cli -- run input.mp4 -o output.mkv -m realesr-general-x4v3 \
    --models-dir third_party/models
```

Useful environment variables: `KINOLIFT_FFMPEG_DIR` (the folder holding `ffmpeg` and `ffprobe`),
`KINOLIFT_MODELS` (model folders, separated like `PATH`), `KINOLIFT_VULKAN_DRIVER` (the absolute
path of the only Vulkan driver to use), `KINOLIFT_LOG` (`off`, `error`, `warn`, `info`, `debug` or
`trace`; `-v`, `-vv`, `-vvv` do the same) and `NO_COLOR`.

### Checks

Every pull request must pass these, as CI runs them:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo deny --locked --all-features check       # if you add or update a dependency
```

Code that differs between systems must also lint for the others. With the Rust targets installed
(`rustup target add ...`), and no ncnn needed:

```sh
KINOLIFT_NCNN_SKIP_LINK=1 cargo clippy --workspace --all-targets --target x86_64-pc-windows-msvc -- -D warnings
KINOLIFT_NCNN_SKIP_LINK=1 cargo clippy --workspace --all-targets --target x86_64-unknown-linux-gnu -- -D warnings
```

### Live GPU tests

The test suite includes live tests that run real models through the real ncnn build on a real
Vulkan device (`crates/kinolift-ncnn/tests/live.rs`, `crates/kinolift-fast/tests/live.rs` and GPU
jobs in `crates/kinolift-cli/tests/cli.rs`). They find the models in `third_party/models/` (or
`KINOLIFT_DEV_MODELS`) and the Vulkan driver as Kinolift does: `KINOLIFT_VULKAN_DRIVER` if set, else
the MoltenVK the bootstrap fetched on macOS, else the system's Vulkan loader.

A missing model or Vulkan device **skips** a live test with a `SKIP:` line on stderr, so that
`cargo test` works on any machine. When you change GPU, model, tiling or render code, run them so
that nothing may skip:

```sh
KINOLIFT_REQUIRE_LIVE=1 cargo test --workspace
```

With `KINOLIFT_REQUIRE_LIVE=1` every skip becomes a failure. CI sets it on Linux and Windows, where
the GPU is Mesa's lavapipe (Vulkan on the CPU), and on macOS when the runner's GPU is usable.

Recovery from GPU failures (out of memory, a lost device) is tested by injecting faults, which needs
a feature that release builds never enable. One test at a time, since recovering from a lost device
recreates the Vulkan instance the whole process shares:

```sh
KINOLIFT_REQUIRE_LIVE=1 cargo test -p kinolift-fast --features fault-injection --test live -- --test-threads=1
```

### Release archives

```sh
tools/build-release.sh --target aarch64-apple-darwin      # build without this machine's folders in it
tools/package.sh --target aarch64-apple-darwin             # archive + .sha256 in target/dist
tools/smoke-test.sh target/dist/kinolift-0.1.0-aarch64-apple-darwin.tar.gz
```

On Windows: `pwsh tools/build-release.ps1 -Target x86_64-pc-windows-msvc`, then
`pwsh tools/package.ps1 -Target x86_64-pc-windows-msvc` and `pwsh tools/smoke-test.ps1 <archive>`. Packaging fails if the archive would
name a folder of the build machine, and the smoke test runs the archive the way a user would, away
from the source tree. The release itself is made by `.github/workflows/release.yml` from a tag.

## Coding standards

- **Lints.** The workspace denies `unsafe_code` everywhere except the FFI modules of
  `kinolift-ncnn-sys`, `kinolift-ncnn` and `kinolift-hw`'s hardware sources; every `unsafe` block
  there carries a `SAFETY:` comment. `missing_docs`, `clippy::all` and `clippy::pedantic` are on,
  and CI turns warnings into errors. Fix a lint rather than allow it; when an `#[allow(...)]` is
  right, give it a `reason = "..."`.
- **Documentation.** Every public item has a doc comment that says what it does and, where it
  matters, why. Comments, docs and messages are plain, precise English.
- **Errors.** Every error a user can see has a stable snake_case code (`output_exists`,
  `vulkan_unavailable`) and a hint that says what to do. The engine's hints name no command-line
  options; the CLI replaces them with hints that do (`crates/kinolift-cli/src/hints.rs`). Codes are
  API: scripts and the MCP server match on them, so do not rename one lightly.
- **No panics on user input**, and no `unwrap` or `expect` on fallible I/O outside tests. The
  engine catches a panic inside a job and reports it as `internal_error`, but it is still a bug.
- **Your files are sacred.** Never write to the input, never delete a file Kinolift did not create,
  never leave a partial file under a finished name, and never call recursive deletion on a path
  that could hold user data.
- **Tests.** Every behaviour change comes with a test that fails without it. Generate media with
  FFmpeg's `lavfi` sources (`testsrc2`, `sine`, ...) into a temporary directory, as the existing
  tests do; keep it small (a few dozen frames, low resolution) so the suite stays fast. Hardware
  differences are tested with recorded observations (`crates/kinolift-hw/tests/fixtures/`).
- **No personal paths.** No committed file may name your home folder, user name, drive or e-mail
  address; tests use temporary directories and docs use relative paths. CI checks this
  (`tools/ci/check-tracked-paths.sh`).
- **Dependencies.** Add one only when the standard library or an existing dependency cannot do
  the job well. Its licence must be one `deny.toml` allows, and `cargo deny check` must pass.
  Say in the pull request why it is needed.

## Commits and pull requests

- Write the subject as an imperative sentence that says what changes for the user or the code,
  in sentence case and without a trailing period: "Refuse an output path that names the input",
  "Report a finished video kept under another name". Scripts and CI may be prefixed with their
  name: "CI: ...", "smoke-test.sh: ...".
- In the body, say why, and anything a reviewer cannot see from the diff (what you measured, what
  you tried that did not work).
- One logical change per commit; keep refactoring apart from behaviour changes.
- Describe user-visible changes in [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]`.
- The pull request template lists the checks; say how you tested (OS, GPU, FFmpeg version).

## Licensing of contributions

Kinolift uses inbound = outbound licensing: a contribution is licensed under the licence of the
code it changes. Changes to the `kinolift` program (`crates/kinolift-cli`) are licensed under the
GNU AGPL 3.0 only ([LICENSE-AGPL](LICENSE-AGPL)); changes to the library crates under the Apache
License 2.0 ([LICENSE-APACHE](LICENSE-APACHE)), whose section 5 says the same. By submitting a
pull request you confirm that you have the right to contribute the code under that licence.

There is no contributor licence agreement to sign, and you keep the copyright to your work.

Everyone taking part in the project follows the [code of conduct](CODE_OF_CONDUCT.md).
