# ncnn build tooling

Scripts that produce everything `kinolift-ncnn-sys` and `kinolift-ncnn` need, pinned and verified.
Nothing they produce is committed: it lands in `third_party/` (see `third_party/README.md`).

| Script | Does |
|---|---|
| `tools/ncnn/build.sh` | Builds ncnn 20261020, with the patches in `tools/ncnn/patches/`, as a static library (macOS, Linux). `--source-only` fetches and patches the source alone. |
| `tools/ncnn/build.ps1` | The same for Windows (MSVC). |
| `tools/ncnn/gen-bindings.sh` | Regenerates (or `--check`s) `crates/kinolift-ncnn-sys/src/bindings.rs`. |
| `tools/ncnn/tests/build-sh.sh` | Tests `build.sh`'s decisions with stub tools in a few seconds (see below). |
| `tools/ncnn/tests/windows-compile.sh` | Compiles the Windows-only C++ (the shim's `_WIN32` branches, patched `simplevk.cpp`) with MinGW-w64 on macOS or Linux (see below). |
| `tools/models/fetch-dev-ncnn.sh` | Fetches the Real-ESRGAN ncnn dev models and installs the JSON sidecars. |
| `tools/models/fetch-general.sh` | Fetches the `realesr-general-x4v3` and `realesr-general-wdn-x4v3` checkpoints (the fast model for real footage), converts them, checks the output against its pins and installs it with the JSON sidecars and the BSD-3-Clause licence. Needs Python ≥ 3.9. |
| `tools/models/convert_srvgg.py` | Converts a Real-ESRGAN SRVGGNetCompact `.pth` into an ncnn `.param`/fp32 `.bin` plus a sidecar. It uses only the standard library, and a restricted unpickler means nothing in the checkpoint runs. Output is deterministic. Run it with `python3 -I`; `--self-test` checks it without any files. |
| `tools/moltenvk/fetch.sh` | Fetches MoltenVK 1.4.2 for macOS. |

## Pins

| What | Pin | Verified by |
|---|---|---|
| ncnn | tag `20261020` = commit `7e36d25cb153092ba87a60530455c7376fedf452` | `git rev-parse HEAD` after a shallow fetch of that commit |
| glslang | `780b6a209132dc74e99458f62ebe5fa7e57c41cf` | gitlink in ncnn's tree **and** the submodule's HEAD |
| Kinolift's ncnn patches | the four files in `tools/ncnn/patches/`, each pinned by SHA-256 in `tools/ncnn/patches/SHA256SUMS` | the file hashes, then the patched checkout's tree against the tree the patches produce; `kinolift-ncnn-sys/build.rs` compares the install's stamp with the pins |
| Real-ESRGAN models | `realesrgan-ncnn-vulkan-20220424-ubuntu.zip` from Real-ESRGAN release v0.2.5.0, SHA-256 `e5aa6eb1…0c96` (46 931 474 bytes) | archive size + SHA-256, then each of the 10 extracted files' SHA-256 |
| Real-ESRGAN general models | `realesr-general-x4v3.pth` SHA-256 `8dc7edb9…6292` and `realesr-general-wdn-x4v3.pth` SHA-256 `1641f8c4…6dca` (4 885 111 bytes each), from Real-ESRGAN release v0.2.5.0 | checkpoint size + SHA-256 (GitHub publishes no digest; the values match OpenModelDB's and the AUR `python-realesrgan` package's records), then the SHA-256 of every converted `.param`/`.bin`/`.json` |
| MoltenVK | v1.4.2 `MoltenVK-macos.tar`, SHA-256 `f95765a6…4024e` (59 563 008 bytes) | archive size + SHA-256 (matches GitHub's asset digest), then each extracted file's SHA-256 |

The Real-ESRGAN-ncnn-vulkan v0.2.0 release zips contain only the executable and no models (we
listed them to check). The models are distributed in the Real-ESRGAN repository's v0.2.5.0 bundle.
Its Windows and Ubuntu zips carry byte-identical model files.

Real-ESRGAN publishes `realesr-general-x4v3` only as PyTorch checkpoints. `convert_srvgg.py` writes
the same layer layout and blob names as the official `realesr-animevideov3-x4.param`; its self-test
regenerates that file byte for byte from the architecture alone. The `.bin` is fp32, so the two
models' files can be blended elementwise: `s · x4v3 + (1 − s) · wdn` is Real-ESRGAN's denoise
strength `s`. The conversion was checked against an independent f64 implementation of the
network, with a maximum error of 3e-5 on the CPU in fp32.

Downloads are untrusted: each archive is hash-checked before it is opened. Only the named members
are extracted, into a fresh `mktemp` directory, and each member is checked to be a regular file
with the expected hash before it is moved into place. Nothing from an archive is executed.
Existing installs are never deleted: a rebuild keeps the old one as `<dir>.previous` (older ones
get a timestamp suffix).

## Patches

Kinolift builds ncnn with four small patches, in `tools/ncnn/patches/`. Each file starts with
what it changes and why; all are candidates for upstreaming.

| Patch | Changes |
|---|---|
| `0001-vulkan-pending-dispatch-threshold` | `Option::vulkan_pending_dispatch_threshold`: how many recorded workgroups make ncnn submit and wait during a forward pass. ncnn derives it from the device's rough score, which on Apple silicon (an "integrated" GPU to MoltenVK) cuts a 512×512 tile into 37 round trips. `NetOptions::pending_dispatch_threshold` sets it; results are bit-identical. With `1 << 20` on an M3 Ultra, `kinolift-fast`'s `frame_bench` ran `realesr-animevideov3-x2` at 1280×720 at 10.2–10.4 fps instead of 3.9–8.3, and `realesrgan-x4plus` 2.1× faster (busy machine; A/B runs alternated). |
| `0002-vulkan-report-allocation-failures` | Failed GPU allocations become errors (`-100`) from `Net::load_model` and `Extractor::extract`. Before, ncnn skipped the upload or bound a dummy buffer, and returned success with wrong output; a failure while a device was created, or of the staging buffer of a layer's input, crashed the process (the latter by a division by zero on x86). `kinolift-ncnn`'s `fault_injection` test fails each allocation in turn. |
| `0003-simplevk-strict-driver-loading` | A Vulkan driver the application names is the only one tried, and its path is UTF-8 on Windows (`LoadLibraryW`). On macOS no library is looked up by bare name, so nothing in the current directory can be loaded. |
| `0004-log-sink` | ncnn's messages go through a sink the application can replace (`kinolift_ncnn::set_native_log_handler`); without one, errors still go to stderr, and the Vulkan device table is no longer printed. |

The scripts accept the ncnn checkout in two states only: the pinned commit (they apply the patches,
all or nothing, with one `git apply`) or the pinned commit with exactly these patches (compared as
git trees, so any other edit or untracked file stops the build).

Each patch is pinned by SHA-256 in `tools/ncnn/patches/SHA256SUMS`, one line per patch in the
order they apply, in `sha256sum`'s format (so `sha256sum -c SHA256SUMS`, or `shasum -a 256 -c
SHA256SUMS` on macOS, checks the files). It is the only list: `build.sh`, `build.ps1` and
`kinolift-ncnn-sys/build.rs` all read it. A patch file that does not match its line, or that has
no line, stops both scripts. The pins are part of every install's fingerprint, so a changed pin
rebuilds every install, and the stamp records them. `kinolift-ncnn-sys` refuses to compile against
ncnn headers that lack the patches (`KINOLIFT_NCNN_PATCH_000N`), and against an install whose
stamp records other patch revisions (an old install, or a cache restored from before a patch
changed), with a message to run the build script again. A cache of installs must therefore be
keyed on `tools/ncnn/patches` as well as the scripts. `tools/ncnn/patches/.gitattributes` keeps
the patches and `SHA256SUMS` byte for byte on Windows.

To change a patch: edit the pinned source in `third_party/ncnn/<tag>/src`, regenerate the patch
with `git diff` against the tree of the patches before it, rewrite the pins with
`cd tools/ncnn/patches && shasum -a 256 *.patch > SHA256SUMS` (or `sha256sum`; lowercase hex, in
the order the patches apply, which their numbers give), and run `tools/ncnn/build.sh`. To add a
patch, also define its `KINOLIFT_NCNN_PATCH_000N` marker in an installed header and add it to
`MARKERS` in `crates/kinolift-ncnn-sys/build/patch_pins.rs`; `kinolift-ncnn`'s
`tests/patch_pins.rs` checks that the pins, the patch files and the markers agree.

## macOS and Linux: `build.sh`

Requirements: git, CMake ≥ 3.10, and a C++14 compiler such as GCC ≥ 5, Clang ≥ 3.4 or Apple clang
(the pinned glslang needs C++14; ncnn itself is C++11). Ninja is used when on `PATH`, Make
otherwise. It runs on the bash 3.2 that ships with macOS.

```sh
tools/ncnn/build.sh                       # host triple (aarch64-apple-darwin, x86_64-unknown-linux-gnu, ...)
tools/ncnn/build.sh --universal           # macOS: both aarch64- and x86_64-apple-darwin
tools/ncnn/build.sh --arch x86_64         # macOS: the other architecture only
tools/ncnn/build.sh --force               # rebuild even if the stamp matches
tools/ncnn/build.sh --lto                 # NCNN_ENABLE_LTO (only if the final link uses the same clang)
tools/ncnn/build.sh --cxx-stdlib libc++   # Linux with clang: build against libc++
tools/ncnn/build.sh --source-only         # the patched source only, build nothing (no CMake needed)
```

On macOS the deployment target is 11.0 for arm64 and 10.12 for x86_64, or `MACOSX_DEPLOYMENT_TARGET`
if set. The script is idempotent. `third_party/ncnn/20261020/<triple>/kinolift-ncnn-build.txt`
records a fingerprint (pins, patch hashes, `CONFIG_REVISION`, triple, compiler target, requested
C++ standard library, toolchain file), and a matching install is left alone without fetching or
checking the source at all. The libraries' architecture is checked before anything is installed.
An interrupted or failed install is left as `<triple>.partial` for inspection; the next run stops
on it before any other work.

**The source alone.** `--source-only` leaves `third_party/ncnn/20261020/src` as a build would
(fetched, verified and patched), builds nothing and leaves the installs alone. It needs git, but
neither CMake nor a compiler, and refuses the build options. The source is what
`tests/windows-compile.sh` and `kinolift-hw`'s ncnn drift tests read. CI caches only the installs,
so its Linux x86_64 test job runs `--source-only` and then both, with
`KINOLIFT_REQUIRE_NCNN_SOURCE=1` so that a missing source fails the drift tests instead of
skipping them.

**Linux cross builds.** On Linux the compiler decides the architecture, so `--arch` for anything
but the host needs a cross toolchain: set `CMAKE_TOOLCHAIN_FILE` (and `CC`/`CXX`), which the script
passes to CMake. Without one it stops.

**C++ standard library.** ncnn, the `kinolift-ncnn-sys` shim and the final link must use the same
one. The stamp records the library the archives were compiled against (`cxx_stdlib=libc++` or
`libstdc++`), and `kinolift-ncnn-sys/build.rs` compiles the shim against it and links it. On
Linux the default is the compiler's own (libstdc++ for GCC and most clang builds); for libc++,
build with clang and `--cxx-stdlib libc++`. `KINOLIFT_NCNN_CXX_STDLIB` (`c++` or `stdc++`) is only
needed for an install made some other way, and must agree with the stamp when there is one.

**Tests.** `tools/ncnn/tests/build-sh.sh` runs copies of `build.sh` against stub `uname`, `git`,
`cmake`, `c++` and `readelf` that emulate a Linux host: no network, no compiler, a few seconds,
bash 3.2 or newer. It checks what the script refuses before doing any work (a cross `--arch`
without a toolchain, a stale `.partial`, libc++ without clang, an edited or unlisted patch, a
missing `SHA256SUMS` or a malformed, uppercase or repeated line in it), what it passes to CMake,
that an archive of the wrong architecture or an install without libraries is never swapped in,
that an up-to-date install calls neither git nor CMake, what the stamp records (the pins, in
order, also from a CRLF `SHA256SUMS`), that an install built from other patch revisions is
rebuilt, that neither script holds pins of its own, and that `--source-only` fetches and patches
the source without CMake, builds nothing and refuses the build options. Its work directory under
`$TMPDIR` is printed and kept. CI runs it in the scripts job.

`tools/ncnn/tests/windows-compile.sh` compiles the code only a Windows build would otherwise see
with a MinGW-w64 cross compiler (`x86_64-w64-mingw32-g++`, on Debian and Ubuntu its `-posix`
variant when installed, or `CXX_WINDOWS`): the shim's `_WIN32` branches with and without the fault
hooks and after a full `<windows.h>`, without a single warning, and ncnn's `simplevk.cpp` as the
patches leave it, without a warning on a line they add (upstream has warnings of its own). It
needs the patched source (`build.sh --source-only` fetches it when only an install is at hand) and
an install from `build.sh`, takes a few seconds and writes nothing; exit status 77 means a
requirement is missing. CI runs it on Linux x86_64, where 77 fails the job. It checks compilation
only: running the Windows code takes a Windows machine.

**Universal macOS apps.** ncnn's generated `platform.h` differs per architecture
(`NCNN_ARM82*` vs `NCNN_AVX*`), so the archives cannot be merged with `lipo`. The script refuses to
do so. Build Kinolift for `aarch64-apple-darwin` and `x86_64-apple-darwin` separately and
`lipo -create` the final executables. The x86_64 slice has been built and its full test suite run
under Rosetta 2, including the GPU (MoltenVK x86_64 slice) and CPU live tests.

## Windows: `build.ps1`

Requirements: git, Visual Studio 2022 or newer (or its Build Tools) with the "Desktop development
with C++" workload (and "MSVC ARM64 build tools" for `-Arch ARM64`), and CMake ≥ 3.21 for Visual
Studio 2022 or ≥ 4.2 for Visual Studio 2026. PowerShell 7 (`pwsh`) or Windows PowerShell 5.1.

```powershell
pwsh tools/ncnn/build.ps1                    # x86_64-pc-windows-msvc
pwsh tools/ncnn/build.ps1 -Arch ARM64        # aarch64-pc-windows-msvc
pwsh tools/ncnn/build.ps1 -Force
pwsh tools/ncnn/build.ps1 -Generator Ninja   # any shell: enters the developer environment for -Arch
```

The generator is never hard-coded. By default `vswhere` finds the newest Visual Studio with the C++
tools for `-Arch` and the script picks its generator (`Visual Studio 17 2022` or
`Visual Studio 18 2026`); for a Visual Studio newer than the script, CMake chooses. `-Generator` or
`CMAKE_GENERATOR` override that. `-A` is passed only to Visual Studio generators. For other
generators the script enters the Visual Studio developer environment for `-Arch` (or checks that
the active one targets it) and checks the architecture of the compiler CMake found. A build tree
configured with another generator stops the build with a message instead of being reused.

It differs from the Unix build in two ways, both forced by MSVC:

- **OpenMP**: `NCNN_SIMPLEOMP` passes `-fopenmp`, which `cl.exe` rejects. The Windows build uses
  MSVC's OpenMP instead (`/openmp`, so `vcomp.lib` and `VCOMP140.DLL` at run time). That DLL ships
  with the Visual C++ Redistributable the installer must include anyway.
- **CRT**: `/MD` (`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL`), matching rustc's default for
  `*-pc-windows-msvc` and the `cc` crate. A `/MT` or `/MDd` ncnn fails at link time with LNK2038.

The Vulkan driver is `vulkan-1.dll`, the loader that every NVIDIA, AMD and Intel driver installs.
ncnn `LoadLibrary`s it at run time, so nothing Vulkan-related is linked or shipped.

**Status:** `build.ps1` has not been run on Windows in this revision; no Windows machine was
available. What is verified: the Rust side type-checks and passes clippy for
`x86_64-pc-windows-msvc` (`KINOLIFT_NCNN_SKIP_LINK=1`); the bindings' layout assertions hold on
that target; the CMake options were checked against ncnn 20261020's `CMakeLists.txt`; and the
Windows-specific logic (Intel and NVIDIA driver-version decoding) is unit-tested with recorded
fixtures. The first Windows run should be `pwsh tools/ncnn/build.ps1`, then
`cargo test -p kinolift-ncnn-sys -p kinolift-ncnn`.

In CI, the test and package jobs build with `build.ps1` on `windows-2022` (Visual Studio 2022, the
image the release is built on). The `windows-vs2026` job runs on `windows-latest`, whose only
Visual Studio is 2026: it builds ncnn from scratch with the generator `build.ps1` picks, checks
that a build tree is not reused with another generator, builds again with Ninja and runs
`kinolift-ncnn`'s tests against the result with Mesa's lavapipe. It runs on main, weekly and on
demand, and must have passed once before a release is tagged.

## Cross-target type checking

```sh
rustup target add x86_64-pc-windows-msvc x86_64-unknown-linux-gnu
KINOLIFT_NCNN_SKIP_LINK=1 cargo check  -p kinolift-ncnn-sys -p kinolift-ncnn --all-targets --target x86_64-pc-windows-msvc
KINOLIFT_NCNN_SKIP_LINK=1 cargo clippy -p kinolift-ncnn-sys -p kinolift-ncnn --all-targets --target x86_64-unknown-linux-gnu
```

## Bindings

```sh
cargo install bindgen-cli --version 0.73.2 --locked
rustup component add rustfmt   # formats the output; the script fails without it
LIBCLANG_PATH=/Library/Developer/CommandLineTools/usr/lib tools/ncnn/gen-bindings.sh
tools/ncnn/gen-bindings.sh --check
```

The input is `crates/kinolift-ncnn-sys/shim/kl_shim.h` (which includes `ncnn/c_api.h`) from the
host install. The allowlist is `ncnn_*` and `kl_*`; libc `FILE` types are blocklisted, and so is
the one function that uses them.
