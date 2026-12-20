# Packaging, installation, distribution and updates (research as of 2026-12-20)

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

Everything below was checked on 2026-12-20 with the gh API, PyPI, download.pytorch.org, live HTTP probes and vendor docs. Anything that could not be confirmed is marked UNVERIFIED.

## 1. How comparable apps ship a heavy ML runtime

- **ComfyUI Desktop.** The old repo, [Comfy-Org/desktop](https://github.com/Comfy-Org/desktop) (2,354★, GPL-3.0), was archived on 2026-06-26. Its replacement is [Comfy-Org/Comfy-Desktop](https://github.com/Comfy-Org/Comfy-Desktop) (971★, v1.3.0 on 2026-12-15).
  - **Old approach:** Electron plus a bundled uv that ran pip installs on first launch.
  - **New approach:** a relocatable Python with PyTorch and the GPU wheels already installed. Their README says "No pip/uv failures, no CUDA roulette at install time."
  - **Torch stacks:** a remote [torch-stack manifest](https://github.com/Comfy-Org/Comfy-Desktop/blob/main/docs/torch-index-stacks.md) lists them, hosted on R2 with a GCS mirror that is reachable from China. Validation rejects anything it doesn't recognise, and the manifest says *what* to install, never *where from*. Each entry carries a supported NVIDIA compute-capability range. Windows ROCm comes from AMD's index.
  - **Mac repair:** [macRepair.ts](https://github.com/Comfy-Org/Comfy-Desktop/blob/main/src/main/sources/standalone/macRepair.ts) runs `xattr -dr com.apple.quarantine` and ad-hoc re-signs Mach-O files.
  - **Lesson:** resolving packages at first run was the main failure mode. They moved to prebuilt, transactional environments with rollback.
- **Stability Matrix** ([9,158★, AGPL-3.0](https://github.com/LykosAI/StabilityMatrix), v2.17.0 on 2026-11-24, 105–136 MB). It bundles uv 0.12.5. Its [CHANGELOG](https://github.com/LykosAI/StabilityMatrix/blob/main/CHANGELOG.md) records:
  - Windows builds were signed only recently, to stop SmartScreen warnings.
  - A UI for managing the uv cache was added.
  - Fixed: mismatched torch/torchvision on Windows ROCm, and "uv not found" on Linux/macOS caused by PATH.
  - `UV_SYSTEM_CERTS` for corporate certificates.
- **InvokeAI launcher** ([59★, Apache-2.0](https://github.com/invoke-ai/launcher), v1.9.0-post.1 on 2026-12-05, 108–139 MB). It already ships a Windows arm64 build. Electron plus bundled uv. [pins.json](https://github.com/invoke-ai/InvokeAI/blob/main/pins.json) pins Python 3.12, cu130 and xpu, and pulls Linux ROCm from AMD's index. The user picks the GPU and confirms it. Index credentials are passed through environment variables, never argv.
- **Pinokio** ([8,501★, MIT](https://github.com/pinokiocomputer/pinokio), v8.4.1, about 150 MB). It installs conda, uv, CUDA, git and ffmpeg itself ([kernel/bin](https://github.com/pinokiocomputer/pinokiod)). Very flexible, but heavy.
- **Upscayl** ([54,589★, AGPL-3.0](https://github.com/upscayl/upscayl)). Electron plus an [ncnn-Vulkan binary](https://github.com/upscayl/upscayl-ncnn) of 2–9 MB.
  - The last release is **v2.15.0 from 2024-12-25**, about two years old. Installers are 237–367 MB.
  - It ships on Flathub, Snap, AUR and brew.
  - The most-discussed issues are "INVALID GPU OR FAILED" ([#326](https://github.com/upscayl/upscayl/issues/326)) and native Windows ARM ([#834](https://github.com/upscayl/upscayl/issues/834)). iGPUs are unreliable.
- **video2x** ([23,176★, AGPL-3.0](https://github.com/k4yt3x/video2x)). Qt6, ncnn, FFmpeg and libplacebo. The last release is 6.4.0 from 2025-01-24 (188–220 MB). It needs AVX2 and Vulkan.
- **LM Studio.** A small app plus downloadable "runtime extension packs" (llama.cpp CPU/CUDA/Vulkan/ROCm/Metal, plus MLX). It upgrades the CUDA runtime automatically when the driver supports it and deletes least-recently-used packs ([changelog](https://lmstudio.ai/changelog), [NVIDIA](https://blogs.nvidia.com/blog/ai-decoded-lm-studio)). **This is the model to copy.**
- **Topaz.** Models download on demand into a folder the user can move. Users keep asking for offline model packs and complain about re-downloads ([thread](https://community.topazlabs.com/t/offline-model-downloads/41913)).

**Gap:** both open-source video/image upscalers have stalled since early 2025.

## 2. Tauri 2 with a managed Python runtime

### Current versions

| Component | Version | Notes |
|---|---|---|
| Tauri | 2.13.1 (2026-12-12) | 3.0.0-alpha.7 exists; stay on 2.x |
| uv | 0.14.0 (2026-12-17) | 14–17 MB per OS |
| python-build-standalone | 20261215 | CPython 3.12.16 "install_only_stripped" is 21–30 MB |
| torch | 2.16.0 (2026-12-17) | |

### Which torch wheel each GPU gets

Checked by probing download.pytorch.org directly.

| Target | What exists (2026-12-20) | Size |
|---|---|---|
| NVIDIA (Windows/Linux) | cu132, cu134, cu135. PyPI's default build is cu132. | Windows: torch 570 MB + cuDNN 407 + cuSPARSELt 157 + cuFFT 166 + cuBLAS (Windows size UNVERIFIED, Linux is 405 MB). Roughly **2–2.5 GB download**. Windows wheels now pull NVIDIA libraries as separate wheels too. |
| Pascal/Maxwell NVIDIA | cu126 stops at torch 2.14.1 | Needs a "legacy" pin |
| AMD Linux | rocm10.1 / rocm10.2 | 1.6 GB wheel |
| AMD Windows | Not on pytorch.org. [AMD multi-arch index](https://repo.amd.com/rocm/whl-multi-arch/) has torch 2.12.0+rocm7.14.1 win_amd64, plus per-architecture `amd-torch-device-gfx10xx…gfx12xx` packages | |
| Intel | xpu, for Linux and Windows | 810 MB Windows wheel |
| Apple Silicon | PyPI default | 125 MB |
| **Intel Macs** | The last macOS x86_64 torch is **2.2.2**. onnxruntime 1.32.0 has no x86_64 macOS wheel either. | Intel Macs therefore get the ncnn-Vulkan (MoltenVK) or CPU tier only. |
| CPU | win_amd64, win_arm64, linux x86_64/arm64 | |

### Don't rely on `uv --torch-backend=auto`

- It works only in the `uv pip` interface ([docs](https://docs.astral.sh/uv/guides/integration/pytorch/)).
- Its [detection order](https://github.com/astral-sh/uv/blob/main/crates/uv-torch/src/accelerator.rs) is: NVIDIA driver, then `rocm_agent_enumerator`, then the Intel PCI vendor ID.
  - AMD needs ROCm already installed, so Windows and stock-Linux AMD machines are missed.
  - Any Intel iGPU is treated as XPU.
- uv 0.14's backend table stops at cu132 and rocm7.2.

Do detection in Rust instead: NVML gives driver version and compute capability; DXGI/Vulkan give vendor, VRAM and device ID; device-ID tables give the AMD gfx architecture and separate Arc from legacy Intel iGPUs. Then choose explicit stacks from a signed remote manifest.

### Recommended architecture

- **The installer works on its own.** It contains:
  - the Tauri shell and Rust core;
  - **uv as `externalBin`**, named `uv-x86_64-pc-windows-msvc.exe` or `uv-aarch64-apple-darwin` (get the triple with `rustc --print host-tuple`, per the [sidecar docs](https://v2.tauri.app/develop/sidecar/));
  - an LGPL FFmpeg;
  - an ncnn-Vulkan worker with Real-ESRGAN/RealCUGAN models.

  So the first launch works offline on any Vulkan GPU or CPU. Target size is about 100 MB or less.
- **Acceleration packs download on demand.**
  - One `pyproject` with conflicting extras: `cpu`, `cu126-legacy`, `cu13x`, `rocm-linux`, `rocm-win`, `xpu`, `mps`. Use `explicit=true` indexes and a single `uv.lock`, which records hashes.
  - Install with `uv sync --frozen --no-dev --extra X`.
  - Environment variables:
    - `UV_NO_CONFIG=1`, so the user's own config can't interfere.
    - `UV_PYTHON_INSTALL_MIRROR` pointing at our mirror. uv checks the Python download's SHA256 against its embedded [download-metadata.json](https://github.com/astral-sh/uv/blob/main/crates/uv-python-managed/download-metadata.json).
    - `UV_CACHE_DIR` inside app data, `UV_SYSTEM_CERTS=1` and `UV_COMPILE_BYTECODE=1`.
  - Mirror every locked wheel into our own R2 wheelhouse and try it first, with PyPI/pytorch.org as fallback. The hashes make any source safe.
- **Offline / air-gapped install:** a pack containing the PBS tarball, the wheelhouse and the models, plus a minisign-signed SHA256 manifest. Install with `uv sync --offline --find-links`. Split archives so each file stays under GitHub's [2 GiB per-asset limit](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
- **Make installs transactional, as Comfy does:**
  1. Install into `runtimes/<lockhash>-<backend>/`.
  2. Run a self-test: import torch, run a tiny convolution on the device, read free VRAM.
  3. Switch `current.json` atomically.
  4. Keep the previous runtime for rollback.

  "Repair" means re-syncing from the cache. The UI should show the cache and let the user prune it.
- **Disk locations** (use `app_local_data_dir()`):
  - Windows: `%LOCALAPPDATA%` (never Roaming). Keep the root path short because of MAX_PATH. Set `PYTHONUTF8=1` for non-ASCII usernames (UNVERIFIED, but a common problem).
  - macOS: `~/Library/Application Support`, not Caches, which macOS can purge.
  - Linux: `$XDG_DATA_HOME`.
  - The model library should be relocatable, for example to an external drive.
- **Process control:** spawn workers only from Rust. Don't give the webview `shell:allow-spawn`; capabilities only gate the webview.
  - Windows: a Job Object with `KILL_ON_JOB_CLOSE`. Linux: `PR_SET_PDEATHSIG`. macOS: the worker exits when its stdin hits EOF.
  - Never set `RLIMIT_AS` on a CUDA process (UNVERIFIED).
- **IPC:**
  - **Control:** length-prefixed JSON-RPC or msgpack over stdio. At worker startup, `dup` fd 1 to a private fd and point fd 1 at stderr, so stray prints and C-level printf can't corrupt the protocol. stderr carries JSON logs.
  - **Frames:** a shared-memory ring buffer:
    - Linux: an mmap'd file in `/dev/shm`.
    - macOS: an mmap'd file in a private directory.
    - Windows: a named mapping (`CreateFileMappingW` on the Rust side, `mmap.mmap(-1, n, tagname=...)` in Python).

    Use [memmap2](https://github.com/RazrFalcon/memmap2-rs) in Rust. Python reads with `np.frombuffer` → `torch.from_numpy`, with zero copies. Signal "slot ready" over the control channel.
  - **Why shared memory:** a 4K RGB24 frame is 24.9 MB, so 30 fps is 746 MB/s. Pipes become the bottleneck, especially on Windows.
  - **Not iceoryx2:** iceoryx2 0.10.1 has no Intel-Mac or older-glibc wheels (its Linux wheels need glibc 2.34).
- **Rust owns all file I/O.** Python never opens user files, which means fewer macOS privacy prompts.
- **Preview:** render frames from Rust through a custom protocol. Don't depend on webview `<video>` codecs: Linux WebKitGTK needs GStreamer, and Tauri's `bundleMediaFramework` comes with licensing caveats ([AppImage docs](https://v2.tauri.app/distribute/appimage/)).

## 3. Model downloads

- **Current HF libraries:** huggingface_hub 2.8.0 and hf-xet 1.8.2.
  - **hf_transfer is deprecated** ("can't be used anymore"). `HF_XET_HIGH_PERFORMANCE` replaces it.
  - The HF cache uses symlinks, which work poorly on Windows without developer mode ([env docs](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)).
- **Plain HTTPS works with Xet-backed files.** A probe of `resolve/main/...` returns a 302 to `us.aws.cdn.hf.co/xet-bridge…` with `accept-ranges: bytes`. Range requests return 206. `x-linked-etag` is the file's SHA256 and `x-linked-size` its size.
  - So write the downloader in Rust with reqwest: parallel ranged chunks, a resume journal, streaming SHA256 check, atomic rename.
  - Store files content-addressed (`blobs/sha256/…`). No Python or symlinks needed.
  - The [hf-hub crate](https://crates.io/crates/hf-hub) (1.0.0) is an option.
- **Model sizes** ([numz/SeedVR2_comfyUI](https://huggingface.co/numz/SeedVR2_comfyUI), Apache-2.0, ungated):

  | File | Size |
  |---|---|
  | 3B fp8 | 3.39 GB |
  | 3B fp16 | 6.78 GB |
  | 7B fp8 | 8.24 GB |
  | 7B fp16 | 16.48 GB |
  | VAE | 0.50 GB |

  ByteDance-Seed/SeedVR2-3B/7B and FlashVSR-v1.1 are also Apache-2.0 and ungated.
- **Signed model manifest** (ed25519/minisign, the same scheme as the Tauri updater). Each entry has repo, **pinned commit**, path, size, sha256, SPDX license and a VRAM class. Mirrors (hf-mirror.com, ModelScope, our R2) are safe because the hash is the authority.
- **Before downloading:** check free space on the *target* volume (size + staging + 10%). Reject FAT32 for files over 4 GB and warn on network drives.
- **License UX:** show the SPDX license and source link before downloading. Require an explicit checkbox for non-commercial or non-OSI licenses. For gated repos, keep the token in the OS keychain and pass it through env, never argv.

## 4. Signing, notarization, updates and CI

### macOS

- Developer ID signing and notarization run through Tauri's environment variables (`APPLE_API_KEY`, `APPLE_API_ISSUER`, `APPLE_API_KEY_PATH`) ([docs](https://v2.tauri.app/distribute/sign/macos/)).
- Tauri's config schema defaults `hardenedRuntime` to **true**.
- [tauri-bundler's macos/app.rs](https://github.com/tauri-apps/tauri/blob/dev/crates/tauri-bundler/src/bundle/macos/app.rs) signs `frameworks` and `externalBin` inside-out, but **does not sign files copied through `resources`**. Unsigned dylibs fail notarization ([Apple forum](https://developer.apple.com/forums/thread/724916)).
  - So pre-sign any Mach-O there (`--options runtime --timestamp`), or ship it as externalBin or frameworks.
- The runtime downloaded later lives outside the .app. Our own downloader writes it, so it has no quarantine flag, and it runs as a separate non-hardened process. No notarization is needed for it.
  - Still run the Comfy-style repair (strip quarantine, ad-hoc sign) on offline packs a user downloaded in a browser.
  - Never embed Python inside the hardened app process (library validation will block it).

### Windows

- **[Azure Artifact Signing](https://azure.microsoft.com/en-us/pricing/details/artifact-signing/)** (formerly Trusted Signing). Microsoft's FAQ says the Basic plan is $9.99/month and unchanged from Trusted Signing, but the pricing page itself shows only placeholders, so confirm the price in the calculator.
  - Eligibility: organisations in the US/CA/EU/UK, individuals in the US/CA ([Q&A](https://learn.microsoft.com/en-us/answers/questions/5810735/cant-create-a-new-trusted-signing-individual-ident), UNVERIFIED as official policy).
- **Otherwise: [SignPath Foundation](https://signpath.org/terms)**, free for open source. Conditions:
  - The publisher shows as "SignPath Foundation".
  - The license must be OSI-approved, with **no commercial dual-licensing**.
  - MFA for the team, builds verifiable from CI, manual approval for every release, and a "Code signing policy" page on the project site.
- Tauri's `signCommand` supports `artifact-signing-cli`, relic, or any custom command ([docs](https://v2.tauri.app/distribute/sign/windows/)).
- EV certificates no longer give instant SmartScreen reputation.
- **Risk: Smart App Control** blocks unsigned `.pyd`/`.dll` files ([MS](https://support.microsoft.com/en-US/Windows/Security/Threat-Malware-Protection/smart-app-control-has-blocked-part-of-this-app), [report](https://www.mql5.com/en/forum/521343)). Test on a VM with SAC turned on, detect it, and consider signing the runtime binaries we redistribute. Whether PBS and torch DLLs are already signed is UNVERIFIED.

### Linux

- AppImage built on ubuntu-22.04 (70 MB or more), plus .deb and .rpm.
- Flatpak later. [Flathub](https://docs.flathub.org/docs/for-app-authors/requirements) forbids prebuilt binaries in the submission and says nothing about runtime downloads; ask its reviewers (UNVERIFIED).

### Updates

- [Updater plugin](https://v2.tauri.app/plugin/updater/): signatures are mandatory and can't be disabled. Use `createUpdaterArtifacts: true` and a static `latest.json` keyed `darwin-aarch64`, `darwin-x86_64`, `windows-x86_64`, `windows-aarch64`, `linux-x86_64`.
- NSIS defaults to a `currentUser` install. The updater can't update deb/rpm packages.
- Runtime packs and models update through their own manifests, separate from the app.

### CI matrix

- [tauri-action v1.0.1](https://github.com/tauri-apps/tauri-action) (2026-12-17).
- Runners confirmed in [runner-images](https://github.com/actions/runner-images):

  | Target | Runner |
  |---|---|
  | macOS arm64 | `macos-15` / `macos-26` |
  | macOS x64 | `macos-15-intel` / `macos-26-intel` |
  | Windows x64 | `windows-2025` |
  | Windows arm64 | `windows-11-arm` |
  | Linux | `ubuntu-22.04` and `ubuntu-22.04-arm` |

- A self-hosted smoke test on each GPU vendor (NVIDIA, AMD, Intel, Apple) should gate promotion of every runtime manifest.

## 5. FFmpeg

- **Current release:** 9.1 (2026-11-20).
- **[BtbN builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds)** (now under the FFmpeg-Builds org, 12,187★, MIT scripts):
  - Daily builds for win64, winarm64, linux64 and linuxarm64. **No macOS.**
  - In `scripts.d`, x264/x265 are disabled for `lgpl*`, while ffnvcodec (NVENC/NVDEC), AMF, oneVPL (QSV, x86 only), VAAPI, Vulkan, libplacebo, SVT-AV1 and openh264 are enabled.
  - n9.1 lgpl-shared sizes: win64 78 MB, linux64 47 MB.
- **Other sources:**

  | Source | License | Platforms / notes |
  |---|---|---|
  | [Gyan](https://www.gyan.dev/ffmpeg/builds/) | GPLv3 only | Windows |
  | [evermeet](https://evermeet.cx/ffmpeg/) | GPL | Intel Mac only, "no Apple Silicon" planned, not notarized |
  | [martin-riedl](https://ffmpeg.martin-riedl.de/) | Includes x264/x265 (GPL) | macOS arm64 + Intel, signed and notarized. Intel snapshot builds ended January 2026; Intel release builds end January 2027 |
  | [ffmpeg-static](https://github.com/eugeneware/ffmpeg-static) | GPL-3.0 | Stuck at FFmpeg 6.1.1 |

- **License compatibility:**
  - A GPLv3 FFmpeg is compatible with the AGPL-3.0 app.
  - The **Apache-2.0 library must not link a GPL FFmpeg**, because the combined work would have to be GPLv3. Dynamic LGPL linking or a separate CLI process is fine.
  - nonfree builds (fdk-aac, libnpp, cuda-nvcc) can never be redistributed.
  - [LGPL checklist](https://ffmpeg.org/legal.html): no `--enable-gpl` or `--enable-nonfree`, dynamic linking, ship the matching source and configure line, credit FFmpeg, don't obfuscate DLL names.
- **What LGPL costs:** only the x264/x265 software encoders. Hardware encoders cover H.264/HEVC (NVENC, AMF, QSV, VideoToolbox, VAAPI), and SVT-AV1, ProRes (`prores_ks`) and an FFV1 archival master are all LGPL.
  - Offer an optional, opt-in GPL codec pack for the app only.
  - Codec patent questions (H.264/HEVC/AAC) are UNVERIFIED; consult counsel.

## Recommended plan

1. **M0:** Tauri 2.13 shell + Rust core. Build FFmpeg 9.1 LGPL shared libraries ourselves in CI: BtbN scripts for Windows/Linux, a custom macOS script with VideoToolbox. Link them with [ffmpeg-next 9.1.0](https://crates.io/crates/ffmpeg-next) and keep a CLI fallback. Bundle the ncnn-Vulkan tier and uv.
2. **M1:** Rust GPU detection, a signed stack manifest, uv.lock acceleration packs with our wheelhouse mirror, transactional install, self-test and rollback, a Rust model downloader, and shared-memory IPC.
3. **M2:** Developer ID notarization; SignPath or Artifact Signing; updater; release matrix for macOS arm64/x64, Windows x64 and Linux x64 (AppImage/deb/rpm). Add Windows/Linux arm64 as CPU/ncnn-only builds.
4. **M3:** Offline packs, mirrors, Flatpak, opt-in GPL codec pack, and a self-hosted GPU test farm.
