# Kinolift: adversarial review of both proposals and the recommended v1 architecture (2026-12-20)

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

## 0. Verdict

Neither proposal ships as written.

- **Native-first gets the core right.** Its fast tier needs no Python, runs first, and is the universal guarantee. Its problems are too many fast-tier runtimes (ncnn, ORT with four execution providers, and wgpu), a fragile single uv lock, and a mux design that silently depends on GPL mkvmerge or never says how timestamps get restored.
- **Runtime-first gets runtime management and the Python worker right.** But it schedules the fast tier for M6 and routes the fast models through torch/spandrel. Under that design, an NVIDIA user's first result waits on a 2–2.5 GB download. That is exactly the "Python dependency hell" trap Upscayl's maintainer warned about.
- **Both proposals:**
  - overstate AMD on Windows;
  - ignore GPU watchdog timeouts (TDR), which crash a GPU with plenty of free memory just as reliably as running out of memory does;
  - ignore hybrid-GPU device matching;
  - under-budget host RAM when BlockSwap is active;
  - leave "never OOM-crash" undefined, so nobody can test it.

The hybrid below fixes all of these.

---

## 1. Facts re-checked on 2026-12-20 (corrections in bold)

| Claim | Finding | Source |
|---|---|---|
| TheRock: Windows RDNA1–4 are "Release Ready" | The table does say that. **But the same file warns "not yet stable for production use", and "Build Passing… does not imply the runtime is functional".** TheRock's Windows doc says Windows support "is relatively new and is not yet mature". amdsmi, rocm_smi and rocminfo are all unsupported on Windows. | [SUPPORTED_GPUS.md](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md), [windows_support.md](https://github.com/ROCm/TheRock/blob/main/docs/development/windows_support.md) |
| AMD's official Windows PyTorch support | **Only gfx1100, gfx1101, gfx1200 and gfx1201 (RX 7900/7700, RX 9060/9070), on PyTorch 2.9, Python 3.12 and ROCm 7.2.1.** The page says "the entire ROCm stack is not yet supported on Windows". It conflicts with the ROCm 10.1 release notes (2026-10-05), which list PyTorch 2.14.0 on Windows **on Windows 11 25H2 only**. | [AMD Windows matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html), [ROCm 10.1 notes](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html) |
| Windows torch.compile on AMD | Triton on Windows is nightly-only (triton-windows), so stable builds must run eager. AOTriton (used for SDPA) is supported. | [TheRock pytorch README](https://github.com/ROCm/TheRock/blob/main/external-builds/pytorch/README.md) |
| torch 2.16 | Released 2026-12-17. Stable CUDA is 13.2; the architectures are 7.5, 8.0, 8.6, 9.0, 10.0 and 12.0, **SASS only (no PTX)**. MPS needs **macOS 15+**. Python ≥3.11. | [v2.16.0](https://github.com/pytorch/pytorch/releases/tag/v2.16.0), [RELEASE.md](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) |
| Legacy NVIDIA | The 2.14.1 cu126 wheels exist (cp312 on Windows, Linux x86_64 and aarch64). `TORCH_CUDA_ARCH_LIST` for 12.6 is {50, 60, 70, 75, 80, 86, 90}. 6.1 and 5.2 cards run the sm_60 and sm_50 SASS (same-major binary compatibility). Driver R580 is the **last branch** for Maxwell, Pascal and Volta, so **gate on compute capability, not on driver version**. | [build_env_setup.py@v2.14.1](https://github.com/pytorch/pytorch/blob/v2.14.1/.ci/manywheel/build_env_setup.py), [download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126/torch/), [Tom's Hardware](https://www.tomshardware.com/pc-components/gpu-drivers/nvidia-to-axe-maxwell-pascal-and-volta-gpus-with-end-of-driver-support-580-series-drivers-will-be-the-last-to-support-gtx-900-and-1000-cards) |
| **New failure mode: SASS-only wheels** | A GPU architecture newer than 12.0 will not run torch 2.16 at all. No JIT fallback exists without PTX. The manifest must handle "unknown compute capability" as "try the newest stack, require the self-test to pass, else fall back to the fast tier". | Same RELEASE.md |
| **Linux glibc floor** | Torch wheels are **manylinux_2_28** (RELEASE.md's "glibc 2.17" line is stale). An AppImage built on ubuntu-22.04 needs glibc ≥2.35, so the app's floor is Ubuntu 22.04 / Debian 12 / RHEL 9. | [whl/rocm10.2 index](https://download.pytorch.org/whl/rocm10.2/torch/) |
| XPU on Windows | torch 2.16.0+xpu wheels exist for win_amd64, cp311–cp315. | [whl/xpu](https://download.pytorch.org/whl/xpu/torch/) |
| Intel Mac | The last x86_64 macOS torch is 2.2.2 (PyPI). | PyPI |
| ncnn 20261020 | `ncnn-20261020-macos-vulkan.zip` (17.4 MB) is a **universal x86_64+arm64** static library. New this release: Vulkan int8 paths, and `NCNN_VALIDATION` is on by default. MoltenVK v1.4.2 is dated 2026-07-24. **Plan to ship and sign `libMoltenVK.dylib` in Frameworks ourselves** (UNVERIFIED whether ncnn's static library embeds it). | [ncnn release](https://github.com/Tencent/ncnn/releases/tag/20261020), [MoltenVK](https://github.com/KhronosGroup/MoltenVK/releases) |
| Real-ESRGAN-ncnn-vulkan | The LICENSE file is MIT (the GitHub API reports NOASSERTION). Last release v0.2.0 (2022-04-24). The repo is effectively dormant, so we own this code. | [repo](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) |
| SeedVR2 on MPS | ComfyUI #15053 (open): 3B fp16 tiled VAE reached **73–88 GB** on MPS and hit OOM. The reporter traced it to `run_temporal_chunks`; once that was removed in nightly (2026-09-30 comment), memory stayed low. **Conclusion: the VAE's temporal chunking is the dangerous part on MPS, not the DiT.** Also open: #16591 (frozen frames every 4th frame), #17014 (fp8 black frames), #17736 (ROCm VAE 3× slower), #17515 (RTX 5090 illegal memory access). | [ComfyUI issues](https://github.com/Comfy-Org/ComfyUI/issues/15053) |
| DirectML | ComfyUI PR #17711 "Remove directml support" closed 2026-11-12. torch-directml is still at 0.2.5.dev240914. | [PR](https://github.com/Comfy-Org/ComfyUI/issues/17711), PyPI |
| **Weights security** | The `ByteDance-Seed/SeedVR2-3B` HF repo ships **`.pth` pickles plus prebuilt apex wheels**. `numz/SeedVR2_comfyUI` and `Comfy-Org/SeedVR2` ship safetensors under apache-2.0, ungated. **Never load a pickle.** Convert in CI once and pin by sha256. | HF API |
| rmcp license | The license is in transition from MIT to Apache-2.0; both are compatible with us. | [LICENSE](https://github.com/modelcontextprotocol/rust-sdk/blob/main/LICENSE) |
| FFmpeg builds | FFmpeg-Builds has n9.1 `lgpl` and `lgpl-shared` for win64, winarm64, linux64 and linuxarm64. **They are rolling "latest" tags, so mirror and pin by hash.** No macOS builds. FFmpeg n9.1 is tagged. | [FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases) |
| MPS on GitHub-hosted runners | Unreliable. `is_available()` has reported true while MPS was unusable. A **self-hosted Apple Silicon runner is mandatory.** | [pytorch#125197](https://github.com/pytorch/pytorch/issues/125197) |

Versions confirmed: uv 0.14.0 (2026-12-17).

---

## 2. Attacks

### Problems in both proposals

1. **"Never OOM-crash" is undefined.** Neither proposal can stop a driver reset or a jetsam kill on the Mac. The testable contract should be:
   - the app process never dies;
   - finished work is never lost;
   - a job either finishes, degrades with a logged reason, or pauses with a coded, actionable error;
   - the app never switches models silently.
2. **Watchdog timeouts are missing from both.**
   - What happens: Windows TDR (about 2 s default), the amdgpu job timeout and the macOS GPU watchdog kill long dispatches regardless of free memory. A big ncnn tile on an iGPU, or a 4K attention kernel on a weak WDDM card, ends in `DEVICE_LOST` / `VK_ERROR_DEVICE_LOST`.
   - Fix: the tile planner must bound **time per dispatch** (calibrated ms/pixel, target under 500 ms) as well as bytes. Never edit `TdrDelay` in the registry ourselves.
3. **Hybrid laptops are ignored.** On Optimus/Enduro machines, Vulkan device 0 is often the iGPU. Match the device across APIs by LUID:
   - DXGI `AdapterLuid`
   - `VkPhysicalDeviceIDProperties.deviceLUID`
   - `cudaDeviceProp.luid`

   On Linux, match by PCI bus ID.
4. **Host RAM is unbudgeted.** BlockSwap or offload of 7B on a 16 GB Windows PC with an 8 GB card thrashes the pagefile, which turns into a slow failure. The memory lease must cover VRAM **and** host RAM. BlockSwap is allowed only if host-free minus the reserve covers the swapped blocks.
5. **16 GB Macs are optimistic in both.**
   - The arithmetic: 3B fp16 is 6.78 GB, plus 0.5 GB VAE, plus activations, against a 0.7 × `recommendedMaxWorkingSetSize` budget (exact value UNVERIFIED, about 10–12 GB).
   - So 16 GB Macs need int8 or GGUF weights **dequantized per layer on MPS**.
   - fp8 storage on MPS under torch 2.14 is UNVERIFIED, so upcast on CPU at load if needed.
   - 8 GB Macs get the fast tier only.
6. **Self-tests only catch black or NaN output, not quality bugs.** Silent failures like FlashVSR skipping LCSA on ROCm, or ComfyUI's every-4th-frame freeze, pass NaN checks. Add a **golden-crop test**: a 64×64×9-frame forward pass compared against a stored CPU fp32 reference (LPIPS ≤ ε), plus a temporal check for frozen frames.
7. **4K output through a pipe.** Both send `rgb48le` to the encoder's stdin, which is about 50 MB per frame at 4K. Convert to `p010`/`yuv444p10` in the worker before encoding (4× fewer bytes). Measure pipe throughput on Windows in M0. If it falls short, the `kl-mux` helper encodes straight from shared memory.
8. **AMD on Windows is labelled "Supported".** Downgrade it:
   - RDNA3/4: Beta (Win11 25H2 only, eager mode).
   - RDNA1/2 and APUs: Experimental.

### Native-first

- **Three fast-tier runtimes plus wgpu is too much support surface.** ORT DirectML is frozen (onnxruntime-directml stopped at 1.24.4), and DirectML is "legacy" in WinML.
  - Cut: ORT down to CPU only, used solely for TransNetV2 (ORT 1.23.2 on Intel Macs, which is the C API floor ort needs).
  - Cut: wgpu from v1.
  - Do pre/post-processing in the worker, or in Rust with SIMD.
- **The NVAPI "disable sysmem fallback" profile is an unverified write to the driver profile.** Detect the condition instead.
- **Mux is unspecified.** Restoring VFR timestamps needs libavformat or mkvmerge, and mkvmerge is GPL.

### Runtime-first

- **Fast tier at M6, through torch: rejected.** It breaks offline first-run and works against the very argument for "works everywhere".
- **TransNetV2 in torch: rejected.** Scene detection must work without the acceleration pack.
- **In-process ffmpeg-next mux: the idea is right, the process is wrong.** The ffmpeg-next README still says "maintenance-only". Isolate it in a helper process.
- **One `uv.lock` with all stacks as conflicting extras is a single point of failure.** Three torch versions and three vendor indexes (one of them AMD's moving multi-arch index) in one lock means one resolve failure blocks every stack. **Use one lock per stack** so each stack is promoted independently.
- **The OOM ladder ends by stepping down a model tier silently.** Quality changes need user consent (`--allow-downgrade`).

---

## 3. Final architecture

```
Tauri app ──in-process──► kinolift-engine (Rust: jobs, SQLite WAL, planner, every file I/O, leases, probe)
   ▲  CLI / MCP attach over the local socket (fd-lock owner election)
   │
   ├─ kl-worker-native   (Rust, ncnn-Vulkan/CPU via our FFI)      ← ships in the installer, works offline
   ├─ kl-worker-torch    (Python 3.12, uv-managed stack)           ← diffusion tier only
   ├─ kl-mux             (Rust + dynamic LGPL libav: pts restore, remux, side data)
   └─ ffmpeg / ffprobe   (LGPL 9.1, pinned by hash; decode, filters, encode)
Frames: memmap2 ring (/dev/shm | private dir | named mapping); control: length-prefixed msgpack on stdio, fd 1 redirected
```

### Decisions

| # | Decision | Choice | Why | Rejected |
|---|---|---|---|---|
| 1 | Shell | Tauri 2.13.x; React 19 + TS | Small installer; Rust core shared with CLI and MCP | Electron |
| 2 | Fast tier | **ncnn-Vulkan → ncnn-CPU only**, Rust worker over `c_api.h` (plus a thin `cc` C++ shim where the C API lacks GPU-device selection; UNVERIFIED) | One runtime, every Vulkan GPU including MoltenVK, Intel Macs and Windows ARM64; reuses `kinolift-plan` directly | ORT multi-EP, wgpu, spandrel-in-torch, C++ worker |
| 3 | Scene detection | `scdet` pre-pass, then TransNetV2 on ORT-CPU (try converting it to ncnn in M1; drop ORT if parity holds) | Must work without the pack | Running it in the torch worker |
| 4 | Quality tier | torch eager, SeedVR2-3B default, 7B gated by memory | Only engine with a SeedVR2 path on CUDA, ROCm, XPU and MPS | ONNX diffusion, MLX in v1, ComfyUI (GPL) |
| 5 | SeedVR2 code | Clean-room port from ByteDance's reference plus the numz node (both Apache). ComfyUI ideas reimplemented, never copied. | GPL-3.0 contamination | Vendoring ComfyUI |
| 6 | Attention / conv | `varlen_attn` on CUDA, batched equal-window SDPA elsewhere; tap-split conv3d wherever the probe fails; `finfo.min` masks; fp32 softmax and norms | Runs on every backend, fp16-safe | flash-attn as a requirement |
| 7 | Weights | safetensors only (fp16, int8, GGUF Q8/Q4), converted and hashed in CI, hosted on our mirror with HF as a pinned-commit fallback | Pickles and apex wheels sit in the upstream repo | Loading `.pth` |
| 8 | Stack selection | Rust probe (NVML compute capability, DXGI, KFD, Level Zero, Metal, Vulkan) feeding a signed `stacks.json`; **one `uv.lock` per stack** | Independent promotion and rollback | `--torch-backend=auto`, a single lock |
| 9 | Runtime install | `uv sync --frozen` into `runtimes/<lockhash>/`, then self-test (numerics plus golden crop), then atomic `current.json`, keeping N-1 | Transactional, repairable | First-run pip, Comfy-style tarballs as the primary path (kept as offline packs) |
| 10 | Memory contract | A lease covers VRAM **and** host RAM; budget = 0.85 × (min(device, OS) − reserve); per-dispatch time cap; calibration fit persisted | Prevents OOM, TDR and thrashing | Byte-only budgets |
| 11 | OOM/TDR ladder | halve tile → VAE tiling → smaller 4n+1 window → BlockSwap (host-budgeted) → quantized weights → **pause with a coded reason and offer a lower tier or the fast tier** | No silent quality change | Automatic model downgrade or automatic CPU |
| 12 | Failure classification | `torch.OutOfMemoryError`; MPS `RuntimeError` "MPS backend out of memory"; worker exit or `DEVICE_LOST` count as a hard failure (−2 rungs); Windows NVIDIA soft OOM when DXGI CurrentUsage > Budget or throughput < 40% of median; 3 failures on one window pause the job | Covers every way a job can die | Retrying forever |
| 13 | Mux | `kl-mux` helper: restores pts from the probe's packet table, copies all streams, writes HDR10/DV side data; **output is never deleted** | VFR and A/V correctness without GPL mkvmerge; crashes stay isolated | mkvmerge, in-process libav |
| 14 | FFmpeg | LGPL 9.1 built in our CI (FFmpeg-Builds scripts for Windows/Linux, our own macOS build with VideoToolbox), hash-pinned; GPL x264/x265 as an opt-in pack | License-clean library crates | Rolling "latest" downloads |
| 15 | Models | Rust ranged downloader, content-addressed blobs, minisign manifest, SPDX licence shown before download | No Python, no symlinks | huggingface_hub |
| 16 | Licences | Library crates and worker: Apache-2.0. App: AGPL-3.0 (this constrains SignPath, which forbids commercial dual-licensing) | Matches the research | — |
| 17 | Mac priority | MPS first. MLX adapter is an R&D track after 1.0, once benchmarked against MPS on M5. | MLX vs MPS speed unverified; MLX ports have 0★ | MLX in v1 |
| 18 | Experimental models | FlashVSR v1.1 only on NVIDIA compute capability ≥8.0, behind a flag; Kandinsky 6 VSR and the rest stay out of v1 | NVIDIA-only kernels | FlashVSR as default |

### Support matrix

| Target | Fast tier | Quality tier (SeedVR2) | Status |
|---|---|---|---|
| Apple Silicon, macOS 15+ | ncnn-Vulkan (MoltenVK) | torch 2.16 MPS; ≥16 GB with int8/GGUF, ≥24 GB with fp16, ≥64 GB for 7B | **Supported** (first platform) |
| Apple Silicon, macOS 14 | ncnn-Vulkan | torch 2.14 MPS (`mps-legacy`) | Experimental |
| Apple Silicon, 8 GB | ncnn-Vulkan | — (estimate shown, blocked) | Fast only |
| Intel Mac | ncnn-Vulkan (universal library) / ncnn-CPU | — (no torch after 2.2.2) | Fast only |
| NVIDIA, compute capability 7.5–12.0, driver ≥580 (Win/Linux) | ncnn-Vulkan | torch 2.16 cu132; bf16 (fp16 on Turing; fp32 if the probe fails, e.g. GTX 16xx) | Supported |
| NVIDIA, compute capability 5.0–7.0 (driver ≤R580) | ncnn-Vulkan | torch 2.14.1 cu126, fp16 or fp32 | Experimental |
| NVIDIA, compute capability >12.0 (unknown) | ncnn-Vulkan | newest stack if the self-test passes | Experimental |
| NVIDIA Kepler and older | ncnn-Vulkan / CPU | — | Fast only |
| AMD RDNA2–4, RDNA3.5, Linux | ncnn-Vulkan | TheRock `[device-gfxN]` torch (upstream rocm10.x for listed archs); fp16 on RDNA2 | Supported (RDNA3/4), Experimental (RDNA1/2) |
| AMD RDNA3/4, Windows 11 25H2 | ncnn-Vulkan | TheRock/AMD index torch 2.14/2.15, eager | **Beta** |
| AMD RDNA1/2 and APUs, Windows | ncnn-Vulkan | same | Experimental |
| AMD GCN/Polaris | ncnn-Vulkan | — | Fast only |
| Intel Arc A/B, Core Ultra (Win/Linux) | ncnn-Vulkan | torch 2.16 XPU | Supported (B-series, Lunar/Arrow Lake), Experimental (A-series) |
| Intel Iris Xe/UHD | ncnn-Vulkan / CPU | — | Fast only |
| Windows ARM64 | ncnn-Vulkan (Adreno) / CPU | — | Fast only |
| CPU only, or VM without Vulkan | ncnn-CPU (AVX2 where available) | torch CPU, opt-in only after an estimate (UNVERIFIED speed; expect hours per minute of video) | Last resort |

### Repo layout

```
crates/
  kinolift-plan      (exists: 4n+1, tiles, blend, cost model)
  kinolift-proto     (serde+schemars → generated Py/TS types)
  kinolift-hw        (probe; [lints] unsafe=deny, audited FFI modules)
  kinolift-shm       (memmap2 ring)
  kinolift-media     (ffmpeg/ffprobe processes, probe card)
  kinolift-scene
  kinolift-runtime   (stacks, uv, transactions, self-test)
  kinolift-models    (manifest, downloader)
  kinolift-store     (SQLite WAL)
  kinolift-jobs
  kinolift-engine
  kinolift-ncnn-sys  (cmake ncnn@20261020 + bindgen)
  kinolift-cli
  kinolift-mcp
bins/
  kl-worker-native
  kl-mux
python/kinolift_worker/{protocol,devices,ops,models/{seedvr2,flashvsr},tiling,selftest,golden}
stacks/
  {mps,mps-legacy,cu13,cu126-legacy,rocm-linux,rocm-win,xpu,cpu}/{pyproject.toml,uv.lock}
apps/desktop/        (src-tauri, src)
packages/            ui, proto-ts, skill/SKILL.md
manifests/           stacks.json, models.json (+.minisig)
tools/               export (pth→safetensors/ncnn/onnx + parity), ffmpeg-build, bench, degrade
tests/
  fixtures/hw/       (recorded DXGI/NVML/KFD/Metal/Vulkan dumps)
  fixtures/media/    (lavfi-generated)
```

### Milestones

Every milestone is verifiable on a single Apple Silicon development Mac, with heavy runs under a memory cap. Small Macs are emulated with `--mem-cap` plus `PYTORCH_MPS_HIGH_WATERMARK_RATIO`.

| M | What ships | Verified on the Mac | Verified in CI for other platforms |
|---|---|---|---|
| **M0** | `kinolift probe/doctor` (macOS), identity pipeline (decode → ring → p010 → encode → `kl-mux`), pinned FFmpeg builds | framemd5 round trip; VFR, anamorphic, rotation, Opus+SRT, HDR10-tag goldens; A/V offset < ½ frame; pipe throughput measured | Same goldens on `windows-2025`, `ubuntu-22.04`, `macos-15-intel`; probe parsers tested against recorded hardware fixtures |
| **M1** | Fast tier: ncnn-sys, native worker, tiles with time and byte caps, OOM/TDR ladder, SQLite resume, NDJSON CLI, brew tap | 1080p→4K; `kill -9` resume is byte-identical; `KL_FAULT=oom/devlost/kill` recovers | ncnn-Vulkan on Mesa lavapipe; ncnn-CPU on all runners; universal binary on the Intel runner |
| **M2** | Desktop alpha: first run, tier card, probe card, presets, preview (split, A/B, flicker clip), queue; notarized DMG; updater | Clean-user install; offline first result under 60 s | Windows/Linux bundles build and launch headless; Playwright + axe against a mocked engine |
| **M3** | Runtime manager: per-stack locks, transactional install and rollback, self-test with golden crop, model downloader, `mps` stack | Install, corrupt, repair, roll back | `cpu` stack installed and self-tested on 3 OSes; `uv lock --check` plus wheel-hash reachability for every stack; manifest signature checks |
| **M4** | SeedVR2-3B on MPS: tap-split conv3d, equal-window SDPA, VAE with no temporal-chunk blowup, calibration, quantized weights, NaN/frozen-frame detection, seam QA | 480p→1080p 10 s clip under caps of 16, 24 and 32 GB with no crash, memory inside the lease; ΔLPIPS within tolerance against the reference | Toy SeedVR2 on CPU torch 2.14 and 2.16 (numerics, fp16 masks, conv3d parity) |
| **M5** | MCP (rmcp; tasks/MRTR support UNVERIFIED, so fall back to polling), SKILL.md, `bench --share` | An agent runs probe → preview → render → verify | MCP contract tests |
| **M6** | NVIDIA: NVML/DXGI probe, `cu13` and `cu126-legacy`, soft OOM, LUID matching, TDR guard | — (the Mac regression suite stays green) | Rented Linux NVIDIA runner nightly; a maintainer's NVIDIA PC when one is available (not needed before M6) |
| **M7** | AMD (`rocm-linux`, `rocm-win` Beta) and Intel `xpu` | — | Farm or community beta: a stack moves Experimental → Supported after N passing `bench --share` reports per architecture |
| **M8 (1.0)** | Windows signing, Smart App Control VM, AppImage/deb/rpm, winget, 8 locales, WCAG 2.2 AA, diagnostics bundle, offline packs | Release checklist | Full matrix |

---

## 4. Top 10 risks and mitigations

1. **SeedVR2 memory and speed on MPS, Arc and RDNA2 are unmeasured.** Mitigation: M4 measures under emulated caps before any marketing claim; the tier card shows confidence levels; fps figures in docs come only from `bench`.
2. **AMD Windows toolchain churn** (the HIP DLL rename broke Adrenalin 26.5.1; the AMD matrix conflicts with ROCm 10.1; Win11 25H2 only). Mitigation: label it Beta; pin per-stack locks; probe HIP in a child process; the fast tier always works.
3. **TDR and watchdog resets on weak GPUs.** Mitigation: per-dispatch time cap, worker isolation, a `DEVICE_LOST` rung, and lowering the backend's rank after 2 resets.
4. **Windows NVIDIA sysmem spill hides OOM as a slowdown.** Mitigation: DXGI budget polling plus throughput detection; tell the user about the control-panel setting, never change it ourselves.
5. **Silent quality failures** (frozen frames, LCSA-style kernel skips, fp8 overflow). Mitigation: golden-crop and temporal checks in the self-test and in each chunk's QA; fp16 accumulation off by default.
6. **Smart App Control or SmartScreen blocking unsigned `.pyd`/`.dll` files** from wheels. Mitigation: test on a SAC VM in M8; detect SAC and explain; investigate signing the redistributed binaries (whether torch DLLs are signed is UNVERIFIED).
7. **Supply chain** (pickle weights, rolling FFmpeg builds, third-party GGUF, malware lures posing as Topaz). Mitigation: safetensors only, our own conversions, minisign manifests, hash pins, an official-channels page, reserving package names.
8. **Disk and path limits** (a CUDA stack is 2.5–4 GB plus uv cache; MAX_PATH; FAT32). Mitigation: short root (`%LOCALAPPDATA%\Kino\rt\<8hex>`); uv clone/hardlink mode; cache pruning UI; preflight free-space and filesystem checks.
9. **Architecture drift** (SASS-only torch wheels, Pascal frozen at 2.14.1 / R580). Mitigation: rules keyed on compute capability, the self-test as the final arbiter, and model code kept compatible with torch ≥2.14 (tested in CI on both).
10. **Licence contamination** (ComfyUI GPL, GPL FFmpeg, CC-BY-NC models, GFPGAN). Mitigation: clean-room rule in CONTRIBUTING; a cargo-deny/SBOM licence gate in CI; NC licences need an explicit checkbox; GFPGAN waits for legal review; face restoration is off by default.
