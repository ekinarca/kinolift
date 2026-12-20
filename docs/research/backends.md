# GPU backend matrix as of 2026-12-20: running diffusion video restoration and fast upscalers on every GPU

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

## 1. Headline findings

- **PyTorch 2.16.0 shipped on 2026-12-17.** It ships CUDA 13.x builds only: 13.2 is the stable default, and 13.4 and 13.5 are experimental (index `https://download.pytorch.org/whl/cu135`). Those builds cover Turing 7.5, Ampere 8.0/8.6, Hopper 9.0 and Blackwell 10.0/12.0 as "SASS only" (https://github.com/pytorch/pytorch/blob/main/RELEASE.md, https://github.com/pytorch/pytorch/releases/tag/v2.16.0).
  - **Older NVIDIA cards are dropped.** Maxwell, Pascal and Volta (GTX 9xx/10xx, Titan V) were last covered by the **torch 2.14 cu126** build, which supported 5.0, 6.0, 7.0 and up (RELEASE.md at commit 1a54030b7e). That makes 2.14.1 cu126 a frozen version we must pin for those cards.
  - **Smaller Windows download.** Windows CUDA wheels now pull the CUDA runtime from NVIDIA's PyPI packages, so the wheel is about 540 MB instead of about 2 GB.
- **Minimum NVIDIA drivers** (https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html):
  - CUDA 13.x through minor-version compatibility: driver ≥580. The 13.2 toolkit itself belongs to the R595 branch.
  - CUDA 12.x: driver ≥525. The 12.6U3 toolkit needs ≥560.35.05 on Linux or ≥561.17 on Windows.
- **AMD on Windows is now real, not a preview.**
  - TheRock (MIT, about 1.5k stars) cut ROCm 10.1 on 2026-10-05 and 10.2 on 2026-11-18. Its SUPPORTED_GPUS.md marks RDNA1, RDNA2, RDNA3, RDNA3.5 and RDNA4 as "Release Ready" on both Linux and Windows (https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md).
  - The ROCm 10.1 release notes list PyTorch 2.14.0 on Windows with Python 3.11 to 3.14 and Adrenalin 26.10.41.05 (https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html).
  - AMD's Radeon PyTorch-on-Windows matrix is more conservative. It still lists only gfx1100, gfx1101, gfx1200 and gfx1201, and says "the entire ROCm stack is not yet supported on Windows" (https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).
- **DirectML is a dead end for PyTorch.**
  - `torch-directml` has had no release since 0.2.5.dev240914 (2024-09-15), per PyPI.
  - ComfyUI removed DirectML support on 2026-11-11 (commit c5751c81ab, PR #17711).
  - ONNX Runtime's DirectML EP is in "sustained engineering", and "new feature development has moved to WinML" (https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html).
- **Intel Macs are cut off from the modern stack** (verified on PyPI):
  - The last macOS x86_64 builds are torch 2.2.2 (2024-03-27), onnxruntime 1.23.2 (2025-10-27) and openvino 2025.4.1 (2025-12-17).
  - MLX never shipped for x86.
- **uv's `--torch-backend=auto` is not good enough** (verified in uv 0.14.0 source, `crates/uv-torch`):
  - It reads the NVIDIA driver version but not compute capability, so it would pick cu13x for a Pascal card that cannot run it.
  - It detects AMD only through `rocm_agent_enumerator`, which is not present on Windows or on a fresh Linux install.
  - Its backend list stops at cu132 and rocm7.2.
  - The app needs its own detection and should pass explicit index URLs.

## 2. Runtime status per target

**NVIDIA, Windows and Linux**
- Best: torch 2.16 cu132 (driver ≥580, compute capability ≥7.5).
  - Blackwell sm_120 is covered.
  - Native varlen attention is now in core (`torch.nn.attention.varlen_attn` with FA2, cuDNN and FA4 backends; see the 2.16 notes).
- Pre-Turing, or drivers 525 to 579: torch 2.14.1 cu126.
- Kepler and older: no CUDA torch. Fast tier only.
- Optional speed-ups: flash-attention (BSD-3, about 25.5k stars, `fa4-v4.0.0.beta44` on 2026-12-16) and SageAttention (Apache-2.0; last tagged release v2.0.1 in January 2025).
- Windows caveat: the driver's "CUDA – Sysmem Fallback Policy" (behavior added in driver 536.40, control-panel toggle around 546.01) quietly spills to system RAM instead of raising out-of-memory (https://civitai.com/articles/2870). The app has to detect this itself.

**AMD Linux**
- Upstream torch 2.16 ships wheels for `rocm10.1` and `rocm10.2`.
  - The built architectures are gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201 and gfx1250 (`.ci/docker/manywheel/build.sh` at v2.16.0).
  - gfx1031, gfx1032 (RX 6700/6600) and RDNA1 are missing.
- Preferred: TheRock's multi-arch index, for example `pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]"`.
  - It pulls `rocm[libraries]` automatically (about 1.1 GB), so a system ROCm install is not needed (https://github.com/ROCm/TheRock/blob/main/RELEASES.md).
  - It covers RDNA1 and every RDNA2 part.
- Kernel-level requirements remain: the in-kernel amdgpu driver and access to `/dev/kfd` (the user must be in the render group).
- SDPA uses AOTriton. AOTriton 0.15b in torch 2.16 fixed SDPA issues on gfx1100 and gfx1201.

**AMD Windows**
- TheRock Windows wheels, built from ROCm/pytorch `release/2.15` and `release/2.14`. AOTriton is supported. Triton (and with it `torch.compile`) is nightly-only through triton-windows, so plan for eager mode (https://github.com/ROCm/TheRock/blob/main/external-builds/pytorch/README.md).
- amdsmi and rocm_smi are **unsupported on Windows** (TheRock `docs/development/windows_support.md`).
- Status:
  - RDNA3 and RDNA4: supported.
  - RDNA2, RDNA1 and RDNA3.5 APUs: experimental. TheRock calls them release-ready, but AMD's Radeon matrix does not list them.

**Intel Arc and Core Ultra iGPUs, Windows 11 and Ubuntu 24.04/26.04**
- Upstream XPU build: `https://download.pytorch.org/whl/xpu`. Only the Intel driver is needed.
- Covered hardware: Arc A and B series, Meteor Lake-H, Arrow Lake-H, Lunar Lake, Panther Lake and Nova Lake S.
- `torch.compile` has worked on Windows since 2.7. Arc A-series has no FP64 (https://docs.pytorch.org/docs/2.16/notes/get_start_xpu.html).
- torch 2.16 added oneDNN SDPA training and FlashAttention on XPU. It also fixed SDPA NaNs (oneDNN 3.14.2) and `DEVICE_LOST` after `empty_cache()` on pre-Battlemage GPUs under Windows.
- IPEX is **archived**; use upstream XPU.
- Iris Xe and UHD (Gen12 and older) are not covered. Use OpenVINO 2026.5.1 or Vulkan for those.

**Apple Silicon**
- Recommended: torch 2.16 (arm64) with MPS.
  - MPS has required **macOS 15+** since 2026-10 (PR #200062). macOS 14 therefore needs torch ≤2.14 (inferred).
  - 2.16 additions: Metal SDPA kernels reported as the memory-efficient backend, fp8 dtypes in `torch.compile`, MXFP8/NVFP4 `scaled_mm`, `is_mpp_available()`, and `mps_large_alloc_threshold_mb`.
- MLX 0.33.0 (2026-12-18, MIT, about 29.5k stars) and mflux 0.25.0. MLX reaches the M5 GPU Neural Accelerators through Metal 4 TensorOps and needs macOS 26.2+ (https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
  - The existing MLX ports of FlashVSR and SeedVR2 (HerRei/flashvsr-mlx, xocialize/mlx-seedvr2-swift) have 0 stars and are immature.
  - No independent MLX vs MPS benchmark on diffusion exists. **UNVERIFIED** which is faster for this workload.

**Intel Mac**
- No modern PyTorch, MLX or ONNX Runtime builds. bf16 on MPS is unsupported with AMD and Intel GPUs (pytorch/pytorch#141864).
- Use ncnn-Vulkan through MoltenVK (v1.4.2, 2026-07-24) or CoreML.

**CPU only**
- torch 2.16 CPU build. ncnn, OpenVINO or ONNX Runtime CPU for the fast tier.

## 3. What a SeedVR2-class model (3B video DiT plus 3D causal VAE) needs

This is based on ComfyUI's native implementation, `comfy/ldm/seedvr/*`. ComfyUI has had native SeedVR2 since v0.28.0 (July 2026) and now ships 3B **Int8** templates. The numz custom node is no longer maintained; its last release is 2.5.24.

- **Ops:**
  - bf16 GEMMs
  - Windowed variable-length attention
  - 3D RoPE
  - RMSNorm and LayerNorm, SiLU
  - Inflated causal **conv3d** (k=3)
  - GroupNorm
  - Pixel-shuffle reshapes
  - Bicubic/area resize
  - Color-fix
- **Attention fallback:**
  - The reference code calls `flash_attn_varlen`. That is CUDA-only.
  - ComfyUI replaces it with **batched SDPA over runs of equal-length windows** (`var_attention_optimized_split`), which runs on any backend.
  - Use torch's built-in `varlen_attn` on CUDA, and SDPA everywhere else.
- **conv3d on MPS:** PyTorch's own test suite skips it, with the comment "doesn't work on M1… partially working on M2 with the exception of float16". `conv_transpose3d` fails in fp16 and bf16 on MPS (`torch/testing/_internal/common_mps.py`).
  - Fix: split causal conv3d into accumulated per-temporal-tap conv2d calls. ComfyUI's VAE already loops over taps. This also makes the VAE exportable to ONNX, CoreML and DirectML.
- **dtype policy:**
  - Run a runtime probe instead of guessing from the GPU model. SeedVR2 v2.5.17 moved to a "runtime bf16 CUBLAS probe" after GTX 970 failures.
  - ComfyUI's quirks list:
    - RDNA2 and older have no bf16, so use fp16.
    - fp16 is "just broken" on GTX 16xx, so use fp32 there.
    - bf16 on MPS needs macOS 14+.
  - When falling back from bf16 to fp16, keep softmax, norms and attention logits in fp32. Use `torch.finfo(dtype).min` as the mask value, never `-1e9` (it overflows to `-inf` in fp16).
  - That mask rule also covers the M5 Max "bf16 softmax NaN" report. Apple's engineer traced it to fully-masked rows and overflowing fp16 mask constants (https://developer.apple.com/forums/thread/841213, August 2026).
- **fp8 and int8:**
  - Native fp8 compute is NVIDIA Ada and newer only.
  - Storing weights in fp8 or int8 and computing in bf16/fp16 works everywhere. ComfyUI tuned int8 for Turing.
  - Memory estimate (arithmetic, not measured): a 3B model is about 6 GB in bf16 and about 3 GB in int8.
- **cuDNN conv3d regression:** PyTorch 2.9+ has a cuDNN conv3d memory bug that roughly tripled VRAM use. SeedVR2 v2.5.23 added a workaround.
- **FlashVSR is effectively NVIDIA-only.**
  - It requires Block-Sparse-Attention, a CUDA extension validated only on A100/A800 and H200.
  - The authors warn that dense-attention fallbacks degrade quality (https://github.com/OpenImagingLab/FlashVSR).
  - FlashVSR+ (Apache-2.0, 2026-10) adds a Triton backend and an SDPA fallback but states "CUDA-only" (https://github.com/OpenImagingLab/FlashVSR_Plus). Triton on ROCm or XPU is a possible port. **UNVERIFIED**.

## 4. Fast tier (Real-ESRGAN-class models)

- **ncnn-Vulkan should be the universal default.**
  - Tencent/ncnn (BSD-3, about 24.2k stars), release 20261020. It ships `macos-vulkan` builds (MoltenVK) and new Vulkan int8 paths.
  - Upscayl (54.6k stars) and video2x (23.2k stars) build on it, but both are **AGPL-3.0**, so write our own wrapper. Real-ESRGAN-ncnn-vulkan is MIT.
  - It sizes tiles from `get_heap_budget()`, which reads VK_EXT_memory_budget. Confirmed in `Real-ESRGAN-ncnn-vulkan/src/main.cpp`.
- **ONNX Runtime 1.32.0** (2026-11-13):
  - The ROCm EP has been removed since 1.23; use MIGraphX instead.
  - CUDA and WebGPU are now shipped as plugin EPs.
  - The in-tree TensorRT-RTX EP was removed in favor of the plugin.
  - New `EpDevice_GetMemoryCapacity` API reports free memory, CUDA EP only for now.
  - `onnxruntime-directml` stopped at 1.24.4 (2026-03-17).
- **Windows ML 2.x** (Windows 11 24H2+):
  - DirectML is labeled "legacy".
  - New EPs: `AMDGPUExecutionProvider` and `NvTensorRtRtx` (RTX 30 and newer).
  - MIGraphX is deprecated.
  - The WebGPU EP is no longer experimental since 2.5.96 and runs on any DX12 GPU (https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers).
  - TensorRT-RTX v1.8.2.18 (2026-12-17) builds engines in seconds; VideoJaNai uses it.
- **Rust-native options:**
  - Burn 0.23.0-pre.3 on CubeCL covers CUDA, ROCm, Metal, Vulkan and WebGPU.
  - candle covers CUDA, Metal and CPU only.
  - Both are pre-1.0, so they are a fast-tier candidate later, not for v1.

## 5. Detecting hardware before PyTorch is installed (Rust probe)

1. **Enumerate adapters.**
   - Windows: DXGI `IDXGIFactory6::EnumAdapterByGpuPreference`. Skip software adapters. Read VendorId (0x10DE NVIDIA, 0x1002 AMD, 0x8086 Intel), DeviceId, DedicatedVideoMemory and LUID.
   - Linux: `/sys/bus/pci/devices` (class 0x03) and `/sys/class/drm/card*/device`.
   - macOS: `MTLCopyAllDevices` for name, `hasUnifiedMemory` and `recommendedMaxWorkingSetSize`; `sysctl hw.memsize`; `sw_vers`.
2. **NVIDIA:** load NVML with dlopen (`nvml.dll` / `libnvidia-ml.so.1`, both installed with the driver). Read driver version, CUDA driver version, `nvmlDeviceGetCudaComputeCapability` and `nvmlDeviceGetMemoryInfo_v2`. Fall back to `nvidia-smi --query-gpu`.
3. **AMD:**
   - Linux: KFD topology `/sys/class/kfd/kfd/topology/nodes/*/properties` (`gfx_target_version`), plus `mem_info_vram_total`, `mem_info_vram_used` and `mem_info_gtt_*` (https://docs.kernel.org/gpu/amdgpu/driver-misc.html). GTT matters on APUs such as Strix Halo gfx1151.
   - Windows: map the DXGI PCI ID to a gfx target using a lookup table (the `rocm-bootstrap` 0.3.0 table). Optionally probe `hipGetDeviceProperties().gcnArchName` from the driver's `amdhip64_N.dll` inside a child process.
   - The HIP DLL version is fragile: Adrenalin 26.5.1 removed `amdhip64_6.dll` (https://www.techpowerup.com/348925/).
4. **Intel:** Level Zero loader (`zeDeviceGetProperties`; Sysman `zesMemoryGetState`), or a PCI ID table.
5. **Vulkan** (via `ash`): `vkEnumeratePhysicalDevices`, plus VK_KHR_driver_properties and VK_EXT_memory_budget. This confirms the fast tier everywhere, including MoltenVK.
6. **Choose the wheel:**

   | Detected hardware | Install |
   |---|---|
   | NVIDIA, compute capability ≥7.5, driver ≥580 | torch 2.16 cu132 |
   | NVIDIA, compute capability 5.0 to 7.0, or driver <580 | torch 2.14.1 cu126 |
   | NVIDIA Blackwell with driver <580 | Ask the user to update the driver |
   | AMD | TheRock index with `[device-gfxNNNN]` (same mechanism on Linux and Windows) |
   | Intel, on the XPU hardware list | XPU index |
   | Apple Silicon, macOS ≥15 | torch 2.16 from PyPI |
   | Anything else | CPU build |

   Different backends will end up on different torch versions (2.14 to 2.16), so the model code must run on torch ≥2.14.
7. **Self-test after install, in a subprocess:** device availability, a small bf16/fp16 matmul, SDPA and conv3d, each checked numerically against CPU. Save the results as a capability profile.

## 6. Measuring free VRAM for the tiling planner

| Backend | Free-memory signal |
|---|---|
| CUDA / ROCm | `torch.cuda.mem_get_info()` plus (reserved − active) from `memory_stats()`. This is what ComfyUI's `get_free_memory` does. On Windows, also read DXGI `IDXGIAdapter3::QueryVideoMemoryInfo` (Budget vs CurrentUsage) to catch sysmem spill. |
| XPU | `torch.xpu.mem_get_info()`, available in 2.16. ComfyUI's total − reserved ignores other processes; prefer Level Zero Sysman. |
| MPS | `torch.mps.recommended_max_memory()` − `driver_allocated_memory()`, combined with the OS available-memory and memory-pressure signals. Lower `PYTORCH_MPS_HIGH_WATERMARK_RATIO` (docs give a default of 1.7) toward 1.0 so jobs fail fast instead of swapping. This is design advice. |
| Vulkan / ncnn | `heapBudget − heapUsage` (VK_EXT_memory_budget). MoltenVK lists the extension. |
| ORT / DirectML / WebGPU | ORT `EpDevice_GetMemoryCapacity` where available, otherwise the DXGI budget. |

**Planner rules:**
- Calibrate peak memory on a small tile and fit `peak ≈ a + b·pixels·frames`. Keep a 10 to 15% margin.
- Run inference in a separate worker process, so a driver reset or Metal abort cannot take down the app.
- Catch out-of-memory errors (`torch.OutOfMemoryError`; on MPS a `RuntimeError` "MPS backend out of memory"), shrink the tile and resume from the last checkpoint.
- On Windows NVIDIA, treat "CurrentUsage > Budget" or a sudden throughput collapse as an out-of-memory event.

## 7. Recommended support matrix

| Target | Diffusion tier (SeedVR2 3B) | Fast tier | Status |
|---|---|---|---|
| NVIDIA Turing+ (Windows, Linux) | torch 2.16 cu132, bf16 (fp16 on Turing), int8/fp8 weights | TensorRT-RTX / ORT-CUDA, else ncnn | Supported |
| NVIDIA Maxwell to Volta | torch 2.14.1 cu126, fp16 with fp32-sensitive layers; GTX 16xx in fp32 | ncnn | Experimental (VRAM-bound) |
| NVIDIA Kepler and older | Not possible | ncnn / DirectML | Fast tier only |
| AMD RDNA3/RDNA4 Linux | TheRock or upstream rocm10.x, bf16 | ncnn / MIGraphX | Supported |
| AMD RDNA3/RDNA4 Windows | TheRock torch 2.14/2.15, eager mode | ncnn / WinML AMDGPU EP | Supported (newer) |
| AMD RDNA1/RDNA2 (both OSes) | TheRock, fp16 only (no bf16) | ncnn | Experimental |
| AMD GCN / Polaris | Not possible | ncnn / DirectML / WebGPU | Fast tier only |
| Intel Arc A/B, Core Ultra (Windows, Linux) | torch 2.16 XPU, bf16 | OpenVINO / ncnn | Supported (A-series: experimental) |
| Intel Iris Xe and older | Not possible | OpenVINO GPU / ncnn | Fast tier only |
| Apple Silicon, macOS 15+ | torch 2.16 MPS, tap-split conv3d, fp32 softmax; ≥16 GB RAM (≥32 GB recommended, an estimate). Port to MLX later. | ncnn-Metal (MoltenVK) / CoreML | Supported (MPS), MLX planned |
| Intel Mac | Not possible | ncnn + MoltenVK / CoreML | Fast tier only |
| CPU only | torch CPU: functional but impractically slow (UNVERIFIED speed) | ncnn / OpenVINO CPU | Last resort |

**Honest limits:**
- FlashVSR at official quality runs only on NVIDIA.
- AMD on Windows depends on a young toolchain with no `torch.compile` and no SMI tools.
- conv3d and bf16 on MPS are only partly covered by PyTorch's own tests.
- No ROCm or MPS support for SageAttention or flash-attn; SDPA is the baseline on those backends.

Not verified: real VRAM and throughput for SeedVR2 3B on Arc, RDNA2 or M-series chips; whether TheRock's Windows wheels work on RDNA1/RDNA2 in practice; MLX vs MPS speed on diffusion. Also, the GitHub API reported only 228 stars for microsoft/onnxruntime, which looks like a data anomaly, so that star count is left out.
