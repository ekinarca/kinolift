# Model zoo for local video restoration and upscaling, as of 2026-12-20

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

Everything was checked through the gh API, the HF model API (including safetensors headers for parameter counts) and web pages. Anything that could not be confirmed is marked UNVERIFIED.

## 1. Diffusion VSR / restoration models

**Headline changes**
- ComfyUI has supported SeedVR2 natively since v0.28.0 (2026-07-15, PR #14424): https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.28.0
- Because of that, the numz custom node is deprecated. Its last version is 2.5.24 (README).
- FlashVSR+ came out in October 2026.
- New permissively licensed models in 2026: Kandinsky 6 VSR 2.0 (MIT), RelayVSR and ReCaVSR (Apache).
- No SeedVR3 was found (UNVERIFIED that none exists).

| Model | Code / weights license | HF repo | Params (verified) | Weights and precisions | Runtimes |
|---|---|---|---|---|---|
| **SeedVR2-3B** (ICLR 2026) | Apache / Apache | `ByteDance-Seed/SeedVR2-3B` (13.6 GB .pth); `Comfy-Org/SeedVR2` | 3.39B | fp16 6.78 GB, fp8 3.39, int8_convrot 3.46, mxfp8 3.56, nvfp4 2.0; GGUF Q3–Q8 1.55–3.66 GB (`cmeka/SeedVR2-GGUF`); MLX int8 4.7 GB (`mlx-community/SeedVR2-3B-mlx-int8`); VAE 0.5 GB | CUDA; ROCm; MPS; MLX (images only); CPU possible but slow (UNVERIFIED speed); Intel XPU UNVERIFIED |
| **SeedVR2-7B / 7B-sharp** | Apache / Apache | `ByteDance-Seed/SeedVR2-7B` | 8.24B | fp16 16.48 GB, fp8 8.24, int8 8.33, nvfp4 4.76; GGUF 3.68–8.84 GB; MLX int8 9.3 GB (`benc0/SeedVR2-7B-mlx-int8`) | same as 3B |
| **FlashVSR v1 / v1.1** (CVPR 2026, 2,009★) | Apache / Apache | `JunhaoZhuang/FlashVSR-v1.1` | DiT 1.42B, stored FP32 | DiT 5.68 GB + LQ_proj 0.58 + TCDecoder 0.19 + Wan2.1 VAE 0.51 | Officially CUDA only. Block-Sparse-Attention verified only on A100/A800/H200; "RTX 40/50 … unknown". ROCm through community forks; Mac through LocalSR (unstable) |
| **FlashVSR+** (ICLR 2027, 287★) | Apache / Apache | `ruchangyao/FlashVSR_plus` (Turbo, Base) | 1.42B | Same layout; lq_proj 1.15 GB | Linux + CUDA only, "does not support CPU". Attention chain BSA → Triton → SDPA |
| **Kandinsky 6.0 VSR 2.0** (2026-11-26) | MIT / MIT | `kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers`, `-GGUF` | DiT 1.41B, plus 7.3 GB latent upscaler and 7 GB KVAE | 17.5 GB bf16; 12.3 GB with Q8_0. In Diffusers ≥0.42 | flex-attention + torch.compile, so in practice CUDA (ROCm and MPS UNVERIFIED) |
| **RelayVSR** (ICLR 2027, 430★) | Apache / Apache | `kopper/RelayVSR` | Wan 5.03B + small model 32M | 10.1 GB bf16 | Linux + NVIDIA |
| **ReCaVSR** (Wan2.2) | Apache / Apache | `kopper/ReCaVSR` | UNVERIFIED | 10.6 + 2.8 + 0.23 GB | Linux + CUDA |
| **SwiftVR** | Apache / **research-only (non-commercial)** | `H-oliday/SwiftVR` | ~10B (20 GB bf16, UNVERIFIED) | — | **Exclude** |
| SparkVSR / DOVE / STAR / Vivid-VR | Built on CogVideoX ("other" license) or carry no license | — | 5B class | — | **Exclude** |
| Stream-DiffVSR | Apache code; weights have no license tag (built on StableVSR) | — | — | — | **Exclude** |

Sources: https://github.com/OpenImagingLab/FlashVSR, https://github.com/OpenImagingLab/FlashVSR_Plus, https://github.com/kandinskylab/kandinsky-video-sr, https://github.com/kopperx/RelayVSR, https://huggingface.co/H-oliday/SwiftVR/blob/main/LICENSE

**Speed and VRAM numbers people report**
- **FlashVSR, official:** about 17 FPS at 768×1408 on an A100.
- **SwiftVR's benchmark table** (H100, 2560×1440, 24 frames):
  - SeedVR2-3B, tiled: 1.39 FPS, 35.4 GB peak
  - FlashVSR-Tiny: 9.61 FPS, 34.4 GB peak
  - DOVE: 0.87 FPS, 59 GB peak
  - Source: https://github.com/H-oliday/SwiftVR
- **FlashVSR at 4K on an RTX 4090** (3840×2048, 85 frames, auto-tiled): 19.96 GiB peak, about 61 s. Stock full-frame 4K needs about 45 GiB. Source: forum post dated 2026-09-27, https://forum.comfy.org/t/i-built-a-flashvsr-node-for-comfyui-4k-video-upscaling-that-auto-tiles-to-your-vram-16-gb-cards-included/4609
- **FlashVSR+** claims untiled 4K on a 24 GB RTX 4090.
- **FlashVSR on an RX 7900 XT** (Tiny, 544→1088): about 0.96 FPS. Source: https://github.com/caokou/ComfyUI-FlashVSR-SeedVR2-AMD-ROCm
- **SeedVR2-7B-sharp fp16 on an RTX 5090** with a TensorRT VAE: an 8 s clip to 2K took about 8 min. Source: https://github.com/vrgamegirl19/VRGDG-SeedVR2-TensorRT-Studio
- **SeedVR2 VRAM tiers** (numz README):
  - ≤8 GB: GGUF Q4_K_M with BlockSwap and VAE tiling
  - 12–16 GB: fp8
  - ≥24 GB: fp16 with no memory options
  - Batch sizes above 5 need more than 24 GB.
- **Kandinsky** (H100, 121 frames, 864×480):
  - Peak VRAM: 25.8 GiB bf16, 21.9 GiB Q8, 16.3 GiB with offload
  - Warm run: 38 s at x2, 123 s at x4
  - Clips are limited to 15 s.

**Temporal consistency and failure modes**
- **SeedVR2 (official notice):** it oversharpens lightly degraded input, especially at 480p, and is "not robust to heavy degradations and very large motions." Source: https://github.com/ByteDance-Seed/SeedVR
- **Open issues in ComfyUI's native SeedVR2:**
  - near-frozen frames exactly every 4 frames (#16591)
  - fp8 produces black frames with fp16 accumulation (#17014)
  - extreme memory use on MPS during tiled VAE (#15053)
  - VAE fp16 path on ROCm is about 3× slower (#17736)
  - illegal memory access on long videos on an RTX 5090 (#17515)
  - tiled VAE decode runtime grows superlinearly (#15782)
- **INT8 checkpoints with FlashAttention** can silently return all-black output. Source: https://docs.comfy.org/tutorials/utility/seedvr2
- **FlashVSR:**
  - Third-party ports that drop LCSA lose quality.
  - On ROCm, LCSA was silently skipped, causing brightness flicker.
  - A causal-cache bug in one ComfyUI node made faces jump every 4 frames.
  - The model is tuned for 4× only.
  - On a Mac through LocalSR it used about 50 GB RAM and triggered Metal GPU resets (https://github.com/OpenImagingLab/FlashVSR/issues/117).
- **Face hallucination** on any of these models: no systematic data (UNVERIFIED).

**numz/ComfyUI-SeedVR2_VideoUpscaler in detail** (https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
- **Status:** 3,038★, Apache-2.0 (switched back from MIT in 2.5.9). Last version 2.5.24, 2025-12-24 (the newest GitHub release tag is v2.5.23). Now unmaintained.
- **Devices:**
  - CUDA.
  - ROCm, with fixes in 2.5.4, 2.5.7 and 2.5.20.
  - MPS, with many fixes. BlockSwap turns itself off on macOS.
  - Intel XPU: PR #590 was closed unmerged on 2026-11-26.
  - DirectML: none.
- **BlockSwap:** 1–32 blocks on 3B, 1–36 on 7B, plus `swap_io_components`.
- **VAE tiling:** separate encode and decode tiling, default 1024 px tiles with 128 px overlap. ComfyUI native defaults to 512 px with 128 overlap.
- **batch_size must be 4n+1** (default 5, at least 5 for temporal consistency). Ideally it matches the shot length. ComfyUI native calls this `frames_per_chunk`, default 21.
- **Other options:**
  - `uniform_batch_size` pads the last batch.
  - `temporal_overlap` 0–16 and `prepend_frames` 0–32.
  - Color correction: lab, wavelet (default), wavelet_adaptive, hsv, adain.
  - Input and latent noise scales.
  - torch.compile, which needs Triton.
  - Attention: FA2, FA3, Sage2, Sage3, falling back to SDPA.
  - Multi-GPU CLI.
- **Apple MLX:** mflux runs SeedVR2 3B and 7B, but on images only, so frame by frame with no temporal batching. Source: https://github.com/mflux-community/mflux

## 2. Fast classic models

| Model | License | Size | ncnn | ONNX |
|---|---|---|---|---|
| RealESRGAN_x4plus / x2plus (RRDB) | BSD-3 | 67 MB each | x4plus is in the official ncnn build (v0.2.0, 2022-04-24, MIT) | Third-party exports (e.g. `qualcomm/Real-ESRGAN-x4plus`) |
| realesr-animevideov3 (SRVGG Compact) | BSD-3 | 2.5 MB | Yes, official, x2/x3/x4 | Third-party |
| realesr-general-x4v3 (+ wdn variant for denoise strength) | BSD-3 | 4.9 MB | Not in the official ncnn list; convert with pnnx | `qualcomm/…`, CoreML and MLX community ports |
| RealCUGAN | MIT (bilibili/ailab/Real-CUGAN/LICENSE) | — | realcugan-ncnn-vulkan (MIT, 931★) | Community (UNVERIFIED) |
| SPAN (NTIRE 2024 winner) | Apache-2.0 | Weights on Google Drive, bicubic-trained | Convertible | Convertible |
| OpenModelDB SPAN / RealPLKSR, e.g. 4x-Nomos8k-span-otf-medium, 1x-DeJPG-realplksr-otf, 1x-DeNoise-realplksr-otf | **CC-BY-4.0**, so commercial use is fine with attribution | — | — | ONNX published |
| UltraSharp (v1/v2), Remacri, AnimeJaNai, AnimeSharpV4, ClearReality | **CC-BY-NC-SA-4.0** | — | — | Upscayl bundles UltraSharp and Remacri |
| NanoVSR (ECCV 2026; real-time temporal VSR for edge devices) | MIT | 226k–5.4M params, 1.1–24.6 MB | ONNX/TensorRT-friendly re-parameterized convs | Export script included |
| RealBasicVSR / AnimeSR | Apache (AnimeSR includes third-party components) | — | UNVERIFIED | — |

- NanoVSR runs at 27 FPS on a Jetson Orin NX for 180×320 input upscaled 4×. It was trained on bicubic degradation only (REDS/Vimeo), so it is not robust to real-world damage. Source: https://github.com/filippawlicki/nanovsr
- Real-ESRGAN repo: https://github.com/xinntao/Real-ESRGAN (38k★, last push 2024-08). OpenModelDB data: https://github.com/OpenModelDB/open-model-database
- Export ONNX yourself from the official .pth files rather than trusting random HF uploads.
- ncnn latest release: 20261020.
- spandrel (MIT) loads all of these architectures in PyTorch.

## 3. Auxiliary models

**Face restoration**
- **CodeFormer:** S-Lab License 1.0, "non-commercial purpose" only. Confirmed. Ship only as an optional user download.
- **GFPGAN v1.4:** Apache-2.0, but its LICENSE lists NVIDIA StyleGAN2 code (non-commercial) and DFDNet code (CC BY-NC-SA) as third-party parts. It is also trained on FFHQ. UNVERIFIED whether the "clean" v1.4 architecture is free of all of that; needs legal review.
- **GPEN:** no license, and the authors withdrew models "due to commercial issues."
- **RestoreFormer++:** Apache-2.0 code.
- **facexlib (detection and parsing):** MIT.
- **Video face models:** DVFace (MIT) has not released code yet; DicFace has no license. There is no license-clean temporal face model, so default face restoration to OFF.

**Frame interpolation (RIFE)**
- Practical-RIFE is MIT. 4.25 is the recommended default; 4.26 is dated 2024-09-21.
- ncnn builds: nihui (MIT) and TNTwise (MIT, models up to v4.25, release 2025-01-12).
- FFmpeg's new `fruc_vulkan` filter needs `VK_NV_optical_flow`, so it is NVIDIA-only.

**Deinterlacing**
- **FFmpeg n9.1** (tagged 2026-11-20): these filters are LGPL:
  - bwdif, with CUDA and Vulkan versions
  - w3fdif
  - estdif
  - yadif, with CUDA and VideoToolbox versions
  - hardware deinterlacers for VAAPI, QSV and D3D12
- **GPL-only in FFmpeg** (per `configure`): nnedi, kerndeint, mcdeint, hqdn3d.
- **QTGMC:**
  - Pieces: vs-jetpack `vsdeinterlace/qtgmc.py` (MIT, v3.0.0, 2026-11-06) on VapourSynth R82 (LGPL-2.1, 2026-11-01).
  - mvtools is "GPL 2". If it is GPL-2.0-only, it cannot be linked into AGPL-3 code; it would have to run as a separate optional process (vspipe). UNVERIFIED whether it is "or later."
  - Quality: QTGMC is clearly better than bwdif.
- **AI post-fix:** 1x-WhereOnEarthDeintFixL (MIT).

**Denoise, deblock, deband**
- Models: SCUNet (Apache), NAFNet (MIT), FBCNN (Apache), and the OpenModelDB RealPLKSR DeJPG/DeNoise models (CC-BY-4.0, ONNX available).
- FFmpeg filters: nlmeans (plus Vulkan), atadenoise, deband, gradfun.

**Colorization (out of scope):** DDColor (Apache), DeOldify (MIT, archived).

**SD-to-HD aspect handling** — the models themselves don't handle this, so the pipeline has to:
- Respect the source's pixel aspect ratio (SAR) and display aspect ratio (DAR); DVDs at 720×480/576 are anamorphic.
- Crop overscan and VHS head-switching lines.
- Never stretch 4:3 to 16:9.
- Pad to each model's stride (16 px for KVAE, 128 px for FlashVSR+), then crop back. Never center-crop; the FlashVSR+ CLI does center-crop.
- Whether to resample to square pixels before or after SR is UNVERIFIED; we should benchmark both.

## 4. Recommended v1 lineup

**Fast (every device, including CPU, iGPU and DirectML-class hardware)**
- Models:
  - realesr-general-x4v3, with the wdn blend as a denoise-strength slider
  - realesr-animevideov3
  - RealESRGAN_x4plus / x2plus
  - RealCUGAN
  - Optional OpenModelDB CC-BY-4.0 DeJPG/DeNoise pre-pass
- Primary runtime is ncnn-Vulkan; ONNX and PyTorch (through spandrel) as fallbacks.
- These are per-frame models, so they flicker; add temporal denoise and a scene-aware pipeline around them.

**Quality**
- SeedVR2-3B is the default:
  - GGUF Q8 or fp16
  - Use plain fp16/bf16 or GGUF; skip nvfp4, mxfp8 and int8_convrot, which are formats tied to ComfyUI or to particular GPU generations
  - On Mac: fp16 or MLX int8
- SeedVR2-7B / 7B-sharp for ≥24 GB VRAM or ≥64 GB unified memory.
- FlashVSR v1.1 as the fast diffusion option, NVIDIA Ampere and newer at first.

**Experimental**
- FlashVSR+, Kandinsky 6 VSR 2.0, RelayVSR, ReCaVSR (all NVIDIA-first).
- NanoVSR, if fine-tuned on real-world degradation.

**Requirements these models put on the engine**
- Chunks of 4n+1 frames, aligned to shots, with reflect padding and overlap crossfade.
- Spatial pad-then-crop.
- A mandatory attention fallback to SDPA.
- Automatic black/NaN frame detection, with retry on SDPA and fp16.
- Wavelet or LAB color correction.
- An OOM ladder: tiled encode → BlockSwap → tiled decode → smaller chunk.

**License-clean set for an AGPL app with an Apache library**
- Include: everything Apache, MIT, BSD-3 or CC-BY-4.0. That is SeedVR2, FlashVSR/FlashVSR+, Kandinsky VSR, RelayVSR, ReCaVSR, Real-ESRGAN, RealCUGAN, SPAN, NanoVSR, RIFE, SCUNet, NAFNet, FBCNN, facexlib and RestoreFormer++, plus FFmpeg's LGPL filters.
- Apache-2.0 code is compatible one way into AGPL-3.0.
- Keep GPL pieces (FFmpeg `--enable-gpl` builds, QTGMC plugins) out of the Apache library; ship them as optional components.
- Exclude from defaults: SwiftVR, CodeFormer, all CC-BY-NC-SA models, CogVideoX-based models, GPEN and Stream-DiffVSR. GFPGAN only after legal review.
- None of this is legal advice; have counsel review it.

**Similar apps:**
- tapewake (MIT, v0.2.1 Nov 2026): QTGMC + Real-ESRGAN, DirectML for AMD/Intel.
- LocalSR (AGPL, 536★): ships FlashVSR on Mac.
- VRGDG SeedVR2 TensorRT Studio: NVIDIA only.

**Ignore:** some search results were "Topaz 4" and "DLSS 5" repos with suspicious star counts, which look like malware lures. They were not opened.
