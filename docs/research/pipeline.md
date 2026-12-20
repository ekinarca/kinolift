# Video pipeline correctness research (as of 2026-12-20)

> Historical research notes from 2026-12-20, kept for the evidence and sources they record. They are not maintained: where they disagree with [the architecture](../ARCHITECTURE.md), that document is authoritative.

## 0. Verified versions (checked on 2026-12-20 with the gh API, crates.io, ffmpeg.org and the Internet Archive API)
- **FFmpeg:** latest release is 9.1 "Gauss", 2026-11-20 ([download](https://ffmpeg.org/download.html)).
  - 8.0 added the `colordetect` filter. Since 8.0, `vf_scale` also takes `in/out_primaries`, `in/out_transfer` and an ICC `intent` option (default `relative_colorimetric`).
  - 9.0 added an ONNX Runtime DNN backend.
  - 9.1 added D3D12/DirectML zero-copy inference, but it only accepts luma-only `[1,1,H,W]` FLOAT models. That makes it useless for RGB super-resolution models ([Changelog](https://github.com/FFmpeg/FFmpeg/blob/n9.1/Changelog), [filters.texi](https://github.com/FFmpeg/FFmpeg/blob/n9.1/doc/filters.texi)).
- **Rust FFmpeg crates:**

| Crate | Version / date | License | Stars | Notes |
|---|---|---|---|---|
| [ffmpeg-sidecar](https://github.com/nathanbabcock/ffmpeg-sidecar) | 2.7.1, 2026-11-27 | MIT | 550 | |
| [ffmpeg-next](https://github.com/zmwangx/rust-ffmpeg) | 9.1.0, 2026-11-11 | WTFPL | 2,048 | README still says "maintenance-only mode" and lists FFmpeg "3.4 til 8.0" |
| [rsmpeg](https://github.com/larksuite/rsmpeg) | 0.18.0+ffmpeg.8.0, 2025-08-24 | MIT | 883 | No release in 16 months |
| [video-rs](https://github.com/oddity-ai/video-rs) | 0.13.0 | Apache-2.0 | 430 | Pins `ffmpeg-next =9.1.0` |
| rusty_ffmpeg | 0.17.0+ffmpeg.8.1 | — | — | Raw FFI bindings |

- **Python FFmpeg binding:** PyAV 19.1.0, BSD-3.
- **FFmpeg builds:** [BtbN builds](https://github.com/BtbN/FFmpeg-Builds) (12,187★) cover Windows and Linux on x86_64 and arm64, in GPL and LGPL variants. They include zimg, libplacebo, Vulkan, libvmaf, AMF, oneVPL, nvcodec, VAAPI, SVT-AV1, x264 and x265. There are no macOS builds, so we build our own arm64 and x86_64 macOS binaries in CI.
- **Encoders:** SVT-AV1 v4.3.0 (2026-11-02), x265 4.2 (2026-04-19).

## 1. Decode and encode correctness

### Recommended I/O design
- **Phase 1:** run our own bundled, pinned ffmpeg and ffprobe as child processes. Use a thin in-house wrapper, or ffmpeg-sidecar with its auto-download turned off.
  - If a decoder crashes, the app survives.
  - Cross-platform builds stay easy.
  - The GPL encoders (x264, x265) live in a separate executable. That is usually treated as aggregation, but get a legal check.
- **Later:** use libav in-process (ffmpeg-next) only for the remux and timestamp module. The cost is bindgen/clang setup, platform-specific headers, and the fact that statically linking GPL code makes our binary GPL.
- **Prior art:** [video2x](https://github.com/k4yt3x/video2x) (AGPL, 23,176★) uses libav from C++. [Av1an](https://github.com/rust-av/Av1an) (GPL-3, 2,026★) does scene-chunked encoding followed by concat.
- **Frame transport:** send frames as `-f rawvideo -pix_fmt rgb48le` (or `gbrpf32le`), never 8-bit RGB. For outputs of 4K and up, use a shared-memory ring buffer rather than stdout pipes, because pipe throughput on Windows is limited (UNVERIFIED figure).

### Timestamps, VFR and A/V sync
- Always pass `-fps_mode passthrough`. The default, `auto`, picks CFR when the muxer cannot carry VFR, and in CFR mode frames "will be duplicated and dropped" ([ffmpeg.texi](https://github.com/FFmpeg/FFmpeg/blob/n9.1/doc/ffmpeg.texi)).
- Build a packet table with `ffprobe -show_entries packet=pts,dts,flags`. Frame *i* maps to pts *i*.
- Process frames strictly 1:1 (no frame-rate change inside the pipeline).
- Restore timing with one of:
  - an in-house libavformat remux of the intra-only intermediates (pts = dts, so rewriting timestamps is safe), or
  - `mkvmerge --timestamps 0:tc.txt` ([Doom9](https://forum.doom9.org/archive/index.php/t-176434.html)).
- **Final mux:** `-map 0:v -map 1:a? -map 1:s? -map 1:t? -c:a copy -c:s copy -map_chapters 1 -map_metadata 1`.
  - Keep the source `start_time` offsets and MP4 edit lists, using `-copyts` or `-itsoffset`. Otherwise the output has a 1–2 frame A/V shift.
  - Default container is MKV. Use MP4 only when every stream fits (for example, SRT/ASS subtitles need converting to `mov_text`).
- **Chunk boundaries:** do one continuous decode and split by frame index, with no seeking.
  - On resume, seek to the keyframe before the chunk, then drop frames until the pts matches exactly (compare pts values, not rounded times).

### Color
- Read matrix, primaries, transfer, range, chroma location and bit depth from both the stream and the first decoded frame.
- If unknown, infer:
  - ≤576 lines: BT.601 matrix. Primaries are bt470bg for 625-line sources and smpte170m for 525-line sources.
  - HD: bt709.
  - PQ or HLG transfer: bt2020nc.
  - Range: assume limited, except MJPEG/`yuvj*` sources, which are full. Confirm with `colordetect` (8.0+; checks for luma outside the limited range, default threshold 0.001).
- Never rely on `auto`. swscale's built-in default is BT.601 limited ([trac colorspace](https://trac.ffmpeg.org/wiki/colorspace)), so pass every value explicitly:
  - `zscale=min=470bg:rin=limited:tin=601:pin=170m:f=spline36,format=gbrpf32le`, or
  - `scale=in_color_matrix=bt601:in_range=tv:flags=spline+accurate_rnd+full_chroma_int`.
- Feed the model gamma-encoded RGB. Do not linearize.
- **Output:** dither the float output to 10-bit (zscale `dither=error_diffusion`).
  - For SD→HD jobs, convert the matrix to bt709 and tag everything: `-colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv`.
  - Keep output dimensions even for 4:2:0 (numz does the same rounding).

### HDR
- **v1 default:** tone-map to SDR and warn the user.
  - GPU: `libplacebo` (`tonemapping=auto|bt.2390|st2094-40…`; needs Vulkan).
  - CPU fallback: `zscale` + `tonemap`.
- **Experimental "keep HDR" mode:** process the PQ signal directly and re-encode 10-bit. The models are SDR-trained, so this input is out of distribution.
- **HDR10 static metadata:** libx265, libsvtav1 and nvenc read `MASTERING_DISPLAY`/`CONTENT_LIGHT` side data in the n9.1 sources. `videotoolboxenc.c` has no such code, so Apple's hardware encoder will drop HDR10 metadata.
  - Raw pipes lose side data. Either pass it explicitly (`-x265-params master-display=…:max-cll=…`, `-svtav1-params`) or carry it as MKV stream side data.
- **Dolby Vision:** drop the RPU by default. Optionally re-inject it with [dovi_tool](https://github.com/quietvoid/dovi_tool) 2.3.4 (MIT), but only if the frame count is identical.

### Interlacing and telecine
- Run `idet` on about 600 frames at each of the 10%, 50% and 90% positions. The thresholds below are heuristics.
  - (tff+bff)/(total) > 0.6 with few repeated fields: interlaced. Use `bwdif=mode=send_field` (double-rate, 50i→50p).
  - repeated.top+bottom ≈ 40% of frames (the 3:2 pulldown signature): telecine. Use `fieldmatch=order=auto:combmatch=full,bwdif=deint=interlaced,decimate`. This is the FFmpeg doc's own example with bwdif swapped in for yadif.
- Never feed combed frames to a model: it turns combing into texture. QTGMC through VapourSynth is an optional higher-quality path (UNVERIFIED status).

### Geometry
- Process at storage resolution and keep the SAR; scaling both axes by the same factor leaves the SAR unchanged. Offer optional square-pixel output.
- Use `-noautorotate` and re-attach rotation with `-display_rotation`.
- `-apply_cropping` defaults to applying codec and container cropping, so take frame dimensions from the first decoded frame, not from ffprobe.

### Encoder defaults
All values are starting points to tune against VMAF. Hardware values are UNVERIFIED.
- **Archival:** `ffv1 -level 3 -g 1 -slices 16 -slicecrc 1` in MKV (yuv444p10 or gbrp16), or `prores_ks -profile:v 3/4` for editors.
- **High quality:** `libx265 -crf 16 -preset slow -pix_fmt yuv420p10le`.
- **Sharing:**
  - `libx264 -crf 18 -preset slow -pix_fmt yuv420p -movflags +faststart`, or
  - `libsvtav1 -crf 28 -preset 4 -pix_fmt yuv420p10le`.
- **Hardware encoders:**
  - `hevc_nvenc -preset p7 -tune hq -rc vbr -cq 19 -b:v 0 -spatial-aq 1 -temporal-aq 1`
  - `hevc_qsv -global_quality 20`
  - `hevc_amf -rc qvbr`
  - `hevc_videotoolbox -q:v ~65` (constant-quality mode is Apple Silicon only)
  - VAAPI with QVBR or CQP
- **Encoder probing:** test each encoder by actually encoding 10 frames at startup. The `-encoders` list only shows what was compiled in, not what works on this machine.

## 2. Scene-aware chunking

### Cut detection
- **Primary:** TransNetV2. PySceneDetect 0.7.4 (2026-12-05, BSD-3, 5,856★) now ships it as a detector running on ONNX Runtime with any execution provider (CPU, CUDA, DirectML, CoreML). Input is 48×27, in 100-frame windows, threshold 0.5 ([source](https://github.com/Breakthrough/PySceneDetect/blob/v0.7.4/scenedetect/detectors/transnet_v2.py)).
- **Accuracy:** TransNetV2 F1 is 77.9 on ClipShots, 96.2 on BBC and 93.9 on RAI ([repo](https://github.com/soCzech/TransNetV2), MIT, last push 2023).
- **Cheap pre-pass:** ffmpeg `scdet=threshold=10` (the doc's suggested range is 8–14).
- **Classic PySceneDetect defaults:** Content 27.0, Adaptive 3.0 (window 2, min_content_val 15), Hash 0.35, Histogram 0.20; `min_scene_len` = 15 frames.
- **Old film:** flicker and dust cause false cuts with ContentDetector. Prefer Adaptive or TransNetV2.
- **Merging:** combine cuts that fall within ±1 frame, and merge shots shorter than 9 frames into a neighbour.

### Window planning (SeedVR2 needs 4n+1 frames)
This design is not taken from an upstream project. It starts from the observation that keeping the step ≡ 0 (mod 4) keeps latent groups aligned across windows.
```
Bmax = largest 4n+1 that fits the VRAM calibration; O = 5 (9 for flickery footage) → step = B-O ≡ 0 mod 4
shot length L ≤ Bmax: one window, B = ceil4n1(L), mirror-pad the tail, drop padded outputs
otherwise: n = ceil((L-O)/(Bmax-O)); B = ceil4n1((L-O)/n + O) ≤ Bmax; uniform windows, last one shifted back to end at L
never blend across a cut
```

### What upstream does
- **numz SeedVR2 node** ([repo](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), Apache-2.0, 3,038★):
  - Uses reversed-frame padding for both the 4n+1 rule and `prepend_frames` (0–32).
  - `temporal_overlap` ranges 0–16 and defaults to 0.
  - Blending happens **in pixel space after VAE decode**. For overlap ≥3 it is a Hann ramp confined to the middle third of the overlap; below that it is linear (`blend_overlapping_frames` in `generation_utils.py`).
  - It pads frames to a multiple of 16 and trims afterwards, so nothing is lost.
  - It does no scene detection.
- **FlashVSR's reference script** (v1.1):
  - Repeats the last frame 4 times, then truncates to 8n+1. That drops up to 7 frames.
  - **Center-crops** to multiples of 128.
  - Only A100, A800 and H200 are confirmed for its Block-Sparse-Attention backend ([README](https://github.com/OpenImagingLab/FlashVSR)).
  - Our wrapper must pad instead of cropping or truncating.

### Avoiding flicker at window seams
- Blend in pixel space with a raised cosine, skipping one guard frame at each end of the overlap. Never blend latents of a causal 3D VAE.
- Make noise deterministic, keyed by absolute frame or latent index, so overlapping frames get identical noise in both windows.
- Anchor every window's color to the source with color correction (wavelet or LAB, as numz does).
- Add a low-frequency Lab mean/std match over the overlap.
- Run a QA check that flags any seam whose warping error is more than 1.5× the median.

## 3. Spatial tiling under a VRAM budget
- **Grid:**
  - Tile size T is a multiple of the model stride. Overlap = max(32, T/8) pixels. numz's VAE defaults are tile 1024, overlap 128.
  - All tiles are the same size; the last one shifts inward rather than shrinking.
  - Reflect-pad the edges.
  - Use the same grid for every window of a shot, so seams never move between frames.
- **Blending:** separable raised-cosine weights, accumulated in fp32 as Σw·y/Σw. A Gaussian weight (σ≈T/4) is an alternative.
  - Real-ESRGAN's pad-and-crop (`tile_pad=10`, `tile=0` by default) only works when the pad is at least the receptive field.
- **Choosing the tile size:**
  - Measure peak memory = a + b·T²·B from 2–3 small probes (`reset_peak_memory_stats` / `max_memory_allocated`).
  - Pick T so that peak ≤ 0.85·(free − reserve). Reserve at least 1 GB on display GPUs.
  - On Macs and other unified-memory machines, budget 0.7 × `torch.mps.recommended_max_memory()`.
- **On OOM, degrade in this order:** halve tile area → turn on VAE tiling → next smaller 4n+1 batch → offload/BlockSwap → fp8/GGUF → CPU. Save the learned limits per (device, model, resolution).
- **Which exceptions to catch:**
  - `torch.OutOfMemoryError`, the shared `torch._C` class used by CUDA, ROCm and XPU.
  - On MPS, a plain `RuntimeError` whose message starts "MPS backend out of memory" (raised via `TORCH_CHECK` in [MPSAllocator.mm](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/mps/MPSAllocator.mm)).
  - DirectML's behaviour is UNVERIFIED.
- **Retry hygiene:** retry outside the `except` block (the traceback keeps tensors alive), then `gc.collect()` and `empty_cache()`.
- **Windows NVIDIA:** the sysmem fallback in driver 536.40+ turns an OOM into a large slowdown instead of an error ([PyTorch forum](https://discuss.pytorch.org/t/documented-fix-slow-execution-pytorch-using-gpu-shared-memory/218909)). Watch throughput and `memory_reserved` against physical VRAM, and treat a sudden slowdown as a soft OOM.

## 4. Resumable, crash-safe jobs
- **Manifest:** SQLite in WAL mode, holding:
  - an input fingerprint (size, mtime, hashes of the head and tail, ffprobe JSON)
  - hashes of the settings, model and app version
  - a deterministic chunk plan
- **Chunk IDs:** hash of (fingerprint, settings, frame range). This makes re-runs idempotent.
- **Writing a chunk:** write to `.part`, fsync, atomically rename, then record the frame count and framemd5.
  - On resume, re-verify each finished chunk and redo the bad ones.
- **Storage modes:**
  - *Archival:* lossless FFV1 chunks, blended at final assembly, one final encode. Check disk space first: estimate W·H·3·bytes/2 per frame (UNVERIFIED ratio) and require 1.2× free.
  - *Standard:* each chunk is encoded with the final codec, closed GOP, starting on an IDR frame.
    - Chunk k stores its last O frames losslessly. Chunk k+1 blends them with its own head before encoding.
    - Join with `-f concat -safe 0 -c copy`.
- **Final checks:**
  - `ffprobe -count_packets` equals the expected count.
  - pts error < ½ frame per frame.
  - Duration within 1 frame.
  - Audio duration unchanged.
  - `ffmpeg -v error -i out -f null -` prints no errors.

## 5. Quality evaluation
- **Full-reference metrics:**
  - LPIPS (BSD-2), DISTS (MIT), PSNR-Y/SSIM as sanity checks.
  - VMAF v1 models in [libvmaf v3.2.0](https://github.com/Netflix/vmaf/releases) (2026-06-20; latest is 3.2.1; BSD-2-Clause-Patent). According to Netflix, v1 adds chroma and turns NEG on by default, which stops it rewarding sharpening ([Netflix blog mirror](https://noise.getoto.net/2026/06/20/vmaf-v1-good-is-not-good-enough/)).
- **No-reference metrics:** MUSIQ (Apache-2.0, google-research).
  - **Licensing:** CLIP-IQA and DOVER are under the **S-Lab non-commercial** license, and pyiqa 0.1.17 is under **PolyForm Noncommercial 1.0.0**. Use them only in the benchmark harness; never ship them in the app.
- **Temporal metrics:**
  - tLPIPS and tOF (TecoGAN, Apache-2.0).
  - Warping error with RAFT flow (BSD-3) and a forward-backward occlusion mask (Lai et al. 2018).
  - The seam and boundary score from section 2.
- **Datasets:**
  - **[REDS](https://seungjunnah.github.io/Datasets/reds):** CC BY 4.0; 240/30/30 sequences × 100 frames.
  - **Vid4, UDM10, SPMCS:** no license found (UNVERIFIED). Use internally only and don't redistribute.
  - **VideoLQ:** its README states no license.
  - **Prelinger:** 10,591 items, of which only **1,871** carry a CC "publicdomain" license URL and 8,677 have none (IA advancedsearch, queried 2026-12-20). Filter on `licenseurl`.
  - **Blender open movies:** CC BY.
  - **Netflix Open Content:** CC BY 4.0, including Sol Levante in HDR10 and Dolby Vision. Meridian may be NC-ND, as sources conflict, so verify.
- **Synthetic degradation:** blur → ×2/×4 downscale → Gaussian/Poisson noise → real MPEG-2/H.264 at low bitrate via ffmpeg → optional `interlace` and 4:1:1 chroma (DV-style). Run a second pass, fix the seeds, and store the generated clips instead of regenerating them.
- **Reproducibility:**
  - Pin the ffmpeg build hash, the torch version and the model SHA-256s.
  - Set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  - Outputs from different GPU vendors won't be bit-identical, so gate on metric tolerances instead (suggested: ΔLPIPS ≤ 0.005, ΔVMAF ≤ 0.5).
