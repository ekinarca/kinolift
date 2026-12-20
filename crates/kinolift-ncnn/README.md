# kinolift-ncnn

The safe Rust API over ncnn for Kinolift's fast tier. It runs Real-ESRGAN-class image-to-image
models on any Vulkan GPU (NVIDIA, AMD, Intel, Apple through MoltenVK, Qualcomm, lavapipe) or on
the CPU, one tile at a time.

```rust
use kinolift_ncnn::{Backend, GpuConfig, GpuInstance, NetOptions, PlanarImage, UpscaleModel};

let gpu = GpuInstance::new(&GpuConfig::default())?;          // process-wide Vulkan guard
let backend = match gpu.preferred_device() {                  // a hardware GPU, if there is one
    Some(device) => Backend::Vulkan { gpu: &gpu, device },
    None => Backend::Cpu,                                     // only a software rasteriser
};
let model = UpscaleModel::load(
    backend,
    &NetOptions::default(),                                   // Precision::Auto
    "third_party/models/realesrgan-ncnn-vulkan-20220424/realesr-animevideov3-x2.json".as_ref(),
    true,                                                     // verify the sidecar's SHA-256s
)?;
let out = model.run_tile(&PlanarImage::zeros(256, 256, 3)?)?; // planar RGB 0..1 in
assert_eq!((out.image.width(), out.image.height()), (512, 512));
```

## API

| Item | What it is |
|---|---|
| `GpuInstance` | Reference-counted guard over ncnn's process-wide Vulkan instance. The first one loads the driver. Asking for a different driver while one is alive is `Error::InstanceConflict`. Dropping the last guard destroys the instance, which is also how a lost device is recovered. `preferred_device` names the hardware GPU to use (discrete, then integrated, then virtual) or `None` when only a software rasteriser (lavapipe, llvmpipe, SwiftShader) is present, where the CPU is faster; `default_device_index` always names a device. |
| `VulkanDriver` | `Auto` (the default), `System` or `Path(..)`. `Auto` is Kinolift's search, which kinolift-fast resolves, loading only a driver that passes its checks: `KINOLIFT_VULKAN_DRIVER` if set, as an absolute path only; on macOS `libMoltenVK.dylib` next to the executable, then in `Contents/Frameworks` only inside an `.app`, or in `<prefix>/lib` only for an executable in `<prefix>/bin`, then the developer, Vulkan SDK and Homebrew copies, where a candidate in a directory every user can write to must belong to root, the user or the executable's owner; on Windows `vulkan-1.dll` next to the executable, then in the system directory; elsewhere the system's loader. `GpuInstance::new` given `Auto` itself refuses a relative variable (`Error::RelativeDriverEnv`), looks in the macOS install's own places, and leaves the rest to ncnn's search. `System` is ncnn's own search, which on Windows opens `vulkan-1.dll` and `momoten.dll` by bare name, the current directory included. A named driver is the only one tried: one that does not load is `Error::DriverLoad`, never replaced by another (ncnn patch 0003; UTF-8 paths on Windows). |
| `GpuDevice` | Name, vendor, device id, type, API version, driver version decoded per driver (`VkDriverId` first: NVIDIA proprietary 10.8.8.6, Intel Windows proprietary 18.14, MoltenVK decimal, everything else including NVK and Dozen the standard packing; vendor id only when no driver id is reported), `VkDriverId`, device-local heap, ncnn heap budget, fp16/int8/bf16 support. Serialisable. |
| `Net`, `Extractor`, `Mat` | RAII handles. A `Net` is built in one step from `.param` text and `.bin` weights. A requested GPU is never silently swapped for the CPU (`Error::VulkanFallback`), and weights of the wrong length are rejected (`ModelLoad`, `ModelTrailingData`). Every extracted `Mat` owns its storage. An `Extractor` always answers for the inputs fed so far: an input fed after an extraction, or an extraction retried after a failure, runs the network again (ncnn alone would hand out the blobs it cached, including those of a GPU run that failed). |
| `Backend` / `DeviceSelection` | CPU or Vulkan device index. `DeviceSelection` is the plain-data form used by job plans. |
| `NetOptions` / `Precision` | `Auto` (the default: fp16 storage with fp32 arithmetic on Vulkan, as Real-ESRGAN-ncnn-vulkan runs, and fp32 on the CPU), `Fp32`, `Fp16Storage` or `Fp16` (fp16 arithmetic too); threads (clamped to the machine and `MAX_THREADS`), lightmode, Winograd/SGEMM, packing, and the Vulkan submit threshold (`pending_dispatch_threshold`, ncnn patch 0001). Serialisable. `Precision` is `#[non_exhaustive]` (match it with a catch-all arm) and displays as `auto`, `fp32`, `fp16 storage` or `fp16`. `Net::precision` reports what a network runs at, `Net::element_bytes` how many bytes its blob elements take (2 where ncnn stores fp16, else 4). |
| `ModelSpec` / `ModelFiles` | The JSON sidecar next to each model: scale, input/output blob, channel order, input/output range (`unit`, `byte`, `signed`), alignment, context padding, SHA-256s, licence, source, and for a model with a weak-denoise twin its `denoise` pairing. Each file is read once and the bytes that were hashed are the bytes that load. |
| `run_tile`, `UpscaleModel` | One tile: reflect-101 padding by `pad` (and up to `align`), range and channel-order conversion, inference, crop to exactly `(w·s)×(h·s)`, NaN/Inf check, clamp to `0..=1`. Returns pre-clamp statistics. `run_tile_into` writes the same output into a buffer the caller reuses from tile to tile. |
| `dni`, `UpscaleModel::from_files_denoised` | Real-ESRGAN's denoise strength `s` for a model and its weak-denoise twin (`realesr-general-x4v3` and `-wdn-x4v3`): the fp32 weights blended elementwise, `s · strong + (1 − s) · weak`, rounded as Real-ESRGAN's float32 PyTorch code rounds them. |
| `set_native_log_handler` | ncnn's own log lines (the failing layer, the short weight read) to the application's logger. Without a handler, errors go to stderr and the Vulkan device table nowhere (ncnn patch 0004). Lines logged during a call into ncnn reach the handler, in order, right after that call returns, when no lock is held, so the handler may call back into the crate. |
| `Error` / `ErrorKind` | ncnn codes mapped to causes: `out_of_memory` (`-100`, including GPU memory that ncnn patch 0002 now reports instead of ignoring), `device_lost` (probed with `vkDeviceWaitIdle` after a failed GPU extraction or weight upload, holding every queue of the device so the probe is safe while other threads use it, and without holding the crate's process-wide lock), `bad_model`, `vulkan_unavailable` (including `GpuLoad`: the model loads on the CPU but not on the device, so the driver is to blame), `invalid_request`, `inference`, `io`. `ErrorKind` drives the recovery ladder. |

### Thread safety

- `Net`: `Send + Sync`. Concurrent inference through separate extractors is a pattern ncnn
  supports. Its layers have no `mutable` state, its pool allocators are the locked variant, and
  Vulkan queue and allocator acquisition is locked. `a_shared_net_runs_concurrently` checks that
  concurrent results are bit-identical to sequential ones, on the CPU and on the GPU.
- `Extractor`: `Send` only. `Mat`: `Send + Sync` (atomic refcount). `GpuInstance`: `Send + Sync`
  (one global mutex).

Each `unsafe impl` carries this reasoning in the source.

### Notes

- ncnn reports some failures only as log text. Route it with `set_native_log_handler`; the
  returned `Error` is the machine-readable signal.
- Input data is always copied into ncnn-owned mats. External CHW buffers would be mis-strided
  whenever `w·h` is not a multiple of 4, because ncnn aligns each channel plane to 16 bytes.

## Development setup

```sh
tools/ncnn/build.sh                  # pinned static ncnn for this triple
tools/models/fetch-dev-ncnn.sh       # Real-ESRGAN ncnn models + sidecars -> third_party/models/
tools/moltenvk/fetch.sh              # macOS only: MoltenVK 1.4.2 -> third_party/moltenvk/1.4.2/
export KINOLIFT_VULKAN_DRIVER="$(tools/moltenvk/fetch.sh --print-path)"   # macOS, for your own programs
cargo run -p kinolift-ncnn --example list_gpus
```

The tests and benchmark find the MoltenVK in `third_party/` themselves, so no environment variable
or `DYLD_LIBRARY_PATH` is needed.

## Tests

```sh
export CARGO_TARGET_DIR=target-ncnn
cargo test -p kinolift-ncnn -- --nocapture         # unit + live tests, prints the numbers
KINOLIFT_REQUIRE_LIVE=1 cargo test -p kinolift-ncnn # fail instead of skip if models/Vulkan are missing
cargo bench -p kinolift-ncnn --bench tile_throughput
```

- **Unit tests** need no model files. Tiny networks built from ncnn's own layers (a 1×1
  convolution, nearest Interp plus convolution) test padding, cropping, range and channel-order
  conversion exactly. Property tests cover reflect padding, alignment and spec validation.
  Recorded device fixtures (RTX 4090/Windows, Arc B580 on Windows and Mesa, RADV, lavapipe, and
  MoltenVK on an M3 Ultra) test enumeration, driver-version decoding and device preference.
- **`tests/live.rs`** runs the real `realesr-animevideov3-x2` on a synthetic 128×96 gradient + noise
  card, on the CPU (fp32 reference and default precision) and on the GPU (every precision). It
  checks size, range and finiteness, fidelity to the input, and GPU/CPU agreement (max abs diff
  and PSNR). `rrdb_models_keep_their_precision_by_default` runs `realesrgan-x4plus-anime` and
  `realesrgan-x4plus` on fractal cards: the CPU default must equal explicit fp32 bit for bit, and
  the GPU default must stay within fp16 storage's error, bounds that fp16 arithmetic fails. It
  also covers: the submit threshold never changing results; concurrent use of one `Net`; device
  probes during concurrent inference; corrupt descriptions, truncated or over-long weights, and a
  tampered file caught by the sidecar hash; bad device indices and driver conflicts; and that the
  test binary links no Vulkan library. `precision_table` (ignored; run it with `--ignored`) prints
  the RRDB table below.
- **`tests/fault_injection.rs`** fails GPU memory allocations and queue submissions through the
  shim's test hooks (`kinolift-ncnn-sys`'s `fault-injection` feature): every allocation while a
  model loads or runs, one at a time and in runs, must end in `out_of_memory` or an unusable
  device, never in a garbage tile, also when retried; a rejected weight upload must blame the
  device (`GpuLoad`, `VulkanFallback`), never the model. A device probe that waits for a busy
  device must hold up no other GPU query.
- **`tests/denoise.rs`** pins the blended weights of the general model pair to SHA-256 goldens for
  three strengths and runs the blend (needs `tools/models/fetch-general.sh`).
- **`tests/driver_fallback.rs`** and **`tests/native_log.rs`** (their own processes) walk ncnn's
  driver search with nothing configured, check that an explicit driver that fails to load is an
  error rather than another driver, and check where ncnn's log lines go with and without a
  handler.
- **Benchmark**: ms per 256×256 tile (configurable with `KINOLIFT_BENCH_TILE` and
  `KINOLIFT_BENCH_ITERS`), GPU vs CPU, default precision and fp16 arithmetic, for animevideov3
  x2/x4 and x4plus.

Measured on an Apple M3 Ultra Mac with macOS 26, MoltenVK 1.4.2 and ncnn 20261020 with Kinolift's
patches. `realesr-animevideov3-x2` on the 128×96 card, against CPU fp32:

| Check | Result |
|---|---|
| GPU fp32 | max abs 7.7e-7, PSNR 140.6 dB |
| GPU fp16 storage (the GPU default) | max abs 1.0e-3, PSNR 74.1 dB |
| GPU fp16 arithmetic | max abs 2.9e-3, PSNR 67.5 dB |
| CPU fp16 arithmetic (ARMv8.2) | max abs 1.1e-2, PSNR 57.0 dB |
| x2 output, 2× box-downsampled vs input | 32.0 dB |

The RRDB models on fractal cards (`precision_table`), against CPU fp32 without Winograd; the last
two columns count output samples (of 786 432 and 442 368):

| Model, input | Backend, precision | max abs diff | PSNR | > 2/255 | > 8/255 |
|---|---|---|---|---|---|
| x4plus-anime, 128×128, no grain | CPU fp32 (the CPU default) | 1.0e-4 | 115.9 dB | 0 | 0 |
| | CPU fp16 storage | 2.3e-2 (5.9/255) | 64.6 dB | 295 | 0 |
| | CPU fp16 arithmetic | 5.5e-1 (140.9/255) | 40.7 dB | 70 714 | 9 341 |
| | GPU fp32 | 5.8e-5 | 122.5 dB | 0 | 0 |
| | GPU fp16 storage (the GPU default) | 8.1e-2 (20.6/255) | 59.8 dB | 1 847 | 46 |
| | GPU fp16 arithmetic | 1.6e-1 (39.5/255) | 50.0 dB | 13 973 | 866 |
| x4plus, 96×96, ±2 % grain | CPU fp32 (the CPU default) | 7.5e-5 | 109.2 dB | 0 | 0 |
| | CPU fp16 storage | 2.7e-2 (7.0/255) | 57.3 dB | 1 366 | 0 |
| | CPU fp16 arithmetic | 4.8e-1 (122.9/255) | 33.2 dB | 148 557 | 45 284 |
| | GPU fp32 | 4.1e-5 | 115.6 dB | 0 | 0 |
| | GPU fp16 storage (the GPU default) | 4.0e-2 (10.1/255) | 53.0 dB | 6 915 | 11 |
| | GPU fp16 arithmetic | 1.7e-1 (42.1/255) | 43.3 dB | 58 867 | 2 967 |

| 256×256 tile, release | min ms | median ms |
|---|---|---|
| animevideov3-x2, Vulkan fp16 storage (default) | 12.9 | 13.9 |
| animevideov3-x2, Vulkan fp16 arithmetic | 12.6 | 13.6 |
| animevideov3-x2, CPU fp32 (default) | 61.9 | 65.0 |
| animevideov3-x2, CPU fp16 arithmetic | 38.9 | 41.0 |
| animevideov3-x4, Vulkan fp16 storage (default) | 16.4 | 17.5 |
| animevideov3-x4, Vulkan fp16 arithmetic | 15.1 | 17.0 |
| animevideov3-x4, CPU fp32 (default) | 69.6 | 83.3 |
| animevideov3-x4, CPU fp16 arithmetic | 41.7 | 45.4 |
| realesrgan-x4plus, Vulkan fp16 storage (default) | 388 | 461 |
| realesrgan-x4plus, Vulkan fp16 arithmetic | 362 | 381 |
| realesrgan-x4plus, CPU fp32 (default) | 2 823 | 2 957 |
| realesrgan-x4plus, CPU fp16 arithmetic | 1 595 | 1 600 |

On the Apple GPU, fp16 arithmetic gains a few per cent at most, so the default keeps fp32
arithmetic. On the CPU it is about 1.6–1.8× faster, but its error on the RRDB models (up to
141/255 in the table above) rules it out as a default. The timings were taken while other jobs
loaded the machine (load average about 36 on 32 cores), so the minimums are closer to an idle
machine than the medians.

## Licences

- This crate: Apache-2.0.
- ncnn and glslang (statically linked through `kinolift-ncnn-sys`): see that crate's README.
- MoltenVK (dev runtime and app bundle): Apache-2.0. Ship `LICENSE` with it.
- Real-ESRGAN models used by the tests and benchmark: weights BSD-3-Clause (Xintao Wang), ncnn
  conversion MIT (Real-ESRGAN-ncnn-vulkan). Fetched, never committed.
