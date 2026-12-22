# third_party

Nothing in this directory is committed except this README and `.gitignore`.
Every artefact is fetched or built by a script that pins its version and verifies
it (commit SHA for sources, SHA-256 for archives):

| Path | Produced by | Contents |
|---|---|---|
| `ncnn/<tag>/src` | `tools/ncnn/build.sh` | Tencent ncnn source at the pinned tag and commit, plus its glslang submodule, with Kinolift's patches from `tools/ncnn/patches/` applied (each pinned by SHA-256 in `tools/ncnn/patches/SHA256SUMS`; the patched checkout is verified as a git tree) |
| `ncnn/<tag>/build/<triple>` | `tools/ncnn/build.sh` | CMake build tree (safe to move aside) |
| `ncnn/<tag>/<triple>` | `tools/ncnn/build.sh` / `build.ps1` | Static install that `kinolift-ncnn-sys` links: `include/` (whose headers define `KINOLIFT_NCNN_PATCH_0001`…`0004`; the crate refuses headers without them), `lib/`, `share/licenses/` (ncnn and glslang notices), and the stamp `kinolift-ncnn-build.txt` (fingerprint of pins, patch hashes and configuration, the libraries, and the C++ standard library the archives were compiled against; the crate refuses an install whose patch hashes are not the ones `SHA256SUMS` pins) |
| `ncnn/<tag>/<triple>.partial` | `tools/ncnn/build.sh` / `build.ps1` | An install that was interrupted (or installed no libraries), left for inspection; the next build stops on it, before any other work, until it is moved aside |
| `models/realesrgan-ncnn-vulkan-20220424/` | `tools/models/fetch-dev-ncnn.sh` | Real-ESRGAN ncnn `.param`/`.bin` dev models (ten named members extracted, each hash-checked) plus Kinolift JSON sidecars |
| `models/realesr-general-x4v3/` | `tools/models/fetch-general.sh` | Real-ESRGAN's fast model for real footage, `realesr-general-x4v3` (strong denoise) and its weak-denoise twin `realesr-general-wdn-x4v3`, converted from the hash-checked `.pth` checkpoints to fp32 ncnn by `tools/models/convert_srvgg.py`. Holds `.param`/`.bin`/JSON sidecar per model (each pinned by SHA-256), plus `LICENSE` (Real-ESRGAN's BSD-3-Clause text) and `NOTICE`. The x4v3 sidecar names its twin (`"denoise": {"weak": "realesr-general-wdn-x4v3", "default": 0.5}`), so `kinolift-ncnn` blends the two fp32 `.bin` files for a denoise strength |
| `moltenvk/<version>/` | `tools/moltenvk/fetch.sh` | MoltenVK runtime (`libMoltenVK.dylib`, ICD JSON, licence) for running ncnn's Vulkan path on macOS |
| `moltenvk/downloads/`, `models/downloads/` | the fetch scripts | Cached, hash-verified archives and checkpoints (re-verified on every run) |
| `ncnn/<tag>/<triple>.previous[.<timestamp>]`, `models/realesr-general-x4v3.previous[.<timestamp>]` | `tools/ncnn/build.sh` / `build.ps1`, `tools/models/fetch-general.sh` | Earlier installs, kept rather than deleted when a new one replaces them |
| `ci/ffmpeg/`, `ci/mesa/`, `ci/downloads/` | `tools/ci/fetch-ffmpeg.sh` / `.ps1`, `tools/ci/fetch-mesa.ps1` (default location; CI passes its temp directory) | Pinned FFmpeg 8.1 builds and Mesa's lavapipe Vulkan driver (Windows) for running the tests and smoke tests in CI; never bundled |

Downloads are treated as untrusted data. Each archive is hash-checked, then extracted into its
own new, empty directory, and nothing from it is executed. The `.pth` checkpoints are read by a
restricted unpickler that only rebuilds tensors. Conversion output is staged in a new, empty
directory under `models/downloads/` and moved into place only after every file matches its pin.
The model catalog searches only `models/` and its immediate subdirectories, so it never sees a
staged directory.

Licences of what lands here: ncnn BSD-3-Clause, glslang (BSD-3-Clause, Apache-2.0
and others; see `ncnn/<tag>/src/glslang/LICENSE.txt`), MoltenVK Apache-2.0,
Real-ESRGAN-ncnn-vulkan MIT (models derived from BSD-3-Clause Real-ESRGAN weights),
Real-ESRGAN weights BSD-3-Clause (`models/realesr-general-x4v3/LICENSE`; it must ship
with those models).
