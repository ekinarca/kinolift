# Licence texts bundled into release archives

`tools/package.sh` and `tools/package.ps1` copy these files into `LICENSES/` of every release
archive, next to the notices that come with the components themselves (ncnn and glslang from the
ncnn install, MoltenVK's `LICENSE`, the `NOTICE`/`LICENSE` files of each model bundle). They are
here because the upstream downloads Kinolift uses do not carry them, while the licences require
the copyright notice and licence text to travel with binary redistributions.

All files are verbatim copies of the upstream files named below (fetched 2026-12-20 through the
GitHub contents API; "blob" is the git blob SHA of the upstream file).

| File | Upstream | Revision | Blob |
| --- | --- | --- | --- |
| `Real-ESRGAN.LICENSE.txt` | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) `LICENSE` (BSD-3-Clause; the model weights) | `master` | `552a1eeaf01f4e7077013ed3496600c608f35202` |
| `Real-ESRGAN-ncnn-vulkan.LICENSE.txt` | [xinntao/Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) `LICENSE` (MIT; the ncnn conversions of the official models) | `master` | `e8ea6d78d0c63ae4038b7169e5d029e67ce9673b` |
| `moltenvk-1.4.2/cereal.LICENSE.txt` | [USCiLab/cereal](https://github.com/USCiLab/cereal) `LICENSE` (BSD-3-Clause) | `a56bad8bbb770ee266e930c95d37fff2a5be7fea` | `e3efbec440095e2a566493b3afc1f87a1236fa5e` |
| `moltenvk-1.4.2/SPIRV-Cross.LICENSE.txt` | [KhronosGroup/SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross) `LICENSE` (Apache-2.0) | `6c09849fe88c48eaed08413aa022aaa136a3a057` | `d645695673349e3947e8e5ae42332d0ac3164cd7` |
| `moltenvk-1.4.2/SPIRV-Headers.LICENSE.txt` | [KhronosGroup/SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers) `LICENSE` | `29981f65241605e08b0ede4cfeb999fe3b723c6a` | `a63e9c620ee123267192113ab0be3814782ba909` |
| `moltenvk-1.4.2/SPIRV-Tools.LICENSE.txt` | [KhronosGroup/SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) `LICENSE` (Apache-2.0) | `0d6fd73ca73830ccab5fa1f00ed5ed40124e2c55` | `d645695673349e3947e8e5ae42332d0ac3164cd7` |
| `moltenvk-1.4.2/Vulkan-Headers.LICENSE.md` | [KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) `LICENSE.md` (Apache-2.0 OR MIT) | `e3b1eec08173d6b825cd3ac88c885a63b621504a` | `17cf4a17d6208dad41b88124d417e0af1d29736d` |
| `microsoft-vc-runtime.txt` | Kinolift's own attribution for the Visual C++ runtime DLLs in the Windows archive | - | - |

The `moltenvk-<version>/` directory lists the libraries compiled into `libMoltenVK.dylib`: the
revisions are MoltenVK's own pins in `ExternalRevisions/*_repo_revision` at tag `v1.4.2`. The
MoltenVK release archive ships only MoltenVK's `LICENSE` (Apache-2.0), which the package scripts
take from `third_party/moltenvk/<version>/`. When `tools/moltenvk/fetch.sh` moves to a new
MoltenVK version, add a matching `moltenvk-<version>/` directory here: the package script refuses
to package a MoltenVK version without one.
