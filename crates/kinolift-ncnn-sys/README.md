# kinolift-ncnn-sys

Raw FFI to a pinned, statically linked [Tencent ncnn](https://github.com/Tencent/ncnn), plus a
small C++ shim. Use [`kinolift-ncnn`](../kinolift-ncnn) instead: it is the safe API. This crate
exists so that all of the `unsafe` surface lives in one audited place.

| Pin | Value |
|---|---|
| ncnn release | `20261020` (commit `7e36d25cb153092ba87a60530455c7376fedf452`) |
| glslang (submodule) | `780b6a209132dc74e99458f62ebe5fa7e57c41cf` |
| Build | static, `NCNN_VULKAN=ON`, `NCNN_SIMPLEVK=ON` (no Vulkan SDK; the driver is `dlopen`ed), `NCNN_SIMPLEOMP=ON` (Unix) / MSVC OpenMP (Windows), C API on, tools/examples/benchmark/tests off |
| Patches | four Kinolift patches from `tools/ncnn/patches/`, pinned by SHA-256 in `tools/ncnn/patches/SHA256SUMS` (see [`tools/ncnn/README.md`](../../tools/ncnn/README.md#patches)) |

The same pins appear as `NCNN_TAG`, `NCNN_COMMIT` and `GLSLANG_COMMIT` in `src/lib.rs`, in
`tools/ncnn/build.sh` and in `tools/ncnn/build.ps1`. `build.rs` refuses an install whose
`platform.h` carries a different version, one built without the patches (each patch defines a
`KINOLIFT_NCNN_PATCH_000N` marker in the installed headers), and one built from other revisions
of them than `SHA256SUMS` pins: the install's stamp (`kinolift-ncnn-build.txt`) records the hash
of every patch it was built from, and must record exactly the pinned ones, in order. That catches
an old install, or a CI cache restored from before a patch changed. An install made without the
scripts needs a stamp with a `patches=` line: the pinned hashes, in order, separated by commas.

## Building

ncnn is not built by `build.rs`. It is built once per target triple by a script that pins and
verifies the source:

```sh
tools/ncnn/build.sh                 # host triple, e.g. aarch64-apple-darwin (about 40 s on an M3 Ultra)
tools/ncnn/build.sh --universal     # macOS: aarch64- and x86_64-apple-darwin installs
pwsh tools/ncnn/build.ps1           # Windows (MSVC), see tools/ncnn/README.md
```

The output goes to `third_party/ncnn/20261020/<target-triple>/`. `build.rs` looks for the install
in this order:

1. `KINOLIFT_NCNN_DIR` (strict: if it is set but wrong, the build fails rather than falling back).
2. `third_party/ncnn/20261020/<TARGET>/`.

If neither exists, the build fails with a message naming the script to run.
`KINOLIFT_NCNN_SKIP_LINK=1` (set automatically on docs.rs) skips the shim and every link directive.
That allows `cargo check --target x86_64-pc-windows-msvc` (or `x86_64-unknown-linux-gnu`) on a
machine without that target's ncnn.

What gets linked:

| Target | Libraries |
|---|---|
| all | `libncnn.a`, `libglslang.a` (+ glslang's helper archives when present), `libkl_shim.a` |
| macOS | `libc++`. **No Vulkan library:** see below |
| Linux | the C++ standard library ncnn was compiled against, `pthread`, `dl`, `m` |
| Windows MSVC | CRT, C++ runtime and `vcomp` through `/DEFAULTLIB` directives in the objects |

On Linux the shim and the final link must use the C++ standard library ncnn's archives were
compiled against. `tools/ncnn/build.sh` records it in the install's stamp
(`kinolift-ncnn-build.txt`, line `cxx_stdlib=`; choose it with `--cxx-stdlib libstdc++|libc++`),
and `build.rs` follows the stamp: it compiles the shim with `-stdlib=libc++` when clang builds it
against libc++, and links `-lc++` or `-lstdc++`. For an install made some other way,
`KINOLIFT_NCNN_CXX_STDLIB=c++` or `=stdc++` names the library (default `stdc++`); if the stamp
records one, the two must agree.

### No Vulkan link dependency

The Vulkan driver is always loaded at run time, so Kinolift binaries start on machines without any
Vulkan installed, and use the CPU there. On Apple platforms ncnn's `simplevk.cpp` holds a
`weak_import` reference to `vkGetInstanceProcAddr`, which ncnn's own CMake satisfies with a stub
for `@rpath/libvulkan.dylib`. Linking that stub from a Cargo build script makes ld64 record a
**strong** `libvulkan` dependency in every binary whose GPU code is dead-stripped. We verified this
by experiment: such binaries fail to launch. The shim therefore *defines* a weak
`vkGetInstanceProcAddr` (`shim/kl_shim.cpp`). It is reached only after every dlopen attempt has
failed, and it reports "no driver" through the entry points ncnn calls next. An application that
statically links MoltenVK still overrides it. Side effect: on Apple, ncnn's very last fallback
(`libmomoten.dylib`) is not tried.

## The shim

`shim/kl_shim.{h,cpp}` covers what ncnn's C API lacks or gets unsafe:

- **GPU enumeration** (`kl_gpu_info_get`): name, vendor/device id, device type, API/driver
  version, `VkDriverId`, driver name, device-local heap size, fp16/int8/bf16 support, queue count,
  subgroup size and pipeline-cache UUID. It is bounds-checked; ncnn's `get_gpu_info` is not.
- **Heap budget** (`kl_gpu_heap_budget_mb`, ncnn's `VulkanDevice::get_heap_budget`), the default
  device, and a device-lost probe (`kl_gpu_device_status`: takes every queue from ncnn's queue
  pool, then `vkDeviceWaitIdle`, as Vulkan's external-synchronisation rule requires).
- **Instance lifecycle with an explicit driver path** (`kl_gpu_instance_create_ex`). An explicit
  driver is loaded and checked for a Vulkan entry point first, and a failure comes back as
  `KL_ERR_DRIVER_LOAD` with the loader's reason (`dlerror()` or the Windows message). With patch
  0003, ncnn then uses exactly that library and never falls back to another. On failure the shim
  resets ncnn's create-once flag (after an error return or a C++ exception), so a retry with
  another driver works. `kl_gpu_instance_create` is the same without the reason.
- **Bounded model loading** (`kl_net_load_model_memory`). It takes a length and reports the bytes
  consumed. `ncnn_net_load_model_memory` takes no length and can read past the buffer.
- `kl_net_uses_vulkan`, which detects ncnn silently falling back to the CPU.
- Extractor input/extract by blob index. An extracted mat never shares storage with the input,
  the extractor's blobs or another output (ncnn returns pass-through blobs such as `Split`
  outputs by reference; the shim copies those), and an extraction that yields no data fails
  with `-100`.
- `lightmode` and the Vulkan submit threshold (`kl_option_set_pending_dispatch_threshold`, patch
  0001), which have no C API accessor.
- `kl_set_log_sink`: ncnn's messages (patch 0004) go to a callback instead of stderr, with a level
  that separates errors from information such as the Vulkan device table.

Every shim function catches C++ exceptions (`bad_alloc` becomes `KL_ERR_OUT_OF_MEMORY`), so no
exception crosses the FFI boundary.

## Bindings

`src/bindings.rs` is generated and checked in. Regenerate or verify it with:

```sh
tools/ncnn/gen-bindings.sh           # needs bindgen-cli 0.73.2, libclang (LIBCLANG_PATH) and rustfmt
tools/ncnn/gen-bindings.sh --check   # fails if the checked-in file is stale
```

The bindings use only fixed-width and pointer types. bindgen's layout assertions compile on
aarch64/x86_64 macOS, x86_64 Linux and x86_64 Windows.

## Tests

```sh
CARGO_TARGET_DIR=target-ncnn cargo test -p kinolift-ncnn-sys
```

The tests cover: the version pin; option round trips, including the submit threshold; the log
sink; the shim mat's ncnn layout (`cstep` padding); argument validation; a bounded reader that
never over-reads truncated weights; and, on macOS, the no-driver entry points.

## Features

- `fault-injection`: compiles test hooks into the shim. `kl_test_fail_device_allocations` and
  `kl_test_fail_queue_submits` make chosen `vkAllocateMemory` or `vkQueueSubmit` calls fail (and
  count them), so tests reach the out-of-memory and driver-failure paths without exhausting or
  breaking a real GPU. `kl_test_hold_device_queues` takes every queue of a device, as in-flight
  work would, so a test can keep a device probe waiting; `kl_test_device_probes_in_flight` says
  when one is. `kinolift-ncnn` turns the feature on for its own tests through a dev-dependency.
  Never enable it in a build that ships.

## Licences

- This crate: Apache-2.0.
- ncnn: BSD-3-Clause (`third_party/ncnn/20261020/src/LICENSE.txt`).
- glslang, statically linked: BSD-3-Clause, BSD-2-Clause, Apache-2.0, MIT and Khronos licences
  (`third_party/ncnn/20261020/src/glslang/LICENSE.txt` and `LICENSES/`). The generated parser
  `glslang_tab.cpp` *is* compiled in. It carries GPL-3.0 with the Bison exception, and that
  exception lets the parser output be distributed under any terms.
- A binary distribution must reproduce the ncnn and glslang notices. `tools/ncnn/build.sh` and
  `build.ps1` copy them into the install as `share/licenses/{ncnn,glslang}/`, and `build.rs`
  exports that directory to dependent build scripts as `DEP_NCNN_LICENSES`.
