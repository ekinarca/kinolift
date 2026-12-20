## What and why

<!-- What does this change, and why? Link the issue it addresses ("Fixes #123"). -->

## How it was tested

<!-- Commands you ran; the OS, GPU and FFmpeg version you tried it with. For picture changes,
     before/after frames or the PSNR/SSIM numbers you measured. -->

## Checklist

- [ ] `cargo fmt --all --check` and `cargo clippy --workspace --all-targets --locked -- -D warnings` are clean
- [ ] `cargo test --workspace --locked` passes (set up with `tools/bootstrap.sh` or `tools/bootstrap.ps1`)
- [ ] User-visible changes are described in `CHANGELOG.md`
- [ ] New dependencies have a licence `deny.toml` allows (`cargo deny check` passes)
- [ ] My contribution is licensed under the licences of the code it changes: AGPL-3.0-only for the `kinolift` application, Apache-2.0 for the library crates
