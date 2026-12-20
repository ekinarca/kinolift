//! Real-ESRGAN's denoise strength on the real general models: realesr-general-x4v3 blended with
//! its weak-denoise twin realesr-general-wdn-x4v3 (`tools/models/fetch-general.sh`).
//!
//! The golden digests are of the blended `.bin` for strengths 0.25, 0.5 and 0.75, computed
//! outside this crate with the same float32 arithmetic (`s * strong`, `(1 - s) * weak`, rounded to
//! float32 each, then added) on every float of the two files and the 4-byte storage tags copied.
//! They pin the blend to the bit, so any change to the arithmetic or to the layout walk shows up
//! here.

mod common;

use common::{compare, general_models_dir, skip, test_card};
use kinolift_ncnn::spec::sha256_hex;
use kinolift_ncnn::{
    Backend, DenoiseSpec, ModelFiles, ModelSpec, NetOptions, PlanarImage, UpscaleModel,
    blend_fp32_weights,
};

const STRONG: &str = "realesr-general-x4v3";
const WEAK: &str = "realesr-general-wdn-x4v3";

/// The `.param` both models share, and the two `.bin` files, as `fetch-general.sh` pins them.
const PARAM_SHA256: &str = "5dd4225f7c1be79dfe13f7eea1d5eeb498109871520276086016ab7d203a6dd9";
const STRONG_BIN_SHA256: &str = "bfdfaebf0b26be9442faa30b8cec617fe04a808ae2aa3616ece85b92d81ae0ce";
const WEAK_BIN_SHA256: &str = "26a607eb84bd114cde27ea9728de9fdeef4e1c33f4f92d88c5a7822b183857c9";
const BIN_BYTES: usize = 4_853_320;

/// (strength, SHA-256 of the blended `.bin`).
const GOLDENS: [(f32, &str); 3] = [
    (
        0.5,
        "0ebca4554182673fb34df3a0a1bd85d33dde6b5d6514524d31448b00c8f54a34",
    ),
    (
        0.25,
        "ed16f539dd7de3aa69de7b5f378d390dfd8e3e45bc59f27cd74bdb2f877a9fd0",
    ),
    (
        0.75,
        "a5f015f998168f88506d7ae11379ac7f38a00129103fb09d77d91e95aa91efd5",
    ),
];

fn read(path: &std::path::Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

/// The installed pack's two sidecars, or `None` (after reporting) when it is missing.
fn pack() -> Option<(ModelFiles, ModelFiles)> {
    let Some(dir) = general_models_dir() else {
        skip("general models missing (run tools/models/fetch-general.sh)");
        return None;
    };
    let strong = ModelSpec::load(&dir.join(format!("{STRONG}.json"))).expect("strong sidecar");
    let weak = ModelSpec::load(&dir.join(format!("{WEAK}.json"))).expect("weak sidecar");
    Some((strong, weak))
}

#[test]
fn blends_match_the_goldens() {
    let Some((strong, weak)) = pack() else { return };
    let param = read(&strong.param_path);
    let strong_bin = read(&strong.bin_path);
    let weak_bin = read(&weak.bin_path);
    assert_eq!(
        sha256_hex(&param),
        PARAM_SHA256,
        "stale install: run tools/models/fetch-general.sh"
    );
    assert_eq!(sha256_hex(&strong_bin), STRONG_BIN_SHA256, "stale install");
    assert_eq!(sha256_hex(&weak_bin), WEAK_BIN_SHA256, "stale install");
    assert_eq!((strong_bin.len(), weak_bin.len()), (BIN_BYTES, BIN_BYTES));
    let text = String::from_utf8(param).expect("the .param is text");

    for (strength, golden) in GOLDENS {
        let blended = blend_fp32_weights(&text, &strong_bin, &weak_bin, strength)
            .unwrap_or_else(|e| panic!("blending at {strength}: {e}"));
        assert_eq!(blended.len(), BIN_BYTES);
        assert_eq!(sha256_hex(&blended), golden, "strength {strength}");
    }
    // The end points are the files themselves, byte for byte.
    let one = blend_fp32_weights(&text, &strong_bin, &weak_bin, 1.0).expect("strength 1");
    let zero = blend_fp32_weights(&text, &strong_bin, &weak_bin, 0.0).expect("strength 0");
    assert!(one == strong_bin, "strength 1 is the strong model");
    assert!(zero == weak_bin, "strength 0 is the weak twin");
}

#[test]
fn the_sidecar_pairs_the_twins_and_the_blend_runs() {
    let Some((strong, weak)) = pack() else { return };
    assert_eq!(
        strong.spec.denoise,
        Some(DenoiseSpec {
            weak: WEAK.into(),
            default_strength: 0.5,
        }),
        "the strong sidecar names its twin, at Real-ESRGAN's default strength"
    );
    let twin = strong.weak.as_ref().expect("the twin is resolved");
    assert_eq!(twin.spec.name, WEAK);
    assert_eq!(twin.bin_path, weak.bin_path);
    assert_eq!(weak.spec.denoise, None, "the twin does not chain");
    strong.verify().expect("the pack matches its sidecars");

    // A small tile on the CPU in fp32, where results are deterministic.
    let options = NetOptions::default();
    let input = test_card(24, 16, 0xd5e);
    let run = |model: &UpscaleModel| -> PlanarImage { model.run_tile(&input).expect("run").image };
    let denoised = |strength| {
        UpscaleModel::from_files_denoised(Backend::Cpu, &options, &strong, strength, true)
            .unwrap_or_else(|e| panic!("loading at {strength:?}: {e}"))
    };

    let default = denoised(None);
    assert_eq!(default.denoise_strength(), Some(0.5));
    let half = run(&default);
    assert_eq!((half.width(), half.height()), (96, 64));

    // The end points are the two models as they are.
    let plain_strong =
        run(&UpscaleModel::from_files(Backend::Cpu, &options, &strong, true).unwrap());
    let plain_weak = run(&UpscaleModel::from_files(Backend::Cpu, &options, &weak, true).unwrap());
    let (max, _) = compare(&plain_strong, &run(&denoised(Some(1.0))));
    assert!(
        max == 0.0,
        "strength 1 differs from the strong model by {max}"
    );
    let (max, _) = compare(&plain_weak, &run(&denoised(Some(0.0))));
    assert!(max == 0.0, "strength 0 differs from the weak twin by {max}");

    // In between, the output is neither model's.
    let (to_strong, _) = compare(&half, &plain_strong);
    let (to_weak, _) = compare(&half, &plain_weak);
    let (apart, _) = compare(&plain_strong, &plain_weak);
    eprintln!(
        "max abs diff: strong vs weak {apart:.4}, s=0.5 vs strong {to_strong:.4}, s=0.5 vs weak {to_weak:.4}"
    );
    assert!(apart > 0.0 && to_strong > 0.0 && to_weak > 0.0);
}
