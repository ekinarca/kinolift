//! Vulkan enumerations started by several threads at once, as the first
//! Vulkan use of a process. A test binary of its own, so that no other test
//! has used the driver before.

use kinolift_hw::OsFamily;
use kinolift_hw::sources::vulkan::enumerate;
use std::path::{Path, PathBuf};
use std::sync::Barrier;

/// The driver the fast tier would use here: the vendored `MoltenVK` on
/// macOS when it is set up, else ncnn's own search.
fn driver() -> Option<PathBuf> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/moltenvk");
    std::fs::read_dir(root).ok().and_then(|d| {
        d.filter_map(Result::ok)
            .map(|e| e.path().join("libMoltenVK.dylib"))
            .find(|p| p.is_file())
    })
}

/// `MoltenVK` 1.4.2 returns no instance commands for one of the first two
/// instances when two threads create them at once; enumerations are
/// serialised, so every thread sees the same devices.
#[test]
fn concurrent_first_enumerations_agree() {
    const THREADS: usize = 4;
    let driver = driver();
    let start = Barrier::new(THREADS);
    let outcomes: Vec<_> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    start.wait();
                    enumerate(driver.as_deref(), OsFamily::current())
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("enumeration thread"))
            .collect()
    });
    let summary: Vec<_> = outcomes
        .iter()
        .map(|o| match o {
            Ok(e) => Ok(e
                .devices
                .iter()
                .map(|d| (d.index, d.name.clone()))
                .collect::<Vec<_>>()),
            Err(f) => Err((f.warning.code, f.warning.message.clone())),
        })
        .collect();
    assert!(
        summary.iter().all(|s| *s == summary[0]),
        "enumerations disagree: {summary:#?}"
    );
    if driver.is_some() {
        assert!(
            matches!(&summary[0], Ok(devices) if !devices.is_empty()),
            "{summary:#?}"
        );
    }
}
