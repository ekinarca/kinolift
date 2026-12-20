//! The shareable report: no hardware identifiers, no home directory, and
//! the same recommendation as the original.

mod common;

use common::machine;
use kinolift_hw::{
    HardwareReport, ProbeWarning, Redactor, SourceKind, VulkanLibrary, VulkanLibraryKind,
    VulkanSearchStep, WarningCode, recommend,
};
use std::path::Path;

const HOME: &str = "/home/tester";

fn machine_names() -> Vec<String> {
    let dir = common::fixtures().join("machines");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("fixtures")
        .filter_map(|e| {
            let path = e.ok()?.path();
            (path.extension()? == "json").then(|| path.file_stem()?.to_str().map(str::to_owned))?
        })
        .collect();
    names.sort();
    names
}

/// Every identifier the report holds, as it appears in its JSON.
fn identifiers(report: &HardwareReport) -> Vec<String> {
    let mut ids = Vec::new();
    for g in &report.gpus {
        ids.extend(g.uuid.clone());
        ids.extend(g.bus_id.map(|b| b.to_string()));
        ids.extend(
            g.luid
                .map(|l| serde_json::to_string(&l).expect("luid json")),
        );
        for v in g.vulkan.iter().chain(&g.vulkan_alternates) {
            ids.extend(v.device_uuid.clone());
            ids.extend(v.pci_bus.map(|b| b.to_string()));
            ids.extend(
                v.luid
                    .map(|l| serde_json::to_string(&l).expect("luid json")),
            );
        }
    }
    ids
}

/// A recorded machine, with the kinds of text that carry paths and
/// identifiers: a Vulkan library under the home directory and warnings that
/// quote a path, a GPU UUID and a PCI address.
fn shared_machine(name: &str) -> HardwareReport {
    let (mut report, _) = machine(name);
    report.vulkan_library = Some(VulkanLibrary {
        path: format!("{HOME}/kinolift/third_party/moltenvk/1.4.2/libMoltenVK.dylib"),
        kind: VulkanLibraryKind::Icd,
        found_by: VulkanSearchStep::Explicit,
    });
    report.warnings.push(ProbeWarning::new(
        SourceKind::Vulkan,
        WarningCode::LibraryNotFound,
        format!("explicit Vulkan loader {HOME}/vk/libvulkan.so could not be loaded"),
    ));
    report.warnings.push(ProbeWarning::new(
        SourceKind::NvidiaSmi,
        WarningCode::ParseError,
        "unparsed nvidia-smi line: \"0, GPU-a3f1c2d4-1b2c-4d5e-8f90-123456789abc, 00000000:01:00.0\"",
    ));
    report
}

#[test]
fn redacted_reports_hold_no_identifiers_or_home_paths() {
    let r = Redactor::new(Some(Path::new(HOME)), None);
    let mut kinds = [false; 4];
    for name in machine_names() {
        let report = shared_machine(&name);
        let ids = identifiers(&report);
        kinds[0] |= report.gpus.iter().any(|g| g.uuid.is_some());
        kinds[1] |= report.gpus.iter().any(|g| g.bus_id.is_some());
        kinds[2] |= report.gpus.iter().any(|g| g.luid.is_some());
        kinds[3] |= report
            .gpus
            .iter()
            .any(|g| g.apple.as_ref().is_some_and(|a| a.registry_id.is_some()));
        let redacted = report.redacted_with(&r);
        assert!(redacted.redacted && !report.redacted);
        let json = serde_json::to_string_pretty(&redacted).expect("json");
        for id in &ids {
            assert!(!json.contains(id.as_str()), "{name}: {id} left in\n{json}");
        }
        for g in &redacted.gpus {
            assert_eq!((g.uuid.as_ref(), g.bus_id, g.luid), (None, None, None));
            assert!(g.apple.as_ref().is_none_or(|a| a.registry_id.is_none()));
            for v in g.vulkan.iter().chain(&g.vulkan_alternates) {
                assert_eq!(
                    (v.device_uuid.as_ref(), v.pci_bus, v.luid),
                    (None, None, None)
                );
            }
        }
        assert!(!json.contains(HOME), "{name}:\n{json}");
        assert!(!json.contains("a3f1c2d4"), "{name}");
        assert!(!json.contains("01:00.0"), "{name}");
        assert_eq!(
            redacted.vulkan_library.as_ref().map(|l| l.path.as_str()),
            Some("~/kinolift/third_party/moltenvk/1.4.2/libMoltenVK.dylib")
        );
        // What the report is for survives: the same recommendation.
        assert_eq!(recommend(&redacted), recommend(&report), "{name}");
    }
    assert_eq!(
        kinds, [true; 4],
        "the fixtures cover GPU UUIDs, PCI addresses, LUIDs and registry ids"
    );
}

/// Reports written before `vulkan_library` and `redacted` existed still
/// parse, as unredacted.
#[test]
fn older_reports_still_parse() {
    let (report, _) = machine("linux_rtx4090");
    let mut value = serde_json::to_value(&report).expect("json");
    let object = value.as_object_mut().expect("object");
    object.remove("vulkan_library");
    object.remove("redacted");
    let back: HardwareReport = serde_json::from_value(value).expect("parses");
    assert!(!back.redacted);
    assert_eq!(back.vulkan_library, None);
}
