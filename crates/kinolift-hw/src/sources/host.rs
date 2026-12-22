//! Host facts: OS, CPU, RAM.
//!
//! sysinfo covers the portable parts. Platform specifics:
//! - macOS: `sysctl` for performance/efficiency core counts
//!   (`hw.perflevel{0,1}.physicalcpu`) and Rosetta detection
//!   (`sysctl.proc_translated`, `hw.optional.arm64`).
//! - Windows: `IsWow64Process2` (resolved at run time; Windows 10 1709+) for
//!   the native machine, so an x64 build under emulation on Arm is noticed.

use crate::observe::HostInfo;
use crate::report::{
    Arch, CpuFeature, CpuInfo, MemoryInfo, OsFamily, OsInfo, ProbeWarning, SourceKind, Version,
    WarningCode,
};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Optional CPU features of the running machine, sorted.
pub fn cpu_features() -> Vec<CpuFeature> {
    #[allow(
        unused_mut,
        reason = "the vector is filled only on architectures with feature detection"
    )]
    let mut f = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        use std::arch::is_x86_feature_detected as d;
        let table: [(bool, CpuFeature); 12] = [
            (d!("sse4.2"), CpuFeature::Sse4_2),
            (d!("avx"), CpuFeature::Avx),
            (d!("avx2"), CpuFeature::Avx2),
            (d!("fma"), CpuFeature::Fma),
            (d!("f16c"), CpuFeature::F16c),
            (d!("avx512f"), CpuFeature::Avx512f),
            (d!("avx512bw"), CpuFeature::Avx512bw),
            (d!("avx512vl"), CpuFeature::Avx512vl),
            (d!("avx512vnni"), CpuFeature::Avx512vnni),
            (d!("avx512bf16"), CpuFeature::Avx512bf16),
            (d!("avx512fp16"), CpuFeature::Avx512fp16),
            (d!("avxvnni"), CpuFeature::AvxVnni),
        ];
        f.extend(table.iter().filter(|(on, _)| *on).map(|(_, c)| *c));
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as d;
        let table: [(bool, CpuFeature); 7] = [
            (d!("neon"), CpuFeature::Neon),
            (d!("fp16"), CpuFeature::Fp16),
            (d!("dotprod"), CpuFeature::Dotprod),
            (d!("i8mm"), CpuFeature::I8mm),
            (d!("bf16"), CpuFeature::Bf16),
            (d!("sve"), CpuFeature::Sve),
            (d!("sve2"), CpuFeature::Sve2),
        ];
        f.extend(table.iter().filter(|(on, _)| *on).map(|(_, c)| *c));
    }
    f.sort();
    f
}

/// The machine's native architecture and whether this process is
/// translated.
fn machine_arch(process: Arch, sysinfo_arch: &str) -> (Arch, bool) {
    #[cfg(target_os = "macos")]
    {
        let _ = sysinfo_arch;
        let translated = super::macos::sysctl_u64("sysctl.proc_translated") == Some(1);
        let arm = translated || super::macos::sysctl_u64("hw.optional.arm64") == Some(1);
        let machine = if arm { Arch::Aarch64 } else { process };
        (machine, translated)
    }
    #[cfg(windows)]
    {
        let _ = sysinfo_arch;
        let machine = super::windows_arch::native_machine().unwrap_or(process);
        let translated = machine == Arch::Aarch64 && matches!(process, Arch::X86_64 | Arch::X86);
        (machine, translated)
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let machine = match Arch::from_name(sysinfo_arch) {
            Arch::Other => process,
            a => a,
        };
        (machine, false)
    }
}

/// Parse sysinfo's OS version: `"26.4.1"`, `"11 (26100)"`, `"24.04"`.
pub fn parse_os_version(
    family: OsFamily,
    os_version: &str,
    kernel: &str,
) -> (Option<Version>, Option<u32>) {
    let version = Version::parse_lenient(os_version);
    let build = if family == OsFamily::Windows {
        os_version
            .split_once('(')
            .and_then(|(_, b)| b.trim_end_matches(')').trim().parse().ok())
            .or_else(|| kernel.trim().parse().ok())
    } else {
        None
    };
    (version, build)
}

/// Collect host facts. Never fails; problems become warnings.
pub fn collect() -> (HostInfo, Vec<ProbeWarning>) {
    let mut warnings = Vec::new();
    let refresh = RefreshKind::nothing()
        .with_memory(MemoryRefreshKind::everything())
        .with_cpu(CpuRefreshKind::nothing().with_frequency());
    let sys = System::new_with_specifics(refresh);
    let family = OsFamily::current();
    let os_version = System::os_version().unwrap_or_default();
    let kernel = System::kernel_version().filter(|k| !k.trim().is_empty());
    let (version, build) = parse_os_version(family, &os_version, kernel.as_deref().unwrap_or(""));
    let name = System::long_os_version()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| System::name().map(|n| format!("{n} {os_version}").trim().to_owned()))
        .unwrap_or_else(|| std::env::consts::OS.to_owned());
    let process_arch = Arch::current();
    let (machine, translated) = machine_arch(process_arch, &System::cpu_arch());

    let cpus = sys.cpus();
    let first = cpus.first();
    let logical = u32::try_from(cpus.len())
        .ok()
        .filter(|n| *n > 0)
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .and_then(|n| u32::try_from(n.get()).ok())
        })
        .unwrap_or(1);
    #[cfg(target_os = "macos")]
    let (perf, eff) = (
        super::macos::sysctl_u64("hw.perflevel0.physicalcpu").and_then(|v| u32::try_from(v).ok()),
        super::macos::sysctl_u64("hw.perflevel1.physicalcpu").and_then(|v| u32::try_from(v).ok()),
    );
    #[cfg(not(target_os = "macos"))]
    let (perf, eff) = (None, None);

    let cpu = CpuInfo {
        brand: first
            .map(|c| c.brand().trim().to_owned())
            .filter(|b| !b.is_empty())
            .unwrap_or_else(|| "unknown CPU".to_owned()),
        vendor: first
            .map(|c| c.vendor_id().trim().to_owned())
            .filter(|v| !v.is_empty()),
        arch: machine,
        physical_cores: System::physical_core_count().and_then(|n| u32::try_from(n).ok()),
        logical_cores: logical,
        performance_cores: perf,
        efficiency_cores: eff,
        frequency_mhz: first.map(sysinfo::Cpu::frequency).filter(|f| *f > 0),
        features: cpu_features(),
    };
    let memory = MemoryInfo {
        total_bytes: sys.total_memory(),
        available_bytes: sys.available_memory(),
        swap_total_bytes: sys.total_swap(),
        cgroup_limit_bytes: sys
            .cgroup_limits()
            .map(|c| c.total_memory)
            .filter(|t| *t > 0),
    };
    if memory.total_bytes == 0 {
        warnings.push(ProbeWarning::new(
            SourceKind::Host,
            WarningCode::QueryFailed,
            "total RAM could not be read",
        ));
    }
    let os = OsInfo {
        family,
        name,
        version,
        build,
        kernel,
        process_arch,
        machine_arch: machine,
        translated,
    };
    (HostInfo { os, cpu, memory }, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_versions() {
        assert_eq!(
            parse_os_version(OsFamily::Windows, "11 (26100)", "26100"),
            (Some(Version::new(11, 0, 0)), Some(26_100))
        );
        assert_eq!(
            parse_os_version(OsFamily::Windows, "10 ()", "19045"),
            (Some(Version::new(10, 0, 0)), Some(19_045))
        );
        assert_eq!(
            parse_os_version(OsFamily::Macos, "26.4.1", "25.4.0"),
            (Some(Version::new(26, 4, 1)), None)
        );
    }

    #[test]
    fn live_host_is_sane() {
        let (h, _) = collect();
        assert!(h.cpu.logical_cores >= 1);
        assert!(h.memory.total_bytes > 0);
        assert_eq!(h.os.family, OsFamily::current());
        let mut sorted = h.cpu.features.clone();
        sorted.sort();
        assert_eq!(sorted, h.cpu.features);
        #[cfg(target_arch = "aarch64")]
        assert!(h.cpu.has(CpuFeature::Neon));
    }
}
