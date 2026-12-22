//! The machine's RAM, as the system reports it.

use sysinfo::{MemoryRefreshKind, RefreshKind, System};

/// The machine's RAM, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ram {
    /// Installed RAM, or the memory limit of the container the process runs
    /// in when that is lower.
    pub total: u64,
    /// RAM a job can take now without making the system swap: what is free
    /// and what the system can drop (file caches, purgeable memory), within
    /// the container's limit.
    pub available: u64,
}

impl Ram {
    /// The RAM now; `None` when the system does not say.
    pub(crate) fn now() -> Option<Self> {
        let sys = System::new_with_specifics(
            RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
        );
        let total = sys.total_memory();
        if total == 0 {
            return None;
        }
        // "Used" is what programs hold: on macOS their own memory, wired
        // memory and the compressor's, as Activity Monitor counts it (the
        // system's "available" there counts active pages too); elsewhere
        // the total less what the system reports available.
        let mut ram = Self {
            total,
            available: total.saturating_sub(sys.used_memory()),
        };
        // A container's limit counts the memory its programs hold, not the
        // file cache the kernel can drop.
        if let Some(limits) = sys.cgroup_limits() {
            ram.total = ram.total.min(limits.total_memory);
            ram.available = ram
                .available
                .min(limits.total_memory.saturating_sub(limits.rss));
        }
        Some(ram)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_reports_its_ram() {
        let ram = Ram::now().expect("every supported system reports its RAM");
        assert!(ram.total >= 256 << 20, "{ram:?}");
        assert!(ram.available <= ram.total, "{ram:?}");
    }
}
