//! Native machine architecture on Windows via `IsWow64Process2`.
//!
//! The function exists from Windows 10 1709; it is resolved at run time so
//! older systems still start (they simply report the process architecture).

#![allow(
    unsafe_code,
    reason = "IsWow64Process2 is looked up in kernel32 at run time and called through a raw pointer"
)]

use crate::report::Arch;
use std::ffi::c_void;

/// `IMAGE_FILE_MACHINE_AMD64`.
const MACHINE_AMD64: u16 = 0x8664;
/// `IMAGE_FILE_MACHINE_ARM64`.
const MACHINE_ARM64: u16 = 0xAA64;
/// `IMAGE_FILE_MACHINE_I386`.
const MACHINE_I386: u16 = 0x014C;

type IsWow64Process2 = unsafe extern "system" fn(*mut c_void, *mut u16, *mut u16) -> i32;

/// Map an `IMAGE_FILE_MACHINE_*` value.
pub fn arch_from_machine(m: u16) -> Option<Arch> {
    match m {
        MACHINE_AMD64 => Some(Arch::X86_64),
        MACHINE_ARM64 => Some(Arch::Aarch64),
        MACHINE_I386 => Some(Arch::X86),
        _ => None,
    }
}

/// The native machine, or `None` when it cannot be determined.
pub fn native_machine() -> Option<Arch> {
    // SAFETY: kernel32 is always mapped into every Windows process; loading
    // it again only bumps its reference count.
    let lib = unsafe {
        libloading::os::windows::Library::load_with_flags(
            "kernel32.dll",
            libloading::os::windows::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    }
    .ok()?;
    // SAFETY: the signature matches IsWow64Process2 in processthreadsapi.h.
    let f = unsafe { lib.get::<IsWow64Process2>(b"IsWow64Process2\0") }.ok()?;
    let (mut process, mut native) = (0u16, 0u16);
    // SAFETY: GetCurrentProcess returns a pseudo-handle valid for this
    // process; both out pointers are valid for writes.
    let ok = unsafe {
        let handle = windows::Win32::System::Threading::GetCurrentProcess();
        f(handle.0, &raw mut process, &raw mut native)
    };
    if ok == 0 {
        return None;
    }
    arch_from_machine(native)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machines() {
        assert_eq!(arch_from_machine(0xAA64), Some(Arch::Aarch64));
        assert_eq!(arch_from_machine(0x8664), Some(Arch::X86_64));
        assert_eq!(arch_from_machine(0x1234), None);
    }
}
