//! macOS `sysctlbyname` and `IORegistry` helpers.
//!
//! `IORegistry` is read through the plain C API of `IOKit` and CoreFoundation:
//! `IORegistryEntryIDMatching` turns a Metal `registryID` into a service,
//! from which `gpu-core-count` (Apple Silicon `AGXAccelerator`) and the PCI
//! `vendor-id` / `device-id` of the parent device (Intel Macs) are read.

#![allow(
    unsafe_code,
    reason = "sysctlbyname, IOKit and CoreFoundation are C APIs with no safe wrapper"
)]

use std::ffi::{CString, c_char, c_void};

/// Read an integer sysctl (`hw.memsize`, `hw.perflevel0.physicalcpu`).
pub fn sysctl_u64(name: &str) -> Option<u64> {
    let c = CString::new(name).ok()?;
    let mut buf = [0u8; 8];
    let mut len: libc::size_t = buf.len();
    // SAFETY: `c` is NUL-terminated; `buf`/`len` describe a writable buffer
    // of `len` bytes; no new value is written (null, 0).
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    match len {
        4 => Some(u64::from(u32::from_ne_bytes([
            buf[0], buf[1], buf[2], buf[3],
        ]))),
        8 => Some(u64::from_ne_bytes(buf)),
        _ => None,
    }
}

/// Read a string sysctl (`machdep.cpu.brand_string`).
pub fn sysctl_string(name: &str) -> Option<String> {
    let c = CString::new(name).ok()?;
    let mut len: libc::size_t = 0;
    // SAFETY: size query: null buffer, `len` receives the size.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            std::ptr::null_mut(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 || len > 4096 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` has `len` writable bytes.
    let rc = unsafe {
        libc::sysctlbyname(
            c.as_ptr(),
            buf.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).trim().to_owned())
}

type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFAllocatorRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type IoObject = u32;
type KernReturn = i32;

const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const K_CF_NUMBER_SINT64_TYPE: i32 = 4;
/// `kIORegistryIterateRecursively | kIORegistryIterateParents`.
const ITERATE_PARENTS_RECURSIVELY: u32 = 0x1 | 0x2;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IORegistryEntryIDMatching(entry_id: u64) -> CFMutableDictionaryRef;
    fn IOServiceGetMatchingService(main_port: u32, matching: CFMutableDictionaryRef) -> IoObject;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IORegistryEntrySearchCFProperty(
        entry: IoObject,
        plane: *const c_char,
        key: CFStringRef,
        allocator: CFAllocatorRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(object: IoObject) -> KernReturn;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(
        alloc: CFAllocatorRef,
        s: *const c_char,
        encoding: u32,
    ) -> CFStringRef;
    fn CFRelease(cf: CFTypeRef);
    fn CFGetTypeID(cf: CFTypeRef) -> usize;
    fn CFNumberGetTypeID() -> usize;
    fn CFDataGetTypeID() -> usize;
    fn CFNumberGetValue(number: CFTypeRef, the_type: i32, value_ptr: *mut c_void) -> u8;
    fn CFDataGetLength(data: CFTypeRef) -> isize;
    fn CFDataGetBytePtr(data: CFTypeRef) -> *const u8;
}

/// An owned CoreFoundation object, released on drop.
struct Cf(CFTypeRef);

impl Drop for Cf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: we own exactly one reference (Create rule).
            unsafe { CFRelease(self.0) };
        }
    }
}

fn cf_string(s: &str) -> Option<Cf> {
    let c = CString::new(s).ok()?;
    // SAFETY: valid NUL-terminated UTF-8; null allocator = default.
    let r = unsafe {
        CFStringCreateWithCString(std::ptr::null(), c.as_ptr(), K_CF_STRING_ENCODING_UTF8)
    };
    (!r.is_null()).then_some(Cf(r))
}

/// Interpret a property as an integer: `CFNumber`, or `CFData` of 1–8 bytes
/// little endian (how PCI `vendor-id` / `device-id` are stored).
fn cf_to_u64(v: &Cf) -> Option<u64> {
    if v.0.is_null() {
        return None;
    }
    // SAFETY: `v.0` is a live CF object; the type ids are global constants.
    let (ty, num, data) = unsafe { (CFGetTypeID(v.0), CFNumberGetTypeID(), CFDataGetTypeID()) };
    if ty == num {
        let mut out: i64 = 0;
        // SAFETY: CFNumber; `out` is a valid i64 destination for SInt64.
        let ok = unsafe { CFNumberGetValue(v.0, K_CF_NUMBER_SINT64_TYPE, (&raw mut out).cast()) };
        return (ok != 0).then(|| out.cast_unsigned());
    }
    if ty == data {
        // SAFETY: CFData; pointer valid for `len` bytes while `v` lives.
        let (len, ptr) = unsafe { (CFDataGetLength(v.0), CFDataGetBytePtr(v.0)) };
        let len = usize::try_from(len).ok()?;
        if ptr.is_null() || len == 0 {
            return None;
        }
        // SAFETY: see above.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len.min(8)) };
        let mut b = [0u8; 8];
        b[..bytes.len()].copy_from_slice(bytes);
        return Some(u64::from_le_bytes(b));
    }
    None
}

/// An `IORegistry` entry, released on drop.
pub struct RegistryEntry(IoObject);

impl Drop for RegistryEntry {
    fn drop(&mut self) {
        // SAFETY: we own the reference returned by
        // IOServiceGetMatchingService.
        unsafe {
            IOObjectRelease(self.0);
        }
    }
}

impl RegistryEntry {
    /// The entry with this registry id (Metal `registryID`).
    pub fn from_id(id: u64) -> Option<Self> {
        // SAFETY: IORegistryEntryIDMatching returns a +1 dictionary that
        // IOServiceGetMatchingService consumes; port 0 is
        // kIOMainPortDefault.
        let svc = unsafe {
            let matching = IORegistryEntryIDMatching(id);
            if matching.is_null() {
                return None;
            }
            IOServiceGetMatchingService(0, matching)
        };
        (svc != 0).then_some(Self(svc))
    }

    /// An integer property of this entry.
    pub fn property_u64(&self, key: &str) -> Option<u64> {
        let k = cf_string(key)?;
        // SAFETY: valid entry and key; Create rule, released by `Cf`.
        let v = Cf(unsafe { IORegistryEntryCreateCFProperty(self.0, k.0, std::ptr::null(), 0) });
        cf_to_u64(&v)
    }

    /// An integer property of this entry or its nearest ancestor that has
    /// it, in the `IOService` plane.
    pub fn search_parents_u64(&self, key: &str) -> Option<u64> {
        let k = cf_string(key)?;
        let plane = c"IOService";
        // SAFETY: valid entry, plane and key; Create rule.
        let v = Cf(unsafe {
            IORegistryEntrySearchCFProperty(
                self.0,
                plane.as_ptr(),
                k.0,
                std::ptr::null(),
                ITERATE_PARENTS_RECURSIVELY,
            )
        });
        cf_to_u64(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_sysctls() {
        assert!(sysctl_u64("hw.memsize").unwrap_or(0) > 0);
        assert!(sysctl_u64("hw.ncpu").unwrap_or(0) > 0);
        assert!(sysctl_string("kern.ostype").is_some_and(|s| s == "Darwin"));
        assert_eq!(sysctl_u64("kinolift.not.a.sysctl"), None);
    }
}
