//! The protocol's own standard input and output.
//!
//! An MCP client reads every byte of the server's stdout as protocol
//! messages: one stray line breaks the session. Kinolift's own output is
//! careful, but the libraries it loads are not all: a Vulkan driver, a
//! layer or a native library can print on stdout, and a child process
//! inherits it. So before anything else runs, the server takes the
//! protocol's streams for itself and points the process's standard output
//! at its standard error, where logs belong, and its standard input at the
//! null device, so that no child (an ffprobe, which is not told to leave
//! its input alone) can read a byte of the client's messages. The
//! protocol's copies are not inherited by children, and neither are the
//! original streams: a child that outlived the server would keep the
//! client from seeing the server's end.

use std::fs::File;
use std::io;

/// The protocol's input and output, taken away from the process's
/// standard streams.
pub struct Protocol {
    /// Messages from the client.
    pub input: File,
    /// Messages to the client; nothing else writes here.
    pub output: File,
}

/// Take stdin and stdout for the protocol. From here on, anything written
/// to the process's stdout (by Rust code, native code or a child) goes to
/// stderr, and reads from its stdin see an empty input.
///
/// # Errors
///
/// When the operating system refuses to duplicate a stream.
pub fn take() -> io::Result<Protocol> {
    imp::take()
}

#[cfg(unix)]
mod imp {
    use super::Protocol;
    use std::fs::File;
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};

    /// A copy of `fd` at a new number that children do not inherit.
    fn private_copy(fd: RawFd) -> io::Result<File> {
        // SAFETY: F_DUPFD_CLOEXEC takes an open descriptor and returns a
        // new one, or -1; no memory is involved.
        #[allow(
            unsafe_code,
            reason = "duplicating a standard descriptor has no safe std API"
        )]
        let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
        if copy < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `copy` was just opened above and nothing else owns it.
        #[allow(unsafe_code, reason = "taking ownership of the new descriptor")]
        Ok(unsafe { File::from_raw_fd(copy) })
    }

    /// Make `target` refer to what `source` refers to.
    fn point(target: RawFd, source: RawFd) -> io::Result<()> {
        // SAFETY: dup2 takes two descriptor numbers; `target` is a standard
        // stream this process owns, and the old one it named is closed by
        // dup2 atomically.
        #[allow(
            unsafe_code,
            reason = "replacing a standard descriptor has no safe std API"
        )]
        let done = unsafe { libc::dup2(source, target) };
        if done < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn take() -> io::Result<Protocol> {
        let (stdin, stdout, stderr) =
            (libc::STDIN_FILENO, libc::STDOUT_FILENO, libc::STDERR_FILENO);
        let input = private_copy(stdin)?;
        let output = private_copy(stdout)?;
        let null = File::open("/dev/null")?;
        point(stdin, null.as_raw_fd())?;
        point(stdout, stderr)?;
        Ok(Protocol { input, output })
    }
}

#[cfg(windows)]
mod imp {
    use super::Protocol;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::{FromRawHandle, IntoRawHandle};
    use windows_sys::Win32::Foundation::{
        DUPLICATE_SAME_ACCESS, DuplicateHandle, FALSE, HANDLE, HANDLE_FLAG_INHERIT,
        INVALID_HANDLE_VALUE, SetHandleInformation,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
        SetStdHandle,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// The handle a standard stream refers to now.
    fn standard(which: STD_HANDLE) -> io::Result<HANDLE> {
        // SAFETY: GetStdHandle takes a constant and returns a handle the
        // process owns, or INVALID_HANDLE_VALUE / null.
        #[allow(unsafe_code, reason = "reading a standard handle")]
        let handle = unsafe { GetStdHandle(which) };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "a standard stream is missing",
            ));
        }
        Ok(handle)
    }

    /// A copy of `handle` that children do not inherit.
    fn private_copy(handle: HANDLE) -> io::Result<File> {
        let mut copy: HANDLE = std::ptr::null_mut();
        // SAFETY: duplicates a valid handle of this process into this
        // process; `copy` receives the new handle.
        #[allow(unsafe_code, reason = "duplicating a standard handle")]
        let done = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                handle,
                GetCurrentProcess(),
                &raw mut copy,
                0,
                FALSE,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if done == FALSE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `copy` was just created above and nothing else owns it.
        #[allow(unsafe_code, reason = "taking ownership of the new handle")]
        Ok(unsafe { File::from_raw_handle(copy) })
    }

    fn point(which: STD_HANDLE, handle: HANDLE) -> io::Result<()> {
        // SAFETY: replaces the process's standard handle with a valid one;
        // Rust's own stdout looks the handle up on every write.
        #[allow(unsafe_code, reason = "replacing a standard handle")]
        let done = unsafe { SetStdHandle(which, handle) };
        if done == FALSE {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Keep children from inheriting `handle`. A console handle may refuse;
    /// it is no pipe a child could hold open, so that is no failure.
    fn not_inherited(handle: HANDLE) {
        // SAFETY: clears a flag of a handle this process owns; no memory is
        // involved.
        #[allow(unsafe_code, reason = "changing a handle's inheritance")]
        let _ = unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) };
    }

    /// Point the C runtime's descriptors 0 and 1, through which native code
    /// (`printf`, `std::cout`) reads and writes, at the null device and at
    /// stderr. `_dup2` closes what they held, the client's original pipes
    /// (the protocol has its own copies), and sets the standard handles to
    /// match. A descriptor the runtime does not have open is left alone.
    fn point_c_runtime() {
        // SAFETY: `_open` takes a NUL-terminated name and flags and returns
        // a descriptor or -1; `_dup2` and `_close` take descriptor numbers.
        // Only descriptors this function opened, and the standard ones, are
        // touched; no memory is shared.
        #[allow(
            unsafe_code,
            reason = "the C runtime's descriptors have no safe Rust API"
        )]
        unsafe {
            let null = libc::open(
                c"NUL".as_ptr(),
                libc::O_RDWR | libc::O_BINARY | libc::O_NOINHERIT,
            );
            if null >= 0 {
                libc::dup2(null, 0);
                libc::close(null);
            }
            libc::dup2(2, 1);
        }
    }

    pub fn take() -> io::Result<Protocol> {
        let original_input = standard(STD_INPUT_HANDLE)?;
        let original_output = standard(STD_OUTPUT_HANDLE)?;
        let input = private_copy(original_input)?;
        let output = private_copy(original_output)?;
        not_inherited(original_input);
        not_inherited(original_output);
        point_c_runtime();
        // The Win32 standard handles, whatever the C runtime did. Kept open
        // for the rest of the process: it is stdin now.
        let null = File::open("NUL")?.into_raw_handle();
        point(STD_INPUT_HANDLE, null)?;
        point(STD_OUTPUT_HANDLE, standard(STD_ERROR_HANDLE)?)?;
        Ok(Protocol { input, output })
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub fn take() -> std::io::Result<super::Protocol> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "the MCP server needs Unix or Windows",
        ))
    }
}

/// A line on the process's stdout, from Rust and from below it, for the
/// test that proves the protocol never sees such lines. Only in debug
/// builds, and only when the test asks for it.
#[cfg(debug_assertions)]
pub fn test_noise(when: &str) {
    if std::env::var_os("KINOLIFT_MCP_TEST_STDOUT_NOISE").is_none() {
        return;
    }
    let line = format!("stdout noise {when}\n");
    print!("{line}");
    #[cfg(unix)]
    {
        // SAFETY: writes a buffer this function owns to descriptor 1.
        #[allow(unsafe_code, reason = "a raw write, as native code would do")]
        let _ = unsafe { libc::write(libc::STDOUT_FILENO, line.as_ptr().cast(), line.len()) };
    }
    let _ = io::Write::flush(&mut io::stdout());
}

/// Nothing in release builds.
#[cfg(not(debug_assertions))]
pub fn test_noise(_when: &str) {}
