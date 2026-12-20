//! ncnn's own log lines, routed to the application.
//!
//! ncnn reports some failures only in text: the layer type it does not know, the weight read that
//! came up short, the shader that did not compile. By default (Kinolift's ncnn patch 0004) its
//! error lines go to standard error and its information lines, such as the Vulkan device table
//! printed when the instance is created, are dropped, so a command-line tool's output stays
//! clean. [`set_native_log_handler`] sends both to a function instead (typically a `tracing`
//! event), and [`reset_native_log_handler`] restores the default.
//!
//! On builds of ncnn without `NCNN_STDIO`, and on Android (where ncnn logs to logcat), there is
//! nothing to route and the handler is never called.

#![allow(
    unsafe_code,
    reason = "registers an extern \"C\" callback with the shim"
)]

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_int};
use std::marker::PhantomData;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, PoisonError, RwLock};

use kinolift_ncnn_sys as sys;

/// Severity of an ncnn log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NativeLogLevel {
    /// `NCNN_LOGE`: something failed. The error that reaches the caller usually says less.
    Error,
    /// `NCNN_LOGI`: information, such as the Vulkan device table.
    Info,
}

type Handler = dyn Fn(NativeLogLevel, &str) + Send + Sync + 'static;

/// The installed handler. Changed only together with the shim's sink, under the write lock, so
/// the two always agree.
static HANDLER: RwLock<Option<Arc<Handler>>> = RwLock::new(None);

/// The most lines one thread holds back (see [`DeferLogs`]); later ones are counted, not kept.
const MAX_HELD: usize = 256;

thread_local! {
    /// How many [`DeferLogs`] guards are alive on this thread.
    static DEFERRING: Cell<u32> = const { Cell::new(0) };
    /// Whether this thread is handing held lines to the handler (which may call into ncnn again
    /// and so hold back more lines, delivered after the earlier ones).
    static DELIVERING: Cell<bool> = const { Cell::new(false) };
    /// The lines held back on this thread.
    static HELD: RefCell<Held> = const { RefCell::new(Held::new()) };
}

/// Lines logged on one thread while a [`DeferLogs`] guard was alive.
struct Held {
    lines: Vec<(NativeLogLevel, String)>,
    /// Lines beyond [`MAX_HELD`], counted but not kept.
    dropped: usize,
    /// Whether one of the dropped lines was an error.
    dropped_error: bool,
}

impl Held {
    const fn new() -> Self {
        Self {
            lines: Vec::new(),
            dropped: 0,
            dropped_error: false,
        }
    }
}

/// Send ncnn's log lines to `handler` instead of standard error, replacing any earlier handler.
///
/// The handler receives one line at a time, without a trailing newline. Lines that ncnn logs
/// while this crate calls into it arrive on the calling thread just after that call returns, in
/// order, once this crate holds no lock and ncnn none on that thread: the handler may call any
/// function of this crate (query a [`crate::GpuInstance`], load a network) without deadlocking.
/// Lines from ncnn's own worker threads arrive at once, on those threads; several threads may
/// call the handler at the same time. A thread holds back at most 256 lines per call into ncnn;
/// any more are summed up in one last line.
///
/// A panic inside the handler is caught and the line dropped (it must not unwind into C++). The
/// handler may call [`set_native_log_handler`] or [`reset_native_log_handler`] itself.
pub fn set_native_log_handler<F>(handler: F)
where
    F: Fn(NativeLogLevel, &str) + Send + Sync + 'static,
{
    let mut slot = HANDLER.write().unwrap_or_else(PoisonError::into_inner);
    *slot = Some(Arc::new(handler));
    // SAFETY: `trampoline` has the signature kl_log_sink_t requires and lives as long as the
    // process; the shim stores it atomically.
    unsafe { sys::kl_set_log_sink(Some(trampoline)) };
}

/// Restore ncnn's default logging: errors to standard error, information dropped.
pub fn reset_native_log_handler() {
    let mut slot = HANDLER.write().unwrap_or_else(PoisonError::into_inner);
    // SAFETY: a null sink restores ncnn's default; the shim stores it atomically.
    unsafe { sys::kl_set_log_sink(None) };
    *slot = None;
}

/// While a guard is alive, ncnn's log lines from this thread are held back; when the last guard
/// of the thread drops, they go to the handler.
///
/// Every call into ncnn takes one, created before any lock it holds across the call (so that it
/// drops after the lock): ncnn logs from inside functions that run under this crate's
/// process-wide GPU lock (the device table, while the instance is created) or under ncnn's own
/// locks, and a handler that called back into this crate would then wait for a lock its own
/// thread holds.
pub(crate) struct DeferLogs {
    // Bound to its thread: the count and the held lines are thread-local.
    _thread: PhantomData<*const ()>,
}

impl DeferLogs {
    pub(crate) fn new() -> Self {
        DEFERRING.with(|n| n.set(n.get().saturating_add(1)));
        Self {
            _thread: PhantomData,
        }
    }
}

impl Drop for DeferLogs {
    fn drop(&mut self) {
        let left = DEFERRING.with(|n| {
            let left = n.get().saturating_sub(1);
            n.set(left);
            left
        });
        // An outer delivery on this thread (whose handler called into ncnn) delivers what this
        // call held back, after the lines before it.
        if left > 0 || DELIVERING.with(Cell::get) {
            return;
        }
        DELIVERING.with(|d| d.set(true));
        while let Some(held) = take_held() {
            // A handler that panicked now would abort the process (a panic while unwinding); the
            // lines are lost instead.
            if std::thread::panicking() {
                continue;
            }
            for (level, text) in held.lines {
                deliver(level, &text);
            }
            if held.dropped > 0 {
                let level = if held.dropped_error {
                    NativeLogLevel::Error
                } else {
                    NativeLogLevel::Info
                };
                let dropped = held.dropped;
                deliver(
                    level,
                    &format!("({dropped} more ncnn log lines from one call were dropped)"),
                );
            }
        }
        DELIVERING.with(|d| d.set(false));
    }
}

/// This thread's held lines, leaving none, or `None` when there are none (or the thread is
/// shutting down).
fn take_held() -> Option<Held> {
    HELD.try_with(|held| {
        let mut held = held.borrow_mut();
        if held.lines.is_empty() && held.dropped == 0 {
            None
        } else {
            Some(std::mem::replace(&mut *held, Held::new()))
        }
    })
    .ok()
    .flatten()
}

/// Hand one line to the current handler, if any, outside every lock.
fn deliver(level: NativeLogLevel, text: &str) {
    let handler = HANDLER
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    if let Some(handler) = handler {
        // Unwinding into ncnn's C++ would abort the process; a failed log line is not worth that.
        let _ = std::panic::catch_unwind(AssertUnwindSafe(|| handler(level, text)));
    }
}

/// Keep a line for this thread's last [`DeferLogs`] guard, or `Err` when no guard is alive (or
/// the thread is shutting down) and the line goes to the handler at once.
fn hold(level: NativeLogLevel, text: &str) -> Result<(), ()> {
    if DEFERRING.with(Cell::get) == 0 {
        return Err(());
    }
    HELD.try_with(|held| {
        let mut held = held.borrow_mut();
        if held.lines.len() < MAX_HELD {
            held.lines.push((level, text.to_string()));
        } else {
            held.dropped += 1;
            held.dropped_error |= level == NativeLogLevel::Error;
        }
    })
    .map_err(|_| ())
}

/// The sink the shim calls: hold the line back while this thread is inside a call into ncnn,
/// otherwise deliver it.
unsafe extern "C" fn trampoline(level: c_int, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: the shim passes a NUL-terminated message that stays valid for this call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let level = if level == 0 {
        NativeLogLevel::Error
    } else {
        NativeLogLevel::Info
    };
    // Nothing may unwind into ncnn's C++.
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if hold(level, &text).is_err() {
            deliver(level, &text);
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Holding back, without ncnn: what the trampoline does with each line on a thread inside a
    /// call into ncnn.
    #[test]
    fn lines_are_held_until_the_last_guard_of_the_thread_drops() {
        assert_eq!(DEFERRING.with(Cell::get), 0);
        assert!(hold(NativeLogLevel::Info, "no guard").is_err());
        let outer = DeferLogs::new();
        let inner = DeferLogs::new();
        assert!(hold(NativeLogLevel::Info, "first").is_ok());
        drop(inner);
        assert!(hold(NativeLogLevel::Error, "second").is_ok());
        for i in 0..MAX_HELD {
            hold(NativeLogLevel::Info, &format!("extra {i}")).unwrap();
        }
        HELD.with(|held| {
            let held = held.borrow();
            assert_eq!(held.lines.len(), MAX_HELD);
            assert_eq!(held.lines[0], (NativeLogLevel::Info, "first".to_string()));
            assert_eq!(held.lines[1], (NativeLogLevel::Error, "second".to_string()));
            assert_eq!((held.dropped, held.dropped_error), (2, false));
        });
        // Delivering (to whatever handler is installed, if any) leaves nothing held.
        drop(outer);
        assert!(take_held().is_none());
        assert!(!DELIVERING.with(Cell::get));
        assert_eq!(DEFERRING.with(Cell::get), 0);
        assert!(hold(NativeLogLevel::Info, "after").is_err());
    }
}
