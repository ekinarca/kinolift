//! Writing to the terminal without ever panicking.
//!
//! `println!` and `eprintln!` panic when the reader has gone (a closed pipe,
//! a terminal that hung up), and a panic in the middle of a job throws the
//! job away. Everything the CLI prints goes through [`out`] (stdout) and
//! [`err`] (stderr) instead, which drop text nobody can read.
//!
//! Lines for stderr also make room for the progress bar: while one is on
//! screen they are printed above it, so log lines, findings and the
//! interrupt message never tear it.

use indicatif::ProgressBar;
use std::fmt::Arguments;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Set once stdout has refused a write: everything after is dropped.
static STDOUT_GONE: AtomicBool = AtomicBool::new(false);

/// The progress bar on screen, if any.
static BAR: Mutex<Option<ProgressBar>> = Mutex::new(None);

/// Print one line on stdout. After the first failed write (the reader has
/// gone) the rest is dropped quietly.
pub fn out(args: Arguments<'_>) {
    if STDOUT_GONE.load(Ordering::Relaxed) {
        return;
    }
    let mut stdout = std::io::stdout().lock();
    if stdout
        .write_fmt(args)
        .and_then(|()| stdout.write_all(b"\n"))
        .is_err()
    {
        STDOUT_GONE.store(true, Ordering::Relaxed);
    }
}

/// Print one line on stderr, above the progress bar when one is showing.
/// Write errors are ignored: a job must finish even when nobody watches.
pub fn err(args: Arguments<'_>) {
    let text = args.to_string();
    let write = || {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{text}");
    };
    // Clone the bar and release the lock before drawing, so a slow
    // terminal never holds up another thread's line.
    let bar = BAR.lock().unwrap_or_else(PoisonError::into_inner).clone();
    match bar {
        Some(bar) => bar.suspend(write),
        None => write(),
    }
}

/// Make `bar` the one lines are printed above (or none).
pub fn set_bar(bar: Option<ProgressBar>) {
    *BAR.lock().unwrap_or_else(PoisonError::into_inner) = bar;
}

/// Take the progress bar off the screen, for a process about to exit.
pub fn clear_bar() {
    let bar = BAR.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(bar) = bar {
        bar.finish_and_clear();
    }
}

/// `println!` that never panics.
macro_rules! outln {
    () => {
        $crate::term::out(format_args!(""))
    };
    ($($arg:tt)*) => {
        $crate::term::out(format_args!($($arg)*))
    };
}

/// `eprintln!` that never panics and keeps clear of the progress bar.
macro_rules! errln {
    () => {
        $crate::term::err(format_args!(""))
    };
    ($($arg:tt)*) => {
        $crate::term::err(format_args!($($arg)*))
    };
}

pub(crate) use {errln, outln};
