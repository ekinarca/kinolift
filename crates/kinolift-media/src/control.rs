//! Cancellation and progress for long FFmpeg runs.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

type Hook = Box<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct Inner {
    cancelled: AtomicBool,
    hooks: Mutex<Hooks>,
}

#[derive(Default)]
struct Hooks {
    next_id: u64,
    list: Vec<(u64, Hook)>,
}

/// Shared flag that asks a running operation to stop. Cloning shares it.
///
/// Besides the flag, a token runs the hooks registered with
/// [`CancelToken::on_cancel`] the moment it is cancelled. The media crate
/// uses them to kill its FFmpeg children at once, so a read or write that is
/// blocked on a stalled FFmpeg returns instead of waiting for the next frame
/// boundary.
#[derive(Clone, Default)]
pub struct CancelToken(Arc<Inner>);

impl std::fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelToken")
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl CancelToken {
    /// A token that has not been cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ask every holder to stop, and run the registered hooks once.
    pub fn cancel(&self) {
        if self.0.cancelled.swap(true, Ordering::SeqCst) {
            return;
        }
        // Run the hooks outside the lock: a hook may drop a registration.
        let hooks = std::mem::take(
            &mut self
                .0
                .hooks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .list,
        );
        for (_, hook) in hooks {
            hook();
        }
    }

    /// Whether cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::SeqCst)
    }

    /// Run `hook` when the token is cancelled (at once if it already is).
    /// The hook stays registered until the returned guard is dropped.
    pub fn on_cancel(&self, hook: impl Fn() + Send + Sync + 'static) -> CancelHook {
        let mut hooks = self.0.hooks.lock().unwrap_or_else(PoisonError::into_inner);
        // `cancel` sets the flag before it drains the list, so checking the
        // flag under the lock cannot miss a cancellation.
        if self.is_cancelled() {
            drop(hooks);
            hook();
            return CancelHook {
                token: Weak::new(),
                id: 0,
            };
        }
        hooks.next_id += 1;
        let id = hooks.next_id;
        hooks.list.push((id, Box::new(hook)));
        CancelHook {
            token: Arc::downgrade(&self.0),
            id,
        }
    }
}

/// Registration of a cancel hook; dropping it removes the hook.
#[must_use = "the hook is removed when this guard is dropped"]
pub struct CancelHook {
    token: Weak<Inner>,
    id: u64,
}

impl std::fmt::Debug for CancelHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelHook")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Drop for CancelHook {
    fn drop(&mut self) {
        if let Some(inner) = self.token.upgrade() {
            inner
                .hooks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .list
                .retain(|(id, _)| *id != self.id);
        }
    }
}

/// What [`emergency_stop`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmergencyStop {
    /// FFmpeg processes that were killed.
    pub killed: usize,
    /// Unfinished output files that were removed.
    pub removed: Vec<std::path::PathBuf>,
}

/// Kill every FFmpeg process this program started that is still running,
/// and remove the unfinished files they were writing.
///
/// Meant for a hard exit (a second Ctrl-C) that will not run destructors:
/// without it, an encoder's FFmpeg sees the end of its input, finalises a
/// truncated file and leaves it next to the output. An FFmpeg that is
/// still writing the end of its file (an MP4's index) is stopped too, and
/// its file removed: cut off there, it would be unreadable. One that has
/// already exited successfully is left alone, and its file is moved into
/// place as usual. Finished outputs and completed resume segments are
/// never touched.
///
/// The stop is final. Afterwards this process starts no FFmpeg or ffprobe
/// (every attempt fails as [`crate::error::MediaError::Cancelled`]), and
/// jobs still running end with that error, keeping nothing. To stop one
/// job and carry on, cancel its [`CancelToken`] instead.
pub fn emergency_stop() -> EmergencyStop {
    crate::process::emergency_stop()
}

/// A progress report from FFmpeg's `-progress` output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    /// Frames processed so far.
    pub frames: u64,
    /// Position in the output, seconds.
    pub out_time_s: f64,
    /// Processing speed relative to real time, when known.
    pub speed: Option<f64>,
    /// Whether this is the final report.
    pub done: bool,
}

impl Progress {
    /// Fold one `key=value` line of `-progress` output into `self`.
    /// Returns `true` when the line completes a report.
    pub fn absorb(&mut self, line: &str) -> bool {
        let Some((key, value)) = line.trim().split_once('=') else {
            return false;
        };
        let value = value.trim();
        match key {
            "frame" => {
                if let Ok(f) = value.parse() {
                    self.frames = f;
                }
            }
            "out_time_us" | "out_time_ms" => {
                // Despite its name, out_time_ms is also in microseconds.
                if let Ok(us) = value.parse::<i64>() {
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "FFmpeg's out_time_us stays far below 2^53 µs (285 years), where f64 is exact"
                    )]
                    let s = us.max(0) as f64 / 1e6;
                    self.out_time_s = s;
                }
            }
            "speed" => {
                self.speed = value.trim_end_matches('x').trim().parse().ok();
            }
            "progress" => {
                self.done = value == "end";
                return true;
            }
            _ => {}
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parses_progress_block() {
        let mut p = Progress::default();
        let lines = [
            "frame=120",
            "fps=240.1",
            "out_time_us=4000000",
            "speed=8.01x",
            "progress=continue",
        ];
        let mut complete = false;
        for l in lines {
            complete = p.absorb(l);
        }
        assert!(complete && !p.done);
        assert_eq!(p.frames, 120);
        assert!((p.out_time_s - 4.0).abs() < 1e-9);
        assert_eq!(p.speed, Some(8.01));
        assert!(p.absorb("progress=end") && p.done);
        p.absorb("speed=N/A");
        assert_eq!(p.speed, None);
    }

    #[test]
    fn token_is_shared() {
        let a = CancelToken::new();
        let b = a.clone();
        assert!(!b.is_cancelled());
        a.cancel();
        assert!(b.is_cancelled());
    }

    #[test]
    fn hooks_run_once_and_can_be_removed() {
        let token = CancelToken::new();
        let fired = Arc::new(AtomicUsize::new(0));
        let kept = {
            let fired = fired.clone();
            token.on_cancel(move || {
                fired.fetch_add(1, Ordering::SeqCst);
            })
        };
        let removed = {
            let fired = fired.clone();
            token.on_cancel(move || {
                fired.fetch_add(100, Ordering::SeqCst);
            })
        };
        drop(removed);
        token.cancel();
        token.cancel();
        assert_eq!(fired.load(Ordering::SeqCst), 1);
        // Registering after cancellation runs the hook at once.
        let late = {
            let fired = fired.clone();
            token.on_cancel(move || {
                fired.fetch_add(10, Ordering::SeqCst);
            })
        };
        assert_eq!(fired.load(Ordering::SeqCst), 11);
        drop((kept, late));
    }
}
