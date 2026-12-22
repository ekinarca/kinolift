//! Run a helper program with a hard time limit.
//!
//! stdout and stderr are drained on their own threads (so a chatty child
//! cannot block on a full pipe), the child is polled until the deadline and
//! killed past it. Collecting the output is bounded by the same deadline: a
//! grandchild that inherited the pipes and outlives the child cannot hold
//! the caller past it. On Windows the child gets no console window, so a
//! GUI host never flashes one.

use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// Output of a finished child.
#[derive(Debug, Clone)]
pub struct Finished {
    /// Exit status.
    pub status: ExitStatus,
    /// Captured stdout (lossy UTF-8).
    pub stdout: String,
    /// Captured stderr (lossy UTF-8).
    pub stderr: String,
}

/// Why a child did not produce output.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// The program could not be started (usually: not installed).
    #[error("could not start {program}: {source}")]
    Spawn {
        /// Program name.
        program: String,
        /// Cause.
        source: std::io::Error,
    },
    /// The program ran past its time limit and was killed.
    #[error("{program} did not finish within {limit:?}")]
    TimedOut {
        /// Program name.
        program: String,
        /// The limit.
        limit: Duration,
    },
    /// Waiting on the child failed.
    #[error("waiting for {program}: {source}")]
    Wait {
        /// Program name.
        program: String,
        /// Cause.
        source: std::io::Error,
    },
}

impl RunError {
    /// The program is not installed.
    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::Spawn { source, .. } if source.kind() == std::io::ErrorKind::NotFound)
    }
}

/// Captured output is capped; the tools we run print a few hundred bytes.
/// Past the cap the pipe is still drained (and discarded) so the child never
/// blocks on a full pipe.
const MAX_OUTPUT: usize = 1024 * 1024;

/// After the child exits, how long the pipe readers get to reach end of
/// file even when the deadline has already passed.
const PIPE_GRACE: Duration = Duration::from_millis(100);

/// A pipe being read on its own thread.
struct Drain {
    buf: Arc<Mutex<Vec<u8>>>,
    done: mpsc::Receiver<()>,
}

impl Drain {
    /// Start reading `r`. `None` when there is no pipe or no thread could be
    /// started (the pipe is then closed and its output lost).
    fn start(r: Option<impl Read + Send + 'static>) -> Option<Self> {
        let mut r = r?;
        let buf = Arc::new(Mutex::new(Vec::new()));
        let (tx, done) = mpsc::channel();
        let sink = Arc::clone(&buf);
        thread::Builder::new()
            .name("kinolift-hw-pipe".to_owned())
            .spawn(move || {
                let mut chunk = [0u8; 8192];
                loop {
                    match r.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            let mut b = sink.lock().unwrap_or_else(PoisonError::into_inner);
                            let room = MAX_OUTPUT.saturating_sub(b.len());
                            b.extend_from_slice(&chunk[..n.min(room)]);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => break,
                    }
                }
                let _ = tx.send(());
            })
            .ok()?;
        Some(Self { buf, done })
    }

    /// What was read, after waiting for end of file until `until` (forever
    /// when `None`). Output read so far is returned even if the pipe is
    /// still open.
    fn finish(self, until: Option<Instant>) -> String {
        match until {
            Some(t) => {
                let _ = self
                    .done
                    .recv_timeout(t.saturating_duration_since(Instant::now()));
            }
            None => {
                let _ = self.done.recv();
            }
        }
        let b = self.buf.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Run `program args...` and wait at most `limit`.
///
/// # Errors
///
/// [`RunError`] when the program cannot start, times out or cannot be
/// waited on. A non-zero exit is not an error: inspect
/// [`Finished::status`].
pub fn run(program: &str, args: &[&str], limit: Duration) -> Result<Finished, RunError> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        // CREATE_NO_WINDOW
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|source| RunError::Spawn {
        program: program.to_owned(),
        source,
    })?;
    let start = Instant::now();
    let out = Drain::start(child.stdout.take());
    let err = Drain::start(child.stderr.take());
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(RunError::TimedOut {
                    program: program.to_owned(),
                    limit,
                });
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(source) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(RunError::Wait {
                    program: program.to_owned(),
                    source,
                });
            }
        }
    };
    // `None` (wait for end of file without a deadline) only when the limit
    // itself is unbounded.
    let until = start
        .checked_add(limit)
        .map(|d| d.max(Instant::now() + PIPE_GRACE));
    let collect = |d: Option<Drain>| d.map(|d| d.finish(until)).unwrap_or_default();
    Ok(Finished {
        status,
        stdout: collect(out),
        stderr: collect(err),
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn captures_output() {
        let f = run(
            "sh",
            &["-c", "echo hi; echo err >&2"],
            Duration::from_secs(5),
        )
        .unwrap();
        assert!(f.status.success());
        assert_eq!(f.stdout, "hi\n");
        assert_eq!(f.stderr, "err\n");
    }

    #[test]
    fn kills_on_timeout() {
        let t = Instant::now();
        let r = run("sh", &["-c", "sleep 10"], Duration::from_millis(200));
        assert!(matches!(r, Err(RunError::TimedOut { .. })));
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn grandchild_holding_the_pipe_cannot_outlast_the_limit() {
        // `sh` exits at once; the backgrounded `sleep` keeps stdout open.
        let t = Instant::now();
        let f = run(
            "sh",
            &["-c", "sleep 5 & echo hi"],
            Duration::from_millis(500),
        )
        .unwrap();
        assert!(f.status.success());
        assert_eq!(f.stdout, "hi\n");
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    }

    #[test]
    fn large_output_is_capped_without_blocking_the_child() {
        let f = run(
            "sh",
            &["-c", "head -c 3000000 /dev/zero"],
            Duration::from_secs(10),
        )
        .unwrap();
        assert!(
            f.status.success(),
            "the child must not block on a full pipe"
        );
        assert_eq!(f.stdout.len(), MAX_OUTPUT);
    }

    #[test]
    fn missing_program() {
        let r = run(
            "kinolift-definitely-not-a-program",
            &[],
            Duration::from_secs(1),
        );
        assert!(r.unwrap_err().is_not_found());
    }
}
