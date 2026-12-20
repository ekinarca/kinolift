//! Progress, speed and time-left estimates.

use kinolift_proto::{ProgressInfo, Stage};
use std::time::{Duration, Instant};

/// How often progress is reported.
const INTERVAL: Duration = Duration::from_millis(250);

/// Weight of the newest interval in the smoothed speed. Low enough that one
/// slow frame (a scene cut, a GPU hiccup) does not swing the estimate,
/// high enough to follow real changes within a few seconds.
const SMOOTHING: f64 = 0.2;

/// Turns a stream of "frames done" counts into throttled progress reports.
#[derive(Debug)]
pub struct Meter {
    stage: Stage,
    total: Option<u64>,
    started: Instant,
    last: Instant,
    last_done: u64,
    /// Frames done before measuring started (a resumed job's).
    first_done: u64,
    rate: Option<f64>,
}

impl Meter {
    /// Start measuring `stage`, which has `total` frames if known.
    pub fn new(stage: Stage, total: Option<u64>) -> Self {
        Self::resuming(stage, total, 0)
    }

    /// Start measuring `stage` of `total` frames, of which `done` were done
    /// before (by an earlier run of a resumed job). Reports count them, so
    /// progress continues where it stopped; the speed and the time left
    /// count only the frames done from now on.
    pub fn resuming(stage: Stage, total: Option<u64>, done: u64) -> Self {
        let now = Instant::now();
        Self {
            stage,
            total: total.filter(|&t| t > 0),
            started: now,
            last: now,
            last_done: done,
            first_done: done,
            rate: None,
        }
    }

    /// Record `done` frames; returns a report when one is due.
    pub fn tick(&mut self, done: u64) -> Option<ProgressInfo> {
        let now = Instant::now();
        let dt = now.duration_since(self.last);
        if dt < INTERVAL {
            return None;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "frame and packet counts are far below 2^53, where f64 is exact"
        )]
        let instant = done.saturating_sub(self.last_done) as f64 / dt.as_secs_f64();
        self.rate = Some(self.rate.map_or(instant, |r| r + SMOOTHING * (instant - r)));
        self.last = now;
        self.last_done = done;
        Some(self.report(done))
    }

    /// The final report.
    pub fn finish(&mut self, done: u64) -> ProgressInfo {
        let elapsed = self.started.elapsed().as_secs_f64();
        #[allow(
            clippy::cast_precision_loss,
            reason = "frame and packet counts are far below 2^53, where f64 is exact"
        )]
        if elapsed > 0.0 && done > self.first_done {
            self.rate = Some((done - self.first_done) as f64 / elapsed);
        }
        let mut p = self.report(done);
        p.eta_s = Some(0.0);
        p
    }

    /// Time since the meter started.
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    fn report(&self, done: u64) -> ProgressInfo {
        #[allow(
            clippy::cast_precision_loss,
            reason = "frame and packet counts are far below 2^53, where f64 is exact"
        )]
        let eta_s = match (self.total, self.rate) {
            (Some(total), Some(rate)) if rate > 0.0 => {
                Some(total.saturating_sub(done) as f64 / rate)
            }
            _ => None,
        };
        ProgressInfo {
            stage: self.stage,
            done,
            total: self.total,
            rate: self.rate,
            eta_s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttles_and_estimates() {
        let mut m = Meter::new(Stage::Render, Some(100));
        assert!(m.tick(1).is_none(), "reports are throttled");
        m.last -= Duration::from_secs(1);
        // The throttled tick is not lost: 11 frames over one second.
        let p = m.tick(11).unwrap();
        assert!((p.rate.unwrap() - 11.0).abs() < 0.1, "{p:?}");
        assert!((p.eta_s.unwrap() - 89.0 / 11.0).abs() < 0.1, "{p:?}");
        let end = m.finish(100);
        assert_eq!(end.eta_s, Some(0.0));
        assert_eq!(Meter::new(Stage::Analyze, Some(0)).total, None);
    }

    /// A resumed render reports the frames done before as done, but its
    /// speed counts only the frames rendered now.
    #[test]
    fn resumed_meters_count_only_new_frames_for_speed() {
        let mut m = Meter::resuming(Stage::Render, Some(100), 60);
        m.last -= Duration::from_secs(1);
        let p = m.tick(70).unwrap();
        assert_eq!(p.done, 70);
        assert!((p.rate.unwrap() - 10.0).abs() < 0.1, "{p:?}");
        assert!((p.eta_s.unwrap() - 3.0).abs() < 0.1, "{p:?}");
        m.started -= Duration::from_secs(4);
        let end = m.finish(100);
        assert_eq!(end.done, 100);
        assert!((end.rate.unwrap() - 10.0).abs() < 0.5, "{end:?}");
        // Nothing rendered now: no speed to report from this run.
        let none = Meter::resuming(Stage::Render, Some(100), 100).finish(100);
        assert_eq!(none.rate, None);
    }
}
