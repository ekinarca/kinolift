//! Injected failures, so that recovery can be tested without a failing GPU.
//!
//! Faults exist only in this crate's tests and with the `fault-injection`
//! feature, which reads them from `KL_FAULT` when an upscaler is built (and
//! lets tests set them with `FastUpscaler::inject_faults`):
//!
//! ```text
//! KL_FAULT=oom@frame0:tile3,devlost@frame2,panic@tile5,slow@tile0:3000ms
//! ```
//!
//! Each rule names a fault (`oom`, `devlost`, `panic`, `cancel`, `slow` or
//! `stall`), optionally the frame (in submission order, from 0) and the tile
//! (in grid order, from 0) it hits, and for `slow` and `stall` a duration.
//! A rule fires once, at the first tile it matches; list it twice to fire
//! twice. `oom`, `devlost`, `panic` and `cancel` take the place of the model
//! run (a panic as if from inside the model), so faults need no GPU. `slow`
//! adds device time to the tile's record without taking any; `stall` makes
//! the tile's worker wait that long before it runs the tile, so tests can
//! order events between workers.

use std::time::Duration;

/// A failure to inject into one tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fault {
    /// The tile runs out of memory.
    OutOfMemory,
    /// The device is lost while the tile runs.
    DeviceLost,
    /// The model panics while it runs the tile.
    Panic,
    /// The job is cancelled (as if by Ctrl-C) just before the tile runs.
    Cancel,
    /// The tile takes this much longer on the device than it did.
    Slow(Duration),
    /// The tile's worker waits this long, then runs the tile.
    Stall(Duration),
}

/// One rule: a fault and where it strikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Rule {
    pub fault: Fault,
    pub frame: Option<u64>,
    pub tile: Option<usize>,
}

/// Parse a `KL_FAULT` value.
///
/// # Errors
///
/// A description of the first rule that does not parse.
#[cfg_attr(
    not(any(test, feature = "fault-injection")),
    allow(
        dead_code,
        reason = "only fault-injection builds and tests read KL_FAULT"
    )
)]
pub(crate) fn parse(spec: &str) -> Result<Vec<Rule>, String> {
    let mut rules = Vec::new();
    for text in spec.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (name, rest) = text.split_once('@').unwrap_or((text, ""));
        let mut rule = Rule {
            fault: match name {
                "oom" => Fault::OutOfMemory,
                "devlost" => Fault::DeviceLost,
                "panic" => Fault::Panic,
                "cancel" => Fault::Cancel,
                "slow" => Fault::Slow(Duration::ZERO),
                "stall" => Fault::Stall(Duration::ZERO),
                _ => return Err(format!("unknown fault {name:?} in {text:?}")),
            },
            frame: None,
            tile: None,
        };
        for part in rest.split(':').filter(|p| !p.is_empty()) {
            let bad = || format!("cannot read {part:?} in {text:?}");
            if let Some(n) = part.strip_prefix("frame") {
                rule.frame = Some(n.parse().map_err(|_| bad())?);
            } else if let Some(n) = part.strip_prefix("tile") {
                rule.tile = Some(n.parse().map_err(|_| bad())?);
            } else if let Some(ms) = part.strip_suffix("ms") {
                let duration = Duration::from_millis(ms.parse().map_err(|_| bad())?);
                rule.fault = match rule.fault {
                    Fault::Slow(_) => Fault::Slow(duration),
                    Fault::Stall(_) => Fault::Stall(duration),
                    _ => return Err(bad()),
                };
            } else {
                return Err(bad());
            }
        }
        rules.push(rule);
    }
    Ok(rules)
}

#[cfg(test)]
thread_local! {
    /// Set by a test: the next GPU model load on this thread fails as if
    /// the GPU had run out of memory.
    pub(crate) static FAIL_GPU_LOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this GPU model load is to fail: only when a test asks for it.
#[cfg(test)]
pub(crate) fn gpu_load_fails() -> bool {
    FAIL_GPU_LOAD.with(|fail| fail.replace(false))
}

/// Outside this crate's tests GPU model loads fail only by themselves.
#[cfg(not(test))]
pub(crate) const fn gpu_load_fails() -> bool {
    false
}

/// The rules still waiting to fire.
#[derive(Debug, Default)]
pub(crate) struct Faults {
    #[cfg(any(test, feature = "fault-injection"))]
    rules: std::sync::Mutex<Vec<Rule>>,
}

impl Faults {
    /// Rules to fire.
    #[cfg(any(test, feature = "fault-injection"))]
    pub(crate) fn new(rules: Vec<Rule>) -> Self {
        Self {
            rules: std::sync::Mutex::new(rules),
        }
    }

    /// Replace the rules still waiting to fire.
    #[cfg(any(test, feature = "fault-injection"))]
    pub(crate) fn set(&self, rules: Vec<Rule>) {
        *self
            .rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = rules;
    }

    /// The rules in `KL_FAULT`, with the `fault-injection` feature; none
    /// otherwise.
    ///
    /// # Errors
    ///
    /// A description of a rule that does not parse.
    #[cfg_attr(
        not(feature = "fault-injection"),
        allow(
            clippy::unnecessary_wraps,
            reason = "parsing KL_FAULT can fail with the fault-injection feature"
        )
    )]
    pub(crate) fn from_env() -> Result<Self, String> {
        #[cfg(feature = "fault-injection")]
        if let Some(spec) = std::env::var_os("KL_FAULT") {
            let spec = spec
                .into_string()
                .map_err(|_| "KL_FAULT is not valid UTF-8".to_string())?;
            let rules = parse(&spec)?;
            tracing::warn!(?rules, "injecting faults from KL_FAULT");
            return Ok(Self::new(rules));
        }
        Ok(Self::default())
    }

    /// The fault for tile `tile` of frame `frame`, if a rule matches; the
    /// rule is used up.
    #[cfg(any(test, feature = "fault-injection"))]
    pub(crate) fn take(&self, frame: u64, tile: usize) -> Option<Fault> {
        let mut rules = self
            .rules
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hit = rules
            .iter()
            .position(|r| r.frame.is_none_or(|f| f == frame) && r.tile.is_none_or(|t| t == tile))?;
        Some(rules.remove(hit).fault)
    }

    /// Without fault injection, no tile ever fails on purpose.
    #[cfg(not(any(test, feature = "fault-injection")))]
    #[allow(
        clippy::unused_self,
        reason = "the same call as with fault injection, so call sites need no cfg"
    )]
    pub(crate) fn take(&self, frame: u64, tile: usize) -> Option<Fault> {
        let _ = (frame, tile);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_parse_as_documented() {
        let rules = parse(
            "oom@frame0:tile3, devlost@frame2,panic@tile5,slow@tile0:3000ms,oom,stall@frame1:tile2:250ms",
        )
        .unwrap();
        assert_eq!(
            rules,
            vec![
                Rule {
                    fault: Fault::OutOfMemory,
                    frame: Some(0),
                    tile: Some(3)
                },
                Rule {
                    fault: Fault::DeviceLost,
                    frame: Some(2),
                    tile: None
                },
                Rule {
                    fault: Fault::Panic,
                    frame: None,
                    tile: Some(5)
                },
                Rule {
                    fault: Fault::Slow(Duration::from_secs(3)),
                    frame: None,
                    tile: Some(0)
                },
                Rule {
                    fault: Fault::OutOfMemory,
                    frame: None,
                    tile: None
                },
                Rule {
                    fault: Fault::Stall(Duration::from_millis(250)),
                    frame: Some(1),
                    tile: Some(2)
                },
            ]
        );
        assert_eq!(parse("").unwrap(), vec![]);
    }

    #[test]
    fn bad_rules_are_refused() {
        for bad in [
            "explode",
            "oom@frameX",
            "oom@tile",
            "panic@3000ms",
            "oom@x1",
            "stall@tile1:soonms",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn each_rule_fires_once_where_it_matches() {
        let faults = Faults::new(parse("oom@frame1:tile2,oom@frame1:tile2,panic").unwrap());
        assert_eq!(faults.take(0, 2), Some(Fault::Panic), "the catch-all rule");
        assert_eq!(faults.take(0, 2), None);
        assert_eq!(faults.take(1, 1), None);
        assert_eq!(faults.take(1, 2), Some(Fault::OutOfMemory));
        assert_eq!(faults.take(1, 2), Some(Fault::OutOfMemory));
        assert_eq!(faults.take(1, 2), None);
    }
}
