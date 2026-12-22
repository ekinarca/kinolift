//! Device-id tables and name parsers. Each table cites its sources; update
//! them when vendors ship new parts (an unknown id is never an error: it
//! degrades to an `unknown` family and a fast-tier-only recommendation).

pub mod amd;
pub mod apple;
pub mod intel;
pub mod nvidia;
