//! The interval-join settings of the bio session, fixed for every engine.
//!
//! `algorithm`/`low_memory` have no public getters on `IntervalJoinExec`, so they cannot be
//! read from an existing node. They are the values of the session's `BioConfig`
//! (`interval_join_algorithm`, `interval_join_low_memory`) that `session::bio_session_config`
//! registers explicitly; the nodes that rebuild an interval join (`indexed_probe.rs`) and the
//! engines' codecs use these constants, so the assumption lives in one place.

use datafusion_bio_function_ranges::Algorithm;

pub const INTERVAL_JOIN_ALGORITHM: Algorithm = Algorithm::Coitrees;
pub const INTERVAL_JOIN_LOW_MEMORY: bool = false;
