//! The number of partitions of the sessions of an engine (`BIO_TARGET_PARTITIONS`).

use datafusion::prelude::SessionConfig;

/// The target number of partitions (`target_partitions`) for ALL sessions - the client,
/// scheduler, executors and the providers' internal sessions. For parallelism P the benchmark
/// orchestrator sets it to `max(P, 2)` (one executor per CPU with one slot each; values below 2
/// are rejected, see `target_partitions`) in the environment
/// of every cluster process and of the client - a mismatch between processes would silently
/// break the distribution (see `bio_session_config`). Unset or empty -> 4 (the value used
/// before it became configurable).
pub const TARGET_PARTITIONS_ENV: &str = "BIO_TARGET_PARTITIONS";
pub const DEFAULT_TARGET_PARTITIONS: usize = 4;

/// The value of `BIO_TARGET_PARTITIONS`: an integer >= 2. The binaries validate it at start-up.
/// The bound comes from plans with a hash shuffle by chromosome, which DataFusion does not insert
/// at 1 partition (so they ran in one stage). The plans of the operations no longer shuffle by
/// chromosome (equal row ranges, `row_range.rs`) and would be correct at 1; the bound is kept so
/// that the binaries and the benchmark's `max(P, 2)` mapping stay as they are.
pub fn target_partitions() -> std::result::Result<usize, String> {
    match std::env::var(TARGET_PARTITIONS_ENV) {
        Ok(v) if !v.is_empty() => v
            .parse::<usize>()
            .ok()
            .filter(|n| *n >= 2)
            .ok_or_else(|| format!("{TARGET_PARTITIONS_ENV}: expected an integer ≥ 2, got {v:?}")),
        _ => Ok(DEFAULT_TARGET_PARTITIONS),
    }
}

/// The session configuration used BOTH by the client/scheduler session AND by the
/// internal sessions built in `DistBioProvider::build()`.
///
/// Why a single place: the internal session builds the physical plans of the children
/// (`create_physical_plan()`), so it decides the number of partitions on which the
/// scheduler's `EnsureRequirements` rule (DataFusion 55; it replaced `EnforceDistribution`)
/// later bases the decision whether to insert a shuffle.
/// A mismatch between these configurations silently broke the distribution.
///
/// `target_partitions >= 2`: see `target_partitions`.
///
/// We register `BioConfig::default()` explicitly, even though `new_with_bio()` does not
/// require it - so that `interval_join_algorithm = Coitrees` and
/// `interval_join_low_memory = false` are written out rather than silently taken
/// from the defaults. `IntervalJoinPhysicalCodec` assumes exactly these values (they
/// cannot be read from a node instance), so the invariant is better visible in the code.
pub fn bio_session_config() -> SessionConfig {
    // The binaries validate the variable at start-up (a usage error, exit code 2), so an
    // invalid value here is a programmer error.
    let partitions = target_partitions().unwrap_or_else(|e| panic!("{e}"));
    crate::session::bio_session_config(partitions)
}
