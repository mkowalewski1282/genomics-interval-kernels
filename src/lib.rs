//! Engine-independent interval kernels, index and planning, shared by ballista-genomics,
//! datafusion-distributed-genomics and sail-genomics: the engines run the same code, so a
//! difference in their measurements comes from the engines, not from the algorithms.
//!
//! The boundary: a stream of Arrow batches of the probe input + an index -> a stream of
//! batches of the result. The engines provide the probe input (`plan::ProbeSource`), carry the
//! parameters of a query (their codecs, request formats) and deliver the result.
//!
//! Module map:
//! - `types`              - `DistOp`, `DistPayload`, `Cols`, `TableRef`, result and index modes
//! - `session`            - the bio session of an operation, its data sources, Parquet footers
//! - `plan`               - `plan_operation`: the plan of one query over an engine's probe input
//! - `plan_props`         - plan properties of the kernel nodes built with a struct literal
//! - `join_config`        - the interval-join settings assumed by every engine
//! - `indexed_probe`      - `IndexedProbeExec`: an indexed operation in one stage, the index built once
//! - `index_build`        - `IndexBuildExec`: the index as a stream of bytes for an engine that broadcasts it
//! - `index_file`         - the index file (Arrow IPC, mapped without a copy)
//! - `index_lock`         - building an index once per host under a lock file
//! - `index_registry`     - the per-process registry of the current query's indexes
//! - `streaming_subtract` - subtract streamed over the union of df2's intervals
//! - `task_label`         - the label of a task in the names of its files and streams
//! - `two_phase_merge`    - merge of equal parts in parallel, then one streaming pass
//! - `result_sink`        - `ResultSinkExec`: result mode A (row count and checksum per partition)
//! - `result_parquet`     - `ResultParquetExec`: result mode parquet (every partition's result to its own file)
//! - `result_stream`      - `ResultStreamExec`: result mode stream (feature `flight`)
//! - `flight_stream`      - the Arrow Flight transport of result mode stream (feature `flight`)
//! - `distributed`        - the layer of the engines built on DataFusion plans: options, planning of a
//!                          query, row ranges, codecs (feature `distributed`)
//! - `checksum`           - row-order-independent checksum of a result
//! - `test_util`          - helpers of the unit tests (feature `test-util`)
//!
//! The vendored crates and their patches: `vendor/PATCH.md`.

pub mod checksum;
#[cfg(feature = "distributed")]
pub mod distributed;
#[cfg(feature = "flight")]
pub mod flight_stream;
pub mod index_build;
pub mod index_file;
pub mod index_lock;
pub mod index_registry;
pub mod indexed_probe;
pub mod join_config;
pub mod plan;
pub mod plan_props;
pub mod result_parquet;
pub mod result_sink;
#[cfg(feature = "flight")]
pub mod result_stream;
pub mod session;
pub mod streaming_subtract;
pub mod task_label;
pub mod two_phase_merge;
pub mod types;

#[cfg(any(test, feature = "test-util"))]
pub mod test_util;

#[cfg(test)]
mod prebuilt_tests;

pub use types::{Cols, DistOp, DistPayload, TableRef};

/// The vendored interval crate (vendor/PATCH.md), for the engines' own uses of its types
/// (codecs, session extensions): the engines take it from here, so they run exactly this copy.
pub use datafusion_bio_function_ranges;

/// The COITree variant the kernels are built with (`"avx"`, `"neon"` or `"basic"`), chosen at
/// compile time from the target features (`.cargo/config.toml`).
pub use coitrees::VARIANT as COITREE_VARIANT;

/// The directory this crate was compiled from: a checkout of a git dependency
/// (`.../.cargo/git/checkouts/...`) or a local path. The engines report it next to the pinned
/// revision of their `Cargo.lock`, so a build from a local copy is visible in the measurements.
pub const SOURCE_DIR: &str = env!("CARGO_MANIFEST_DIR");

#[cfg(test)]
mod tests {
    /// `.cargo/config.toml` builds for `target-cpu=skylake`, which selects the AVX tree, as in
    /// the polars-bio wheel.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn variant_is_avx_on_x86_64() {
        assert_eq!(super::COITREE_VARIANT, "avx");
    }
}
