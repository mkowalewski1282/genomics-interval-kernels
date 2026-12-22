//! `DistBioProvider` - a single, generic `TableProvider` for the range operations.
//!
//! It keeps next to the vendored provider an explicit `DistQuery` (the constructor parameters
//! and the query options), because the fields of the vendored providers are private and cannot
//! be read during serialization. The vendored provider gives the schema; `scan()` builds the
//! plan for a cluster with the shared planning (`plan_operation`:
//! `IndexedProbeExec` over equal parts of the probe input, the two-phase merge), with the probe
//! input split into row ranges (`RowRangeProbe`), and puts the result sink of the query's result
//! mode on top. Every task runs the vendored kernels - the algorithms (COITrees) are not
//! reimplemented.
//!
//! One type instead of one type per operation. Adding another operation = one enum
//! variant + one `match` arm in the shared planning.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::datasource::{TableProvider, TableType};
use datafusion::error::Result;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionContext as DFSessionContext;
use crate::datafusion_bio_function_ranges::BioSessionExt;
use crate::plan::{plan_operation, project_columns, vendored_provider};
use crate::result_sink::{normalized_columns, result_mode_schema, ResultSinkExec};

use crate::distributed::dist_options::ResultMode;
use crate::distributed::dist_payload::{DistPayload, DistQuery};
use crate::result_parquet::ResultParquetExec;
use crate::result_stream::ResultStreamExec;
use crate::distributed::row_range::RowRangeProbe;
use crate::distributed::config::bio_session_config;

pub struct DistBioProvider {
    inner: Arc<dyn TableProvider>,
    query: DistQuery,
    /// The provider's own session with the tables of the query registered.
    session: Arc<DFSessionContext>,
}

impl fmt::Debug for DistBioProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DistBioProvider({:?})", self.query)
    }
}

impl DistBioProvider {
    pub fn payload(&self) -> &DistPayload {
        &self.query.payload
    }

    pub fn query(&self) -> &DistQuery {
        &self.query
    }

    /// Builds its own, one-off bio session (it does not share state with the query's
    /// session) - registers the data sources (Parquet or CSV, see
    /// `register_source`) and constructs the actual vendored provider.
    ///
    /// Building the session ourselves on every reconstruction is DELIBERATE: it is
    /// exactly what a real executor in a separate process would have to do
    /// (it has no access to the client's memory) - so the same code works both in
    /// in-process standalone mode and in a multi-process deployment.
    ///
    /// The session uses THE SAME `bio_session_config()` as the client/scheduler session.
    /// This matters: this session builds the physical plans of the children, so it decides
    /// the number of partitions on which the scheduler's `EnsureRequirements` rule later bases
    /// its decision to insert a shuffle. A configuration mismatch between these two places
    /// silently broke the distribution.
    pub async fn build(query: DistQuery) -> Result<Self> {
        let payload = &query.payload;
        let session = Arc::new(DFSessionContext::new_with_bio(bio_session_config()));

        let inner = vendored_provider(&session, payload).await?;

        Ok(Self { inner, query, session })
    }
}

#[async_trait]
impl TableProvider for DistBioProvider {
    /// In result mode A and in mode `stream` the table is the sink's rows `{rows, checksum}`.
    fn schema(&self) -> SchemaRef {
        if self.query.options.result_mode.returns_summary() {
            result_mode_schema()
        } else {
            self.inner.schema()
        }
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // Mode stream without an endpoint, mode parquet without a directory (or either outside
        // its mode) is a plan error.
        self.query.options.validate()?;
        let mode = self.query.options.result_mode;
        // In result mode A and in modes stream and parquet the projection refers to the sink's
        // rows: the operation is planned whole and the sink (`ResultSinkExec`, `ResultStreamExec`,
        // `ResultParquetExec`) goes on top.
        let probe = RowRangeProbe { partitions: state.config().target_partitions() };
        let index = self.query.options.index_params();
        let plan = plan_operation(&self.session, state, &self.query.payload, &probe, &index).await?;
        if mode == ResultMode::Full {
            return project_columns(plan, projection);
        }
        let payload = &self.query.payload;
        let columns = normalized_columns(payload.op(), payload.cols());
        let options = &self.query.options;
        let sink: Arc<dyn ExecutionPlan> = match (mode, &options.stream_endpoint, &options.parquet_dir) {
            (ResultMode::Stream, Some(endpoint), _) => {
                Arc::new(ResultStreamExec::try_new(plan, payload.op(), columns, endpoint.clone())?)
            }
            (ResultMode::Parquet, _, Some(dir)) => {
                Arc::new(ResultParquetExec::try_new(plan, payload.op(), columns, dir.clone())?)
            }
            _ => Arc::new(ResultSinkExec::try_new(plan, payload.op(), mode, columns)?),
        };
        project_columns(sink, projection)
    }
}

#[cfg(test)]
mod task_plan_tests {
    //! The plans of the indexed operations as the scheduler serializes them for the tasks.
    use super::*;
    use crate::distributed::bio_phys_codec::BioRangesPhysicalCodec;
    use crate::distributed::dist_options::{DistOptions, OverlapSide};
    use crate::distributed::dist_payload::{Cols, TableRef};
    use crate::test_util::parquet_dir;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;

    fn payload(op: &str, df1: &str, df2: &str, side: OverlapSide) -> (DistPayload, OverlapSide) {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let (a, b) = (TableRef::new("df1", df1), TableRef::new("df2", df2));
        let payload = match op {
            "overlap" => DistPayload::Overlap { left: a, right: b, cols, strict: true },
            "nearest" => DistPayload::Nearest {
                left: b, right: a, lcols: cols.clone(), rcols: cols, strict: true, k: 1,
                include_overlaps: true, compute_distance: true,
            },
            _ => DistPayload::Coverage { left: b, right: a, lcols: cols.clone(), rcols: cols, strict: true, coverage: true },
        };
        (payload, side)
    }

    async fn encoded_plan_bytes(payload: DistPayload, side: OverlapSide, index_dir: &std::path::Path) -> usize {
        let mut options = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Count);
        options.overlap_side = side;
        options.index_dir = index_dir.to_path_buf();
        let provider = DistBioProvider::build(DistQuery { payload, options }).await.unwrap();
        let ctx = DFSessionContext::new_with_bio(bio_session_config());
        let plan = provider.scan(&ctx.state(), None, &[], None).await.unwrap();
        let mut bytes = Vec::new();
        PhysicalPlanNode::try_from_physical_plan(plan, &BioRangesPhysicalCodec::default())
            .unwrap()
            .try_encode(&mut bytes)
            .unwrap();
        bytes.len()
    }

    /// The plan of an indexed task carries no data: its size does not depend on the inputs
    /// (only file paths, schemas and the kernel template travel).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn task_plan_is_small() {
        let tmp = tempfile::tempdir().unwrap();
        let mut dirs = Vec::new();
        for scale in [1, 10] {
            dirs.push((
                parquet_dir(&tmp.path().join(format!("a{scale}")), 4_000 * scale, 1),
                parquet_dir(&tmp.path().join(format!("b{scale}")), 2_000 * scale, 9),
            ));
        }
        for (op, side) in [("overlap", OverlapSide::Smaller), ("overlap", OverlapSide::Right), ("nearest", OverlapSide::Smaller), ("coverage", OverlapSide::Smaller)] {
            let mut sizes = Vec::new();
            for (df1, df2) in &dirs {
                let (payload, side) = payload(op, df1, df2, side);
                sizes.push(encoded_plan_bytes(payload, side, &tmp.path().join("index")).await);
            }
            assert!(sizes.iter().all(|&n| n < 64 * 1024), "{op}/{side:?}: {sizes:?}");
            // Ten times the rows, the same plan (up to the digits of the paths and statistics).
            let (small, large) = (sizes[0] as f64, sizes[1] as f64);
            assert!((large - small).abs() / small < 0.05, "{op}/{side:?}: {sizes:?}");
        }
    }

    /// The same on the real data: nearest and coverage with ex-rna (9.9 M rows) as df2, overlap
    /// 8-7. Run with `cargo test --lib task_plan_is_small_on_real_data -- --ignored` (needs
    /// `~/bench_data/databio-8p`, or `BIO_BENCH_DATA` pointing at it).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[ignore = "needs the databio-8p data"]
    async fn task_plan_is_small_on_real_data() {
        let root = std::env::var("BIO_BENCH_DATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap()).join("bench_data/databio-8p"));
        let (anno, rna) = (root.join("ex-anno"), root.join("ex-rna"));
        let tmp = tempfile::tempdir().unwrap();
        for (op, df1, df2) in [("nearest", &anno, &rna), ("coverage", &anno, &rna), ("overlap", &rna, &anno)] {
            let (payload, side) = payload(op, &df1.to_string_lossy(), &df2.to_string_lossy(), OverlapSide::Smaller);
            let bytes = encoded_plan_bytes(payload, side, tmp.path()).await;
            eprintln!("{op}: task plan of {bytes} bytes");
            assert!(bytes < 64 * 1024, "{op}: task plan of {bytes} bytes");
        }
    }
}
