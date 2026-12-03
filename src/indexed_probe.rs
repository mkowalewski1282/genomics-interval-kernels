//! `IndexedProbeExec`: an interval operation in ONE stage, with an index built once.
//!
//! The node has one child - the probe input of the engine (`plan::ProbeSource`): in Ballista
//! P equal parts of the probe table, so the stage has P tasks and each task gets only its part;
//! in Sail the batches one task receives. The indexed input is not a child: the node carries a
//! *template* of the kernel plan (for overlap: the interval join that `OverlapProvider` plans,
//! with the scan of the indexed input as its build side and an empty stand-in for the probe
//! side), planned once (in Ballista by the scheduler, serialized with the node).
//!
//! In `execute(p)` the task gets the index of the query from the process registry
//! (`index_registry.rs`):
//! - index mode `shared`: the first task of the query on the host builds it from the
//!   template's scan of the indexed input and writes it to `BIO_INDEX_DIR/<query_id>/<kind>`
//!   under the lock-file protocol (`index_lock.rs`); every process maps the file
//!   (`index_file.rs`, no copy) - one build per query;
//! - index mode `local`: the first task in each process builds it in memory - one build per
//!   executor process;
//!
//! and then runs the unchanged kernel of datafusion-bio-function-ranges on its part of the
//! probe input: for overlap, the template's `IntervalJoinExec` rebuilt with the prebuilt build
//! side (`try_new_with_build_side`, vendor/PATCH.md L2) and the real probe as its right child.
//!
//! Metrics: `index_builds`, `index_loads` (a process mapped an index another process built),
//! `index_rows` and `index_build_time`, counted by the task that built or loaded; the task that
//! built the index also logs `index_build_ms=<n> index_rows=<n> index_bytes=<n>` (the benchmark
//! harness reads it from the executor logs).

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions, execute_stream,
};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::physical_plan::collect;
use datafusion_bio_function_ranges::{
    CountOverlapsExec, CountOverlapsIndex, FilterOp, IntervalJoinExec, NearestExec, PrebuiltBuildSide,
    build_coitree_from_batches, build_count_index_from_batches, build_nearest_indexes,
    build_prebuilt_build_side,
};

use crate::plan_props::{placeholder_props, recompute_with_children};
use futures::{StreamExt, TryStreamExt};

use crate::types::{Cols, IndexMode, TableRef};
use crate::index_file::{IndexData, IndexKind, SubtractIndex, open_index_file, write_index_file};
use crate::streaming_subtract::subtract_stream;
use crate::index_lock::{BuildOutcome, DEFAULT_INDEX_WAIT, build_or_wait};
use crate::index_registry::{IndexKey, query_dir, registry_get_or_init};
use crate::join_config::{INTERVAL_JOIN_ALGORITHM, INTERVAL_JOIN_LOW_MEMORY};

/// Index builds in this process since it started (every kind, every query).
static INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);

/// The number of indexes built in this process since it started: a task that builds an index
/// (mode `local`, or the building task of mode `shared`) adds one; a task that maps an index file
/// another process built, or that waits for the index of its query, adds nothing. Proof of
/// "one build per query" for an engine that runs all tasks in one process.
pub fn index_builds_in_process() -> u64 {
    INDEX_BUILDS.load(Ordering::Relaxed)
}

/// Where the index of a query comes from in an executor process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexSource {
    /// Built once per host into the file in `dir` (`BIO_INDEX_DIR/<query_id>/<kind>`).
    Shared { dir: PathBuf },
    /// Built by the process itself.
    Local,
}

/// The operation and its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeOp {
    /// `swapped`: df1 is the indexed side (the result columns are put back in df1, df2 order).
    Overlap { swapped: bool, strict: bool },
    Nearest { k: u32, include_overlaps: bool, compute_distance: bool, strict: bool },
    Coverage { coverage: bool, strict: bool },
    Subtract { strict: bool },
}

impl ProbeOp {
    pub fn kind(&self) -> IndexKind {
        match self {
            ProbeOp::Overlap { .. } => IndexKind::Overlap,
            ProbeOp::Nearest { .. } => IndexKind::Nearest,
            ProbeOp::Coverage { coverage: true, .. } => IndexKind::Coverage,
            ProbeOp::Coverage { coverage: false, .. } => IndexKind::Count,
            ProbeOp::Subtract { .. } => IndexKind::Subtract,
        }
    }
}

/// See the module documentation.
pub struct IndexedProbeExec {
    pub op: ProbeOp,
    pub query_id: u128,
    pub index_mode: IndexMode,
    /// `BIO_INDEX_DIR` of the query (the root of all query directories).
    pub index_dir: PathBuf,
    pub indexed: TableRef,
    pub indexed_cols: Cols,
    pub probe: Arc<dyn ExecutionPlan>,
    pub probe_cols: Cols,
    pub schema: SchemaRef,
    /// Overlap: the kernel template (the join with the indexed input's scan as its build
    /// side); nearest, coverage: the scan of the indexed input.
    pub template: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl IndexedProbeExec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        op: ProbeOp,
        query_id: u128,
        index_mode: IndexMode,
        index_dir: PathBuf,
        indexed: TableRef,
        indexed_cols: Cols,
        probe: Arc<dyn ExecutionPlan>,
        probe_cols: Cols,
        schema: SchemaRef,
        template: Arc<dyn ExecutionPlan>,
    ) -> Result<Self> {
        if matches!(op, ProbeOp::Overlap { .. }) && template.schema().fields() != schema.fields() {
            return internal_err!("IndexedProbeExec: the template's output schema differs from the node's");
        }
        let partitions = probe.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            op,
            query_id,
            index_mode,
            index_dir,
            indexed,
            indexed_cols,
            probe,
            probe_cols,
            schema,
            template,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    pub fn source(&self) -> IndexSource {
        match self.index_mode {
            IndexMode::Shared => IndexSource::Shared {
                dir: query_dir(&self.index_dir, self.query_id).join(self.op.kind().as_str()),
            },
            IndexMode::Local => IndexSource::Local,
        }
    }
}

impl fmt::Debug for IndexedProbeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IndexedProbeExec({:?}, indexed={})", self.op, self.indexed.name)
    }
}

impl DisplayAs for IndexedProbeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self.op {
            ProbeOp::Overlap { swapped, .. } => format!("overlap, indexed={}", if swapped { "df1" } else { "df2" }),
            ProbeOp::Nearest { .. } => "nearest".to_string(),
            ProbeOp::Coverage { coverage, .. } => if coverage { "coverage" } else { "count" }.to_string(),
            ProbeOp::Subtract { .. } => "subtract".to_string(),
        };
        let mode = match self.index_mode {
            IndexMode::Shared => "shared",
            IndexMode::Local => "local",
        };
        write!(f, "IndexedProbeExec: op={op}, index={mode}, table={}", self.indexed.name)
    }
}

/// The metrics of one task.
#[derive(Clone)]
struct ProbeMetrics {
    builds: Count,
    loads: Count,
    rows: Count,
    build_time: Time,
}

impl ProbeMetrics {
    fn new(set: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            builds: MetricBuilder::new(set).counter("index_builds", partition),
            loads: MetricBuilder::new(set).counter("index_loads", partition),
            rows: MetricBuilder::new(set).counter("index_rows", partition),
            build_time: MetricBuilder::new(set).subset_time("index_build_time", partition),
        }
    }
}

/// Everything a task needs to get the index, detached from the node (moved into the stream).
struct IndexJob {
    op: ProbeOp,
    /// The interval columns of the indexed input.
    cols: Cols,
    key: IndexKey,
    index_dir: PathBuf,
    source: IndexSource,
    template: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    metrics: ProbeMetrics,
}

impl IndexJob {
    async fn index(self) -> Result<Arc<IndexData>> {
        let key = self.key;
        let index_dir = self.index_dir.clone();
        let (index, _) = registry_get_or_init(key, &index_dir, || self.init()).await?;
        Ok(index)
    }

    /// The index of this process: built here, or mapped from the file another task built.
    async fn init(self) -> Result<IndexData> {
        let kind = self.op.kind();
        match &self.source {
            IndexSource::Local => {
                let started = Instant::now();
                let data = self.build().await?;
                let bytes = approx_bytes(&data);
                self.built(started, &data, bytes);
                Ok(data)
            }
            IndexSource::Shared { dir } => {
                let started = Instant::now();
                let built = std::sync::Mutex::new(None);
                let (this, built_ref) = (&self, &built);
                let (path, outcome) = build_or_wait(
                    dir,
                    |path| async move {
                        let data = this.build().await?;
                        let bytes = write_index_file(&path, &data)?;
                        *built_ref.lock().unwrap() = Some(bytes);
                        Ok(())
                    },
                    DEFAULT_INDEX_WAIT,
                )
                .await?;
                let data = open_index_file(&path, kind)?;
                match outcome {
                    BuildOutcome::Built => {
                        let bytes = built.lock().unwrap().take().unwrap_or_default();
                        self.built(started, &data, bytes);
                    }
                    BuildOutcome::Loaded => self.metrics.loads.add(1),
                }
                Ok(data)
            }
        }
    }

    fn built(&self, started: Instant, data: &IndexData, bytes: u64) {
        let elapsed = started.elapsed();
        let rows = indexed_rows(data);
        self.metrics.builds.add(1);
        INDEX_BUILDS.fetch_add(1, Ordering::Relaxed);
        self.metrics.rows.add(rows);
        self.metrics.build_time.add_duration(elapsed);
        tracing::info!("index_build_ms={} index_rows={rows} index_bytes={bytes}", elapsed.as_millis());
    }

    /// The index built from the template's scan of the indexed input.
    async fn build(&self) -> Result<IndexData> {
        match self.op {
            ProbeOp::Overlap { .. } => {
                let join = template_join(&self.template)?;
                let input = execute_stream(Arc::clone(&join.left), Arc::clone(&self.context))?;
                let on_left = join.on.iter().map(|(left, _)| Arc::clone(left)).collect();
                let side = build_prebuilt_build_side(
                    input,
                    on_left,
                    join.intervals.left_interval.clone(),
                    INTERVAL_JOIN_ALGORITHM,
                )
                .await?;
                Ok(IndexData::Overlap(Arc::new(side)))
            }
            ProbeOp::Nearest { .. } => {
                // The index points to rows of one batch (as `NearestProvider::scan` builds it).
                let batch = self.indexed_batch().await?;
                let indexes = build_nearest_indexes(&batch, self.cols.as_refs())?;
                Ok(IndexData::Nearest { batch, indexes: Arc::new(indexes) })
            }
            ProbeOp::Coverage { coverage, .. } => {
                let batches = collect(Arc::clone(&self.template), Arc::clone(&self.context)).await?;
                Ok(if coverage {
                    IndexData::Coverage(Arc::new(build_coitree_from_batches(batches, self.cols.as_refs(), true)?))
                } else {
                    IndexData::Count(Arc::new(build_count_index_from_batches(batches, self.cols.as_refs())?))
                })
            }
            ProbeOp::Subtract { strict } => {
                // The union of df2 merged with the touching rule of this query's `strict`.
                let batches = collect(Arc::clone(&self.template), Arc::clone(&self.context)).await?;
                Ok(IndexData::Subtract(Arc::new(SubtractIndex::from_batches(batches, self.cols.as_refs(), strict)?)))
            }
        }
    }

    /// The indexed input (the template is its scan) as one batch.
    async fn indexed_batch(&self) -> Result<RecordBatch> {
        let batches = collect(Arc::clone(&self.template), Arc::clone(&self.context)).await?;
        Ok(concat_batches(&self.template.schema(), &batches)?)
    }
}

fn filter_op(strict: bool) -> FilterOp {
    if strict { FilterOp::Strict } else { FilterOp::Weak }
}

/// Rows of the indexed input in an index.
fn indexed_rows(data: &IndexData) -> usize {
    match data {
        IndexData::Overlap(side) => side.num_rows(),
        IndexData::Nearest { batch, .. } => batch.num_rows(),
        IndexData::Coverage(trees) => trees.values().map(coitrees::IntervalTree::len).sum(),
        IndexData::Count(indexes) => indexes.values().map(|i| i.parts().0.len()).sum(),
        // Subtract: the union intervals (fewer than the input rows where df2 overlaps itself).
        IndexData::Subtract(index) => {
            index.contigs.values().map(|c| c.starts.len()).sum::<usize>()
                + index.trees.values().map(coitrees::IntervalTree::len).sum::<usize>()
        }
    }
}

/// Approximate size in memory of an index built in a process (mode `local`).
fn approx_bytes(data: &IndexData) -> u64 {
    match data {
        IndexData::Overlap(side) => side.parts().map_or(0, |(trees, batch)| {
            let nodes: usize = trees.iter().map(|(_, t)| t.raw_parts().node_count).sum();
            (nodes * coitrees::node_size::<usize, u32>() + batch.get_array_memory_size()) as u64
        }),
        IndexData::Nearest { batch, indexes } => {
            let arrays: usize = indexes
                .values()
                .map(|index| {
                    let (tree, by_start, prefix, by_end) = index.parts();
                    tree.raw_parts().node_count * coitrees::node_size::<usize, u32>()
                        + std::mem::size_of_val(by_start)
                        + std::mem::size_of_val(prefix)
                        + std::mem::size_of_val(by_end)
                })
                .sum();
            (arrays + batch.get_array_memory_size()) as u64
        }
        IndexData::Coverage(trees) => {
            trees.values().map(|t| t.raw_parts().node_count * coitrees::node_size::<(), u32>()).sum::<usize>() as u64
        }
        IndexData::Count(indexes) => {
            indexes.values().map(|i| std::mem::size_of_val(i.parts().0) * 2).sum::<usize>() as u64
        }
        IndexData::Subtract(index) => {
            (index.contigs.values().map(|c| std::mem::size_of_val(&*c.starts) * 2).sum::<usize>()
                + index.trees.values().map(|t| t.raw_parts().node_count * coitrees::node_size::<(), u32>()).sum::<usize>())
                as u64
        }
    }
}

/// The interval join of an overlap template.
fn template_join(plan: &Arc<dyn ExecutionPlan>) -> Result<&IntervalJoinExec> {
    if let Some(join) = plan.downcast_ref::<IntervalJoinExec>() {
        return Ok(join);
    }
    plan.children()
        .into_iter()
        .find_map(|child| template_join(child).ok())
        .ok_or_else(|| DataFusionError::Internal("overlap template without IntervalJoinExec".into()))
}

/// The overlap plan of a task: the template with its join rebuilt over the prebuilt build side
/// and the task's probe input.
fn overlap_plan(
    template: &Arc<dyn ExecutionPlan>,
    side: Arc<PrebuiltBuildSide>,
    probe: Arc<dyn ExecutionPlan>,
) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(template)
        .transform_up(|node| {
            let Some(join) = node.downcast_ref::<IntervalJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            let rebuilt = IntervalJoinExec::try_new_with_build_side(
                Arc::new(EmptyExec::new(join.left.schema())),
                Arc::clone(&probe),
                join.on.clone(),
                join.filter.clone(),
                join.intervals.clone(),
                &join.join_type,
                join.projection.clone(),
                join.null_equals_null,
                INTERVAL_JOIN_ALGORITHM,
                INTERVAL_JOIN_LOW_MEMORY,
                Arc::clone(&side),
            )?;
            Ok(Transformed::yes(Arc::new(rebuilt) as _))
        })
        .data()
}

impl ExecutionPlan for IndexedProbeExec {
    fn name(&self) -> &str {
        "IndexedProbeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.probe]
    }

    // The template's expressions are evaluated inside the kernel plan built in `execute`.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn replace_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("IndexedProbeExec: expected one child");
        }
        Ok(Arc::new(Self::try_new(
            self.op,
            self.query_id,
            self.index_mode,
            self.index_dir.clone(),
            self.indexed.clone(),
            self.indexed_cols.clone(),
            children.swap_remove(0),
            self.probe_cols.clone(),
            Arc::clone(&self.schema),
            Arc::clone(&self.template),
        )?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let job = IndexJob {
            op: self.op,
            cols: self.indexed_cols.clone(),
            key: IndexKey { query_id: self.query_id, kind: self.op.kind() },
            index_dir: self.index_dir.clone(),
            source: self.source(),
            template: Arc::clone(&self.template),
            context: Arc::clone(&context),
            metrics: ProbeMetrics::new(&self.metrics, partition),
        };
        let (template, probe, op) = (Arc::clone(&self.template), Arc::clone(&self.probe), self.op);
        let (schema, indexed_cols, probe_cols) =
            (Arc::clone(&self.schema), self.indexed_cols.as_tuple(), self.probe_cols.as_tuple());
        let probe_cols_struct = self.probe_cols.clone();
        let stream = futures::stream::once(async move {
            let index = job.index().await?;
            if let (ProbeOp::Subtract { strict }, IndexData::Subtract(index)) = (op, index.as_ref()) {
                let probe_stream = probe.execute(partition, context)?;
                return Ok(subtract_stream(probe_stream, Arc::clone(index), probe_cols_struct, strict, schema));
            }
            let plan = match (op, index.as_ref()) {
                (ProbeOp::Overlap { .. }, IndexData::Overlap(side)) => {
                    overlap_plan(&template, Arc::clone(side), probe)?
                }
                // The kernels' own nodes over the task's probe input, with the shared index; the
                // batch and the maps are shared through `Arc`s (no copy).
                (ProbeOp::Nearest { k, include_overlaps, compute_distance, strict }, IndexData::Nearest { batch, indexes }) => {
                    let exec = NearestExec {
                        schema: Arc::clone(&schema),
                        left_batch: Arc::new(batch.clone()),
                        indexes: Arc::clone(indexes),
                        right: Arc::clone(&probe),
                        columns_1: Arc::new(indexed_cols),
                        columns_2: Arc::new(probe_cols),
                        filter_op: filter_op(strict),
                        include_overlaps,
                        k: k as usize,
                        compute_distance,
                        cache: placeholder_props(Arc::clone(&schema)),
                    };
                    recompute_with_children(Arc::new(exec), vec![probe])?
                }
                (ProbeOp::Coverage { strict, .. }, data @ (IndexData::Coverage(_) | IndexData::Count(_))) => {
                    let index = match data {
                        IndexData::Coverage(trees) => CountOverlapsIndex::Coverage(Arc::clone(trees)),
                        IndexData::Count(indexes) => CountOverlapsIndex::Count(Arc::clone(indexes)),
                        _ => unreachable!(),
                    };
                    let exec = CountOverlapsExec {
                        schema: Arc::clone(&schema),
                        index,
                        right: Arc::clone(&probe),
                        columns_2: Arc::new(probe_cols),
                        filter_op: filter_op(strict),
                        cache: placeholder_props(Arc::clone(&schema)),
                    };
                    recompute_with_children(Arc::new(exec), vec![probe])?
                }
                (op, data) => return internal_err!("IndexedProbeExec: {op:?} got an index of kind {data:?}"),
            };
            plan.execute(partition, context)
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&self.schema), stream.boxed())))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{IndexParams, ProbeSource, plan_operation};
    use crate::session::{bio_session_config, read_view_types};
    use crate::test_util::{interval_batch, parquet_dir};
    use crate::types::{DistPayload, OverlapSide};
    use datafusion::datasource::MemTable;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::prelude::SessionContext;
    use datafusion_bio_function_ranges::BioSessionExt;

    /// The probe input as an engine that receives the batches itself provides it: a table the
    /// engine registered under the probe name, read in four partitions.
    struct MemoryProbe(Vec<Vec<RecordBatch>>);

    #[async_trait::async_trait]
    impl ProbeSource for MemoryProbe {
        async fn probe_plan(&self, _table: &TableRef, _cols: &Cols) -> Result<Arc<dyn ExecutionPlan>> {
            let schema = self.0[0][0].schema();
            Ok(DataSourceExec::from_data_source(MemorySourceConfig::try_new(&self.0, schema, None)?))
        }
    }

    /// Held by every test that executes `IndexedProbeExec`: `index_builds_in_process` counts the
    /// builds of the whole test process, and the tests of a binary run in parallel.
    static EXECUTES_INDEXED_PROBE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Four tasks of one query in one process with index mode `local`: one index build.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn local_index_is_built_once_for_the_tasks_of_a_query() {
        let _serial = EXECUTES_INDEXED_PROBE.lock().await;
        let tmp = tempfile::tempdir().unwrap();
        let indexed = parquet_dir(&tmp.path().join("b"), 2_000, 9);
        let parts: Vec<Vec<RecordBatch>> = (0..4).map(|p| vec![interval_batch(500, 20 + p)]).collect();
        let session = Arc::new(SessionContext::new_with_bio(read_view_types(bio_session_config(4), false)));
        let probe_table = MemTable::try_new(parts[0][0].schema(), parts.clone()).unwrap();
        session.register_table("df1", Arc::new(probe_table)).unwrap();
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let payload = DistPayload::Overlap {
            left: TableRef::new("df1", "registered by the engine"),
            right: TableRef::new("df2", &indexed),
            cols,
            strict: true,
        };
        let index = IndexParams {
            query_id: 0x5eed_0001,
            index_mode: IndexMode::Local,
            index_dir: tmp.path().join("index"),
            overlap_side: OverlapSide::Right,
        };
        let plan = plan_operation(&session, &session.state(), &payload, &MemoryProbe(parts), &index).await.unwrap();
        let before = index_builds_in_process();
        let tasks = (0..4).map(|p| {
            let plan = Arc::clone(&plan);
            let context = session.task_ctx();
            tokio::spawn(async move { collect_partition(plan, p, context).await })
        });
        let rows: usize = futures::future::try_join_all(tasks).await.unwrap().into_iter().map(|r| r.unwrap()).sum();
        assert_eq!(index_builds_in_process() - before, 1);
        assert!(rows > 0);
    }

    async fn collect_partition(plan: Arc<dyn ExecutionPlan>, partition: usize, context: Arc<TaskContext>) -> Result<usize> {
        let batches: Vec<RecordBatch> = plan.execute(partition, context)?.try_collect().await?;
        Ok(batches.iter().map(RecordBatch::num_rows).sum())
    }
}
