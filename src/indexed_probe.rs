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
//! - index mode `broadcast`: the index is the output of a second child, `IndexBuildExec`
//!   (`index_build.rs`) behind the engine's broadcast (`with_index_input`); one task of the query
//!   on each host writes it to the same file under the same protocol - one build per query, one
//!   copy per host;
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
use datafusion::common::{DataFusionError, Result, exec_err, internal_err};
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
use datafusion::physical_plan::collect;
use datafusion_bio_function_ranges::{
    CountOverlapsExec, CountOverlapsIndex, FilterOp, IntervalJoinExec, NearestExec, PrebuiltBuildSide,
    build_coitree_from_batches, build_count_index_from_batches, build_nearest_indexes,
    build_prebuilt_build_side,
};

use crate::plan_props::{placeholder_props, recompute_with_children};
use futures::{StreamExt, TryStreamExt};

use crate::types::{Cols, IndexMode, TableRef};
use crate::index_build::{index_chunk_schema, open_index_stream, receive_index};
use crate::index_file::{IndexData, IndexKind, SubtractIndex, open_index_file, write_index_file};
use crate::streaming_subtract::subtract_stream;
use crate::index_lock::{BuildOutcome, DEFAULT_INDEX_WAIT, INDEX_FILE, build_or_wait};
use crate::index_registry::{IndexKey, global_registry, query_dir, registry_get_or_init};
use crate::join_config::{INTERVAL_JOIN_ALGORITHM, INTERVAL_JOIN_LOW_MEMORY};

/// Index builds in this process since it started (every kind, every query).
static INDEX_BUILDS: AtomicU64 = AtomicU64::new(0);

/// The number of indexes built in this process since it started: a task that builds an index
/// (mode `local`, the building task of mode `shared`, `IndexBuildExec` of mode `broadcast`) adds
/// one; a task that maps an index file another process built, or that waits for the index of its
/// query, adds nothing. Proof of "one build per query" for an engine that runs all tasks in one
/// process.
pub fn index_builds_in_process() -> u64 {
    INDEX_BUILDS.load(Ordering::Relaxed)
}

pub(crate) fn count_index_build() {
    INDEX_BUILDS.fetch_add(1, Ordering::Relaxed);
}

/// Where the index of a query comes from in an executor process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexSource {
    /// Built once per host into the file in `dir` (`BIO_INDEX_DIR/<query_id>/<kind>`).
    Shared { dir: PathBuf },
    /// Built by the process itself.
    Local,
    /// Received from the index input, once per host, into the file in `dir` (as for `Shared`).
    Broadcast { dir: PathBuf },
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
    /// Index mode `broadcast`: where the bytes of the index come from (`with_index_input`).
    pub index_input: Option<Arc<dyn ExecutionPlan>>,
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
            index_input: None,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    /// This node with `input` as its second child: a plan whose only partition is the index stream
    /// of the query (`IndexBuildExec`, for every task all of it). For index mode `broadcast`.
    pub fn with_index_input(&self, input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        self.with_inputs(Arc::clone(&self.probe), Some(input))
    }

    fn with_inputs(&self, probe: Arc<dyn ExecutionPlan>, index_input: Option<Arc<dyn ExecutionPlan>>) -> Result<Self> {
        if let Some(input) = &index_input {
            if self.index_mode != IndexMode::Broadcast {
                return internal_err!("IndexedProbeExec: an index input in index mode {}", self.index_mode.as_str());
            }
            if input.schema().fields() != index_chunk_schema().fields() {
                return internal_err!("IndexedProbeExec: {} does not return an index", input.name());
            }
        }
        let node = Self::try_new(
            self.op,
            self.query_id,
            self.index_mode,
            self.index_dir.clone(),
            self.indexed.clone(),
            self.indexed_cols.clone(),
            probe,
            self.probe_cols.clone(),
            Arc::clone(&self.schema),
            Arc::clone(&self.template),
        )?;
        Ok(Self { index_input, ..node })
    }

    pub fn source(&self) -> IndexSource {
        let dir = || query_dir(&self.index_dir, self.query_id).join(self.op.kind().as_str());
        match self.index_mode {
            IndexMode::Shared => IndexSource::Shared { dir: dir() },
            IndexMode::Local => IndexSource::Local,
            IndexMode::Broadcast => IndexSource::Broadcast { dir: dir() },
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
        write!(f, "IndexedProbeExec: op={op}, index={}, table={}", self.index_mode.as_str(), self.indexed.name)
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
    /// `chunks`: the index stream of this task (mode `broadcast`).
    async fn index(self, chunks: Option<SendableRecordBatchStream>) -> Result<Arc<IndexData>> {
        if let (IndexSource::Broadcast { dir }, Some(mut chunks)) = (&self.source, chunks) {
            global_registry().enter(self.key.query_id);
            open_index_stream(&mut chunks).await?;
            // Before the registry, where the tasks of a process wait for each other: a waiting task
            // must not hold its stream (`build_or_wait` drops it).
            let kind = self.op.kind();
            let write = |path: PathBuf| async move { receive_index(chunks, &path, kind).await.map(|_| ()) };
            build_or_wait(dir, write, DEFAULT_INDEX_WAIT).await?;
        }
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
                let data = build_index(self.op, &self.cols, &self.template, &self.context).await?;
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
                        let data = build_index(this.op, &this.cols, &this.template, &this.context).await?;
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
            IndexSource::Broadcast { dir } => {
                let data = open_index_file(&dir.join(INDEX_FILE), kind)?;
                self.metrics.loads.add(1);
                Ok(data)
            }
        }
    }

    fn built(&self, started: Instant, data: &IndexData, bytes: u64) {
        let elapsed = started.elapsed();
        let rows = indexed_rows(data);
        self.metrics.builds.add(1);
        count_index_build();
        self.metrics.rows.add(rows);
        self.metrics.build_time.add_duration(elapsed);
        tracing::info!("index_build_ms={} index_rows={rows} index_bytes={bytes}", elapsed.as_millis());
    }
}

/// The index of `op` built from the template's scan of the indexed input (`cols`: its interval
/// columns).
pub(crate) async fn build_index(
    op: ProbeOp,
    cols: &Cols,
    template: &Arc<dyn ExecutionPlan>,
    context: &Arc<TaskContext>,
) -> Result<IndexData> {
    // For all but overlap the template is the scan of the indexed input.
    let indexed = || collect(Arc::clone(template), Arc::clone(context));
    match op {
        ProbeOp::Overlap { .. } => {
            let join = template_join(template)?;
            let input = execute_stream(Arc::clone(&join.left), Arc::clone(context))?;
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
            let batch = concat_batches(&template.schema(), &indexed().await?)?;
            let indexes = build_nearest_indexes(&batch, cols.as_refs())?;
            Ok(IndexData::Nearest { batch, indexes: Arc::new(indexes) })
        }
        ProbeOp::Coverage { coverage, .. } => {
            let batches = indexed().await?;
            Ok(if coverage {
                IndexData::Coverage(Arc::new(build_coitree_from_batches(batches, cols.as_refs(), true)?))
            } else {
                IndexData::Count(Arc::new(build_count_index_from_batches(batches, cols.as_refs())?))
            })
        }
        ProbeOp::Subtract { strict } => {
            // The union of df2 merged with the touching rule of this query's `strict`.
            let batches = indexed().await?;
            Ok(IndexData::Subtract(Arc::new(SubtractIndex::from_batches(batches, cols.as_refs(), strict)?)))
        }
    }
}

fn filter_op(strict: bool) -> FilterOp {
    if strict { FilterOp::Strict } else { FilterOp::Weak }
}

/// Rows of the indexed input in an index.
pub(crate) fn indexed_rows(data: &IndexData) -> usize {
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
        std::iter::once(&self.probe).chain(&self.index_input).collect()
    }

    // The template's expressions are evaluated inside the kernel plan built in `execute`.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false; self.children().len()]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false; self.children().len()]
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let expected = self.children().len();
        if children.len() != expected {
            return internal_err!("IndexedProbeExec: expected {expected} children, got {}", children.len());
        }
        let mut children = children.into_iter();
        let probe = children.next().expect("the probe input is always there");
        Ok(Arc::new(self.with_inputs(probe, children.next())?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let chunks = match (self.index_mode, &self.index_input) {
            // Every task opens its stream, so that the sender learns which of them it may forget.
            (IndexMode::Broadcast, Some(input)) => Some(input.execute(0, Arc::clone(&context))?),
            (IndexMode::Broadcast, None) => {
                return exec_err!(
                    "index mode broadcast: the plan has no index input (the engine does not broadcast the index)"
                );
            }
            (IndexMode::Shared | IndexMode::Local, _) => None,
        };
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
            let index = job.index(chunks).await?;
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
    use crate::index_build::IndexBuildExec;
    use crate::plan::{IndexParams, ProbeSource, plan_operation};
    use crate::prebuilt_tests::row_multiset;
    use crate::session::{bio_session_config, read_view_types};
    use crate::test_util::{interval_batch, parquet_dir};
    use crate::types::{DistPayload, OverlapSide};
    use datafusion::arrow::array::{AsArray, BinaryArray, RecordBatch};
    use datafusion::common::exec_datafusion_err;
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

    // Index mode `broadcast`, without an engine: the index input of the node is `IndexBuildExec`
    // itself, or a node that hands out its chunks in the way a test needs.

    /// The operations with an index, by the kind of the index.
    const KINDS: [IndexKind; 5] =
        [IndexKind::Overlap, IndexKind::Nearest, IndexKind::Coverage, IndexKind::Count, IndexKind::Subtract];

    /// One operation on small data: the probe input in three partitions in memory, the indexed
    /// input in Parquet files.
    struct Query {
        session: Arc<SessionContext>,
        node: Arc<dyn ExecutionPlan>,
        dir: tempfile::TempDir,
    }

    impl Query {
        async fn new(kind: IndexKind, query_id: u128, index_mode: IndexMode) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let files = parquet_dir(&dir.path().join("indexed"), 2_000, 9);
            let parts: Vec<Vec<RecordBatch>> = (0..3).map(|p| vec![interval_batch(500, 20 + p)]).collect();
            let session = Arc::new(SessionContext::new_with_bio(read_view_types(bio_session_config(3), false)));
            let probe_table = MemTable::try_new(parts[0][0].schema(), parts.clone()).unwrap();
            session.register_table("probe", Arc::new(probe_table)).unwrap();
            let cols = || Cols("contig".into(), "pos_start".into(), "pos_end".into());
            let probe = TableRef::new("probe", "registered by the engine");
            let indexed = TableRef::new("indexed", files);
            let (lcols, rcols, strict) = (cols(), cols(), true);
            let payload = match kind {
                IndexKind::Overlap => DistPayload::Overlap { left: probe, right: indexed, cols: lcols, strict },
                IndexKind::Subtract => DistPayload::Subtract { left: probe, right: indexed, lcols, rcols, strict },
                IndexKind::Nearest => DistPayload::Nearest {
                    left: indexed,
                    right: probe,
                    lcols,
                    rcols,
                    strict,
                    k: 1,
                    include_overlaps: true,
                    compute_distance: true,
                },
                IndexKind::Coverage | IndexKind::Count => {
                    let coverage = kind == IndexKind::Coverage;
                    DistPayload::Coverage { left: indexed, right: probe, lcols, rcols, strict, coverage }
                }
            };
            let index_dir = dir.path().join("index");
            let index = IndexParams { query_id, index_mode, index_dir, overlap_side: OverlapSide::Right };
            let node = plan_operation(&session, &session.state(), &payload, &MemoryProbe(parts), &index).await.unwrap();
            Self { session, node, dir }
        }

        fn probe(&self) -> &IndexedProbeExec {
            self.node.downcast_ref().unwrap()
        }

        fn index_build(&self) -> IndexBuildExec {
            let node = self.probe();
            IndexBuildExec::new(node.op, node.indexed.clone(), node.indexed_cols.clone(), Arc::clone(&node.template))
        }

        fn with_index_input(mut self, input: Arc<dyn ExecutionPlan>) -> Self {
            self.node = Arc::new(self.probe().with_index_input(input).unwrap());
            self
        }

        /// The result of every partition, computed at the same time.
        async fn run(&self) -> Vec<Result<Vec<RecordBatch>>> {
            let tasks = (0..3).map(|p| {
                let (node, context) = (Arc::clone(&self.node), self.session.task_ctx());
                tokio::spawn(async move { node.execute(p, context)?.try_collect::<Vec<_>>().await })
            });
            futures::future::try_join_all(tasks).await.unwrap()
        }

        async fn rows(&self) -> Vec<String> {
            let batches: Vec<RecordBatch> = self.run().await.into_iter().flat_map(|part| part.unwrap()).collect();
            row_multiset(&batches)
        }

        /// The files of the index directory of the query.
        fn index_files(&self) -> Vec<String> {
            let IndexSource::Broadcast { dir } = self.probe().source() else { panic!("not in mode broadcast") };
            let mut names: Vec<String> = std::fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    type Chunks = Box<dyn Fn(usize) -> SendableRecordBatchStream + Send + Sync>;

    /// An index input whose streams are made by a test; the closure gets the number of the stream.
    struct TestInput {
        chunks: Chunks,
        executed: std::sync::atomic::AtomicUsize,
        cache: Arc<PlanProperties>,
    }

    impl TestInput {
        fn new(chunks: Chunks) -> Arc<Self> {
            Arc::new(Self { chunks, executed: Default::default(), cache: placeholder_props(index_chunk_schema()) })
        }
    }

    impl fmt::Debug for TestInput {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "TestInput")
        }
    }

    impl DisplayAs for TestInput {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "TestInput")
        }
    }

    // The path is spelled out for the copy audit of ballista-genomics (see `result_parquet.rs`).
    impl datafusion::physical_plan::ExecutionPlan for TestInput {
        fn name(&self) -> &str {
            "TestInput"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.cache
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn with_new_children(self: Arc<Self>, _children: Vec<Arc<dyn ExecutionPlan>>) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(&self, _partition: usize, _context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
            Ok((self.chunks)(self.executed.fetch_add(1, Ordering::SeqCst)))
        }
    }

    fn empty_chunk() -> RecordBatch {
        RecordBatch::try_new(index_chunk_schema(), vec![Arc::new(BinaryArray::from_vec(vec![b""]))]).unwrap()
    }

    fn chunk_stream(
        chunks: impl futures::Stream<Item = Result<RecordBatch>> + Send + 'static,
    ) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(index_chunk_schema(), chunks))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn broadcast_index_gives_the_shared_result() {
        let _serial = EXECUTES_INDEXED_PROBE.lock().await;
        for (i, kind) in KINDS.into_iter().enumerate() {
            let shared = Query::new(kind, 0xb0 + i as u128, IndexMode::Shared).await.rows().await;
            let query = Query::new(kind, 0xc0 + i as u128, IndexMode::Broadcast).await;
            let build = Arc::new(query.index_build());
            let query = query.with_index_input(build);
            assert!(shared.len() > 100, "{kind:?}: {} rows", shared.len());
            assert!(query.rows().await == shared, "{kind:?}: the results differ");
        }
    }

    /// Every stream is opened (its empty first chunk is read), then the one that is read on waits for
    /// the others to be dropped: with a task that kept its stream while waiting for the file the query
    /// would not end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn one_partition_writes_the_index_the_others_map_it() {
        let _serial = EXECUTES_INDEXED_PROBE.lock().await;
        let query = Query::new(IndexKind::Nearest, 0xd0, IndexMode::Broadcast).await;
        let (build, context) = (Arc::new(query.index_build()), query.session.task_ctx());
        let (open, read) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let opened = Arc::new(AtomicU64::new(0));

        struct Open(Arc<AtomicU64>);
        impl Drop for Open {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let input = TestInput::new({
            let (open, read, opened) = (Arc::clone(&open), Arc::clone(&read), Arc::clone(&opened));
            Box::new(move |_| {
                open.fetch_add(1, Ordering::SeqCst);
                let (this, open, read) = (Open(Arc::clone(&open)), Arc::clone(&open), Arc::clone(&read));
                let (build, context, opened) = (Arc::clone(&build), Arc::clone(&context), Arc::clone(&opened));
                let greeting = async move {
                    opened.fetch_add(1, Ordering::SeqCst);
                    Ok(empty_chunk())
                };
                let index = async move {
                    read.fetch_add(1, Ordering::SeqCst);
                    while open.load(Ordering::SeqCst) > 1 {
                        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    }
                    Ok::<_, DataFusionError>(build.execute(0, context)?.skip(1))
                };
                let chunks = futures::stream::once(greeting).chain(futures::stream::once(index).try_flatten());
                chunk_stream(chunks.inspect(move |_| {
                    let _ = &this;
                }))
            })
        });
        let query = query.with_index_input(Arc::clone(&input) as _);
        let before = index_builds_in_process();
        let rows = tokio::time::timeout(std::time::Duration::from_secs(20), query.rows()).await;
        assert!(!rows.expect("a waiting task holds its stream").is_empty());
        assert_eq!(index_builds_in_process() - before, 1);
        assert_eq!((input.executed.load(Ordering::SeqCst), opened.load(Ordering::SeqCst)), (3, 3));
        assert_eq!((read.load(Ordering::SeqCst), open.load(Ordering::SeqCst)), (1, 0));
        assert_eq!(query.index_files(), ["index.arrow", "index.lock"]);
        let metrics = query.probe().metrics().unwrap();
        let count = |name: &str| metrics.sum_by_name(name).map_or(0, |value| value.as_usize());
        assert_eq!((count("index_builds"), count("index_loads")), (0, 1));
    }

    /// A process keeps the index of its last query until the next one comes. That one has to let go of it
    /// before it receives its own index, or both are in memory.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn previous_index_is_dropped_before_the_next_is_received() {
        let _serial = EXECUTES_INDEXED_PROBE.lock().await;
        let first = Query::new(IndexKind::Nearest, 0xda, IndexMode::Broadcast).await;
        let build = Arc::new(first.index_build());
        first.with_index_input(build).rows().await;
        assert_eq!(global_registry().len(), 1);

        let next = Query::new(IndexKind::Nearest, 0xdb, IndexMode::Broadcast).await;
        let (build, context) = (Arc::new(next.index_build()), next.session.task_ctx());
        let held = Arc::new(AtomicU64::new(u64::MAX));
        let seen = Arc::clone(&held);
        let next = next.with_index_input(TestInput::new(Box::new(move |_| {
            let (build, context, seen) = (Arc::clone(&build), Arc::clone(&context), Arc::clone(&seen));
            let index = async move {
                seen.store(global_registry().len() as u64, Ordering::SeqCst);
                Ok::<_, DataFusionError>(build.execute(0, context)?.skip(1))
            };
            let greeting = futures::stream::once(async { Ok(empty_chunk()) });
            chunk_stream(greeting.chain(futures::stream::once(index).try_flatten()))
        })));
        assert!(!next.rows().await.is_empty());
        assert_eq!(held.load(Ordering::SeqCst), 0, "indexes held while the next one is received");
    }

    /// datafusion-distributed 5.0.0 ends the stream of a task that panicked like the stream of a
    /// task that finished: the file must show that its end is missing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn truncated_index_stream_is_an_error() {
        let _serial = EXECUTES_INDEXED_PROBE.lock().await;
        for (i, kind) in KINDS.into_iter().enumerate() {
            let query = Query::new(kind, 0xe00 + (i as u128) * 16, IndexMode::Broadcast).await;
            let index = query.index_build().execute(0, query.session.task_ctx()).unwrap();
            let chunks: Vec<RecordBatch> = index.try_collect().await.unwrap();
            assert_eq!(chunks.len(), 2, "{kind:?}: the empty chunk and small data in one chunk");
            assert_eq!(chunks[0], empty_chunk());
            let bytes = chunks[1].column(0).as_binary::<i32>().value(0).to_vec();
            let part = |range: std::ops::Range<usize>| {
                let chunk = Arc::new(BinaryArray::from_vec(vec![&bytes[range]])) as _;
                RecordBatch::try_new(index_chunk_schema(), vec![chunk]).unwrap()
            };
            let (half, last) = (bytes.len() / 2, bytes.len() - 1);
            let failed = || exec_datafusion_err!("the sender failed");
            let empty = || Some(empty_chunk());
            // (the stream, what the error of the query says, whether a task began to write the file)
            let streams: [(Vec<Option<RecordBatch>>, &str, bool); 8] = [
                (vec![], "not complete", false),
                (vec![None], "the sender failed", false),
                (vec![Some(part(0..half)), Some(part(half..bytes.len()))], "first chunk is not empty", false),
                (vec![empty()], "not complete", true),
                (vec![empty(), Some(part(0..half))], "not complete", true),
                (vec![empty(), Some(part(0..half)), Some(part(half..last))], "not complete", true),
                (vec![empty(), Some(part(0..half)), None], "the sender failed", true),
                (vec![empty(), Some(part(0..half)), Some(part(half..bytes.len()))], "", true),
            ];
            for (j, (stream, expected, writes)) in streams.into_iter().enumerate() {
                let query = Query::new(kind, 0xe01 + (i * 16 + j) as u128, IndexMode::Broadcast).await;
                let query = query.with_index_input(TestInput::new(Box::new(move |_| {
                    let items: Vec<Result<RecordBatch>> =
                        stream.iter().map(|chunk| chunk.clone().ok_or_else(failed)).collect();
                    chunk_stream(futures::stream::iter(items))
                })));
                let results = query.run().await;
                if expected.is_empty() {
                    // The whole stream in two chunks: the check rejects only what is incomplete.
                    assert!(results.iter().all(|part| part.is_ok()), "{kind:?}: {results:?}");
                    continue;
                }
                for part in results {
                    let error = part.unwrap_err().to_string();
                    assert!(error.contains(expected), "{kind:?}, stream {j}: {error}");
                }
                if writes {
                    assert_eq!(query.index_files(), ["index.error", "index.lock"], "{kind:?}, stream {j}");
                }
            }
            drop(query.dir);
        }
    }

    #[tokio::test]
    async fn broadcast_without_index_input_is_an_error() {
        let query = Query::new(IndexKind::Coverage, 0xf0, IndexMode::Broadcast).await;
        let error = query.node.execute(0, query.session.task_ctx()).map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("no index input"), "{error}");
    }

    #[tokio::test]
    async fn index_input_is_a_child_only_in_mode_broadcast() {
        let shared = Query::new(IndexKind::Coverage, 0xf1, IndexMode::Shared).await;
        assert_eq!(shared.node.children().len(), 1);
        let error = shared.probe().with_index_input(Arc::new(shared.index_build())).unwrap_err().to_string();
        assert!(error.contains("index mode shared"), "{error}");

        let query = Query::new(IndexKind::Coverage, 0xf2, IndexMode::Broadcast).await;
        // Something that is not an index.
        let error = query.probe().with_index_input(Arc::clone(&query.probe().probe)).unwrap_err().to_string();
        assert!(error.contains("does not return an index"), "{error}");
        let build = Arc::new(query.index_build());
        let query = query.with_index_input(build);
        let names = |plan: &Arc<dyn ExecutionPlan>| -> Vec<String> {
            plan.children().iter().map(|child| child.name().to_string()).collect()
        };
        assert_eq!(names(&query.node), ["DataSourceExec", "IndexBuildExec"]);
        // Replacing the children keeps both, and refuses to lose one.
        let children: Vec<_> = query.node.children().into_iter().cloned().collect();
        let replace = |children| {
            let options = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute);
            Arc::clone(&query.node).replace_children(children, options)
        };
        assert_eq!(names(&replace(children.clone()).unwrap()), names(&query.node));
        assert!(replace(children[..1].to_vec()).is_err());
    }
}
