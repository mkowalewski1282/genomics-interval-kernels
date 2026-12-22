//! Merge in two phases, without a shuffle of the input by chromosome.
//!
//! Phase 1 (`PartialMergeExec`, P tasks): each task merges its part of the input (the engine's
//! probe input, `plan::ProbeSource`) with the unchanged kernel (`MergeExec` of datafusion-bio-function-ranges,
//! built inside `execute` - in the plan its `KeyPartitioned` requirement would force a shuffle by
//! chromosome); its output is sorted by chromosome name, start and end, declared as the node's output
//! ordering. A distributed engine cuts the stage at the `SortPreservingMergeExec` above it.
//!
//! Phase 2 (`FinalMergeExec`, one task): one pass over the sorted partial results glues the
//! intervals that meet at the seams between the parts - with the kernel's condition (`start <
//! end + min_dist`, `<=` when not strict) - and adds up their `n_intervals`. For `min_dist >= 0`
//! (the engines reject a negative one) gluing merged parts equals merging the whole input in one pass.
//! The partial results (not the input) are the only data exchanged.
//!
//! Every input row is counted in the `n_intervals` of exactly one partial interval, so the final
//! node can tell that partial results are missing: with `expected_rows` (the rows of the input,
//! known from the Parquet footers) a different sum of `n_intervals` is an error. An engine that may
//! end the stream of a failed task without an error needs this - the summary row of the result is
//! computed above the final node and says nothing about the tasks of the first phase.

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{AsArray, Int64Builder, RecordBatch, StringBuilder};
use datafusion::arrow::compute::SortOptions;
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result, exec_err, internal_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, OrderingRequirements, Partitioning,
    PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, InputDistributionRequirements,
    PlanProperties, ReplaceChildrenOptions,
};
use datafusion_bio_function_ranges::MergeExec;
use futures::StreamExt;

use crate::plan_props::{placeholder_props, recompute_with_children};
use crate::types::Cols;

/// The result schema of merge (as `MergeProvider`'s).
pub fn merge_schema(cols: &Cols) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(&cols.0, DataType::Utf8, false),
        Field::new(&cols.1, DataType::Int64, false),
        Field::new(&cols.2, DataType::Int64, false),
        Field::new("n_intervals", DataType::Int64, false),
    ]))
}

/// Chromosome, start and end ascending: the order of the kernel's output, and the order in which
/// its single pass meets the intervals (it sorts a chromosome by `(start, end)`,
/// `grouped_stream.rs`). Within a chromosome a merged interval with the same start as the
/// previous one can only follow a zero-length (strict) or inverted (weak) one, so the ends are
/// non-decreasing there. Without `end`, `SortPreservingMergeExec` would break a tie of starts
/// between parts by stream index and the seam pass would glue [10, 20) with a later [10, 10).
pub fn merge_ordering(schema: &SchemaRef) -> LexOrdering {
    let sort = |i: usize| {
        PhysicalSortExpr::new(Arc::new(Column::new(schema.field(i).name(), i)), SortOptions::default())
    };
    LexOrdering::new([sort(0), sort(1), sort(2)]).expect("three sort expressions")
}

/// Phase 1 + phase 2 over `input` (P partitions): `FinalMerge(SortPreservingMerge(PartialMerge))`.
pub fn two_phase_merge(input: Arc<dyn ExecutionPlan>, columns: Cols, min_dist: i64, strict: bool) -> Result<Arc<dyn ExecutionPlan>> {
    let partial = Arc::new(PartialMergeExec::try_new(input, columns.clone(), min_dist, strict)?);
    let sorted = Arc::new(SortPreservingMergeExec::new(merge_ordering(&partial.schema()), partial));
    Ok(Arc::new(FinalMergeExec::try_new(sorted, columns, min_dist, strict)?))
}

/// See the module documentation (phase 1).
pub struct PartialMergeExec {
    pub input: Arc<dyn ExecutionPlan>,
    pub columns: Cols,
    pub min_dist: i64,
    pub strict: bool,
    cache: Arc<PlanProperties>,
}

impl PartialMergeExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, columns: Cols, min_dist: i64, strict: bool) -> Result<Self> {
        let schema = merge_schema(&columns);
        let partitions = input.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new_with_orderings(Arc::clone(&schema), [merge_ordering(&schema)]),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self { input, columns, min_dist, strict, cache })
    }
}

/// See the module documentation (phase 2).
pub struct FinalMergeExec {
    pub input: Arc<dyn ExecutionPlan>,
    pub columns: Cols,
    pub min_dist: i64,
    pub strict: bool,
    /// The rows of the input of the first phase; `None` - not checked.
    pub expected_rows: Option<u64>,
    cache: Arc<PlanProperties>,
}

impl FinalMergeExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, columns: Cols, min_dist: i64, strict: bool) -> Result<Self> {
        let schema = merge_schema(&columns);
        if input.schema().fields() != schema.fields() {
            return internal_err!("FinalMergeExec: the input is not partial merge results");
        }
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new_with_orderings(Arc::clone(&schema), [merge_ordering(&schema)]),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self { input, columns, min_dist, strict, expected_rows: None, cache })
    }

    /// The node fails when the partial results do not hold exactly `rows` input rows.
    pub fn with_expected_rows(self, rows: Option<u64>) -> Self {
        Self { expected_rows: rows, ..self }
    }
}

macro_rules! merge_node_common {
    // `$keep`: what a node rebuilt with other children takes over from the old one besides the
    // arguments of `try_new`.
    ($name:literal, $keep:expr) => {
        fn name(&self) -> &str {
            $name
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.cache
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![&self.input]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
        }

        fn replace_children(
            self: Arc<Self>,
            mut children: Vec<Arc<dyn ExecutionPlan>>,
            _options: ReplaceChildrenOptions,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if children.len() != 1 {
                return internal_err!("{}: expected one child", $name);
            }
            let node = Self::try_new(children.swap_remove(0), self.columns.clone(), self.min_dist, self.strict)?;
            let keep: fn(&Self, Self) -> Self = $keep;
            Ok(Arc::new(keep(&self, node)))
        }

        fn with_new_children(self: Arc<Self>, children: Vec<Arc<dyn ExecutionPlan>>) -> Result<Arc<dyn ExecutionPlan>> {
            self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
        }
    };
}

impl fmt::Debug for PartialMergeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PartialMergeExec(min_dist={}, strict={})", self.min_dist, self.strict)
    }
}

impl DisplayAs for PartialMergeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PartialMergeExec: min_dist={}, strict={}", self.min_dist, self.strict)
    }
}

impl ExecutionPlan for PartialMergeExec {
    merge_node_common!("PartialMergeExec", |_, node| node);

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false]
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let kernel = MergeExec {
            schema: Arc::clone(&schema),
            input: Arc::clone(&self.input),
            columns: Arc::new(self.columns.as_tuple()),
            min_dist: self.min_dist,
            strict: self.strict,
            cache: placeholder_props(schema),
        };
        recompute_with_children(Arc::new(kernel), vec![Arc::clone(&self.input)])?.execute(partition, context)
    }
}

impl fmt::Debug for FinalMergeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FinalMergeExec(min_dist={}, strict={})", self.min_dist, self.strict)
    }
}

impl DisplayAs for FinalMergeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FinalMergeExec: min_dist={}, strict={}", self.min_dist, self.strict)?;
        match self.expected_rows {
            Some(rows) => write!(f, ", expected_rows={rows}"),
            None => Ok(()),
        }
    }
}

impl ExecutionPlan for FinalMergeExec {
    merge_node_common!("FinalMergeExec", |old, node| node.with_expected_rows(old.expected_rows));

    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![Distribution::SinglePartition])
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![Some(OrderingRequirements::from(merge_ordering(&self.schema())))]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("FinalMergeExec has one partition, got {partition}");
        }
        let state = Glue {
            min_dist: self.min_dist,
            strict: self.strict,
            current: None,
            schema: self.schema(),
            rows: 0,
            expected_rows: self.expected_rows,
        };
        let input = self.input.execute(0, context)?;
        let stream = futures::stream::unfold((input, state, false), |(mut input, mut state, done)| async move {
            if done {
                return None;
            }
            loop {
                match input.next().await {
                    Some(Ok(batch)) => match state.push(&batch) {
                        Ok(out) if out.num_rows() == 0 => continue,
                        out => return Some((out, (input, state, false))),
                    },
                    Some(Err(e)) => return Some((Err(e), (input, state, true))),
                    None => {
                        let out = state.finish();
                        return match out {
                            Ok(batch) if batch.num_rows() == 0 => None,
                            out => Some((out, (input, state, true))),
                        };
                    }
                }
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(self.schema(), stream)))
    }
}

/// The interval being glued: chromosome, start, end, number of merged input intervals.
type Current = (String, i64, i64, i64);

struct Glue {
    min_dist: i64,
    strict: bool,
    current: Option<Current>,
    schema: SchemaRef,
    /// The input rows counted in the partial results so far.
    rows: i64,
    expected_rows: Option<u64>,
}

impl Glue {
    /// Glues the rows of a batch of sorted partial results; returns the completed intervals.
    fn push(&mut self, batch: &RecordBatch) -> Result<RecordBatch> {
        let contigs = batch.column(0).as_string::<i32>();
        let (starts, ends, counts) = (
            batch.column(1).as_primitive::<Int64Type>(),
            batch.column(2).as_primitive::<Int64Type>(),
            batch.column(3).as_primitive::<Int64Type>(),
        );
        let mut out = Output::default();
        for i in 0..batch.num_rows() {
            let (contig, start, end, count) = (contigs.value(i), starts.value(i), ends.value(i), counts.value(i));
            self.rows += count;
            match &mut self.current {
                Some((c, _, cur_end, n)) if c == contig && {
                    let boundary = cur_end.saturating_add(self.min_dist);
                    if self.strict { start < boundary } else { start <= boundary }
                } => {
                    *cur_end = (*cur_end).max(end);
                    *n += count;
                }
                _ => {
                    if let Some(done) = self.current.replace((contig.to_string(), start, end, count)) {
                        out.push(done);
                    }
                }
            }
        }
        out.batch(&self.schema)
    }

    /// The last interval, once the partial results are complete.
    fn finish(&mut self) -> Result<RecordBatch> {
        if let Some(expected) = self.expected_rows.filter(|&expected| expected != self.rows as u64) {
            return exec_err!(
                "merge: the partial results hold {} of {expected} input rows (a task of the first phase ended early)",
                self.rows
            );
        }
        let mut out = Output::default();
        if let Some(done) = self.current.take() {
            out.push(done);
        }
        out.batch(&self.schema)
    }
}

#[derive(Default)]
struct Output {
    contigs: StringBuilder,
    starts: Int64Builder,
    ends: Int64Builder,
    counts: Int64Builder,
}

impl Output {
    fn push(&mut self, (contig, start, end, count): Current) {
        self.contigs.append_value(contig);
        self.starts.append_value(start);
        self.ends.append_value(end);
        self.counts.append_value(count);
    }

    fn batch(mut self, schema: &SchemaRef) -> Result<RecordBatch> {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(self.contigs.finish()),
                Arc::new(self.starts.finish()),
                Arc::new(self.ends.finish()),
                Arc::new(self.counts.finish()),
            ],
        )
        .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::{ArrayRef, AsArray, Int64Array, StringArray};
    use datafusion::arrow::datatypes::Int64Type;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::prelude::SessionContext;
    use futures::TryStreamExt;

    fn cols() -> Cols {
        Cols("contig".into(), "pos_start".into(), "pos_end".into())
    }

    /// Phase-1 output rows (sorted by contig, start) in one partition.
    fn partial(rows: &[(&str, i64, i64, i64)]) -> Arc<dyn ExecutionPlan> {
        let batch = RecordBatch::try_new(
            merge_schema(&cols()),
            vec![
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
            ],
        )
        .unwrap();
        DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&[vec![batch.clone()]], batch.schema(), None).unwrap(),
        )
    }

    async fn final_merge(rows: &[(&str, i64, i64, i64)], min_dist: i64, strict: bool) -> Vec<(String, i64, i64, i64)> {
        let exec = FinalMergeExec::try_new(partial(rows), cols(), min_dist, strict).unwrap();
        let batches: Vec<RecordBatch> =
            exec.execute(0, SessionContext::new().task_ctx()).unwrap().try_collect().await.unwrap();
        let mut out = Vec::new();
        for b in &batches {
            for i in 0..b.num_rows() {
                out.push((
                    b.column(0).as_string::<i32>().value(i).to_string(),
                    b.column(1).as_primitive::<Int64Type>().value(i),
                    b.column(2).as_primitive::<Int64Type>().value(i),
                    b.column(3).as_primitive::<Int64Type>().value(i),
                ));
            }
        }
        out
    }

    fn rows(r: &[(&str, i64, i64, i64)]) -> Vec<(String, i64, i64, i64)> {
        r.iter().map(|(c, s, e, n)| (c.to_string(), *s, *e, *n)).collect()
    }

    #[tokio::test]
    async fn final_merge_glues_seams_and_sums_counts() {
        // Two parts merged separately: [20, 30) from one and [25, 40) from the other overlap at
        // the seam; their counts add up.
        let got = final_merge(
            &[("chr1", 0, 10, 2), ("chr1", 20, 30, 1), ("chr1", 25, 40, 3), ("chr2", 5, 6, 1)],
            0,
            true,
        )
        .await;
        assert_eq!(got, rows(&[("chr1", 0, 10, 2), ("chr1", 20, 40, 4), ("chr2", 5, 6, 1)]));
    }

    /// Raw input rows, one partition per slice (as P row-range parts).
    fn parts(parts: &[&[(&str, i64, i64)]]) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8, false),
            Field::new("pos_start", DataType::Int64, false),
            Field::new("pos_end", DataType::Int64, false),
        ]));
        let partitions: Vec<Vec<RecordBatch>> = parts
            .iter()
            .map(|rows| {
                vec![RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
                        Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
                    ],
                )
                .unwrap()]
            })
            .collect();
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, schema, None).unwrap())
    }

    async fn two_phase(input: &[&[(&str, i64, i64)]], min_dist: i64, strict: bool) -> Vec<(String, i64, i64, i64)> {
        let plan = two_phase_merge(parts(input), cols(), min_dist, strict).unwrap();
        let batches: Vec<RecordBatch> =
            plan.execute(0, SessionContext::new().task_ctx()).unwrap().try_collect().await.unwrap();
        let mut out = Vec::new();
        for b in &batches {
            for i in 0..b.num_rows() {
                out.push((
                    b.column(0).as_string::<i32>().value(i).to_string(),
                    b.column(1).as_primitive::<Int64Type>().value(i),
                    b.column(2).as_primitive::<Int64Type>().value(i),
                    b.column(3).as_primitive::<Int64Type>().value(i),
                ));
            }
        }
        out
    }

    /// Random rows in `partitions` parts: duplicates, inverted intervals and null chromosomes.
    fn random_parts(rows: usize, partitions: usize, seed: u64) -> Arc<dyn ExecutionPlan> {
        let mut state = seed;
        let mut next = |bound: u64| crate::test_util::next(&mut state, bound) as i64;
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8, true),
            Field::new("pos_start", DataType::Int64, false),
            Field::new("pos_end", DataType::Int64, false),
        ]));
        let mut parts = Vec::new();
        for part in 0..partitions {
            let n = rows * (part + 1) / partitions - rows * part / partitions;
            let (mut contigs, mut starts, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..n {
                contigs.push([Some("chr1"), Some("chr2"), Some("chr10"), None][next(4) as usize]);
                // Few distinct starts: many duplicates; one interval in five is inverted.
                let start = next(200);
                starts.push(start);
                ends.push(if next(5) == 0 { start - next(20) } else { start + next(15) });
            }
            let columns: Vec<ArrayRef> = vec![
                Arc::new(StringArray::from(contigs)),
                Arc::new(Int64Array::from(starts)),
                Arc::new(Int64Array::from(ends)),
            ];
            parts.push(vec![RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()]);
        }
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&parts, schema, None).unwrap())
    }

    async fn merged_rows(plan: Arc<dyn ExecutionPlan>) -> Result<i64> {
        let batches: Vec<RecordBatch> =
            plan.execute(0, SessionContext::new().task_ctx())?.try_collect().await?;
        Ok(batches.iter().flat_map(|b| b.column(3).as_primitive::<Int64Type>().values().to_vec()).sum())
    }

    /// Every input row is counted in exactly one merged interval, so the sum of `n_intervals` is
    /// the number of input rows - what `expected_rows` compares.
    #[tokio::test]
    async fn n_intervals_add_up_to_the_input_rows() {
        for (seed, strict) in [(1, true), (2, false), (3, true)] {
            for (rows, partitions) in [(1_000, 4), (3, 4), (0, 2)] {
                let plan = two_phase_merge(random_parts(rows, partitions, seed), cols(), 0, strict).unwrap();
                assert_eq!(merged_rows(plan).await.unwrap(), rows as i64, "{rows} rows in {partitions} parts");
            }
        }
    }

    fn expecting(rows: Option<u64>) -> Arc<dyn ExecutionPlan> {
        let plan = two_phase_merge(random_parts(1_000, 4, 5), cols(), 0, true).unwrap();
        let merge = plan.downcast_ref::<FinalMergeExec>().unwrap();
        let merge = FinalMergeExec::try_new(Arc::clone(&merge.input), cols(), 0, true).unwrap();
        Arc::new(merge.with_expected_rows(rows))
    }

    #[tokio::test]
    async fn missing_partial_rows_are_an_error() {
        assert_eq!(merged_rows(expecting(None)).await.unwrap(), 1_000);
        assert_eq!(merged_rows(expecting(Some(1_000))).await.unwrap(), 1_000);
        // One row more than the partial results hold: a task of the first phase ended early.
        let err = merged_rows(expecting(Some(1_001))).await.unwrap_err().to_string();
        assert!(err.contains("ended early") && err.contains("1000") && err.contains("1001"), "{err}");
        // The optimizer and the engines rebuild the node with new children.
        let plan = expecting(Some(1_001));
        let children = plan.children().into_iter().map(Arc::clone).collect();
        let rebuilt = Arc::clone(&plan).with_new_children(children).unwrap();
        assert_eq!(rebuilt.downcast_ref::<FinalMergeExec>().unwrap().expected_rows, Some(1_001));
        assert!(merged_rows(rebuilt).await.is_err());
    }

    #[tokio::test]
    async fn two_phase_breaks_start_ties_by_end() {
        // The kernel sorts a chromosome by (start, end): in one pass [10, 10) comes before
        // [10, 20) and, strict with min_dist 0, they stay apart (10 < 10 + 0 is false). The parts'
        // results must meet in the same order, whichever part each interval is in.
        let want = rows(&[("chr1", 10, 10, 1), ("chr1", 10, 20, 1)]);
        assert_eq!(two_phase(&[&[("chr1", 10, 20)], &[("chr1", 10, 10)]], 0, true).await, want);
        assert_eq!(two_phase(&[&[("chr1", 10, 10)], &[("chr1", 10, 20)]], 0, true).await, want);
        // Weak: an inverted interval [10, 9] before [10, 20] (10 <= 9 + 0 is false).
        let want = rows(&[("chr1", 10, 9, 1), ("chr1", 10, 20, 1)]);
        assert_eq!(two_phase(&[&[("chr1", 10, 20)], &[("chr1", 10, 9)]], 0, false).await, want);
    }

    #[tokio::test]
    async fn final_merge_respects_strict_and_min_dist() {
        let touching = [("chr1", 0, 10, 1), ("chr1", 10, 20, 1), ("chr10", 20, 30, 1)];
        assert_eq!(final_merge(&touching, 0, true).await, rows(&touching));
        assert_eq!(final_merge(&touching, 0, false).await, rows(&[("chr1", 0, 20, 2), ("chr10", 20, 30, 1)]));
        assert_eq!(final_merge(&touching, 1, true).await, rows(&[("chr1", 0, 20, 2), ("chr10", 20, 30, 1)]));
        assert_eq!(final_merge(&[], 0, true).await, rows(&[]));
    }
}
