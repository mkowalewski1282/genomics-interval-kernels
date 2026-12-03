//! Result mode A: the result stays with the data.
//!
//! `ResultSinkExec` sits at the top of the last stage of a query in modes `count` and
//! `checksum`. Each of its partitions consumes the whole batches of the operation's result in
//! that partition and emits ONE row `{rows, checksum}`: the row count and, in mode `checksum`,
//! the partial checksum of those rows (`checksum.rs`; additive, so the client adds the partial
//! sums with `wrapping_add`). In mode `count` the checksum is null and is not computed. The
//! client therefore receives P small rows instead of the result.
//!
//! The checksum is defined on the normalized schema (`chrom_1`, `start_1`, ...), the same one a
//! full-mode query produces with SQL aliases (`normalized_columns`). The sink renames the columns
//! of each batch to it (a new schema over the same arrays, no data copied); for nearest `_1` is
//! the probed df1 (`right_*`) and `_2` the indexed df2 (`left_*`).

use std::fmt;
use std::sync::{Arc, OnceLock};

use datafusion::arrow::array::{ArrayRef, UInt64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::StreamExt;

use crate::checksum::{key_columns, Checksum};
use crate::types::{Cols, DistOp, ResultMode};

/// Pairs (column of the operation's result, column of the normalized schema), in the order of
/// the normalized schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedColumns(pub Vec<(String, String)>);

/// The normalized columns of an operation's result - the mapping a full-mode query writes as SQL
/// aliases (for nearest: `_1` from the `right_*` columns, `_2` from `left_*`).
pub fn normalized_columns(op: DistOp, cols: &Cols) -> NormalizedColumns {
    let Cols(c, s, e) = cols;
    let side = |prefix: &str, n: u8| {
        vec![
            (format!("{prefix}_{c}"), format!("chrom_{n}")),
            (format!("{prefix}_{s}"), format!("start_{n}")),
            (format!("{prefix}_{e}"), format!("end_{n}")),
        ]
    };
    let own = || {
        vec![
            (c.clone(), "chrom".to_string()),
            (s.clone(), "start".to_string()),
            (e.clone(), "end".to_string()),
        ]
    };
    let same = |name: &str| (name.to_string(), name.to_string());
    NormalizedColumns(match op {
        DistOp::Overlap => [side("left", 1), side("right", 2)].concat(),
        DistOp::Nearest => [side("right", 1), side("left", 2), vec![same("distance")]].concat(),
        DistOp::Coverage => [own(), vec![same("coverage")]].concat(),
        DistOp::Merge => [own(), vec![same("n_intervals")]].concat(),
        DistOp::Subtract => own(),
    })
}

/// The schema of the rows of result mode A: `rows` and `checksum` (null in mode `count`).
pub fn result_mode_schema() -> SchemaRef {
    static SCHEMA: OnceLock<SchemaRef> = OnceLock::new();
    Arc::clone(SCHEMA.get_or_init(|| {
        Arc::new(Schema::new(vec![
            Field::new("rows", DataType::UInt64, false),
            Field::new("checksum", DataType::UInt64, true),
        ]))
    }))
}

/// Selects and renames columns of a batch: a new schema over the same arrays, no data copied.
#[derive(Debug, Clone)]
pub struct RenamedColumns {
    schema: SchemaRef,
    indices: Vec<usize>,
}

impl RenamedColumns {
    /// `pairs`: (column of `input`, its new name), in the order of the output.
    pub fn try_new<'a>(
        input: &Schema,
        pairs: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<Self> {
        let mut fields = Vec::new();
        let mut indices = Vec::new();
        for (source, target) in pairs {
            let index = input.index_of(source)?;
            fields.push(input.field(index).clone().with_name(target));
            indices.push(index);
        }
        Ok(Self { schema: Arc::new(Schema::new(fields)), indices })
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn apply(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let columns = self.indices.iter().map(|&i| Arc::clone(batch.column(i))).collect();
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), columns)?)
    }
}

/// The key columns of the checksum, renamed to the normalized schema.
fn key_columns_of(op: DistOp, input: &Schema, columns: &NormalizedColumns) -> Result<RenamedColumns> {
    let mut pairs = Vec::new();
    for key in key_columns(op) {
        let (source, _) = columns.0.iter().find(|(_, target)| target == key).ok_or_else(|| {
            DataFusionError::Plan(format!("result sink {}: no column maps to {key}", op.as_str()))
        })?;
        pairs.push((source.as_str(), *key));
    }
    RenamedColumns::try_new(input, pairs)
}

/// See the module documentation.
pub struct ResultSinkExec {
    input: Arc<dyn ExecutionPlan>,
    op: DistOp,
    mode: ResultMode,
    columns: NormalizedColumns,
    keys: RenamedColumns,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl ResultSinkExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        op: DistOp,
        mode: ResultMode,
        columns: NormalizedColumns,
    ) -> Result<Self> {
        if !mode.is_mode_a() {
            return Err(DataFusionError::Internal(
                "ResultSinkExec: result mode full delivers the whole result, there is no sink".into(),
            ));
        }
        let keys = key_columns_of(op, &input.schema(), &columns)?;
        let partitions = input.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(result_mode_schema()),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self { input, op, mode, columns, keys, metrics: ExecutionPlanMetricsSet::new(), cache })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn op(&self) -> DistOp {
        self.op
    }

    pub fn mode(&self) -> ResultMode {
        self.mode
    }

    pub fn columns(&self) -> &NormalizedColumns {
        &self.columns
    }
}

impl fmt::Debug for ResultSinkExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultSinkExec(op={}, mode={})", self.op.as_str(), self.mode.as_str())
    }
}

impl DisplayAs for ResultSinkExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultSinkExec: op={}, mode={}", self.op.as_str(), self.mode.as_str())
    }
}

impl ExecutionPlan for ResultSinkExec {
    fn name(&self) -> &str {
        "ResultSinkExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    // No expressions of its own.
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
            return Err(DataFusionError::Internal("ResultSinkExec: expected one child".into()));
        }
        Ok(Arc::new(Self::try_new(
            children.swap_remove(0),
            self.op,
            self.mode,
            self.columns.clone(),
        )?))
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut input = self.input.execute(partition, context)?;
        let (op, mode, keys) = (self.op, self.mode, self.keys.clone());
        let input_rows = MetricBuilder::new(&self.metrics).counter("input_rows", partition);
        let row = async move {
            let mut rows = 0u64;
            let mut checksum = Checksum::new(op);
            while let Some(batch) = input.next().await {
                let batch = batch?;
                if mode == ResultMode::Checksum {
                    checksum.update(&keys.apply(&batch)?)?;
                }
                rows += batch.num_rows() as u64;
                input_rows.add(batch.num_rows());
            }
            let sum: ArrayRef = match mode {
                ResultMode::Checksum => Arc::new(UInt64Array::from(vec![checksum.sum()])),
                _ => Arc::new(UInt64Array::from(vec![None::<u64>])),
            };
            let rows: ArrayRef = Arc::new(UInt64Array::from(vec![rows]));
            Ok(RecordBatch::try_new(result_mode_schema(), vec![rows, sum])?)
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            result_mode_schema(),
            futures::stream::once(row),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checksum::Checksum;
    use crate::types::{Cols, DistOp};
    use datafusion::arrow::array::{Int32Array, StringArray, UInt64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::prelude::SessionContext;
    use futures::TryStreamExt;
    use std::sync::Arc;

    fn pairs(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    /// The normalized schema of every operation, written out: overlap `_1` = df1 (`left_*`),
    /// nearest `_1` from `right_*` (the probed df1) and `_2` from `left_*` (the indexed df2).
    #[test]
    fn normalized_columns_of_every_operation() {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let own = [("contig", "chrom"), ("pos_start", "start"), ("pos_end", "end")];
        let expected = |op| match op {
            DistOp::Overlap => pairs(&[
                ("left_contig", "chrom_1"), ("left_pos_start", "start_1"), ("left_pos_end", "end_1"),
                ("right_contig", "chrom_2"), ("right_pos_start", "start_2"), ("right_pos_end", "end_2"),
            ]),
            DistOp::Nearest => pairs(&[
                ("right_contig", "chrom_1"), ("right_pos_start", "start_1"), ("right_pos_end", "end_1"),
                ("left_contig", "chrom_2"), ("left_pos_start", "start_2"), ("left_pos_end", "end_2"),
                ("distance", "distance"),
            ]),
            DistOp::Coverage => pairs(&[own.as_slice(), &[("coverage", "coverage")]].concat()),
            DistOp::Merge => pairs(&[own.as_slice(), &[("n_intervals", "n_intervals")]].concat()),
            DistOp::Subtract => pairs(&own),
        };
        for op in DistOp::ALL {
            assert_eq!(normalized_columns(op, &cols).0, expected(op), "{op:?}");
        }
    }

    fn coverage_batch(rows: &[(&str, i32, i32, i64)]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8, false),
            Field::new("pos_start", DataType::Int32, false),
            Field::new("pos_end", DataType::Int32, false),
            Field::new("coverage", DataType::Int64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
                Arc::new(datafusion::arrow::array::Int64Array::from_iter_values(rows.iter().map(|r| r.3))),
            ],
        )
        .unwrap()
    }

    const ROWS: [(&str, i32, i32, i64); 5] = [
        ("chr1", 100, 200, 2),
        ("chr1", 150, 300, 0),
        ("chr2", 50, 150, 1),
        ("chr10", 1000, 1100, 3),
        ("chrA", 10, 20, 0),
    ];

    /// The normalized names of the coverage result (as the sink renames them).
    fn normalized(batch: &RecordBatch) -> RecordBatch {
        let names = ["chrom", "start", "end", "coverage"];
        let fields: Vec<Field> = batch
            .schema()
            .fields()
            .iter()
            .zip(names)
            .map(|(f, n)| f.as_ref().clone().with_name(n))
            .collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), batch.columns().to_vec()).unwrap()
    }

    #[test]
    fn partial_checksums_add_up() {
        let whole = normalized(&coverage_batch(&ROWS));
        let mut all = Checksum::new(DistOp::Coverage);
        all.update(&whole).unwrap();
        let (mut a, mut b) = (Checksum::new(DistOp::Coverage), Checksum::new(DistOp::Coverage));
        a.update(&whole.slice(0, 2)).unwrap();
        b.update(&whole.slice(2, 3)).unwrap();
        let joined =
            Checksum::from_parts(DistOp::Coverage, a.rows() + b.rows(), a.sum().wrapping_add(b.sum()));
        assert_eq!(joined.hex(), all.hex());
        assert_eq!(joined.rows(), 5);
    }

    async fn run_sink(mode: ResultMode) -> Vec<RecordBatch> {
        let batch = coverage_batch(&ROWS);
        let partitions = vec![vec![batch.slice(0, 2)], vec![batch.slice(2, 3)], vec![]];
        let input = DataSourceExec::from_data_source(
            MemorySourceConfig::try_new(&partitions, batch.schema(), None).unwrap(),
        );
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let sink = Arc::new(ResultSinkExec::try_new(
            input,
            DistOp::Coverage,
            mode,
            normalized_columns(DistOp::Coverage, &cols),
        ).unwrap());
        let ctx = SessionContext::new();
        let mut out = Vec::new();
        for p in 0..3 {
            let stream = sink.execute(p, ctx.task_ctx()).unwrap();
            out.extend(stream.try_collect::<Vec<_>>().await.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn sink_emits_one_row_per_partition() {
        let out = run_sink(ResultMode::Checksum).await;
        assert_eq!(out.len(), 3);
        assert!(out.iter().all(|b| b.num_rows() == 1 && b.schema() == result_mode_schema()));
        let rows: Vec<u64> = out
            .iter()
            .map(|b| b.column(0).as_any().downcast_ref::<UInt64Array>().unwrap().value(0))
            .collect();
        assert_eq!(rows, vec![2, 3, 0]);
        let sum = out.iter().fold(0u64, |acc, b| {
            acc.wrapping_add(b.column(1).as_any().downcast_ref::<UInt64Array>().unwrap().value(0))
        });
        let mut all = Checksum::new(DistOp::Coverage);
        all.update(&normalized(&coverage_batch(&ROWS))).unwrap();
        assert_eq!(Checksum::from_parts(DistOp::Coverage, 5, sum).hex(), all.hex());
    }

    #[tokio::test]
    async fn count_mode_has_null_checksum() {
        let out = run_sink(ResultMode::Count).await;
        assert!(out.iter().all(|b| b.column(1).is_null(0)));
    }
}
