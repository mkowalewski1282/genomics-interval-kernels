//! Result mode `stream`: the result goes to the client while it is computed.
//!
//! `ResultStreamExec` sits where `ResultSinkExec` sits in result mode A: at the top of the plan
//! of a task that computes the result (the last stage in ballista-genomics, a `mapInArrow` task
//! in sail-genomics). Each of its partitions renames the batches of the operation's result to the
//! normalized schema (a new schema over the same arrays, no data copied; for nearest the sides
//! are swapped, `result_sink::normalized_columns`), turns view columns into offsets and bytes
//! (`to_wire_types`), sends the batches over Arrow Flight to the client's receiver
//! (`flight_stream::send_stream`), and emits ONE row `{rows, checksum = null}` once the
//! receiver has consumed the whole partition. The client compares the sum of `rows` with the
//! rows it received.
//!
//! Metrics: `output_rows` (rows sent), `bytes_sent` (the Arrow memory size of the batches
//! sent) and `send_time` (the time between handing a batch to the sender and asking the
//! operation for the next one: waiting for room in the sender's channel, i.e. for the
//! receiver).

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use datafusion::arrow::array::{ArrayRef, UInt64Array};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, Time};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::{Stream, StreamExt};

use crate::flight_stream::{StreamEndpoint, send_stream};
use crate::result_sink::{NormalizedColumns, RenamedColumns, result_mode_schema};
use crate::task_label::task_label;
use crate::types::DistOp;

/// See the module documentation.
pub struct ResultStreamExec {
    input: Arc<dyn ExecutionPlan>,
    op: DistOp,
    columns: NormalizedColumns,
    endpoint: StreamEndpoint,
    renamed: RenamedColumns,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl ResultStreamExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        op: DistOp,
        columns: NormalizedColumns,
        endpoint: StreamEndpoint,
    ) -> Result<Self> {
        let renamed = RenamedColumns::try_new(
            &input.schema(),
            columns.0.iter().map(|(source, target)| (source.as_str(), target.as_str())),
        )
        .map_err(|e| DataFusionError::Plan(format!("result stream {}: {e}", op.as_str())))?;
        let partitions = input.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(result_mode_schema()),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self { input, op, columns, endpoint, renamed, metrics: ExecutionPlanMetricsSet::new(), cache })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn op(&self) -> DistOp {
        self.op
    }

    pub fn columns(&self) -> &NormalizedColumns {
        &self.columns
    }

    pub fn endpoint(&self) -> &StreamEndpoint {
        &self.endpoint
    }
}

impl fmt::Debug for ResultStreamExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultStreamExec(op={})", self.op.as_str())
    }
}

impl DisplayAs for ResultStreamExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultStreamExec: op={}", self.op.as_str())
    }
}

/// View columns (`Utf8View`, `BinaryView`) are sent as `Utf8` / `Binary`: offsets and bytes.
/// A view column keeps every data buffer of the arrays it was built from (`take` in the kernels,
/// `concat_batches` of the indexed input and the Parquet reader share whole buffers between
/// batches), and Arrow IPC would send all of them with every batch (1078 instead of 48 bytes per
/// row of overlap fBrain-DS14718 × exons). Without the buffers a view still takes 16 bytes per
/// value; a contig name takes 4 bytes of offset and its own few bytes: overlap sends 33 instead
/// of 48 bytes per row, and both receivers decode offsets more cheaply than views (overlap 7-8 at
/// P = 8: 14.75 -> 10.18 GB on the wire, 29.5 -> 23.5 s with the Rust receiver, 26 -> 21 s with
/// the Python one).
fn to_wire_types(batch: RecordBatch) -> Result<RecordBatch> {
    let is_view = |c: &ArrayRef| matches!(c.data_type(), DataType::Utf8View | DataType::BinaryView);
    if !batch.columns().iter().any(is_view) {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .map(|c| match c.data_type() {
            DataType::Utf8View => cast(c, &DataType::Utf8),
            DataType::BinaryView => cast(c, &DataType::Binary),
            _ => Ok(Arc::clone(c)),
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(wire_schema(&batch.schema()), columns)?)
}

/// The schema of the batches on the wire: view types replaced as in `to_wire_types`.
fn wire_schema(schema: &Schema) -> SchemaRef {
    let field = |f: &Field| match f.data_type() {
        DataType::Utf8View => f.clone().with_data_type(DataType::Utf8),
        DataType::BinaryView => f.clone().with_data_type(DataType::Binary),
        _ => f.clone(),
    };
    Arc::new(Schema::new(schema.fields().iter().map(|f| field(f)).collect::<Vec<_>>()))
}

/// The renamed batches of one partition, with the metrics of the sender.
struct Outgoing {
    input: SendableRecordBatchStream,
    renamed: RenamedColumns,
    output_rows: Count,
    bytes_sent: Count,
    send_time: Time,
    /// When the last batch was handed to the sender.
    handed_over: Option<Instant>,
}

impl Stream for Outgoing {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(at) = self.handed_over.take() {
            self.send_time.add_duration(at.elapsed());
        }
        let next = match self.input.poll_next_unpin(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(next) => next,
        };
        Poll::Ready(next.map(|batch| {
            let batch = to_wire_types(self.renamed.apply(&batch?)?)?;
            self.output_rows.add(batch.num_rows());
            self.bytes_sent.add(batch.get_array_memory_size());
            self.handed_over = Some(Instant::now());
            Ok(batch)
        }))
    }
}

impl ExecutionPlan for ResultStreamExec {
    fn name(&self) -> &str {
        "ResultStreamExec"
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
            return Err(DataFusionError::Internal("ResultStreamExec: expected one child".into()));
        }
        Ok(Arc::new(Self::try_new(
            children.swap_remove(0),
            self.op,
            self.columns.clone(),
            self.endpoint.clone(),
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
        let outgoing = Outgoing {
            input: self.input.execute(partition, Arc::clone(&context))?,
            renamed: self.renamed.clone(),
            output_rows: MetricBuilder::new(&self.metrics).output_rows(partition),
            bytes_sent: MetricBuilder::new(&self.metrics).counter("bytes_sent", partition),
            send_time: MetricBuilder::new(&self.metrics).subset_time("send_time", partition),
            handed_over: None,
        };
        // The task attempt (`task_label.rs`; `TID job/stage.attempt/task.attempt` in Ballista) and the partition
        // within the task's plan: the task's plan holds only its own partitions.
        let stream = format!("{}/{partition}", task_label(&context).unwrap_or_else(|| "local".into()));
        let (endpoint, schema) = (self.endpoint.clone(), wire_schema(self.renamed.schema()));
        let row = async move {
            let rows = send_stream(&endpoint, &stream, schema, outgoing).await?;
            let rows: ArrayRef = Arc::new(UInt64Array::from(vec![rows]));
            let checksum: ArrayRef = Arc::new(UInt64Array::from(vec![None::<u64>]));
            Ok(RecordBatch::try_new(result_mode_schema(), vec![rows, checksum])?)
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(result_mode_schema(), futures::stream::once(row))))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    use crate::checksum::Checksum;
    use crate::flight_stream::{ReceiveMode, StreamReceiver};
    use crate::result_sink::{ResultSinkExec, normalized_columns};
    use crate::types::{Cols, ResultMode};
    use datafusion::arrow::array::{Array, Int32Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::physical_plan::{collect, displayable};
    use datafusion::prelude::SessionContext;

    const INPUT_ROWS: u64 = 12;

    fn cols() -> Cols {
        Cols("contig".into(), "pos_start".into(), "pos_end".into())
    }

    /// An overlap result as the kernel emits it (`left_*`, `right_*` columns), in three
    /// partitions, one of them empty.
    fn overlap_input() -> Arc<dyn ExecutionPlan> {
        let side = |prefix: &str| {
            vec![
                Field::new(format!("{prefix}_contig"), DataType::Utf8, false),
                Field::new(format!("{prefix}_pos_start"), DataType::Int32, false),
                Field::new(format!("{prefix}_pos_end"), DataType::Int32, false),
            ]
        };
        let schema = Arc::new(Schema::new([side("left"), side("right")].concat()));
        let batch = |seed: i32, n: i32| {
            let chrom = |k: i32| {
                Arc::new(StringArray::from_iter_values((0..n).map(|i| format!("chr{}", (seed + i + k) % 3 + 1))))
                    as ArrayRef
            };
            let int = |k: i32| Arc::new(Int32Array::from_iter_values((0..n).map(|i| seed * 100 + i + k))) as ArrayRef;
            RecordBatch::try_new(Arc::clone(&schema), vec![chrom(0), int(0), int(50), chrom(1), int(20), int(90)])
                .unwrap()
        };
        let partitions = vec![vec![batch(1, 4), batch(2, 3)], vec![], vec![batch(3, 5)]];
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, Arc::clone(&schema), None).unwrap())
    }

    fn column_sum(batches: &[RecordBatch], column: usize) -> (u64, usize) {
        let mut sum = 0u64;
        let mut nulls = 0;
        for batch in batches {
            let values = batch.column(column).as_any().downcast_ref::<UInt64Array>().unwrap();
            nulls += values.null_count();
            for i in 0..values.len() {
                if !values.is_null(i) {
                    sum = sum.wrapping_add(values.value(i));
                }
            }
        }
        (sum, nulls)
    }

    fn unreachable_endpoint() -> StreamEndpoint {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        StreamEndpoint { url: format!("grpc://127.0.0.1:{port}"), token: 1 }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_exec_delivers_every_partition_to_the_receiver() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Checksum, 42).await.unwrap();
        let input = overlap_input();
        let columns = normalized_columns(DistOp::Overlap, &cols());
        let node = Arc::new(
            ResultStreamExec::try_new(Arc::clone(&input), DistOp::Overlap, columns.clone(), receiver.endpoint())
                .unwrap(),
        );
        assert_eq!(node.schema(), result_mode_schema());
        assert_eq!(node.properties().partitioning.partition_count(), 3);
        let ctx = SessionContext::new();
        let out = collect(node, ctx.task_ctx()).await.unwrap();
        assert_eq!(out.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        let (rows, _) = column_sum(&out, 0);
        assert_eq!(rows, INPUT_ROWS);
        assert_eq!(column_sum(&out, 1).1, 3, "mode stream sends no checksum with the summary");
        let summary = receiver.finish(rows).await.unwrap();
        assert_eq!(summary.streams, 3);
        // The receiver's checksum of the streamed rows is the one result mode A computes.
        let sink = Arc::new(ResultSinkExec::try_new(input, DistOp::Overlap, ResultMode::Checksum, columns).unwrap());
        let (sum, _) = column_sum(&collect(sink, ctx.task_ctx()).await.unwrap(), 1);
        assert_eq!(summary.checksum.unwrap().hex(), Checksum::from_parts(DistOp::Overlap, INPUT_ROWS, sum).hex());
    }

    /// Short strings (contig names) travel as offsets and bytes, about 8 bytes per value,
    /// not as 16-byte views: a third fewer bytes for overlap, and cheaper for both receivers.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn short_view_strings_are_sent_as_offsets_and_bytes() {
        use datafusion::arrow::array::StringViewArray;
        let rows = 10_000;
        let contig = StringViewArray::from_iter_values((0..rows).map(|i| format!("chr{}", i % 22 + 1)));
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8View, false),
            Field::new("pos_start", DataType::Int32, false),
            Field::new("pos_end", DataType::Int32, false),
        ]));
        let ints = || Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(contig), ints(), ints()]).unwrap();
        let normalized = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("chrom", DataType::Utf8View, false),
                Field::new("start", DataType::Int32, false),
                Field::new("end", DataType::Int32, false),
            ])),
            batch.columns().to_vec(),
        )
        .unwrap();
        let mut expected = Checksum::new(DistOp::Subtract);
        expected.update(&normalized).unwrap();
        let input =
            DataSourceExec::from_data_source(MemorySourceConfig::try_new(&[vec![batch]], schema, None).unwrap());
        let receiver = StreamReceiver::start(DistOp::Subtract, ReceiveMode::Checksum, 7).await.unwrap();
        let node = Arc::new(
            ResultStreamExec::try_new(input, DistOp::Subtract, normalized_columns(DistOp::Subtract, &cols()), receiver.endpoint())
                .unwrap(),
        );
        collect(Arc::clone(&node) as Arc<dyn ExecutionPlan>, SessionContext::new().task_ctx()).await.unwrap();
        let summary = receiver.finish(rows as u64).await.unwrap();
        assert_eq!(summary.checksum.unwrap().hex(), expected.hex());
        let bytes_sent = node.metrics().unwrap().sum_by_name("bytes_sent").unwrap().as_usize();
        // Arrow memory size (with buffer capacity): about 25 bytes per row as offsets and bytes,
        // 48 as views.
        assert!(bytes_sent < 32 * rows, "{bytes_sent} bytes sent for {rows} rows");
    }

    /// A view column taken from a larger array keeps its data buffers (here 1 MiB of a long
    /// string no row refers to); Arrow IPC would send them with every batch. The node sends the
    /// views compacted.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_exec_compacts_view_columns() {
        use datafusion::arrow::array::StringViewArray;
        let rows = 100;
        let long = "x".repeat(1 << 20);
        let values: Vec<&str> = (0..rows).map(|_| "chr1").chain([long.as_str()]).collect();
        let contig = StringViewArray::from_iter_values(values).slice(0, rows);
        assert!(contig.get_buffer_memory_size() > 1 << 20);
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8View, false),
            Field::new("pos_start", DataType::Int32, false),
            Field::new("pos_end", DataType::Int32, false),
        ]));
        let ints = || Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(contig), ints(), ints()]).unwrap();
        let input =
            DataSourceExec::from_data_source(MemorySourceConfig::try_new(&[vec![batch]], schema, None).unwrap());
        let receiver = StreamReceiver::start(DistOp::Subtract, ReceiveMode::Checksum, 7).await.unwrap();
        let node = Arc::new(
            ResultStreamExec::try_new(
                input,
                DistOp::Subtract,
                normalized_columns(DistOp::Subtract, &cols()),
                receiver.endpoint(),
            )
            .unwrap(),
        );
        collect(Arc::clone(&node) as Arc<dyn ExecutionPlan>, SessionContext::new().task_ctx()).await.unwrap();
        receiver.finish(rows as u64).await.unwrap();
        let bytes_sent = node.metrics().unwrap().sum_by_name("bytes_sent").unwrap().as_usize();
        assert!(bytes_sent < 64 * rows, "{bytes_sent} bytes sent for {rows} rows");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_exec_fails_when_the_receiver_is_unreachable() {
        let node = Arc::new(
            ResultStreamExec::try_new(
                overlap_input(),
                DistOp::Overlap,
                normalized_columns(DistOp::Overlap, &cols()),
                unreachable_endpoint(),
            )
            .unwrap(),
        );
        let started = Instant::now();
        assert!(collect(node, SessionContext::new().task_ctx()).await.is_err());
        assert!(started.elapsed() < Duration::from_secs(10), "{:?}", started.elapsed());
    }

    #[test]
    fn result_stream_exec_shows_its_operation() {
        let endpoint = StreamEndpoint { url: "grpc://127.0.0.1:4100".into(), token: 0xabcd };
        let columns = normalized_columns(DistOp::Overlap, &cols());
        let node = ResultStreamExec::try_new(overlap_input(), DistOp::Overlap, columns.clone(), endpoint.clone()).unwrap();
        assert_eq!(node.op(), DistOp::Overlap);
        assert_eq!(node.columns(), &columns);
        assert_eq!(node.endpoint(), &endpoint);
        assert_eq!(node.schema(), result_mode_schema());
        assert_eq!(displayable(&node).one_line().to_string().trim_end(), "ResultStreamExec: op=overlap");
    }
}
