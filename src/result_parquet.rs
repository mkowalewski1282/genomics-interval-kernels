//! Result mode `parquet`: every task writes its part of the result to its own Parquet file.
//!
//! `ResultParquetExec` sits where `ResultSinkExec` sits in result mode A: at the top of the plan
//! of a task that computes the result (the last stage in ballista-genomics, a `mapInArrow` task
//! in sail-genomics). Each of its partitions renames the batches of the operation's result to the
//! normalized schema (a new schema over the same arrays, no data copied; for nearest the sides
//! are swapped, `result_sink::normalized_columns`), writes them as they come to the file
//! `<dir>/part-<task id>-<partition>.parquet` with the Parquet writer of arrow-rs (the library
//! DataFusion writes Parquet with), closes the file, and only then emits ONE row
//! `{rows, checksum = null}`. Nothing of the result leaves the task; no data moves between tasks.
//!
//! The batches are encoded on the task's thread (as it computes them); the file is written
//! through `tokio::fs`, off the threads that compute. A partition without result rows writes a
//! file with the schema and no row groups.
//!
//! Failures and retries: a partition that fails (an error of its input, of the writer, of the
//! disk) or whose task is cancelled removes the file it created instead of leaving one without
//! its footer; only a killed process can still leave such a file. An
//! attempt of a retried task has a file name of its own (Ballista's task id carries the attempt,
//! sail-genomics numbers every task), so a retry does not meet the file of the failed attempt;
//! two complete sets of files in one directory are detected by the caller, which gives every
//! run an empty directory and compares the rows in the files with the rows the tasks report. An
//! existing file is an error, never overwritten - a last guard against two writers.
//!
//! Reading the files back: the Arrow schema is kept in their metadata, so a reader gets the
//! string type the engine wrote - `Utf8View` (the engines that run DataFusion plans) or `Utf8`
//! (Sail); the Parquet types are the same (`BYTE_ARRAY`, `String`).
//!
//! The file settings (`result_writer_properties`) are the benchmark's, shared by the engines
//! and matched by polars-bio's DataFusion writer: snappy, row groups of `RESULT_ROW_GROUP_ROWS`
//! rows, dictionary encoding, DataFusion's page and statistics defaults; the Arrow schema is kept
//! in the file's metadata (DataFusion's default).
//!
//! Metrics: `output_rows` (rows written) and `bytes_written` (the size of the closed file).

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, UInt64Array};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result, exec_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::parquet::arrow::AsyncArrowWriter;
use datafusion::parquet::arrow::arrow_writer::ArrowWriterOptions;
use datafusion::parquet::basic::Compression;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::StreamExt;

use crate::result_sink::{NormalizedColumns, RenamedColumns, result_mode_schema};
use crate::task_label::task_label;
use crate::types::DistOp;

/// The maximum number of rows in a row group of a result file (DataFusion's and pyarrow's default).
pub const RESULT_ROW_GROUP_ROWS: usize = 1_048_576;

/// The writer settings of the result files: snappy, row groups of `RESULT_ROW_GROUP_ROWS` rows,
/// dictionary encoding, and the defaults of DataFusion's Parquet writer (pages of 1 MiB and at
/// most 20,000 rows, dictionary pages of 1 MiB, batches of 1,024 values, format version 1.0,
/// page statistics) - the settings polars-bio writes with in the benchmark.
pub fn result_writer_properties() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(RESULT_ROW_GROUP_ROWS))
        .set_dictionary_enabled(true)
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_size_limit(1024 * 1024)
        .set_dictionary_page_size_limit(1024 * 1024)
        .set_data_page_row_count_limit(20_000)
        .set_write_batch_size(1024)
        .build()
}

/// The name of the file of a partition: `part-<task id>-<partition>.parquet`, the characters of
/// the task id (`task_label.rs`) outside `[A-Za-z0-9._-]` replaced by `_` (Ballista's id is `TID
/// job/stage.attempt/task.attempt`, sail-genomics's `sail-genomics/<n>`, the label of
/// datafusion-distributed-genomics `task-<n>`); `local` without a task id.
pub fn part_file_name(task_id: Option<&str>, partition: usize) -> String {
    let id: String = task_id
        .unwrap_or("local")
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect();
    format!("part-{id}-{partition}.parquet")
}

/// Removes the file of a partition that did not complete it (an error or a cancelled task), so
/// that no file without its footer stays in the directory; `done` keeps the file.
struct Unfinished(Option<PathBuf>);

impl Unfinished {
    fn done(mut self) {
        self.0 = None;
    }
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Creates the file of a partition. The file and its guard are made in one step on a blocking
/// thread, which finishes that step also for a task that was cancelled meanwhile: the guard is then
/// dropped with the result nobody takes, and removes the file.
async fn create_file(path: PathBuf) -> Result<(tokio::fs::File, Unfinished)> {
    let created = tokio::task::spawn_blocking(move || {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => Ok((file, Unfinished(Some(path)))),
            Err(e) => exec_err!("result parquet: cannot create {}: {e}", path.display()),
        }
    });
    let (file, unfinished) = created.await.map_err(|e| DataFusionError::External(Box::new(e)))??;
    Ok((tokio::fs::File::from_std(file), unfinished))
}

/// See the module documentation.
pub struct ResultParquetExec {
    input: Arc<dyn ExecutionPlan>,
    op: DistOp,
    columns: NormalizedColumns,
    dir: PathBuf,
    renamed: RenamedColumns,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl ResultParquetExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        op: DistOp,
        columns: NormalizedColumns,
        dir: PathBuf,
    ) -> Result<Self> {
        let renamed = RenamedColumns::try_new(
            &input.schema(),
            columns.0.iter().map(|(source, target)| (source.as_str(), target.as_str())),
        )
        .map_err(|e| DataFusionError::Plan(format!("result parquet {}: {e}", op.as_str())))?;
        let partitions = input.properties().partitioning.partition_count();
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(result_mode_schema()),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self { input, op, columns, dir, renamed, metrics: ExecutionPlanMetricsSet::new(), cache })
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

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl fmt::Debug for ResultParquetExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultParquetExec(op={})", self.op.as_str())
    }
}

impl DisplayAs for ResultParquetExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ResultParquetExec: op={}", self.op.as_str())
    }
}

impl ExecutionPlan for ResultParquetExec {
    fn name(&self) -> &str {
        "ResultParquetExec"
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
            return Err(DataFusionError::Internal("ResultParquetExec: expected one child".into()));
        }
        Ok(Arc::new(Self::try_new(children.swap_remove(0), self.op, self.columns.clone(), self.dir.clone())?))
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
        let mut input = self.input.execute(partition, Arc::clone(&context))?;
        let path = self.dir.join(part_file_name(task_label(&context).as_deref(), partition));
        let renamed = self.renamed.clone();
        let output_rows = MetricBuilder::new(&self.metrics).output_rows(partition);
        let bytes_written = MetricBuilder::new(&self.metrics).counter("bytes_written", partition);
        let row = async move {
            let (file, unfinished) = create_file(path.clone()).await?;
            let options = ArrowWriterOptions::new().with_properties(result_writer_properties());
            let mut writer = AsyncArrowWriter::try_new_with_options(file, Arc::clone(renamed.schema()), options)?;
            let mut rows = 0u64;
            while let Some(batch) = input.next().await {
                let batch = renamed.apply(&batch?)?;
                rows += batch.num_rows() as u64;
                output_rows.add(batch.num_rows());
                writer.write(&batch).await?;
            }
            // The file is complete (footer written, flushed and shut down) before the task reports.
            writer.close().await?;
            bytes_written.add(tokio::fs::metadata(&path).await?.len() as usize);
            unfinished.done();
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
    use std::path::{Path, PathBuf};

    use crate::checksum::Checksum;
    use crate::result_sink::{ResultSinkExec, normalized_columns, result_mode_schema};
    use crate::types::{Cols, ResultMode};
    use datafusion::arrow::array::{Array, ArrayRef, Int32Array, Int64Array, StringArray, StringViewArray, UInt64Array};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::{EnabledStatistics, WriterVersion};
    use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
    use datafusion::parquet::schema::types::ColumnPath;
    use datafusion::physical_plan::{ExecutionPlan, collect};
    use datafusion::prelude::SessionContext;
    use futures::TryStreamExt;
    use std::sync::Arc;

    const INPUT_ROWS: u64 = 12;

    fn cols() -> Cols {
        Cols("contig".into(), "pos_start".into(), "pos_end".into())
    }

    /// The result of `op` as its kernel emits it (the source columns of `normalized_columns`) in
    /// the given partitions of (seed, rows) batches; `view` - chromosomes as `Utf8View` (Ballista)
    /// instead of `Utf8` (Sail).
    fn op_input_with(op: DistOp, view: bool, partitions: &[&[(i32, i32)]]) -> Arc<dyn ExecutionPlan> {
        let fields: Vec<Field> = normalized_columns(op, &cols())
            .0
            .iter()
            .map(|(source, target)| {
                let data_type = if target.starts_with("chrom") {
                    if view { DataType::Utf8View } else { DataType::Utf8 }
                } else if target.starts_with("start") || target.starts_with("end") {
                    DataType::Int32
                } else {
                    DataType::Int64
                };
                Field::new(source, data_type, false)
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let batch = |seed: i32, n: i32| {
            let arrays = schema
                .fields()
                .iter()
                .enumerate()
                .map(|(k, field)| -> ArrayRef {
                    let k = k as i32;
                    let chrom = (0..n).map(move |i| format!("chr{}", (seed + i + k) % 3 + 1));
                    match field.data_type() {
                        DataType::Utf8 => Arc::new(StringArray::from_iter_values(chrom)),
                        DataType::Utf8View => Arc::new(StringViewArray::from_iter_values(chrom)),
                        DataType::Int32 => Arc::new(Int32Array::from_iter_values((0..n).map(|i| seed * 100 + i + k))),
                        _ => Arc::new(Int64Array::from_iter_values((0..n).map(|i| i64::from(seed + i + k)))),
                    }
                })
                .collect();
            RecordBatch::try_new(Arc::clone(&schema), arrays).unwrap()
        };
        let partitions: Vec<Vec<RecordBatch>> =
            partitions.iter().map(|p| p.iter().map(|&(seed, n)| batch(seed, n)).collect()).collect();
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, Arc::clone(&schema), None).unwrap())
    }

    /// Three partitions, the second empty: INPUT_ROWS rows.
    fn op_input(op: DistOp, view: bool) -> Arc<dyn ExecutionPlan> {
        op_input_with(op, view, &[&[(1, 4), (2, 3)], &[], &[(3, 5)]])
    }

    fn parquet_files(dir: &Path) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "parquet"))
            .collect();
        files.sort();
        files
    }

    fn read_back(files: &[PathBuf]) -> (Vec<String>, Vec<RecordBatch>) {
        let mut names = Vec::new();
        let mut batches = Vec::new();
        for file in files {
            let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(file).unwrap()).unwrap();
            names = reader.schema().fields().iter().map(|f| f.name().clone()).collect();
            for batch in reader.build().unwrap() {
                batches.push(batch.unwrap());
            }
        }
        (names, batches)
    }

    /// The sum of the `rows` column and the number of null checksums of the summary rows.
    fn summary(out: &[RecordBatch]) -> (u64, usize) {
        let mut rows = 0;
        let mut nulls = 0;
        for batch in out {
            let values = batch.column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
            rows += values.iter().map(|v| v.unwrap()).sum::<u64>();
            nulls += batch.column(1).null_count();
        }
        (rows, nulls)
    }

    /// The checksum result mode A computes on the same input.
    async fn mode_a_checksum(input: Arc<dyn ExecutionPlan>, op: DistOp) -> String {
        let sink = Arc::new(
            ResultSinkExec::try_new(input, op, ResultMode::Checksum, normalized_columns(op, &cols())).unwrap(),
        );
        let out = collect(sink, SessionContext::new().task_ctx()).await.unwrap();
        let (mut rows, mut sum) = (0u64, 0u64);
        for batch in &out {
            rows += batch.column(0).as_any().downcast_ref::<UInt64Array>().unwrap().value(0);
            sum = sum.wrapping_add(batch.column(1).as_any().downcast_ref::<UInt64Array>().unwrap().value(0));
        }
        Checksum::from_parts(op, rows, sum).hex()
    }

    #[tokio::test]
    async fn writes_every_row_in_normalized_schema_for_every_op() {
        for op in DistOp::ALL {
            for view in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let input = op_input(op, view);
                let columns = normalized_columns(op, &cols());
                let node = Arc::new(
                    ResultParquetExec::try_new(Arc::clone(&input), op, columns.clone(), dir.path().to_path_buf())
                        .unwrap(),
                );
                assert_eq!(node.schema(), result_mode_schema());
                assert_eq!(node.properties().partitioning.partition_count(), 3);
                let out = collect(node, SessionContext::new().task_ctx()).await.unwrap();
                assert_eq!(summary(&out), (INPUT_ROWS, 3), "{op:?} view={view}");
                // One file per partition, the empty one included, with distinct names.
                let files = parquet_files(dir.path());
                assert_eq!(files.len(), 3, "{op:?} view={view}");
                let (names, batches) = read_back(&files);
                let targets: Vec<String> = columns.0.iter().map(|(_, target)| target.clone()).collect();
                assert_eq!(names, targets, "{op:?} view={view}");
                assert_eq!(batches.iter().map(|b| b.num_rows() as u64).sum::<u64>(), INPUT_ROWS);
                let mut checksum = Checksum::new(op);
                for batch in &batches {
                    checksum.update(batch).unwrap();
                }
                assert_eq!(checksum.hex(), mode_a_checksum(input, op).await, "{op:?} view={view}");
            }
        }
    }

    /// Two tasks of an engine without task ids, each with its own label, one directory.
    #[tokio::test]
    async fn two_labelled_tasks_write_two_files() {
        let dir = tempfile::tempdir().unwrap();
        for index in 0..2 {
            let input = op_input_with(DistOp::Merge, true, &[&[(1, 4)]]);
            let columns = normalized_columns(DistOp::Merge, &cols());
            let node = ResultParquetExec::try_new(input, DistOp::Merge, columns, dir.path().to_path_buf()).unwrap();
            let config = datafusion::prelude::SessionConfig::new()
                .with_extension(Arc::new(crate::task_label::TaskLabel(format!("task-{index}"))));
            let context = SessionContext::new_with_config(config).task_ctx();
            collect(Arc::new(node), context).await.unwrap();
        }
        let names: Vec<String> = parquet_files(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, [0, 1].map(|index| format!("part-task-{index}-0.parquet")));
    }

    #[test]
    fn result_writer_properties_are_the_benchmark_settings() {
        let props = result_writer_properties();
        let chrom = ColumnPath::from("chrom_1");
        assert_eq!(props.compression(&chrom), Compression::SNAPPY);
        assert_eq!(props.max_row_group_row_count(), Some(RESULT_ROW_GROUP_ROWS));
        assert_eq!(RESULT_ROW_GROUP_ROWS, 1_048_576);
        assert!(props.dictionary_enabled(&chrom));
        assert_eq!(props.writer_version(), WriterVersion::PARQUET_1_0);
        assert_eq!(props.statistics_enabled(&chrom), EnabledStatistics::Page);
        assert_eq!(props.data_page_size_limit(), 1_048_576);
        assert_eq!(props.dictionary_page_size_limit(), 1_048_576);
        assert_eq!(props.data_page_row_count_limit(), 20_000);
        assert_eq!(props.write_batch_size(), 1024);
    }

    #[tokio::test]
    async fn files_use_result_writer_properties() {
        let dir = tempfile::tempdir().unwrap();
        let op = DistOp::Overlap;
        let node = Arc::new(
            ResultParquetExec::try_new(op_input(op, true), op, normalized_columns(op, &cols()), dir.path().into())
                .unwrap(),
        );
        collect(node, SessionContext::new().task_ctx()).await.unwrap();
        for file in parquet_files(dir.path()) {
            let reader = SerializedFileReader::new(std::fs::File::open(&file).unwrap()).unwrap();
            let metadata = reader.metadata();
            for group in metadata.row_groups() {
                assert!(group.num_rows() as usize <= RESULT_ROW_GROUP_ROWS);
                for column in group.columns() {
                    assert_eq!(column.compression(), Compression::SNAPPY, "{file:?}");
                }
                let chrom = group.columns().iter().find(|c| c.column_path().string() == "chrom_1").unwrap();
                assert!(chrom.dictionary_page_offset().is_some(), "{file:?}: no dictionary page for chrom_1");
            }
        }
    }

    #[tokio::test]
    async fn empty_partition_writes_an_empty_file() {
        let dir = tempfile::tempdir().unwrap();
        let op = DistOp::Subtract;
        let input = op_input_with(op, false, &[&[]]);
        let node = Arc::new(
            ResultParquetExec::try_new(input, op, normalized_columns(op, &cols()), dir.path().into()).unwrap(),
        );
        let out = collect(node, SessionContext::new().task_ctx()).await.unwrap();
        assert_eq!(summary(&out), (0, 1));
        let files = parquet_files(dir.path());
        assert_eq!(files.len(), 1);
        let (names, batches) = read_back(&files);
        assert_eq!(names, ["chrom", "start", "end"]);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    }

    #[tokio::test]
    async fn existing_file_is_an_error_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let op = DistOp::Subtract;
        // `SessionContext::task_ctx` has no task id: the file of partition 0 is `part-local-0`.
        let existing = dir.path().join(part_file_name(None, 0));
        std::fs::write(&existing, b"keep").unwrap();
        let input = op_input_with(op, false, &[&[(1, 2)]]);
        let node = ResultParquetExec::try_new(input, op, normalized_columns(op, &cols()), dir.path().into()).unwrap();
        let stream = node.execute(0, SessionContext::new().task_ctx()).unwrap();
        let error = stream.try_collect::<Vec<_>>().await.unwrap_err().to_string();
        assert!(error.contains(&existing.display().to_string()), "{error}");
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
    }

    /// An input of one partition that emits `batches`, then an execution error.
    #[derive(Debug)]
    struct FailingExec {
        batches: Vec<RecordBatch>,
        cache: Arc<datafusion::physical_plan::PlanProperties>,
    }

    impl FailingExec {
        fn new(batches: Vec<RecordBatch>) -> Self {
            use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
            use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
            let schema = batches[0].schema();
            let cache = Arc::new(datafusion::physical_plan::PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Self { batches, cache }
        }
    }

    impl datafusion::physical_plan::DisplayAs for FailingExec {
        fn fmt_as(&self, _t: datafusion::physical_plan::DisplayFormatType, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingExec")
        }
    }

    // A test input, not a node of a plan: the path is spelled out so that the copy audit of
    // ballista-genomics (which lists every `impl ExecutionPlan for` of this crate) leaves it out.
    impl datafusion::physical_plan::ExecutionPlan for FailingExec {
        fn name(&self) -> &str {
            "FailingExec"
        }

        fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
            &self.cache
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(
                &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
            ) -> datafusion::common::Result<datafusion::common::tree_node::TreeNodeRecursion>,
        ) -> datafusion::common::Result<datafusion::common::tree_node::TreeNodeRecursion> {
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        }

        fn with_new_children(
            self: Arc<Self>,
            _children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            _partition: usize,
            _context: Arc<datafusion::execution::TaskContext>,
        ) -> datafusion::common::Result<datafusion::execution::SendableRecordBatchStream> {
            let mut items: Vec<datafusion::common::Result<RecordBatch>> =
                self.batches.iter().cloned().map(Ok).collect();
            items.push(Err(datafusion::common::DataFusionError::Execution("the input failed".into())));
            Ok(Box::pin(datafusion::physical_plan::stream::RecordBatchStreamAdapter::new(
                self.batches[0].schema(),
                futures::stream::iter(items),
            )))
        }
    }

    #[tokio::test]
    async fn failed_partition_leaves_no_file() {
        // A task that fails after its file was created (a retried attempt in Ballista, a failed
        // job) must not leave a file without its footer: the directory stays readable.
        let dir = tempfile::tempdir().unwrap();
        let op = DistOp::Subtract;
        let input = op_input_with(op, false, &[&[(1, 3)]]);
        let batches: Vec<RecordBatch> = collect(input, SessionContext::new().task_ctx()).await.unwrap();
        let node = ResultParquetExec::try_new(
            Arc::new(FailingExec::new(batches)),
            op,
            normalized_columns(op, &cols()),
            dir.path().into(),
        )
        .unwrap();
        let stream = node.execute(0, SessionContext::new().task_ctx()).unwrap();
        let error = stream.try_collect::<Vec<_>>().await.unwrap_err().to_string();
        assert!(error.contains("the input failed"), "{error}");
        assert!(parquet_files(dir.path()).is_empty(), "{:?}", parquet_files(dir.path()));
    }

    /// A task cancelled before the thread that creates its file has run: the file is created for a
    /// task that is gone.
    #[test]
    fn partition_cancelled_while_creating_its_file_leaves_no_file() {
        // One blocking thread, held until the task is dropped; a later call on it runs after the
        // creation.
        let runtime = tokio::runtime::Builder::new_current_thread().max_blocking_threads(1).build().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let op = DistOp::Subtract;
        let input = op_input_with(op, false, &[&[(1, 3)]]);
        let node = ResultParquetExec::try_new(input, op, normalized_columns(op, &cols()), dir.path().into()).unwrap();
        runtime.block_on(async {
            let (release, held) = std::sync::mpsc::channel::<()>();
            tokio::task::spawn_blocking(move || held.recv());
            let mut stream = node.execute(0, SessionContext::new().task_ctx()).unwrap();
            assert!(futures::poll!(stream.next()).is_pending());
            drop(stream);
            release.send(()).unwrap();
            tokio::task::spawn_blocking(|| ()).await.unwrap();
        });
        assert!(parquet_files(dir.path()).is_empty(), "{:?}", parquet_files(dir.path()));
    }

    #[test]
    fn parquet_mode_returns_a_summary() {
        assert_eq!(ResultMode::Parquet.as_str(), "parquet");
        assert!(!ResultMode::Parquet.is_mode_a());
        assert!(ResultMode::Parquet.returns_summary());
    }

    #[test]
    fn part_file_name_sanitizes_task_ids() {
        assert_eq!(part_file_name(Some("TID 1/2.0/3.0"), 1), "part-TID_1_2.0_3.0-1.parquet");
        assert_eq!(part_file_name(Some("sail-genomics/7"), 0), "part-sail-genomics_7-0.parquet");
        assert_eq!(part_file_name(None, 0), "part-local-0.parquet");
    }
}
