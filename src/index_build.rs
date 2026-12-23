//! `IndexBuildExec`: the index of a query as a stream of bytes (index mode `broadcast`).
//!
//! In index mode `shared` the task that builds the index writes it to a file that every process
//! maps, so all of them need one file system. In mode `broadcast` the index is built by a node of
//! its own, a leaf with one partition; an engine puts it into a stage of one task and sends its
//! output to every task of the probe stage:
//!
//! ```text
//! IndexBuildExec (1 task) -> the engine's broadcast -> IndexedProbeExec (P tasks)
//! ```
//!
//! The output is the index file of `index_file.rs`, byte for byte, cut into chunks of
//! `INDEX_CHUNK_BYTES` (one row of one binary column each). On every host one task writes the
//! chunks it receives to `BIO_INDEX_DIR/<query_id>/<kind>/index.arrow` under the lock-file
//! protocol (`index_lock.rs`); the others drop their streams at once and wait for the file. So a
//! host has one copy of the index, and the sender may forget a chunk as soon as the writing tasks
//! have read it.
//!
//! The first chunk is empty and comes before the index is built; every task reads it before it may
//! drop its stream (`open_index_stream`). An engine may open a stream only when it is first read, and
//! then a stream dropped unread is one the sender keeps waiting for, with the whole index in memory:
//! datafusion-distributed 5.0.0 means to tell the sender, but the drop also stops the task that would.
//!
//! A stream that ends early (a sender that died in an engine that does not report it) is an error:
//! the footer is at the end of the file, and the file is opened before the other tasks can see it
//! (`receive_index`).
//!
//! The node logs `index_build_ms=<n> index_rows=<n> index_bytes=<n>` like a task that builds the
//! index itself (building, and handing over the last chunk); the task that wrote the file logs
//! `index_receive_ms=<n> index_bytes=<n>` (from its first chunk to the checked file).

use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::arrow::array::{Array, AsArray, BinaryArray, RecordBatch};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result, exec_err, internal_err};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::{RecordBatchReceiverStream, RecordBatchStreamAdapter};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, ReplaceChildrenOptions,
};
use futures::{StreamExt, TryStreamExt};
use tokio::runtime::Handle;
use tokio::sync::mpsc::Sender;

use crate::index_file::{IndexKind, open_index_file, write_index_to};
use crate::indexed_probe::{ProbeOp, build_index, count_index_build, indexed_rows};
use crate::types::{Cols, TableRef};

/// The size of a chunk (the last one is smaller).
pub const INDEX_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Chunks written and not yet taken by the reader of the stream.
const CHUNKS_AHEAD: usize = 2;

/// The schema of an index stream: a chunk of the file per row.
pub fn index_chunk_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("index_bytes", DataType::Binary, false)]))
}

/// See the module documentation. The parameters are those of the `IndexedProbeExec` it feeds.
pub struct IndexBuildExec {
    pub op: ProbeOp,
    pub indexed: TableRef,
    pub indexed_cols: Cols,
    pub template: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

impl IndexBuildExec {
    pub fn new(op: ProbeOp, indexed: TableRef, indexed_cols: Cols, template: Arc<dyn ExecutionPlan>) -> Self {
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(index_chunk_schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self { op, indexed, indexed_cols, template, metrics: ExecutionPlanMetricsSet::new(), cache }
    }
}

impl fmt::Debug for IndexBuildExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IndexBuildExec({:?}, indexed={})", self.op, self.indexed.name)
    }
}

impl DisplayAs for IndexBuildExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "IndexBuildExec: kind={}, table={}", self.op.kind().as_str(), self.indexed.name)
    }
}

impl ExecutionPlan for IndexBuildExec {
    fn name(&self) -> &str {
        "IndexBuildExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    // The template is not a child: its scan runs inside `execute`, as in `IndexedProbeExec`.
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("IndexBuildExec: expected no children");
        }
        Ok(self)
    }

    fn with_new_children(self: Arc<Self>, children: Vec<Arc<dyn ExecutionPlan>>) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
    }

    /// Nothing is built before the stream is read. The index is built and written on a thread of
    /// its own, so the runtime of a worker with one CPU keeps answering meanwhile.
    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("IndexBuildExec: no partition {partition}");
        }
        let (op, cols, template) = (self.op, self.indexed_cols.clone(), Arc::clone(&self.template));
        let builds = MetricBuilder::new(&self.metrics).counter("index_builds", partition);
        let index_rows = MetricBuilder::new(&self.metrics).counter("index_rows", partition);
        let build_time = MetricBuilder::new(&self.metrics).subset_time("index_build_time", partition);
        let chunks = async move {
            let mut stream = RecordBatchReceiverStream::builder(index_chunk_schema(), CHUNKS_AHEAD);
            let (chunks, runtime) = (stream.tx(), Handle::current());
            stream.spawn_blocking(move || {
                let started = Instant::now();
                let data = runtime.block_on(build_index(op, &cols, &template, &context))?;
                let mut writer = ChunkWriter::new(chunks, INDEX_CHUNK_BYTES);
                write_index_to(&mut writer, &data)?;
                let bytes = writer.finish()?;
                let (elapsed, rows) = (started.elapsed(), indexed_rows(&data));
                builds.add(1);
                count_index_build();
                index_rows.add(rows);
                build_time.add_duration(elapsed);
                tracing::info!("index_build_ms={} index_rows={rows} index_bytes={bytes}", elapsed.as_millis());
                Ok(())
            });
            Ok::<_, DataFusionError>(stream.build())
        };
        let chunks = futures::stream::once(chunks).try_flatten();
        let chunks = futures::stream::once(async { chunk(Vec::new()) }).chain(chunks);
        Ok(Box::pin(RecordBatchStreamAdapter::new(index_chunk_schema(), chunks)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

fn chunk(bytes: Vec<u8>) -> Result<RecordBatch> {
    let offsets = OffsetBuffer::from_lengths([bytes.len()]);
    let chunk = BinaryArray::try_new(offsets, Buffer::from_vec(bytes), None)?;
    Ok(RecordBatch::try_new(index_chunk_schema(), vec![Arc::new(chunk)])?)
}

/// The bytes in a batch of an index stream.
fn chunk_bytes(batch: &RecordBatch) -> Result<impl Iterator<Item = &[u8]>> {
    match batch.column(0).as_binary_opt::<i32>() {
        Some(column) => Ok(column.iter().flatten()),
        None => internal_err!("index stream: a chunk of type {}", batch.column(0).data_type()),
    }
}

/// Reads the empty first chunk of an index stream: from then on the sender knows of this reader, and
/// notices when it drops the stream (see the module documentation).
pub(crate) async fn open_index_stream(chunks: &mut SendableRecordBatchStream) -> Result<()> {
    let Some(first) = chunks.next().await else {
        return exec_err!("the index stream is not complete (it ended before its first chunk)");
    };
    if chunk_bytes(&first?)?.any(|bytes| !bytes.is_empty()) {
        return internal_err!("index stream: the first chunk is not empty");
    }
    Ok(())
}

/// Cuts what is written to it into chunks and sends them; the last one is sent by `finish`.
struct ChunkWriter {
    chunks: Sender<Result<RecordBatch>>,
    chunk_bytes: usize,
    chunk: Vec<u8>,
    sent: u64,
}

impl ChunkWriter {
    fn new(chunks: Sender<Result<RecordBatch>>, chunk_bytes: usize) -> Self {
        Self { chunks, chunk_bytes, chunk: Vec::new(), sent: 0 }
    }

    /// Sends the last chunk; returns the number of bytes sent in all.
    fn finish(mut self) -> std::io::Result<u64> {
        if !self.chunk.is_empty() {
            self.send()?;
        }
        Ok(self.sent)
    }

    fn send(&mut self) -> std::io::Result<()> {
        self.sent += self.chunk.len() as u64;
        let batch = chunk(std::mem::take(&mut self.chunk)).map_err(std::io::Error::other)?;
        self.chunks
            .blocking_send(Ok(batch))
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "nobody reads the index stream"))
    }
}

impl Write for ChunkWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.chunk.reserve_exact(self.chunk_bytes - self.chunk.len());
        let taken = bytes.len().min(self.chunk_bytes - self.chunk.len());
        self.chunk.extend_from_slice(&bytes[..taken]);
        if self.chunk.len() == self.chunk_bytes {
            self.send()?;
        }
        Ok(taken)
    }

    /// Chunks are sent when they are full.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Writes the chunks of an index stream (after `open_index_stream`) to `path` and opens the file, which fails unless the
/// stream was complete (the footer of the file is its end); returns the size of the file.
pub(crate) async fn receive_index(mut chunks: SendableRecordBatchStream, path: &Path, kind: IndexKind) -> Result<u64> {
    let mut file = File::create(path)?;
    let (mut bytes, mut started) = (0u64, None);
    while let Some(batch) = chunks.next().await {
        let batch = batch?;
        started.get_or_insert_with(Instant::now);
        for chunk in chunk_bytes(&batch)? {
            file.write_all(chunk)?;
            bytes += chunk.len() as u64;
        }
    }
    open_index_file(path, kind).map_err(|e| e.context(format!("the index stream is not complete ({bytes} bytes)")))?;
    let elapsed = started.map_or(Duration::ZERO, |started| started.elapsed());
    tracing::info!("index_receive_ms={} index_bytes={bytes}", elapsed.as_millis());
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_file::{IndexData, SubtractIndex, write_index_file};
    use crate::test_util::interval_batch;
    use datafusion_bio_function_ranges::{
        build_coitree_from_batches, build_count_index_from_batches, build_nearest_indexes,
    };
    use tokio::sync::mpsc;

    const COLS: (&str, &str, &str) = ("contig", "pos_start", "pos_end");

    /// The bytes of the chunks, one `Vec` per chunk.
    fn contents(batches: &[RecordBatch]) -> Vec<Vec<u8>> {
        batches
            .iter()
            .map(|batch| {
                assert_eq!((batch.schema(), batch.num_rows()), (index_chunk_schema(), 1));
                batch.column(0).as_binary::<i32>().value(0).to_vec()
            })
            .collect()
    }

    async fn written_in_chunks(chunk: usize, write: impl FnOnce(&mut ChunkWriter) + Send + 'static) -> (u64, Vec<Vec<u8>>) {
        let (tx, mut rx) = mpsc::channel(1);
        let writing = tokio::task::spawn_blocking(move || {
            let mut writer = ChunkWriter::new(tx, chunk);
            write(&mut writer);
            writer.finish().unwrap()
        });
        let mut batches = Vec::new();
        while let Some(batch) = rx.recv().await {
            batches.push(batch.unwrap());
        }
        (writing.await.unwrap(), contents(&batches))
    }

    #[tokio::test]
    async fn chunks_have_the_given_size_and_every_byte() {
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        // Written in pieces shorter and longer than a chunk; a multiple of the chunk leaves no
        // empty chunk at the end.
        for (chunk, sizes) in [(300, vec![300, 300, 300, 100]), (250, vec![250; 4]), (5000, vec![1000])] {
            let input = bytes.clone();
            let (sent, chunks) = written_in_chunks(chunk, move |writer| {
                for piece in [&input[..7], &input[7..7], &input[7..720], &input[720..]] {
                    writer.write_all(piece).unwrap();
                }
            })
            .await;
            assert_eq!(sent, 1000);
            assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), sizes);
            assert_eq!(chunks.concat(), bytes);
        }
    }

    /// The reader of the stream is gone (a cancelled query): writing stops instead of building
    /// the rest of the index for nobody.
    #[tokio::test]
    async fn writing_to_a_dropped_stream_is_an_error() {
        let (tx, rx) = mpsc::channel(1);
        drop(rx);
        let result = tokio::task::spawn_blocking(move || ChunkWriter::new(tx, 10).write_all(&[0; 100])).await.unwrap();
        assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::BrokenPipe);
    }

    #[tokio::test]
    async fn stream_and_file_have_the_same_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let rows = interval_batch(3_000, 31);
        let batches = vec![rows.clone()];
        let indexes = [
            IndexData::Nearest { batch: rows.clone(), indexes: Arc::new(build_nearest_indexes(&rows, COLS).unwrap()) },
            IndexData::Coverage(Arc::new(build_coitree_from_batches(batches.clone(), COLS, true).unwrap())),
            IndexData::Count(Arc::new(build_count_index_from_batches(batches.clone(), COLS).unwrap())),
            IndexData::Subtract(Arc::new(SubtractIndex::from_batches(batches, COLS, true).unwrap())),
            IndexData::Overlap(Arc::new(crate::index_file::tests::overlap_side())),
        ];
        for index in indexes {
            let kind = index.kind();
            let path = dir.path().join(kind.as_str());
            write_index_file(&path, &index).unwrap();
            let file = std::fs::read(&path).unwrap();
            let (sent, chunks) = written_in_chunks(1_000, move |writer| {
                write_index_to(writer, &index).unwrap();
            })
            .await;
            assert_eq!(sent, file.len() as u64, "{kind:?}");
            assert!(chunks.concat() == file, "{kind:?}: the stream differs from the file");
            assert!(chunks.len() > 1, "{kind:?}");
        }
    }
}
