//! A `PhysicalExtensionCodec` for the nodes of the operations -
//! `IndexedProbeExec` (`indexed_probe.rs`), `IndexBuildExec` (`index_build.rs`), `PartialMergeExec` and `FinalMergeExec`
//! (`two_phase_merge.rs`) and the result sink of result mode A (`ResultSinkExec`,
//! `result_sink.rs`), the result stream of mode stream (`ResultStreamExec`, `result_stream.rs`)
//! and the Parquet writer of mode parquet (`ResultParquetExec`, `result_parquet.rs`) - and for the
//! probe scan
//! with row ranges (`DataSourceExec` with `RowRangeParquetSource`, `row_range.rs`).
//!
//! A separate codec, not an extension of `physical_codec.rs`, deliberately: that one is
//! a VERIFIED artifact (the overlap test depends on it), so
//! we sit BEFORE it in the delegation chain and leave its path
//! byte-for-byte untouched:
//!
//! ```text
//! BioRangesPhysicalCodec   (MAGIC 0xD1570003 + operation tag)
//!   -> not mine? -> IntervalJoinPhysicalCodec (0xD1570002)
//!        -> not mine? -> the engine's codec (`new`)
//! ```
//!
//! Unlike `IntervalJoinExec`, none of these operations has fields of type
//! `Arc<dyn PhysicalExpr>` - so the codec does not need
//! `serialize_physical_expr`/`parse_physical_expr` at all and is much simpler.
//!
//! The nodes are built with a struct literal (thanks to the visibility patch, see
//! vendor/PATCH.md, Patch 2), because the vendored crate provides no constructors for them.

use std::sync::Arc;

use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::datasource::physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder};
use datafusion::datasource::source::DataSourceExec;
use datafusion_proto::physical_plan::{
    AsExecutionPlan, DefaultPhysicalExtensionCodec, PhysicalExtensionCodec,
    PhysicalProtoConverterExtension,
};
use datafusion_proto::protobuf::PhysicalPlanNode;

use crate::distributed::codec_io::*;
use crate::distributed::physical_codec::IntervalJoinPhysicalCodec;
use crate::distributed::dist_options::{IndexMode, OptionTag, ResultMode};
use crate::distributed::dist_payload::{Cols, DistOp, DistOpCodec, TableRef};
use crate::index_build::IndexBuildExec;
use crate::indexed_probe::{IndexedProbeExec, ProbeOp};
use crate::two_phase_merge::{FinalMergeExec, PartialMergeExec};
use crate::distributed::dist_options::StreamEndpoint;
use crate::result_sink::{NormalizedColumns, ResultSinkExec};
use crate::result_parquet::ResultParquetExec;
use crate::result_stream::ResultStreamExec;
use crate::distributed::row_range::{row_range_source, with_row_range, FileRowRange, RowRangeParquetSource};

pub const BIO_PHYS_MAGIC: u32 = 0xD157_0003;

// Tag 1 was MergeExec in the plan (now built inside `PartialMergeExec`).
// Tag 2 was SubtractExec (replaced by the streaming subtract of `IndexedProbeExec`).
// Tags 3 and 4 were the nearest and coverage nodes with the indexed table in the plan
// (replaced by `IndexedProbeExec`, tag 7).
const TAG_ROW_RANGE_SCAN: u8 = 5;
const TAG_RESULT_SINK: u8 = 6;
const TAG_INDEXED_PROBE: u8 = 7;
const TAG_PARTIAL_MERGE: u8 = 8;
const TAG_FINAL_MERGE: u8 = 9;
const TAG_RESULT_STREAM: u8 = 10;
const TAG_RESULT_PARQUET: u8 = 11;
const TAG_INDEX_BUILD: u8 = 12;

#[derive(Debug)]
pub struct BioRangesPhysicalCodec {
    inner: Arc<dyn PhysicalExtensionCodec>,
}

impl BioRangesPhysicalCodec {
    /// `inner` serializes every node that is not one of the operations' nodes. It has to know
    /// `IntervalJoinExec` (the kernel template of overlap): an `IntervalJoinPhysicalCodec` over the
    /// engine's own codec.
    pub fn new(inner: Arc<dyn PhysicalExtensionCodec>) -> Self {
        Self { inner }
    }
}

/// `IntervalJoinPhysicalCodec` behind this codec and no codec of an engine behind that one.
impl Default for BioRangesPhysicalCodec {
    fn default() -> Self {
        Self::new(Arc::new(IntervalJoinPhysicalCodec::default()))
    }
}

/// `PartialMergeExec`, `FinalMergeExec` (`two_phase_merge.rs`): columns, `min_dist`, `strict`;
/// the schema follows from the columns, the input is the child.
fn encode_two_phase_merge(tag: u8, columns: &Cols, min_dist: i64, strict: bool, buf: &mut Vec<u8>) {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, tag);
    write_cols(buf, &columns.as_tuple());
    write_i64(buf, min_dist);
    write_bool(buf, strict);
}

fn decode_two_phase_merge(
    tag: u8,
    buf: &[u8],
    pos: &mut usize,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    let (c, s, e) = read_cols(buf, pos)?;
    let columns = Cols(c, s, e);
    let min_dist = read_i64(buf, pos)?;
    let strict = read_bool(buf, pos)?;
    let input = inputs
        .first()
        .ok_or_else(|| DataFusionError::Internal("merge node: missing input".into()))?
        .clone();
    Ok(if tag == TAG_PARTIAL_MERGE {
        Arc::new(PartialMergeExec::try_new(input, columns, min_dist, strict)?)
    } else {
        Arc::new(FinalMergeExec::try_new(input, columns, min_dist, strict)?)
    })
}

/// The probe scan (`row_range.rs`): `datafusion-proto` does not know `RowRangeParquetSource`
/// and hands the whole `DataSourceExec` to us. The scan is written as the same scan with the
/// plain `ParquetSource` (serialized by `datafusion-proto` itself, so every reader option is
/// kept), followed by the planned rows per partition and, for every file in group order, its
/// row range (`PartitionedFile` extensions are not serialized by `datafusion-proto`).
fn encode_row_range_scan(
    config: &FileScanConfig,
    source: &RowRangeParquetSource,
    buf: &mut Vec<u8>,
) -> Result<()> {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_ROW_RANGE_SCAN);
    let plain = DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::clone(source.inner()))
            .build(),
    );
    let mut node = Vec::new();
    PhysicalPlanNode::try_from_physical_plan(plain, &DefaultPhysicalExtensionCodec {})?
        .try_encode(&mut node)?;
    write_bytes(buf, &node);
    write_u32(buf, source.rows_per_partition().len() as u32);
    for &rows in source.rows_per_partition() {
        write_u64(buf, rows);
    }
    for file in config.file_groups.iter().flat_map(|g| g.iter()) {
        match file.extensions.get::<FileRowRange>() {
            Some(range) => {
                write_bool(buf, true);
                write_u64(buf, range.first_row);
                write_u64(buf, range.rows);
                write_u64(buf, range.file_rows);
            }
            None => write_bool(buf, false),
        }
    }
    Ok(())
}

fn decode_row_range_scan(
    buf: &[u8],
    pos: &mut usize,
    registry: &TaskContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let node = PhysicalPlanNode::try_decode(read_bytes(buf, pos)?)?;
    let plain = node.try_into_physical_plan(registry, &DefaultPhysicalExtensionCodec {})?;
    let config = plain
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        .ok_or_else(|| DataFusionError::Internal("row range scan: not a file scan".into()))?
        .clone();
    let parts = read_u32(buf, pos)? as usize;
    let mut rows_per_partition = Vec::with_capacity(parts);
    for _ in 0..parts {
        rows_per_partition.push(read_u64(buf, pos)?);
    }
    let mut file_groups = Vec::with_capacity(config.file_groups.len());
    for group in &config.file_groups {
        let mut files = Vec::with_capacity(group.len());
        for file in group.iter() {
            let file = if read_bool(buf, pos)? {
                let range = FileRowRange {
                    first_row: read_u64(buf, pos)?,
                    rows: read_u64(buf, pos)?,
                    file_rows: read_u64(buf, pos)?,
                };
                with_row_range(file.clone(), range)
            } else {
                file.clone()
            };
            files.push(file);
        }
        file_groups.push(FileGroup::new(files));
    }
    let source = RowRangeParquetSource::try_new(Arc::clone(config.file_source()), rows_per_partition)?;
    Ok(DataSourceExec::from_data_source(
        FileScanConfigBuilder::from(config)
            .with_source(Arc::new(source))
            .with_file_groups(file_groups)
            .build(),
    ))
}

fn encode_result_sink(sink: &ResultSinkExec, buf: &mut Vec<u8>) {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_RESULT_SINK);
    write_u8(buf, sink.op().tag());
    write_u8(buf, sink.mode() as u8);
    write_normalized_columns(buf, sink.columns());
}

fn write_normalized_columns(buf: &mut Vec<u8>, columns: &NormalizedColumns) {
    write_u32(buf, columns.0.len() as u32);
    for (source, target) in &columns.0 {
        write_str(buf, source);
        write_str(buf, target);
    }
}

fn read_normalized_columns(buf: &[u8], pos: &mut usize) -> Result<NormalizedColumns> {
    let n = read_u32(buf, pos)? as usize;
    let mut columns = Vec::with_capacity(n);
    for _ in 0..n {
        columns.push((read_str(buf, pos)?, read_str(buf, pos)?));
    }
    Ok(NormalizedColumns(columns))
}

/// `ResultStreamExec` (`result_stream.rs`): the operation, the normalized columns and the
/// client's endpoint with the token of the run.
fn encode_result_stream(node: &ResultStreamExec, buf: &mut Vec<u8>) {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_RESULT_STREAM);
    write_u8(buf, node.op().tag());
    write_normalized_columns(buf, node.columns());
    write_str(buf, &node.endpoint().url);
    write_u64(buf, node.endpoint().token);
}

fn decode_result_stream(
    buf: &[u8],
    pos: &mut usize,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    let tag = read_u8(buf, pos)?;
    let op = DistOp::from_tag(tag)
        .ok_or_else(|| DataFusionError::Internal(format!("ResultStreamExec: invalid operation tag {tag}")))?;
    let columns = read_normalized_columns(buf, pos)?;
    let endpoint = StreamEndpoint { url: read_str(buf, pos)?, token: read_u64(buf, pos)? };
    let input = inputs
        .first()
        .ok_or_else(|| DataFusionError::Internal("ResultStreamExec: missing input".into()))?
        .clone();
    Ok(Arc::new(ResultStreamExec::try_new(input, op, columns, endpoint)?))
}

/// `ResultParquetExec` (`result_parquet.rs`): the operation, the normalized columns and the
/// directory the tasks write their files into.
fn encode_result_parquet(node: &ResultParquetExec, buf: &mut Vec<u8>) {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_RESULT_PARQUET);
    write_u8(buf, node.op().tag());
    write_normalized_columns(buf, node.columns());
    write_str(buf, &node.dir().to_string_lossy());
}

fn decode_result_parquet(
    buf: &[u8],
    pos: &mut usize,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    let tag = read_u8(buf, pos)?;
    let op = DistOp::from_tag(tag)
        .ok_or_else(|| DataFusionError::Internal(format!("ResultParquetExec: invalid operation tag {tag}")))?;
    let columns = read_normalized_columns(buf, pos)?;
    let dir = std::path::PathBuf::from(read_str(buf, pos)?);
    let input = inputs
        .first()
        .ok_or_else(|| DataFusionError::Internal("ResultParquetExec: missing input".into()))?
        .clone();
    Ok(Arc::new(ResultParquetExec::try_new(input, op, columns, dir)?))
}

fn decode_result_sink(
    buf: &[u8],
    pos: &mut usize,
    inputs: &[Arc<dyn ExecutionPlan>],
) -> Result<Arc<dyn ExecutionPlan>> {
    let tag = read_u8(buf, pos)?;
    let op = DistOp::from_tag(tag)
        .ok_or_else(|| DataFusionError::Internal(format!("ResultSinkExec: invalid operation tag {tag}")))?;
    let mode = ResultMode::from_tag(read_u8(buf, pos)?)?;
    let columns = read_normalized_columns(buf, pos)?;
    let input = inputs
        .first()
        .ok_or_else(|| DataFusionError::Internal("ResultSinkExec: missing input".into()))?
        .clone();
    Ok(Arc::new(ResultSinkExec::try_new(input, op, mode, columns)?))
}

/// `IndexedProbeExec` (`indexed_probe.rs`): the operation, the query's index options, the
/// indexed table, the result schema and the kernel template - a small plan of its own (no data;
/// the indexed input appears only as a file scan), serialized with this codec. The probe input
/// is the node's child, the index input of index mode `broadcast` its second one.
fn encode_indexed_probe(node: &IndexedProbeExec, codec: &BioRangesPhysicalCodec, buf: &mut Vec<u8>) -> Result<()> {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_INDEXED_PROBE);
    write_probe_op(buf, node.op);
    write_bytes(buf, &node.query_id.to_le_bytes());
    write_u8(buf, node.index_mode as u8);
    write_str(buf, &node.index_dir.to_string_lossy());
    write_str(buf, &node.indexed.name);
    write_str(buf, &node.indexed.path);
    write_cols(buf, &node.indexed_cols.as_tuple());
    write_cols(buf, &node.probe_cols.as_tuple());
    write_schema(buf, node.schema.as_ref())?;
    write_template(buf, &node.template, codec)
}

fn write_template(buf: &mut Vec<u8>, template: &Arc<dyn ExecutionPlan>, codec: &BioRangesPhysicalCodec) -> Result<()> {
    let mut node = Vec::new();
    PhysicalPlanNode::try_from_physical_plan(Arc::clone(template), codec)?.try_encode(&mut node)?;
    write_bytes(buf, &node);
    Ok(())
}

fn read_template(
    buf: &[u8],
    pos: &mut usize,
    codec: &BioRangesPhysicalCodec,
    registry: &TaskContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    PhysicalPlanNode::try_decode(read_bytes(buf, pos)?)?.try_into_physical_plan(registry, codec)
}

fn write_probe_op(buf: &mut Vec<u8>, op: ProbeOp) {
    match op {
        ProbeOp::Overlap { swapped, strict } => {
            write_u8(buf, 0);
            write_bool(buf, swapped);
            write_bool(buf, strict);
        }
        ProbeOp::Nearest { k, include_overlaps, compute_distance, strict } => {
            write_u8(buf, 1);
            write_u32(buf, k);
            write_bool(buf, include_overlaps);
            write_bool(buf, compute_distance);
            write_bool(buf, strict);
        }
        ProbeOp::Coverage { coverage, strict } => {
            write_u8(buf, 2);
            write_bool(buf, coverage);
            write_bool(buf, strict);
        }
        ProbeOp::Subtract { strict } => {
            write_u8(buf, 3);
            write_bool(buf, strict);
        }
    }
}

fn read_probe_op(buf: &[u8], pos: &mut usize) -> Result<ProbeOp> {
    Ok(match read_u8(buf, pos)? {
        0 => ProbeOp::Overlap { swapped: read_bool(buf, pos)?, strict: read_bool(buf, pos)? },
        1 => ProbeOp::Nearest {
            k: read_u32(buf, pos)?,
            include_overlaps: read_bool(buf, pos)?,
            compute_distance: read_bool(buf, pos)?,
            strict: read_bool(buf, pos)?,
        },
        2 => ProbeOp::Coverage { coverage: read_bool(buf, pos)?, strict: read_bool(buf, pos)? },
        3 => ProbeOp::Subtract { strict: read_bool(buf, pos)? },
        other => {
            return Err(DataFusionError::Internal(format!("IndexedProbeExec: invalid operation tag {other}")));
        }
    })
}

/// `IndexBuildExec` (`index_build.rs`): a leaf with the operation, the indexed table and the kernel
/// template, as in the `IndexedProbeExec` it feeds.
fn encode_index_build(node: &IndexBuildExec, codec: &BioRangesPhysicalCodec, buf: &mut Vec<u8>) -> Result<()> {
    write_magic(buf, BIO_PHYS_MAGIC);
    write_u8(buf, TAG_INDEX_BUILD);
    write_probe_op(buf, node.op);
    write_str(buf, &node.indexed.name);
    write_str(buf, &node.indexed.path);
    write_cols(buf, &node.indexed_cols.as_tuple());
    write_template(buf, &node.template, codec)
}

fn decode_index_build(
    codec: &BioRangesPhysicalCodec,
    buf: &[u8],
    pos: &mut usize,
    registry: &TaskContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let op = read_probe_op(buf, pos)?;
    let indexed = TableRef::new(read_str(buf, pos)?, read_str(buf, pos)?);
    let (c, s, e) = read_cols(buf, pos)?;
    let template = read_template(buf, pos, codec, registry)?;
    Ok(Arc::new(IndexBuildExec::new(op, indexed, Cols(c, s, e), template)))
}

fn decode_indexed_probe(
    codec: &BioRangesPhysicalCodec,
    buf: &[u8],
    pos: &mut usize,
    inputs: &[Arc<dyn ExecutionPlan>],
    registry: &TaskContext,
) -> Result<Arc<dyn ExecutionPlan>> {
    let op = read_probe_op(buf, pos)?;
    let id = read_bytes(buf, pos)?;
    let query_id = u128::from_le_bytes(
        id.try_into().map_err(|_| DataFusionError::Internal("IndexedProbeExec: bad query id".into()))?,
    );
    let index_mode = IndexMode::from_tag(read_u8(buf, pos)?)?;
    let index_dir = std::path::PathBuf::from(read_str(buf, pos)?);
    let indexed = TableRef::new(read_str(buf, pos)?, read_str(buf, pos)?);
    let (c, s, e) = read_cols(buf, pos)?;
    let indexed_cols = Cols(c, s, e);
    let (c, s, e) = read_cols(buf, pos)?;
    let probe_cols = Cols(c, s, e);
    let schema = read_schema(buf, pos)?;
    let template = read_template(buf, pos, codec, registry)?;
    let probe = inputs
        .first()
        .ok_or_else(|| DataFusionError::Internal("IndexedProbeExec: missing input".into()))?
        .clone();
    let node = IndexedProbeExec::try_new(
        op, query_id, index_mode, index_dir, indexed, indexed_cols, probe, probe_cols, schema, template,
    )?;
    Ok(Arc::new(match inputs.get(1) {
        Some(index_input) => node.with_index_input(Arc::clone(index_input))?,
        None => node,
    }))
}

impl PhysicalExtensionCodec for BioRangesPhysicalCodec {
    fn try_encode(
        &self,
        node: Arc<dyn ExecutionPlan>,
        buf: &mut Vec<u8>,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<()> {
        if let Some(m) = node.downcast_ref::<PartialMergeExec>() {
            encode_two_phase_merge(TAG_PARTIAL_MERGE, &m.columns, m.min_dist, m.strict, buf);
            return Ok(());
        }
        if let Some(m) = node.downcast_ref::<FinalMergeExec>() {
            // Set only where the node is executed; there is no place for it in the encoding.
            if let Some(rows) = m.expected_rows {
                return internal_err!("FinalMergeExec with expected_rows={rows} cannot be sent to another process");
            }
            encode_two_phase_merge(TAG_FINAL_MERGE, &m.columns, m.min_dist, m.strict, buf);
            return Ok(());
        }
        if let Some(probe) = node.downcast_ref::<IndexedProbeExec>() {
            return encode_indexed_probe(probe, self, buf);
        }
        if let Some(build) = node.downcast_ref::<IndexBuildExec>() {
            return encode_index_build(build, self, buf);
        }
        if let Some(sink) = node.downcast_ref::<ResultSinkExec>() {
            encode_result_sink(sink, buf);
            return Ok(());
        }
        if let Some(stream) = node.downcast_ref::<ResultStreamExec>() {
            encode_result_stream(stream, buf);
            return Ok(());
        }
        if let Some(parquet) = node.downcast_ref::<ResultParquetExec>() {
            encode_result_parquet(parquet, buf);
            return Ok(());
        }
        if let Some((config, source)) = row_range_source(&node) {
            return encode_row_range_scan(config, source, buf);
        }
        self.inner.try_encode(node, buf, proto_converter)
    }

    fn try_decode(
        &self,
        buf: &[u8],
        inputs: &[Arc<dyn ExecutionPlan>],
        registry: &TaskContext,
        proto_converter: &dyn PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !has_magic(buf, BIO_PHYS_MAGIC) {
            return self.inner.try_decode(buf, inputs, registry, proto_converter);
        }
        let mut pos = 4usize;
        let tag = read_u8(buf, &mut pos)?;
        match tag {
            TAG_PARTIAL_MERGE | TAG_FINAL_MERGE => decode_two_phase_merge(tag, buf, &mut pos, inputs),
            TAG_ROW_RANGE_SCAN => decode_row_range_scan(buf, &mut pos, registry),
            TAG_RESULT_SINK => decode_result_sink(buf, &mut pos, inputs),
            TAG_RESULT_STREAM => decode_result_stream(buf, &mut pos, inputs),
            TAG_RESULT_PARQUET => decode_result_parquet(buf, &mut pos, inputs),
            TAG_INDEXED_PROBE => decode_indexed_probe(self, buf, &mut pos, inputs, registry),
            TAG_INDEX_BUILD => decode_index_build(self, buf, &mut pos, registry),
            other => Err(DataFusionError::Internal(format!(
                "BioRangesPhysicalCodec: unknown operation tag {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::Schema;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::DefaultPhysicalProtoConverter;

    /// The codec of an engine: writes its own bytes for every node it is given.
    #[derive(Debug)]
    struct EngineCodec;

    impl PhysicalExtensionCodec for EngineCodec {
        fn try_encode(
            &self,
            _node: Arc<dyn ExecutionPlan>,
            buf: &mut Vec<u8>,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<()> {
            buf.extend_from_slice(b"engine");
            Ok(())
        }

        fn try_decode(
            &self,
            buf: &[u8],
            _inputs: &[Arc<dyn ExecutionPlan>],
            _registry: &TaskContext,
            _proto_converter: &dyn PhysicalProtoConverterExtension,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            assert_eq!(buf, b"engine");
            Ok(Arc::new(EmptyExec::new(Arc::new(Schema::empty()))))
        }
    }

    /// The expected rows of merge are set in the coordinator, where the node stays; encoding the
    /// node would drop them without a word.
    #[test]
    fn final_merge_with_expected_rows_is_not_encoded() {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(crate::two_phase_merge::merge_schema(&cols)));
        let merge = |rows| {
            let merge = FinalMergeExec::try_new(Arc::clone(&input), cols.clone(), 0, true).unwrap();
            Arc::new(merge.with_expected_rows(rows)) as Arc<dyn ExecutionPlan>
        };
        let encode = |node| {
            let mut buf = Vec::new();
            BioRangesPhysicalCodec::default().try_encode(node, &mut buf, &DefaultPhysicalProtoConverter {})
        };
        assert!(encode(merge(None)).is_ok());
        let err = encode(merge(Some(7))).unwrap_err().to_string();
        assert!(err.contains("expected_rows"), "{err}");
    }

    /// Index mode `broadcast`: the node that builds the index, and the probe node with the index
    /// stream as its second child.
    #[test]
    fn indexed_probe_with_index_input_round_trips() {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let scan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(crate::test_util::interval_schema()));
        let op = ProbeOp::Nearest { k: 3, include_overlaps: false, compute_distance: true, strict: true };
        let indexed = TableRef::new("df2", "/data/ex rna");
        let build = IndexBuildExec::new(op, indexed.clone(), cols.clone(), Arc::clone(&scan));
        let node = |mode| {
            IndexedProbeExec::try_new(
                op,
                7,
                mode,
                "/dev/shm/index".into(),
                indexed.clone(),
                cols.clone(),
                Arc::clone(&scan),
                cols.clone(),
                crate::test_util::interval_schema(),
                Arc::clone(&scan),
            )
            .unwrap()
        };
        let round_trip = |plan: Arc<dyn ExecutionPlan>| {
            let codec = BioRangesPhysicalCodec::default();
            let proto = PhysicalPlanNode::try_from_physical_plan(plan, &codec).unwrap();
            proto.try_into_physical_plan(&SessionContext::new().task_ctx(), &codec).unwrap()
        };

        let decoded = round_trip(Arc::new(node(IndexMode::Broadcast).with_index_input(Arc::new(build)).unwrap()));
        let probe = decoded.downcast_ref::<IndexedProbeExec>().unwrap();
        assert_eq!((probe.op, probe.query_id, probe.index_mode), (op, 7, IndexMode::Broadcast));
        assert_eq!(probe.probe.name(), "EmptyExec");
        let build = probe.index_input.as_ref().unwrap().downcast_ref::<IndexBuildExec>().unwrap();
        assert_eq!((build.op, &build.indexed, &build.indexed_cols), (op, &indexed, &cols));
        assert_eq!(build.template.schema(), crate::test_util::interval_schema());

        for mode in [IndexMode::Shared, IndexMode::Local, IndexMode::Broadcast] {
            let decoded = round_trip(Arc::new(node(mode)));
            let probe = decoded.downcast_ref::<IndexedProbeExec>().unwrap();
            assert_eq!(probe.index_mode, mode);
            assert!(probe.index_input.is_none());
        }
    }

    /// A node of no operation goes through both codecs to the one the engine gave.
    #[test]
    fn other_nodes_go_to_the_codec_of_the_engine() {
        let codec = BioRangesPhysicalCodec::new(Arc::new(IntervalJoinPhysicalCodec::new(Arc::new(EngineCodec))));
        let node: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        let converter = DefaultPhysicalProtoConverter {};
        let mut buf = Vec::new();
        codec.try_encode(Arc::clone(&node), &mut buf, &converter).unwrap();
        assert_eq!(buf, b"engine");
        let ctx = SessionContext::new().task_ctx();
        assert_eq!(codec.try_decode(&buf, &[], &ctx, &converter).unwrap().name(), "EmptyExec");
        // Without a codec of an engine such a node is an error.
        assert!(BioRangesPhysicalCodec::default().try_encode(node, &mut Vec::new(), &converter).is_err());
    }
}
