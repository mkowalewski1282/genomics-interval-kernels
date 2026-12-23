//! The index file of index modes `shared` and `broadcast`.
//!
//! One uncompressed Arrow IPC file per query and index kind
//! (`BIO_INDEX_DIR/<query_id>/<kind>/index.arrow`), written once by the task that builds the
//! index (`index_lock.rs`) and mapped into memory by every executor process on the host. The
//! file is never written after it is renamed into place, so all processes share its pages.
//!
//! Layout. The header is the schema metadata: `magic` (`BGIDX001`), `version` (`2` - subtract stores union intervals since 2), `kind`,
//! `coitrees_variant` (`coitrees::VARIANT`: a tree written by one variant cannot be read by
//! another) and `node_size` (bytes of a tree node of this kind). A mismatch is a query error
//! naming the field. Then one record batch per array ("section"): `part` (`nodes`, `by_start`,
//! `prefix_max_end`, `by_end`, `starts`, `ends` or `rows`), the `contig` or the join
//! `key` it belongs to, the tree shape (`node_count`, `len`, `root_idx`, `height`; for an array
//! its length) and `bytes` - the memory image of the array: `node_bytes()` of a tree,
//! `plain_bytes()` of an array, or an Arrow IPC stream of the indexed rows (overlap, nearest).
//!
//! No copy when loading. The writer aligns every buffer to 64 bytes and the file is mapped at
//! a page boundary, so the bytes of a section start at a 64-byte boundary in memory: trees and
//! arrays are used where they lie (`COITree::from_borrowed`, `SliceStorage::borrow`), and the
//! rows are decoded from a slice of the mapping by `StreamDecoder` with `require_alignment =
//! true` (with the default `false`, arrow-ipc silently copies misaligned buffers). Writing
//! copies the arrays once (node images with zeroed padding, the rows as an IPC stream).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use ahash::AHashMap;
use coitrees::{BorrowedParts, COITree, Interval, Plain, RawParts, SliceStorage};
use datafusion::arrow::array::{Array, AsArray, LargeBinaryArray, RecordBatch, StringArray, UInt64Array};
use datafusion::arrow::buffer::{Buffer, OffsetBuffer};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, UInt64Type};
use datafusion::arrow::ipc::convert::fb_to_schema;
use datafusion::arrow::ipc::reader::{FileDecoder, StreamDecoder, read_footer_length};
use datafusion::arrow::ipc::writer::{FileWriter, IpcWriteOptions, StreamWriter};
use datafusion::arrow::ipc::{MetadataVersion, root_as_footer};
use datafusion::common::{DataFusionError, Result};
use datafusion_bio_function_ranges::array_utils::get_join_col_arrays;
use datafusion_bio_function_ranges::PrebuiltBuildSide;
use datafusion_bio_function_ranges::interval_tree::CountOverlapIndex;
use datafusion_bio_function_ranges::nearest_index::{NearestIntervalIndex, Position};
use memmap2::Mmap;

pub const INDEX_MAGIC: &str = "BGIDX001";
pub const INDEX_FORMAT_VERSION: &str = "2";
/// Alignment of every buffer in the file (the largest node alignment is 32 bytes: AVX).
const ALIGNMENT: usize = 64;

/// What an index file holds, by operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexKind {
    Overlap,
    Nearest,
    Coverage,
    Count,
    Subtract,
}

impl IndexKind {
    pub fn as_str(self) -> &'static str {
        match self {
            IndexKind::Overlap => "overlap",
            IndexKind::Nearest => "nearest",
            IndexKind::Coverage => "coverage",
            IndexKind::Count => "count",
            IndexKind::Subtract => "subtract",
        }
    }

    /// Bytes of a node of the trees of this kind (0: no tree).
    fn node_size(self) -> usize {
        match self {
            IndexKind::Overlap | IndexKind::Nearest => coitrees::node_size::<Position, u32>(),
            IndexKind::Coverage | IndexKind::Subtract => coitrees::node_size::<(), u32>(),
            IndexKind::Count => 0,
        }
    }
}

/// The index of subtract: per chromosome, the union of the df2 intervals - sorted, disjoint,
/// merged with subtract's touching rule (`strict`: an interval starting at or before the current
/// end joins it; otherwise also one starting right after it). Subtract depends only on the union
/// of df2, so a probe row reads the few union intervals in its range instead of querying a tree
/// of the raw intervals and sorting the hits (`streaming_subtract.rs`). A chromosome with an
/// inverted interval (`strict`: start > end; otherwise start > end + 1 - start = end + 1 is a
/// zero-length split point and stays in the union) keeps the tree of its raw intervals in
/// `trees`: the cursor cuts at both bounds of an inverted interval, which no union reproduces
/// (the previous algorithm and polars-bio do the same).
pub struct SubtractIndex {
    pub contigs: AHashMap<String, CoveredIntervals>,
    pub trees: AHashMap<String, COITree<(), u32>>,
}

/// The union intervals of one chromosome: `starts` and `ends` ascending (closed bounds).
pub struct CoveredIntervals {
    pub starts: SliceStorage<i32>,
    pub ends: SliceStorage<i32>,
}

impl CoveredIntervals {
    /// The indices of the union intervals overlapping the closed range `[lo, hi]` (`lo > hi` -
    /// the strict narrowing of a one-base probe - is answered like the tree query was).
    pub fn overlapping(&self, lo: i32, hi: i32) -> Range<usize> {
        let first = self.ends.partition_point(|&end| end < lo);
        let last = self.starts.partition_point(|&start| start <= hi);
        first..last.max(first)
    }
}

impl SubtractIndex {
    /// The union of the df2 intervals of `batches` (`columns`: chromosome, start, end), merged
    /// with the touching rule of `strict`.
    pub fn from_batches(batches: Vec<RecordBatch>, columns: (&str, &str, &str), strict: bool) -> Result<Self> {
        let mut raw: AHashMap<String, Vec<(i32, i32)>> = AHashMap::new();
        for batch in batches {
            let (contigs, starts, ends) = get_join_col_arrays(&batch, columns)?;
            let (starts, ends) = (starts.resolve()?, ends.resolve()?);
            for i in 0..batch.num_rows() {
                let contig = contigs.value(i);
                match raw.get_mut(contig) {
                    Some(intervals) => intervals.push((starts[i], ends[i])),
                    None => {
                        raw.insert(contig.to_owned(), vec![(starts[i], ends[i])]);
                    }
                }
            }
        }
        let (mut contigs, mut trees) = (AHashMap::new(), AHashMap::new());
        for (contig, mut intervals) in raw {
            let inverted = |&(start, end): &(i32, i32)| {
                if strict { start > end } else { i64::from(start) > i64::from(end) + 1 }
            };
            if intervals.iter().any(inverted) {
                let nodes: Vec<Interval<()>> = intervals.iter().map(|&(start, end)| Interval::new(start, end, ())).collect();
                trees.insert(contig, <COITree<(), u32> as coitrees::IntervalTree>::new(&nodes));
                continue;
            }
            intervals.sort_unstable();
            let (mut starts, mut ends): (Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new());
            for (start, end) in intervals {
                // The cursor of `subtract_batch` moves to `end` (strict) or `end + 1`: an interval
                // starting at or before that position leaves no gap - it joins the union interval.
                let joins = ends.last().is_some_and(|&last| {
                    if strict { start <= last } else { i64::from(start) <= i64::from(last) + 1 }
                });
                if joins {
                    let last = ends.last_mut().expect("joins implies a union interval");
                    *last = (*last).max(end);
                } else {
                    starts.push(start);
                    ends.push(end);
                }
            }
            contigs.insert(contig, CoveredIntervals { starts: starts.into(), ends: ends.into() });
        }
        Ok(SubtractIndex { contigs, trees })
    }
}

/// An index, built in memory or loaded from an index file.
pub enum IndexData {
    Overlap(Arc<PrebuiltBuildSide>),
    Nearest { batch: RecordBatch, indexes: Arc<AHashMap<String, NearestIntervalIndex>> },
    Coverage(Arc<AHashMap<String, COITree<(), u32>>>),
    Count(Arc<AHashMap<String, CountOverlapIndex>>),
    Subtract(Arc<SubtractIndex>),
}

impl std::fmt::Debug for IndexData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IndexData({})", self.kind().as_str())
    }
}

impl IndexData {
    pub fn kind(&self) -> IndexKind {
        match self {
            IndexData::Overlap(_) => IndexKind::Overlap,
            IndexData::Nearest { .. } => IndexKind::Nearest,
            IndexData::Coverage(_) => IndexKind::Coverage,
            IndexData::Count(_) => IndexKind::Count,
            IndexData::Subtract(_) => IndexKind::Subtract,
        }
    }
}

/// The header of an index file (schema metadata).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Header {
    pub magic: String,
    pub version: String,
    pub kind: String,
    pub coitrees_variant: String,
    pub node_size: String,
}

impl Header {
    pub(crate) fn current(kind: IndexKind) -> Self {
        Self {
            magic: INDEX_MAGIC.to_string(),
            version: INDEX_FORMAT_VERSION.to_string(),
            kind: kind.as_str().to_string(),
            coitrees_variant: coitrees::VARIANT.to_string(),
            node_size: kind.node_size().to_string(),
        }
    }

    fn fields(&self) -> [(&'static str, &String); 5] {
        [
            ("magic", &self.magic),
            ("version", &self.version),
            ("kind", &self.kind),
            ("coitrees_variant", &self.coitrees_variant),
            ("node_size", &self.node_size),
        ]
    }

    fn metadata(&self) -> HashMap<String, String> {
        self.fields().into_iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    /// The file's header must be the one this build writes for `kind`.
    fn check(metadata: &HashMap<String, String>, kind: IndexKind, path: &Path) -> Result<()> {
        for (field, expected) in Header::current(kind).fields() {
            let found = metadata.get(field).map(String::as_str).unwrap_or("(missing)");
            if found != expected {
                return Err(DataFusionError::Execution(format!(
                    "index file {}: {field}: expected {expected}, found {found}",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

/// One array of an index file.
struct Section {
    part: &'static str,
    contig: Option<String>,
    key: Option<u64>,
    shape: RawParts,
    bytes: Buffer,
}

impl Section {
    fn tree<T: Clone + Copy + Default + Plain>(part: &'static str, contig: Option<String>, key: Option<u64>, tree: &COITree<T, u32>) -> Self {
        Self { part, contig, key, shape: tree.raw_parts(), bytes: Buffer::from_vec(tree.node_bytes()) }
    }

    fn array<T: Plain>(part: &'static str, contig: &str, values: &[T]) -> Self {
        let n = values.len();
        Self {
            part,
            contig: Some(contig.to_string()),
            key: None,
            shape: RawParts { node_count: n, len: n, root_idx: 0, height: 0 },
            bytes: Buffer::from_slice_ref(coitrees::plain_bytes(values)),
        }
    }

    fn rows(batch: &RecordBatch) -> Result<Self> {
        let mut stream = Vec::new();
        let mut writer = StreamWriter::try_new_with_options(&mut stream, &batch.schema(), write_options()?)?;
        writer.write(batch)?;
        writer.finish()?;
        drop(writer);
        Ok(Self {
            part: "rows",
            contig: None,
            key: None,
            shape: RawParts { node_count: 0, len: batch.num_rows(), root_idx: 0, height: 0 },
            bytes: Buffer::from_vec(stream),
        })
    }

    fn batch(self, schema: &SchemaRef) -> Result<RecordBatch> {
        let len = self.bytes.len() as i64;
        let bytes = LargeBinaryArray::try_new(OffsetBuffer::new(vec![0i64, len].into()), self.bytes, None)?;
        let shape = |v: usize| Arc::new(UInt64Array::from(vec![v as u64])) as _;
        Ok(RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(StringArray::from(vec![self.part])),
                Arc::new(StringArray::from(vec![self.contig])),
                Arc::new(UInt64Array::from(vec![self.key])),
                shape(self.shape.node_count),
                shape(self.shape.len),
                shape(self.shape.root_idx),
                shape(self.shape.height),
                Arc::new(bytes),
            ],
        )?)
    }
}

fn write_options() -> Result<IpcWriteOptions> {
    Ok(IpcWriteOptions::try_new(ALIGNMENT, false, MetadataVersion::V5)?)
}

fn section_schema(header: &Header) -> SchemaRef {
    let shape = |name| Field::new(name, DataType::UInt64, false);
    Arc::new(
        Schema::new(vec![
            Field::new("part", DataType::Utf8, false),
            Field::new("contig", DataType::Utf8, true),
            Field::new("key", DataType::UInt64, true),
            shape("node_count"),
            shape("len"),
            shape("root_idx"),
            shape("height"),
            Field::new("bytes", DataType::LargeBinary, false),
        ])
        .with_metadata(header.metadata()),
    )
}

/// The sections of `data`, in a deterministic order (by contig or key), handed to `emit` one at
/// a time - each section's copy is dropped once it is written, so writing never holds a second
/// copy of the whole index.
fn write_sections(data: &IndexData, mut emit: impl FnMut(Section) -> Result<()>) -> Result<()> {
    fn sorted<V>(map: &AHashMap<String, V>) -> Vec<(&String, &V)> {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        entries
    }
    match data {
        IndexData::Overlap(side) => {
            let (trees, batch) = side.parts()?;
            for (key, tree) in trees {
                emit(Section::tree("nodes", None, Some(key), tree))?;
            }
            emit(Section::rows(batch)?)?;
        }
        IndexData::Nearest { batch, indexes } => {
            for (contig, index) in sorted(indexes) {
                let (tree, by_start, prefix_max_end, by_end) = index.parts();
                emit(Section::tree("nodes", Some(contig.clone()), None, tree))?;
                emit(Section::array("by_start", contig, by_start))?;
                emit(Section::array("prefix_max_end", contig, prefix_max_end))?;
                emit(Section::array("by_end", contig, by_end))?;
            }
            emit(Section::rows(batch)?)?;
        }
        IndexData::Coverage(trees) => {
            for (contig, tree) in sorted(trees) {
                emit(Section::tree("nodes", Some(contig.clone()), None, tree))?;
            }
        }
        IndexData::Count(indexes) => {
            for (contig, index) in sorted(indexes) {
                let (starts, ends) = index.parts();
                emit(Section::array("starts", contig, starts))?;
                emit(Section::array("ends", contig, ends))?;
            }
        }
        IndexData::Subtract(index) => {
            for (contig, covered) in sorted(&index.contigs) {
                emit(Section::array("starts", contig, &covered.starts))?;
                emit(Section::array("ends", contig, &covered.ends))?;
            }
            for (contig, tree) in sorted(&index.trees) {
                emit(Section::tree("nodes", Some(contig.clone()), None, tree))?;
            }
        }
    }
    Ok(())
}

/// Writes `data` to `path` (through `<path>.tmp`, renamed into place when complete); returns
/// the file size in bytes.
pub fn write_index_file(path: &Path, data: &IndexData) -> Result<u64> {
    write_index_file_with_header(path, data, &Header::current(data.kind()))
}

pub(crate) fn write_index_file_with_header(path: &Path, data: &IndexData, header: &Header) -> Result<u64> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    write_with_header(BufWriter::new(File::create(&tmp)?), data, header)?;
    std::fs::rename(&tmp, path)?;
    Ok(std::fs::metadata(path)?.len())
}

/// Writes `data` to `writer` as an index file - the bytes `write_index_file` puts into the file -
/// flushes it and returns it.
pub fn write_index_to<W: Write>(writer: W, data: &IndexData) -> Result<W> {
    write_with_header(writer, data, &Header::current(data.kind()))
}

fn write_with_header<W: Write>(writer: W, data: &IndexData, header: &Header) -> Result<W> {
    let schema = section_schema(header);
    let mut writer = FileWriter::try_new_with_options(writer, &schema, write_options()?)?;
    write_sections(data, |section| Ok(writer.write(&section.batch(&schema)?)?))?;
    Ok(writer.into_inner()?)
}

/// Maps the index file at `path` and uses its arrays in place (see the module documentation).
pub fn open_index_file(path: &Path, kind: IndexKind) -> Result<IndexData> {
    open_mapped(path, kind).map(|(data, _)| data)
}

fn corrupt(path: &Path, what: impl std::fmt::Display) -> DataFusionError {
    DataFusionError::Execution(format!("index file {}: {what}", path.display()))
}

/// `open_index_file`, also returning the address range of the mapping (tests: no copies).
pub(crate) fn open_mapped(path: &Path, kind: IndexKind) -> Result<(IndexData, Range<usize>)> {
    let file = File::open(path)?;
    // SAFETY: an index file is complete when it appears under its name (written to a temporary
    // file and renamed) and is never written again; it is removed only with its query.
    let map = Arc::new(unsafe { Mmap::map(&file)? });
    let base = map.as_ptr() as usize;
    let range = base..base + map.len();
    let ptr = NonNull::new(map.as_ptr() as *mut u8).ok_or_else(|| corrupt(path, "empty file"))?;
    // SAFETY: the buffer covers exactly the mapping, which `map` (its owner) keeps alive.
    let buffer = unsafe { Buffer::from_custom_allocation(ptr, map.len(), Arc::clone(&map) as _) };
    let shared: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::clone(&map) as _;

    if buffer.len() < 10 {
        return Err(corrupt(path, "too short for an Arrow IPC file"));
    }
    let trailer_start = buffer.len() - 10;
    let footer_len = read_footer_length(buffer[trailer_start..].try_into().unwrap())?;
    let footer_start = trailer_start.checked_sub(footer_len).ok_or_else(|| corrupt(path, "bad footer"))?;
    let footer = root_as_footer(&buffer[footer_start..trailer_start]).map_err(|e| corrupt(path, e))?;
    let schema = fb_to_schema(footer.schema().ok_or_else(|| corrupt(path, "no schema"))?);
    Header::check(schema.metadata(), kind, path)?;
    if footer.dictionaries().is_some_and(|d| !d.is_empty()) {
        return Err(corrupt(path, "unexpected dictionaries"));
    }
    let decoder = FileDecoder::new(Arc::new(schema), footer.version()).with_require_alignment(true);

    let mut loaded = Loaded::default();
    for block in footer.recordBatches().ok_or_else(|| corrupt(path, "no record batches"))? {
        let len = block.metaDataLength() as usize + block.bodyLength() as usize;
        let data = buffer.slice_with_length(block.offset() as usize, len);
        let batch = decoder.read_record_batch(block, &data)?.ok_or_else(|| corrupt(path, "empty block"))?;
        loaded.add(&batch, base, &shared, path)?;
    }
    Ok((loaded.into_index(kind, path)?, range))
}

/// A section as read from the file: where its bytes lie in the mapping.
struct Located {
    part: String,
    contig: Option<String>,
    key: Option<u64>,
    shape: RawParts,
    offset: usize,
    bytes: Buffer,
}

#[derive(Default)]
struct Loaded {
    sections: Vec<Located>,
    shared: Option<Arc<dyn AsRef<[u8]> + Send + Sync>>,
}

impl Loaded {
    fn add(&mut self, batch: &RecordBatch, base: usize, shared: &Arc<dyn AsRef<[u8]> + Send + Sync>, path: &Path) -> Result<()> {
        if batch.num_rows() != 1 {
            return Err(corrupt(path, "a section must have one row"));
        }
        let text = |i: usize| {
            let column = batch.column(i).as_string::<i32>();
            (!column.is_null(0)).then(|| column.value(0).to_string())
        };
        let number = |i: usize| batch.column(i).as_primitive::<UInt64Type>();
        let shape = |i: usize| number(i).value(0) as usize;
        let bytes = batch.column(7).as_any().downcast_ref::<LargeBinaryArray>().ok_or_else(|| corrupt(path, "bytes"))?;
        let (start, end) = (bytes.value_offsets()[0] as usize, bytes.value_offsets()[1] as usize);
        let value = bytes.values().slice_with_length(start, end - start);
        self.sections.push(Located {
            part: text(0).ok_or_else(|| corrupt(path, "no part"))?,
            contig: text(1),
            key: (!number(2).is_null(0)).then(|| number(2).value(0)),
            shape: RawParts { node_count: shape(3), len: shape(4), root_idx: shape(5), height: shape(6) },
            offset: value.as_ptr() as usize - base,
            bytes: value,
        });
        self.shared = Some(Arc::clone(shared));
        Ok(())
    }

    fn shared(&self) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        Arc::clone(self.shared.as_ref().expect("sections were read"))
    }

    fn tree<T: Clone + Copy + Default + Plain>(&self, s: &Located, path: &Path) -> Result<COITree<T, u32>> {
        if s.bytes.len() != s.shape.node_count * coitrees::node_size::<T, u32>() {
            return Err(corrupt(path, format!("tree of {} nodes in {} bytes", s.shape.node_count, s.bytes.len())));
        }
        let parts = BorrowedParts { buf: self.shared(), offset: s.offset, parts: s.shape };
        // SAFETY: the bytes are `node_bytes()` of a `COITree<T, u32>` written by this build: the
        // header (kind, coitrees variant, node size) was checked, and the length just above.
        unsafe { COITree::from_borrowed(parts) }.map_err(|e| corrupt(path, e))
    }

    fn array<T: Plain>(&self, s: &Located, path: &Path) -> Result<SliceStorage<T>> {
        if s.bytes.len() != s.shape.len * std::mem::size_of::<T>() {
            return Err(corrupt(path, format!("array of {} values in {} bytes", s.shape.len, s.bytes.len())));
        }
        // SAFETY: `plain_bytes()` of a `[T]` (`T: Plain`: every bit pattern is a valid value).
        unsafe { SliceStorage::borrow(self.shared(), s.offset, s.shape.len) }.map_err(|e| corrupt(path, e))
    }

    fn rows(&self, path: &Path) -> Result<RecordBatch> {
        let s = self.sections.iter().find(|s| s.part == "rows").ok_or_else(|| corrupt(path, "no rows"))?;
        let mut bytes = s.bytes.clone();
        let mut decoder = StreamDecoder::new().with_require_alignment(true);
        let batch = decoder.decode(&mut bytes)?.ok_or_else(|| corrupt(path, "no rows batch"))?;
        if decoder.decode(&mut bytes)?.is_some() {
            return Err(corrupt(path, "more than one rows batch"));
        }
        decoder.finish()?;
        Ok(batch)
    }

    fn contig<'a>(s: &'a Located, path: &Path) -> Result<&'a String> {
        s.contig.as_ref().ok_or_else(|| corrupt(path, format!("{} without a contig", s.part)))
    }

    fn parts<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Located> + 'a {
        self.sections.iter().filter(move |s| s.part == name)
    }

    /// The section `name` of `contig`.
    fn of<'a>(&'a self, name: &'a str, contig: &String, path: &Path) -> Result<&'a Located> {
        self.parts(name)
            .find(|a| a.contig.as_ref() == Some(contig))
            .ok_or_else(|| corrupt(path, format!("no {name} for {contig}")))
    }

    fn into_index(self, kind: IndexKind, path: &Path) -> Result<IndexData> {
        let parts = |name| self.parts(name);
        Ok(match kind {
            IndexKind::Overlap => {
                let mut keys = Vec::new();
                let mut trees = Vec::new();
                for s in parts("nodes") {
                    keys.push(s.key.ok_or_else(|| corrupt(path, "nodes without a key"))?);
                    trees.push(self.tree::<Position>(s, path)?);
                }
                IndexData::Overlap(Arc::new(PrebuiltBuildSide::from_parts(keys, trees, self.rows(path)?)?))
            }
            IndexKind::Nearest => {
                let mut indexes = AHashMap::new();
                for s in parts("nodes") {
                    let contig = Self::contig(s, path)?;
                    let index = NearestIntervalIndex::from_parts(
                        self.tree::<Position>(s, path)?,
                        self.array::<Interval<Position>>(self.of("by_start", contig, path)?, path)?,
                        self.array::<i32>(self.of("prefix_max_end", contig, path)?, path)?,
                        self.array::<Interval<Position>>(self.of("by_end", contig, path)?, path)?,
                    )?;
                    indexes.insert(contig.clone(), index);
                }
                IndexData::Nearest { batch: self.rows(path)?, indexes: Arc::new(indexes) }
            }
            IndexKind::Coverage => {
                let mut trees = AHashMap::new();
                for s in parts("nodes") {
                    trees.insert(Self::contig(s, path)?.clone(), self.tree::<()>(s, path)?);
                }
                IndexData::Coverage(Arc::new(trees))
            }
            IndexKind::Count => {
                let mut indexes = AHashMap::new();
                for s in parts("starts") {
                    let contig = Self::contig(s, path)?;
                    let ends = self.of("ends", contig, path)?;
                    let index = CountOverlapIndex::from_parts(self.array(s, path)?, self.array(ends, path)?)?;
                    indexes.insert(contig.clone(), index);
                }
                IndexData::Count(Arc::new(indexes))
            }
            IndexKind::Subtract => {
                let mut contigs = AHashMap::new();
                for s in parts("starts") {
                    let contig = Self::contig(s, path)?;
                    let ends = self.of("ends", contig, path)?;
                    contigs.insert(contig.clone(), CoveredIntervals { starts: self.array(s, path)?, ends: self.array(ends, path)? });
                }
                let mut trees = AHashMap::new();
                for s in parts("nodes") {
                    trees.insert(Self::contig(s, path)?.clone(), self.tree::<()>(s, path)?);
                }
                IndexData::Subtract(Arc::new(SubtractIndex { contigs, trees }))
            }
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::test_util::{interval_batch, next};
    use coitrees::{COITree, Interval, IntervalTree};
    use datafusion_bio_function_ranges::{
        build_coitree_from_batches, build_count_index_from_batches, build_nearest_indexes,
    };

    const COLS: (&str, &str, &str) = ("contig", "pos_start", "pos_end");

    fn queries(seed: u64) -> Vec<(i32, i32)> {
        let mut state = seed;
        (0..300)
            .map(|_| {
                let first = next(&mut state, 52_000) as i32 - 1_000;
                (first, first + next(&mut state, 3_000) as i32)
            })
            .collect()
    }

    fn hits<T: Copy + Default + Ord>(tree: &COITree<T, u32>, first: i32, last: i32) -> Vec<T> {
        let mut out = Vec::new();
        tree.query(first, last, |node| out.push(*coitrees::GenericInterval::<T>::metadata(node)));
        out.sort_unstable();
        out
    }

    pub(crate) fn overlap_side() -> PrebuiltBuildSide {
        let batch = interval_batch(1_000, 21);
        let mut state = 5u64;
        let trees: Vec<COITree<usize, u32>> = (0..3)
            .map(|_| {
                let intervals: Vec<Interval<usize>> = (0..400)
                    .map(|_| {
                        let first = next(&mut state, 50_000) as i32;
                        Interval::new(first, first + next(&mut state, 300) as i32, next(&mut state, 1_000) as usize)
                    })
                    .collect();
                COITree::new(intervals.iter())
            })
            .collect();
        PrebuiltBuildSide::from_parts(vec![11, 7, 1 << 60], trees, batch).unwrap()
    }

    fn subtract_index() -> SubtractIndex {
        SubtractIndex::from_batches(vec![interval_batch(1_000, 23)], COLS, false).unwrap()
    }

    fn written(dir: &Path, data: &IndexData) -> PathBuf {
        let path = dir.join("index.arrow");
        let bytes = write_index_file(&path, data).unwrap();
        assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
        assert!(!dir.join("index.arrow.tmp").exists());
        path
    }

    #[test]
    fn round_trip_each_kind() {
        let dir = tempfile::tempdir().unwrap();

        // overlap: the trees per join key and the build-side rows
        let side = overlap_side();
        let path = written(dir.path(), &IndexData::Overlap(Arc::new(overlap_side())));
        let IndexData::Overlap(loaded) = open_index_file(&path, IndexKind::Overlap).unwrap() else {
            panic!("not an overlap index")
        };
        let ((before, batch), (after, loaded_batch)) = (side.parts().unwrap(), loaded.parts().unwrap());
        assert_eq!(loaded_batch, batch);
        assert_eq!(before.iter().map(|e| e.0).collect::<Vec<_>>(), after.iter().map(|e| e.0).collect::<Vec<_>>());
        for ((_, a), (_, b)) in before.iter().zip(&after) {
            for (first, last) in queries(1) {
                assert_eq!(hits(b, first, last), hits(a, first, last));
            }
        }

        // nearest: the indexes per chromosome and the indexed rows
        let rows = interval_batch(2_000, 22);
        let built = build_nearest_indexes(&rows, COLS).unwrap();
        let path = written(
            dir.path(),
            &IndexData::Nearest { batch: rows.clone(), indexes: Arc::new(build_nearest_indexes(&rows, COLS).unwrap()) },
        );
        let IndexData::Nearest { batch, indexes } = open_index_file(&path, IndexKind::Nearest).unwrap() else {
            panic!("not a nearest index")
        };
        assert_eq!(batch, rows);
        assert_eq!(indexes.len(), built.len());
        for (contig, index) in &built {
            let loaded = &indexes[contig];
            for (start, end) in queries(2) {
                for include_overlaps in [true, false] {
                    assert_eq!(
                        loaded.nearest_one(start, end, include_overlaps, true),
                        index.nearest_one(start, end, include_overlaps, true)
                    );
                }
            }
        }

        // coverage: a tree per chromosome
        let rows = interval_batch(2_000, 24);
        let built = build_coitree_from_batches(vec![rows.clone()], COLS, true).unwrap();
        let path = written(
            dir.path(),
            &IndexData::Coverage(Arc::new(build_coitree_from_batches(vec![rows], COLS, true).unwrap())),
        );
        let IndexData::Coverage(trees) = open_index_file(&path, IndexKind::Coverage).unwrap() else {
            panic!("not a coverage index")
        };
        assert_eq!(trees.len(), built.len());
        for (contig, tree) in &built {
            for (first, last) in queries(3) {
                assert_eq!(trees[contig].coverage(first, last), tree.coverage(first, last));
                assert_eq!(trees[contig].query_count(first, last), tree.query_count(first, last));
            }
        }

        // count: the sorted starts and ends per chromosome
        let rows = interval_batch(2_000, 25);
        let built = build_count_index_from_batches(vec![rows.clone()], COLS).unwrap();
        let path = written(
            dir.path(),
            &IndexData::Count(Arc::new(build_count_index_from_batches(vec![rows], COLS).unwrap())),
        );
        let IndexData::Count(indexes) = open_index_file(&path, IndexKind::Count).unwrap() else {
            panic!("not a count index")
        };
        assert_eq!(indexes.len(), built.len());
        for (contig, index) in &built {
            assert_eq!(indexes[contig].parts(), index.parts());
        }

        // subtract: the union intervals per chromosome
        let built = subtract_index();
        let path = written(dir.path(), &IndexData::Subtract(Arc::new(subtract_index())));
        let IndexData::Subtract(loaded) = open_index_file(&path, IndexKind::Subtract).unwrap() else {
            panic!("not a subtract index")
        };
        assert_eq!(loaded.contigs.len(), built.contigs.len());
        for (contig, covered) in &built.contigs {
            assert_eq!(&*loaded.contigs[contig].starts, &*covered.starts);
            assert_eq!(&*loaded.contigs[contig].ends, &*covered.ends);
        }
    }

    #[test]
    fn rejects_wrong_magic_version_kind_variant() {
        let dir = tempfile::tempdir().unwrap();
        let data = IndexData::Count(Arc::new(build_count_index_from_batches(vec![interval_batch(50, 1)], COLS).unwrap()));
        let path = dir.path().join("index.arrow");
        write_index_file(&path, &data).unwrap();
        let err = open_index_file(&path, IndexKind::Coverage).unwrap_err().to_string();
        assert!(err.contains("kind"), "{err}");
        let good = Header::current(IndexKind::Count);
        for (field, header) in [
            ("magic", Header { magic: "BGIDX000".into(), ..good.clone() }),
            ("version", Header { version: "1".into(), ..good.clone() }),
            ("coitrees_variant", Header { coitrees_variant: "neon-or-other".into(), ..good.clone() }),
            ("node_size", Header { node_size: "7".into(), ..good.clone() }),
        ] {
            write_index_file_with_header(&path, &data, &header).unwrap();
            let err = open_index_file(&path, IndexKind::Count).unwrap_err().to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
        std::fs::write(&path, b"not an arrow file at all").unwrap();
        assert!(open_index_file(&path, IndexKind::Count).is_err());
    }

    #[test]
    fn load_does_not_copy() {
        let dir = tempfile::tempdir().unwrap();
        let rows = interval_batch(3_000, 26);
        let path = written(
            dir.path(),
            &IndexData::Nearest { batch: rows.clone(), indexes: Arc::new(build_nearest_indexes(&rows, COLS).unwrap()) },
        );
        let (data, mapped) = open_mapped(&path, IndexKind::Nearest).unwrap();
        let inside = |ptr: *const u8, len: usize| {
            let start = ptr as usize;
            mapped.contains(&start) && start + len <= mapped.end
        };
        let IndexData::Nearest { batch, indexes } = data else { panic!("not a nearest index") };
        for column in batch.columns() {
            for buffer in column.to_data().buffers() {
                assert!(inside(buffer.as_ptr(), buffer.len()), "a batch buffer outside the mapping");
            }
        }
        for index in indexes.values() {
            let (_, by_start, prefix_max_end, by_end) = index.parts();
            assert!(inside(by_start.as_ptr() as _, std::mem::size_of_val(by_start)));
            assert!(inside(prefix_max_end.as_ptr() as _, std::mem::size_of_val(prefix_max_end)));
            assert!(inside(by_end.as_ptr() as _, std::mem::size_of_val(by_end)));
        }
    }
}
