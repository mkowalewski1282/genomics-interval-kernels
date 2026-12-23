//! Equal split of the probe input into row ranges.
//!
//! The probe side of an operation (the input read as a stream and matched against an index) is
//! split into P parts by ROW COUNT, never by chromosome: part k holds the rows
//! `[k·total/P, (k+1)·total/P)` of the files taken in path order, so the parts differ by at most
//! one row. When splitting by whole files is already balanced to within `FILE_ALIGN_TOLERANCE`
//! (databio-8p: 8 files of almost equal size, P ∈ {1, 2, 4, 8}), the parts are whole files and
//! no row selection is needed. The scheduler reads only the Parquet footers (row counts) here.
//!
//! The scan is a standard `DataSourceExec` with a `FileScanConfig` of P file groups, because
//! Ballista restricts a task to its own partition only for its known leaf types
//! (`task_builder.rs`, `select_output_partitions`); a custom leaf would make every task read all
//! P parts. The file source is `RowRangeParquetSource`, a thin wrapper of `ParquetSource` that
//! (1) refuses byte-range repartitioning, so `EnforceDistribution` (re-run by AQE) cannot regroup
//! the parts, and (2) is unknown to `datafusion-proto`, so the scan is serialized by
//! `BioRangesPhysicalCodec`, which carries the row ranges.
//!
//! The row range of a file travels WITH THE FILE, as a `PartitionedFile` extension
//! (`FileRowRange`), not as a per-partition table in the source: Ballista restricts the file
//! groups of a task and re-indexes them (the task of partition p executes its group as
//! partition 0), so a lookup by partition number would read the wrong range. The extension
//! survives that restriction (the scheduler clones the files), the codec writes it per file, and
//! next to it the reader finds a `ParquetRowSelection` - the standard DataFusion hook for reading
//! a subset of rows. Row groups outside the range are skipped; inside a selected row group
//! DataFusion 55 decodes whole column chunks and drops the unselected rows (it loads the page
//! index only for a page-pruning predicate), so a row group split between two parts is read by
//! both tasks. When P divides a set of equal files (databio-8p: 8 files, P ∈ {1, 2, 4, 8}) the
//! parts are whole files and nothing is read twice.
//!
//! A CSV input (the small test data) keeps the standard CSV scan, split into min(P, files)
//! groups of whole files.

use std::fmt;
use std::sync::Arc;

use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result, internal_err};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::parquet::ParquetRowSelection;
use datafusion::datasource::physical_plan::{
    FileGroup, FileOpener, FileScanConfig, FileScanConfigBuilder, FileSource, ParquetSource,
};
use datafusion::datasource::source::DataSourceExec;
use datafusion::datasource::table_schema::TableSchema;
use datafusion::object_store::ObjectStore;
use datafusion::parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use datafusion::physical_expr::projection::ProjectionExprs;
use datafusion::physical_expr::{LexOrdering, PhysicalExpr};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::{DisplayFormatType, ExecutionPlan};
use datafusion_datasource::morsel::Morselizer;

use async_trait::async_trait;
use crate::plan::ProbeSource;
pub use crate::session::{FileRows, read_file_rows, table_rows};
use crate::session::{parquet_rows, planned_scan};

use crate::distributed::dist_payload::{Cols, TableRef};
use crate::distributed::config::bio_session_config;

/// Splitting by whole files is used when it leaves the parts within 0.1% of each other.
pub const FILE_ALIGN_TOLERANCE: f64 = 0.001;

/// A contiguous range of rows of one file; `file` is the index in the `&[FileRows]` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowSegment {
    pub file: usize,
    pub first_row: u64,
    pub rows: u64,
}

/// Splits the rows of `files` (in the given order) into `parts` groups of segments.
pub fn split_rows(files: &[FileRows], parts: usize) -> Vec<Vec<RowSegment>> {
    assert!(parts > 0, "split_rows: parts must be positive");
    let total: u64 = files.iter().map(|f| f.rows).sum();
    whole_file_split(files, parts, total).unwrap_or_else(|| row_range_split(files, parts, total))
}

/// Whole files, each in the part that contains its middle row; `None` when the parts would
/// differ by more than `FILE_ALIGN_TOLERANCE` of the mean part.
fn whole_file_split(files: &[FileRows], parts: usize, total: u64) -> Option<Vec<Vec<RowSegment>>> {
    let mut groups = vec![Vec::new(); parts];
    let mut sizes = vec![0u64; parts];
    let mut offset = 0u64;
    for (file, f) in files.iter().enumerate() {
        if f.rows > 0 {
            // floor((offset + rows/2) * P / total), in integers.
            let middle2 = 2 * offset as u128 + f.rows as u128;
            let part = ((middle2 * parts as u128) / (2 * total as u128)) as usize;
            let part = part.min(parts - 1);
            groups[part].push(RowSegment { file, first_row: 0, rows: f.rows });
            sizes[part] += f.rows;
        }
        offset += f.rows;
    }
    let mean = total as f64 / parts as f64;
    let spread = (sizes.iter().max()? - sizes.iter().min()?) as f64;
    (mean == 0.0 || spread / mean <= FILE_ALIGN_TOLERANCE).then_some(groups)
}

/// Part k = rows `[floor(k·total/P), floor((k+1)·total/P))`, cut into per-file segments.
fn row_range_split(files: &[FileRows], parts: usize, total: u64) -> Vec<Vec<RowSegment>> {
    let bound = |k: usize| ((total as u128 * k as u128) / parts as u128) as u64;
    let mut groups = vec![Vec::new(); parts];
    let mut offset = 0u64;
    for (file, f) in files.iter().enumerate() {
        let (file_start, file_end) = (offset, offset + f.rows);
        offset = file_end;
        for (part, group) in groups.iter_mut().enumerate() {
            let start = bound(part).max(file_start);
            let end = bound(part + 1).min(file_end);
            if end > start {
                group.push(RowSegment { file, first_row: start - file_start, rows: end - start });
            }
        }
    }
    groups
}

/// The row range of one file read by its partition - a `PartitionedFile` extension, written
/// per file by the codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileRowRange {
    pub first_row: u64,
    pub rows: u64,
    /// All rows of the file: a Parquet row selection must account for every row of the file.
    pub file_rows: u64,
}

impl FileRowRange {
    fn selection(&self) -> RowSelection {
        let rest = self.file_rows - self.first_row - self.rows;
        let selectors = [
            RowSelector::skip(self.first_row as usize),
            RowSelector::select(self.rows as usize),
            RowSelector::skip(rest as usize),
        ];
        selectors.into_iter().filter(|s| s.row_count > 0).collect::<Vec<_>>().into()
    }
}

/// Attaches a row range to a file: our extension (read by the codec) and the Parquet row
/// selection (read by the Parquet reader). A range covering the whole file attaches nothing.
pub fn with_row_range(mut file: PartitionedFile, range: FileRowRange) -> PartitionedFile {
    if !(range.first_row == 0 && range.rows == range.file_rows) {
        file.extensions.insert(range);
        file.extensions.insert(ParquetRowSelection::new(range.selection()));
    }
    file
}

/// `ParquetSource` that keeps the planned parts: no byte-range repartitioning, and serialized by
/// our codec (see the module documentation). Everything else is delegated.
#[derive(Clone)]
pub struct RowRangeParquetSource {
    inner: Arc<dyn FileSource>,
    rows_per_partition: Arc<Vec<u64>>,
}

impl RowRangeParquetSource {
    /// `inner` must be a `ParquetSource`.
    pub fn try_new(inner: Arc<dyn FileSource>, rows_per_partition: Vec<u64>) -> Result<Self> {
        if !inner.is::<ParquetSource>() {
            return Err(DataFusionError::Internal(format!(
                "RowRangeParquetSource wraps a ParquetSource, got {}",
                inner.file_type()
            )));
        }
        Ok(Self { inner, rows_per_partition: Arc::new(rows_per_partition) })
    }

    pub fn inner(&self) -> &Arc<dyn FileSource> {
        &self.inner
    }

    /// The planned rows of each partition (shown in EXPLAIN).
    pub fn rows_per_partition(&self) -> &[u64] {
        &self.rows_per_partition
    }

    fn rewrap(&self, inner: Arc<dyn FileSource>) -> Arc<dyn FileSource> {
        Arc::new(Self { inner, rows_per_partition: Arc::clone(&self.rows_per_partition) })
    }
}

impl FileSource for RowRangeParquetSource {
    fn create_file_opener(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        self.inner.create_file_opener(object_store, base_config, partition)
    }

    // ParquetSource implements only the morsel API in DataFusion 55; the row range reaches the
    // reader through the file's `ParquetRowSelection` extension, so the call is delegated as is.
    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
        self.inner.create_morselizer(object_store, base_config, partition)
    }

    fn table_schema(&self) -> &TableSchema {
        self.inner.table_schema()
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        self.rewrap(self.inner.with_batch_size(batch_size))
    }

    fn filter(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.inner.filter()
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        self.inner.projection()
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        self.inner.metrics()
    }

    fn file_type(&self) -> &str {
        self.inner.file_type()
    }

    fn fmt_extra(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        self.inner.fmt_extra(t, f)?;
        write!(f, ", rows_per_partition={:?}", self.rows_per_partition)
    }

    fn supports_repartitioning(&self) -> bool {
        false
    }

    fn repartitioned(
        &self,
        _target_partitions: usize,
        _repartition_file_min_size: usize,
        _output_ordering: Option<LexOrdering>,
        _config: &FileScanConfig,
    ) -> Result<Option<FileScanConfig>> {
        Ok(None)
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        Ok(self.inner.try_pushdown_projection(projection)?.map(|inner| self.rewrap(inner)))
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }
}

/// The probe scan of `table` in `parts` partitions (see the module documentation); `projection`
/// as in `TableProvider::scan`.
pub async fn row_range_scan(
    table: &TableRef,
    parts: usize,
    projection: Option<&Vec<usize>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    // The scan as DataFusion plans it for this table; only its file groups are replaced below.
    let (config, files) = planned_scan(table, bio_session_config().target_partitions()).await?;
    let builder = if config.file_source().is::<ParquetSource>() {
        let rows = parquet_rows(&files)?;
        let groups = split_rows(&rows, parts);
        let rows_per_partition = groups.iter().map(|g| g.iter().map(|s| s.rows).sum()).collect();
        let file_groups = groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|s| {
                        let range = FileRowRange {
                            first_row: s.first_row,
                            rows: s.rows,
                            file_rows: rows[s.file].rows,
                        };
                        with_row_range(files[s.file].clone(), range)
                    })
                    .collect::<FileGroup>()
            })
            .collect();
        let source = RowRangeParquetSource::try_new(Arc::clone(config.file_source()), rows_per_partition)?;
        FileScanConfigBuilder::from(config.clone())
            .with_source(Arc::new(source))
            .with_file_groups(file_groups)
    } else {
        // Whole files in g = min(P, n) groups: group k gets the files [floor(k·n/g),
        // floor((k+1)·n/g)). Fewer files than P would only add empty tasks.
        let n = files.len();
        let groups = parts.min(n).max(1);
        let file_groups = (0..groups)
            .map(|k| files[k * n / groups..(k + 1) * n / groups].iter().cloned().collect::<FileGroup>())
            .collect();
        FileScanConfigBuilder::from(config.clone()).with_file_groups(file_groups)
    };
    let config = builder.with_projection_indices(projection.cloned())?.build();
    Ok(DataSourceExec::from_data_source(config))
}

/// The scan of row ranges `scan` is, if it is one: its configuration and its source.
pub(crate) fn row_range_source(scan: &Arc<dyn ExecutionPlan>) -> Option<(&FileScanConfig, &RowRangeParquetSource)> {
    let config = scan.downcast_ref::<DataSourceExec>()?.data_source().downcast_ref::<FileScanConfig>()?;
    Some((config, config.file_source().downcast_ref::<RowRangeParquetSource>()?))
}

/// The scan of N parts as N scans of one part each, in the order of the parts, for an engine that
/// sends every task its own scan (Ballista narrows the scan of a task itself). `None` when `scan`
/// is not a scan of row ranges (`row_range_scan` over Parquet files).
pub fn single_partition_scans(scan: &Arc<dyn ExecutionPlan>) -> Option<Result<Vec<Arc<dyn ExecutionPlan>>>> {
    let (config, source) = row_range_source(scan)?;
    let (groups, planned) = (&config.file_groups, source.rows_per_partition());
    if groups.len() != planned.len() {
        return Some(internal_err!("a scan of {} planned parts has {} file groups", planned.len(), groups.len()));
    }
    let parts = groups.iter().zip(planned);
    Some(
        parts
            .map(|(group, &rows)| {
                let source = RowRangeParquetSource::try_new(Arc::clone(source.inner()), vec![rows])?;
                let config = FileScanConfigBuilder::from(config.clone())
                    .with_source(Arc::new(source))
                    .with_file_groups(vec![group.clone()])
                    .build();
                Ok(DataSourceExec::from_data_source(config) as Arc<dyn ExecutionPlan>)
            })
            .collect(),
    )
}

/// The rows the only scan of row ranges in `plan` reads (from the Parquet footers, read when the
/// scan was planned); `None` without such a scan or with more than one.
pub fn planned_rows(plan: &Arc<dyn ExecutionPlan>) -> Option<u64> {
    let mut scans = Vec::new();
    let mut nodes = vec![plan];
    while let Some(node) = nodes.pop() {
        if let Some((_, source)) = row_range_source(node) {
            scans.push(source.rows_per_partition().iter().sum());
        }
        nodes.extend(node.children());
    }
    match scans[..] {
        [rows] => Some(rows),
        _ => None,
    }
}

/// The probe input of these engines for the shared planning (`plan_operation`): the probe table read
/// in `partitions` equal row ranges (`row_range_scan`), one per task.
#[derive(Debug, Clone, Copy)]
pub struct RowRangeProbe {
    pub partitions: usize,
}

#[async_trait]
impl ProbeSource for RowRangeProbe {
    async fn probe_plan(&self, table: &TableRef, _cols: &Cols) -> Result<Arc<dyn ExecutionPlan>> {
        row_range_scan(table, self.partitions, None).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(rows: &[u64]) -> Vec<FileRows> {
        rows.iter()
            .enumerate()
            .map(|(i, &rows)| FileRows { path: format!("part-{i:05}.parquet"), rows })
            .collect()
    }

    fn group_sizes(groups: &[Vec<RowSegment>]) -> Vec<u64> {
        groups.iter().map(|g| g.iter().map(|s| s.rows).sum()).collect()
    }

    /// An engine that sends every task its own scan: the scan of N parts as N scans of one part.
    #[tokio::test]
    async fn single_partition_scans_cover_the_input_once() {
        let tmp = tempfile::tempdir().unwrap();
        // 4 files of 1000 rows in 3 parts: the ranges end in the middle of files.
        let dir = crate::test_util::parquet_dir(&tmp.path().join("a"), 4_000, 1);
        let table = TableRef::new("a", &dir);
        let scan = row_range_scan(&table, 3, None).await.unwrap();
        let ctx = datafusion::prelude::SessionContext::new();
        let rows = |plan: Arc<dyn ExecutionPlan>| {
            let ctx = ctx.task_ctx();
            async move {
                let batches = datafusion::physical_plan::collect(plan, ctx).await.unwrap();
                let text = datafusion::arrow::util::pretty::pretty_format_batches(&batches).unwrap().to_string();
                let mut lines: Vec<String> = text.lines().filter(|l| l.contains("chr")).map(String::from).collect();
                lines.sort();
                lines
            }
        };
        let scans = single_partition_scans(&scan).unwrap().unwrap();
        assert_eq!(scans.len(), 3);
        let mut together = Vec::new();
        for (part, one) in scans.iter().enumerate() {
            assert_eq!(one.properties().partitioning.partition_count(), 1);
            assert_eq!(one.schema(), scan.schema());
            let read = rows(Arc::clone(one)).await;
            assert_eq!(planned_rows(one), Some(read.len() as u64), "part {part}");
            assert!((1_333..=1_334).contains(&read.len()), "part {part}: {} rows", read.len());
            together.extend(read);
        }
        together.sort();
        assert_eq!(together.len(), 4_000);
        assert_eq!(together, rows(Arc::clone(&scan)).await);
        assert_eq!(planned_rows(&scan), Some(4_000));

        // Under another node the rows are found, but the node is not a scan to split.
        let above: Arc<dyn ExecutionPlan> =
            Arc::new(datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec::new(scan));
        assert_eq!(planned_rows(&above), Some(4_000));
        assert!(single_partition_scans(&above).is_none());
        // Two scans: no single number of rows.
        let two = datafusion::physical_plan::union::UnionExec::try_new(vec![Arc::clone(&above), above]).unwrap();
        assert_eq!(planned_rows(&two), None);
    }

    /// A scan whose file groups were changed after the split (an optimizer, an engine narrowing a
    /// task) no longer agrees with the planned rows; splitting it must not drop the surplus group.
    #[tokio::test]
    async fn a_scan_with_other_groups_than_planned_is_not_split() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = crate::test_util::parquet_dir(&tmp.path().join("a"), 400, 1);
        let scan = row_range_scan(&TableRef::new("a", &dir), 2, None).await.unwrap();
        let (config, _) = row_range_source(&scan).unwrap();
        let mut groups = config.file_groups.clone();
        groups.push(groups[0].clone());
        for groups in [groups.clone(), groups[..1].to_vec()] {
            let config = FileScanConfigBuilder::from(config.clone()).with_file_groups(groups).build();
            let changed: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(config);
            let err = single_partition_scans(&changed).unwrap().unwrap_err().to_string();
            assert!(err.contains("2 planned parts"), "{err}");
        }
    }

    #[test]
    fn files_within_tolerance_split_by_whole_files() {
        // 8 files of 149_285..=149_287 rows, P=4 -> 4 groups of 2 whole files, no row selection.
        let f = files(&[149_285, 149_286, 149_287, 149_285, 149_285, 149_286, 149_287, 149_285]);
        let g = split_rows(&f, 4);
        assert_eq!(g.len(), 4);
        assert!(g.iter().all(|grp| grp.len() == 2 && grp.iter().all(|s| s.first_row == 0)));
        assert!(g.iter().flatten().all(|s| s.rows == f[s.file].rows));
    }

    #[test]
    fn uneven_p_splits_rows_plus_minus_one() {
        let g = split_rows(&files(&[100; 8]), 3); // 800 rows
        let sizes = group_sizes(&g);
        assert_eq!(sizes.iter().sum::<u64>(), 800);
        assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
    }

    #[test]
    fn more_parts_than_rows_gives_empty_groups() {
        let g = split_rows(&files(&[2, 1]), 5);
        assert_eq!(g.len(), 5);
        assert_eq!(group_sizes(&g).iter().sum::<u64>(), 3);
        assert!(g.iter().flatten().all(|s| s.rows > 0));
    }

    #[test]
    fn segments_cover_every_row_exactly_once() {
        // A deterministic pseudo-random sequence (LCG): no extra dependency for the test.
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = |bound: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (state >> 33) % bound
        };
        for round in 0..50 {
            let n_files = 1 + next(9) as usize;
            let rows: Vec<u64> = (0..n_files)
                .map(|_| if round % 7 == 0 { next(3) } else { next(1000) })
                .collect();
            let f = files(&rows);
            let total: u64 = rows.iter().sum();
            for parts in 1..=9 {
                let g = split_rows(&f, parts);
                assert_eq!(g.len(), parts);
                // Every row of every file is covered exactly once.
                let mut covered: Vec<Vec<u32>> = rows.iter().map(|&r| vec![0; r as usize]).collect();
                for s in g.iter().flatten() {
                    assert!(s.rows > 0, "empty segment {s:?}");
                    for r in s.first_row..s.first_row + s.rows {
                        covered[s.file][r as usize] += 1;
                    }
                }
                assert!(covered.iter().flatten().all(|&c| c == 1), "rows {rows:?}, P={parts}");
                assert_eq!(group_sizes(&g).iter().sum::<u64>(), total);
                // Within a group, segments follow the file order, and inside a file the
                // ranges grow from group to group.
                let order: Vec<(usize, u64)> =
                    g.iter().flatten().map(|s| (s.file, s.first_row)).collect();
                assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
                // The rule: either whole files, or groups equal to within one row.
                let sizes = group_sizes(&g);
                let whole_files = g.iter().flatten().all(|s| s.first_row == 0 && s.rows == rows[s.file]);
                let balanced = sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1;
                assert!(whole_files || balanced, "rows {rows:?}, P={parts}: {sizes:?}");
                if !balanced {
                    let mean = total as f64 / parts as f64;
                    let spread = (sizes.iter().max().unwrap() - sizes.iter().min().unwrap()) as f64;
                    assert!(spread / mean <= FILE_ALIGN_TOLERANCE, "{sizes:?}");
                }
            }
        }
    }
}
