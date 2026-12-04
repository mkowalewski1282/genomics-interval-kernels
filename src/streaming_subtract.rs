//! Streaming subtract: df1 minus df2, batch by batch, over the union of df2's intervals per chromosome.
//!
//! polars-bio's subtract (`subtract.rs` of datafusion-bio-function-ranges) collects both inputs
//! per chromosome and sweeps them sorted; that needs the whole df1 of a task in memory. Here df2 is
//! the index (built once, `indexed_probe.rs`) and df1 is streamed: for every df1 interval the
//! union intervals of df2 in its range (`index_file::SubtractIndex`, two binary searches) are
//! walked in order and the uncovered fragments are cut with the kernel's arithmetic
//! (`subtract.rs`, the emit phase):
//!
//! - `strict` (0-based, half-open `[s, e)`): df2 `[rs, re)` overlaps `[ls, le)` when
//!   `rs < le && re > ls`; a fragment ends at `rs`, the cursor resumes at `re`;
//! - weak (1-based, closed): overlap when `rs <= le && re >= ls`; a fragment ends at `rs - 1`,
//!   the cursor resumes at `re + 1`.
//!
//! The union is merged with the touching rule of `strict` (the same rule as the cursor's), and the
//! range is read with the bounds narrowed by one under `strict` (as `interval_tree.rs` does), so
//! the fragments are those of the previous per-row tree query + sort of df2's raw intervals -
//! including empty df2 intervals (`rs = re`; weak `rs = re + 1`), which split a df1 interval as in
//! polars-bio. A chromosome with an inverted df2 interval keeps that tree query (see
//! `SubtractIndex`). Coordinates are `i32`; a df1
//! coordinate outside `i32` or a null coordinate is a query error, and a row with a null
//! chromosome gives no fragment. The df1 columns are read where they lie, as the kernels read
//! them (`array_utils::get_join_col_arrays`): Utf8, Utf8View or LargeUtf8 chromosomes and `Int32`
//! coordinates (DataFusion's types for the databio-8p Parquet files) without a copy; `Int64` or
//! unsigned coordinates are narrowed to `i32` (a copy per batch). The other df1 columns follow
//! each fragment's row (`take`); start and end are `Int64`, as in polars-bio.

use std::borrow::Cow;

use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, Int64Array, RecordBatch, UInt32Array};
use datafusion::arrow::compute::{cast, take};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_bio_function_ranges::array_utils::{ContigArray, PosArray, get_join_col_arrays};
use futures::StreamExt;

use crate::types::Cols;
use crate::index_file::{CoveredIntervals, SubtractIndex};

/// `probe` (df1) minus the intervals of `index` (df2), as a stream with `schema`.
pub fn subtract_stream(
    probe: SendableRecordBatchStream,
    index: Arc<SubtractIndex>,
    cols: Cols,
    strict: bool,
    schema: SchemaRef,
) -> SendableRecordBatchStream {
    let out = Arc::clone(&schema);
    let stream = probe.map(move |batch| subtract_batch(&batch?, &index, &cols, strict, &out));
    Box::pin(RecordBatchStreamAdapter::new(schema, stream))
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| DataFusionError::Execution(format!("subtract: no column {name}")))
}

/// One coordinate column as `i32`: borrowed from an `Int32` column, narrowed (copied) from the
/// other integer types; a null or a value outside `i32` is an error.
fn coordinates<'a>(pos: PosArray<'a>, name: &str) -> Result<Cow<'a, [i32]>> {
    let nulls = match &pos {
        PosArray::Int32(a) => a.null_count(),
        PosArray::Int64(a) => a.null_count(),
        PosArray::UInt32(a) => a.null_count(),
        PosArray::UInt64(a) => a.null_count(),
    };
    if nulls > 0 {
        return Err(DataFusionError::Execution(format!("subtract: {nulls} null value(s) in df1 coordinate column {name}")));
    }
    match pos {
        PosArray::Int32(a) => Ok(Cow::Borrowed(a.values())),
        other => Ok(Cow::Owned(other.resolve().map_err(|e| DataFusionError::Execution(format!("subtract: {e}")))?.into_owned())),
    }
}

/// The chromosome, start and end of a probe batch.
type ProbeColumns<'a> = (ContigArray<'a>, Cow<'a, [i32]>, Cow<'a, [i32]>);

/// The chromosome, start and end of a probe batch, read in place where the types allow.
fn probe_columns<'a>(batch: &'a RecordBatch, cols: &Cols) -> Result<ProbeColumns<'a>> {
    let (contigs, starts, ends) = get_join_col_arrays(batch, cols.as_refs())?;
    Ok((contigs, coordinates(starts, &cols.1)?, coordinates(ends, &cols.2)?))
}

fn subtract_batch(batch: &RecordBatch, index: &SubtractIndex, cols: &Cols, strict: bool, schema: &SchemaRef) -> Result<RecordBatch> {
    let contig_nulls = column(batch, &cols.0)?.logical_nulls();
    let (contigs, starts, ends) = probe_columns(batch, cols)?;

    let (mut rows, mut out_starts, mut out_ends) = (Vec::new(), Vec::new(), Vec::new());
    let mut cached: Option<(&str, Option<&CoveredIntervals>, Option<&coitrees::COITree<(), u32>>)> = None;
    let mut hits: Vec<(i64, i64)> = Vec::new();
    for i in 0..batch.num_rows() {
        if contig_nulls.as_ref().is_some_and(|n| n.is_null(i)) {
            continue;
        }
        let (qs, qe) = (starts[i], ends[i]);
        let (ls, le) = (i64::from(qs), i64::from(qe));
        let empty = if strict { ls >= le } else { ls > le };
        if empty {
            continue;
        }
        let contig = contigs.value(i);
        let (covered, tree) = match cached {
            Some((name, covered, tree)) if name == contig => (covered, tree),
            _ => {
                let (covered, tree) = (index.contigs.get(contig), index.trees.get(contig));
                cached = Some((contig, covered, tree));
                (covered, tree)
            }
        };
        let mut cursor = ls;
        if let Some(tree) = tree {
            // A chromosome with inverted df2 intervals: the per-row tree query of the raw
            // intervals, the hits sorted (as before the union index).
            let (qs, qe) = if strict { (qs + 1, qe - 1) } else { (qs, qe) };
            hits.clear();
            coitrees::IntervalTree::query(tree, qs, qe, |node| {
                hits.push((coitrees::GenericInterval::<()>::first(node) as i64, coitrees::GenericInterval::<()>::last(node) as i64));
            });
            hits.sort_unstable();
            for &(rs, re) in &hits {
                if rs > cursor {
                    rows.push(i as u32);
                    out_starts.push(cursor);
                    out_ends.push(if strict { rs } else { rs - 1 });
                }
                cursor = cursor.max(if strict { re } else { re + 1 });
            }
        } else if let Some(covered) = covered {
            // Narrowed under `strict`, so the closed range is the half-open overlap (as the tree
            // query was); the union intervals in range are ascending, the cursor as before.
            let (lo, hi) = if strict { (qs + 1, qe - 1) } else { (qs, qe) };
            for k in covered.overlapping(lo, hi) {
                let (rs, re) = (i64::from(covered.starts[k]), i64::from(covered.ends[k]));
                if rs > cursor {
                    rows.push(i as u32);
                    out_starts.push(cursor);
                    out_ends.push(if strict { rs } else { rs - 1 });
                }
                cursor = cursor.max(if strict { re } else { re + 1 });
            }
        }
        if if strict { cursor < le } else { cursor <= le } {
            rows.push(i as u32);
            out_starts.push(cursor);
            out_ends.push(le);
        }
    }

    let rows = UInt32Array::from(rows);
    let (out_starts, out_ends) = (Arc::new(Int64Array::from(out_starts)) as ArrayRef, Arc::new(Int64Array::from(out_ends)) as ArrayRef);
    let columns = schema
        .fields()
        .iter()
        .map(|field| {
            if field.name() == &cols.1 {
                return Ok(Arc::clone(&out_starts));
            }
            if field.name() == &cols.2 {
                return Ok(Arc::clone(&out_ends));
            }
            let taken = take(column(batch, field.name())?.as_ref(), &rows, None)?;
            Ok(if taken.data_type() == field.data_type() { taken } else { cast(&taken, field.data_type())? })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ahash::AHashMap;
    use datafusion::arrow::array::{AsArray, Int32Array, StringArray, StringViewArray};
    use datafusion::arrow::datatypes::{DataType, Int32Type, Int64Type};
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion_bio_function_ranges::build_coitree_from_batches;

    fn batch(rows: &[(&str, i64, i64)], extra: Option<&[&str]>) -> RecordBatch {
        let mut fields = vec![
            Field::new("contig", DataType::Utf8, false),
            Field::new("pos_start", DataType::Int64, false),
            Field::new("pos_end", DataType::Int64, false),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.0))),
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.1))),
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.2))),
        ];
        if let Some(names) = extra {
            fields.push(Field::new("name", DataType::Utf8, false));
            columns.push(Arc::new(StringArray::from_iter_values(names.iter())));
        }
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    fn df2_batch(df2: &[(&str, i32, i32)]) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("contig", DataType::Utf8, false),
                Field::new("pos_start", DataType::Int32, false),
                Field::new("pos_end", DataType::Int32, false),
            ])),
            vec![
                Arc::new(StringArray::from_iter_values(df2.iter().map(|r| r.0))),
                Arc::new(Int32Array::from_iter_values(df2.iter().map(|r| r.1))),
                Arc::new(Int32Array::from_iter_values(df2.iter().map(|r| r.2))),
            ],
        )
        .unwrap()
    }

    fn index(df2: &[(&str, i32, i32)], strict: bool) -> SubtractIndex {
        SubtractIndex::from_batches(vec![df2_batch(df2)], ("contig", "pos_start", "pos_end"), strict).unwrap()
    }

    /// The rows of `subtract_batch` in the order it emits them.
    fn subtract_in_order(df1: &RecordBatch, df2: &[(&str, i32, i32)], strict: bool) -> Vec<(String, i64, i64)> {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let out = subtract_batch(df1, &index(df2, strict), &cols, strict, &df1.schema()).unwrap();
        let (c, s, e) = (out.column(0).as_string::<i32>(), out.column(1).as_primitive::<Int64Type>(), out.column(2).as_primitive::<Int64Type>());
        (0..out.num_rows()).map(|i| (c.value(i).to_string(), s.value(i), e.value(i))).collect()
    }

    /// The previous algorithm, kept as the oracle of the union index: per probe row, a query of a
    /// tree of the raw df2 intervals, the hits sorted, then the same cursor.
    fn subtract_with_trees(df1: &RecordBatch, df2: &[(&str, i32, i32)], strict: bool) -> Vec<(String, i64, i64)> {
        let trees = if df2.is_empty() {
            AHashMap::new()
        } else {
            build_coitree_from_batches(vec![df2_batch(df2)], ("contig", "pos_start", "pos_end"), false).unwrap()
        };
        let (c, s, e) = (df1.column(0).as_string::<i32>(), df1.column(1).as_primitive::<Int64Type>(), df1.column(2).as_primitive::<Int64Type>());
        let mut out = Vec::new();
        for i in 0..df1.num_rows() {
            let (ls, le) = (s.value(i), e.value(i));
            if df1.column(0).is_null(i) || if strict { ls >= le } else { ls > le } {
                continue;
            }
            let mut hits: Vec<(i64, i64)> = Vec::new();
            if let Some(tree) = trees.get(c.value(i)) {
                let (qs, qe) = (ls as i32, le as i32);
                let (qs, qe) = if strict { (qs + 1, qe - 1) } else { (qs, qe) };
                coitrees::IntervalTree::query(tree, qs, qe, |node| {
                    hits.push((coitrees::GenericInterval::<()>::first(node) as i64, coitrees::GenericInterval::<()>::last(node) as i64));
                });
                hits.sort_unstable();
            }
            let mut cursor = ls;
            for &(rs, re) in &hits {
                if rs > cursor {
                    out.push((c.value(i).to_string(), cursor, if strict { rs } else { rs - 1 }));
                }
                cursor = cursor.max(if strict { re } else { re + 1 });
            }
            if if strict { cursor < le } else { cursor <= le } {
                out.push((c.value(i).to_string(), cursor, le));
            }
        }
        out
    }

    /// A small deterministic generator (no extra dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, bound: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % bound
        }
    }

    #[test]
    fn union_subtract_matches_tree_subtract() {
        let names = ["c1", "c2", "c3", "c4"];
        let mut rng = Lcg(20261204);
        for case in 0..400 {
            let contigs = 1 + rng.next(3) as usize;
            let mut df2: Vec<(&str, i32, i32)> = Vec::new();
            for _ in 0..rng.next(61) {
                if !df2.is_empty() && rng.next(8) == 0 {
                    df2.push(*df2.last().unwrap()); // duplicate
                    continue;
                }
                let start = rng.next(200) as i32;
                // Mostly regular intervals; also start = end + 1 (a weak zero-length split point)
                // and inverted ones (start > end + 1).
                let end = match rng.next(20) {
                    0 => start - 1,
                    1 => start - 2 - rng.next(10) as i32,
                    _ => start + rng.next(15) as i32,
                };
                df2.push((names[rng.next(contigs as u64) as usize], start, end));
            }
            let mut df1: Vec<(&str, i64, i64)> = Vec::new();
            for _ in 0..rng.next(41) {
                let start = rng.next(220) as i64;
                let end = if rng.next(10) == 0 { start - 1 } else { start + rng.next(40) as i64 };
                df1.push((names[rng.next(contigs as u64 + 1) as usize], start, end));
            }
            let mut probe = batch(&df1, None);
            if !df1.is_empty() && rng.next(4) == 0 {
                probe = with_null_contig(&probe, rng.next(df1.len() as u64) as usize);
            }
            for strict in [false, true] {
                assert_eq!(
                    subtract_in_order(&probe, &df2, strict),
                    subtract_with_trees(&probe, &df2, strict),
                    "case {case}, strict {strict}, df1 {df1:?}, df2 {df2:?}"
                );
            }
        }
    }

    /// `batch` with the chromosome of row `row` set to null.
    fn with_null_contig(batch: &RecordBatch, row: usize) -> RecordBatch {
        let c = batch.column(0).as_string::<i32>();
        let contigs = StringArray::from_iter((0..c.len()).map(|i| if i == row { None } else { Some(c.value(i)) }));
        let schema = Schema::new(vec![
            Field::new("contig", DataType::Utf8, true),
            Field::new("pos_start", DataType::Int64, false),
            Field::new("pos_end", DataType::Int64, false),
        ]);
        RecordBatch::try_new(Arc::new(schema), vec![Arc::new(contigs), Arc::clone(batch.column(1)), Arc::clone(batch.column(2))]).unwrap()
    }

    #[test]
    fn inverted_df2_interval_cuts_as_before() {
        // As the previous algorithm and polars-bio: an inverted df2 interval is returned for a
        // wide probe and the cursor cuts at both of its bounds.
        let df1 = batch(&[("c", 0, 100)], None);
        assert_eq!(subtract(&df1, &[("c", 50, 40)], false).unwrap(), rows(&[("c", 0, 49), ("c", 41, 100)]));
    }

    fn subtract(df1: &RecordBatch, df2: &[(&str, i32, i32)], strict: bool) -> Result<Vec<(String, i64, i64)>> {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let out = subtract_batch(df1, &index(df2, strict), &cols, strict, &df1.schema())?;
        let (c, s, e) = (out.column(0).as_string::<i32>(), out.column(1).as_primitive::<Int64Type>(), out.column(2).as_primitive::<Int64Type>());
        let mut rows: Vec<_> = (0..out.num_rows()).map(|i| (c.value(i).to_string(), s.value(i), e.value(i))).collect();
        rows.sort();
        Ok(rows)
    }

    fn rows(r: &[(&str, i64, i64)]) -> Vec<(String, i64, i64)> {
        r.iter().map(|(c, s, e)| (c.to_string(), *s, *e)).collect()
    }

    #[test]
    fn touching_intervals_strict_vs_weak() {
        // df2 [10, 20) touches df1 [20, 30): no overlap half-open; one shared base 1-based.
        let df1 = batch(&[("chr1", 20, 30), ("chr1", 0, 10)], None);
        let df2 = [("chr1", 10, 20)];
        assert_eq!(subtract(&df1, &df2, true).unwrap(), rows(&[("chr1", 0, 10), ("chr1", 20, 30)]));
        assert_eq!(subtract(&df1, &df2, false).unwrap(), rows(&[("chr1", 0, 9), ("chr1", 21, 30)]));
    }

    #[test]
    fn empty_df2_interval_splits_df1() {
        let df1 = batch(&[("chr1", 0, 100)], None);
        assert_eq!(subtract(&df1, &[("chr1", 40, 40)], true).unwrap(), rows(&[("chr1", 0, 40), ("chr1", 40, 100)]));
        // At an end of df1 it splits nothing.
        assert_eq!(subtract(&df1, &[("chr1", 0, 0)], true).unwrap(), rows(&[("chr1", 0, 100)]));
    }

    #[test]
    fn overlapping_df2_intervals() {
        let df1 = batch(&[("chr1", 0, 100)], None);
        let df2 = [("chr1", 10, 50), ("chr1", 30, 60), ("chr1", 20, 25), ("chr1", 80, 90)];
        assert_eq!(subtract(&df1, &df2, true).unwrap(), rows(&[("chr1", 0, 10), ("chr1", 60, 80), ("chr1", 90, 100)]));
        // Covered entirely.
        assert_eq!(subtract(&df1, &[("chr1", 0, 100)], true).unwrap(), rows(&[]));
    }

    #[test]
    fn empty_df2() {
        let df1 = batch(&[("chr1", 5, 15), ("chr2", 1, 2)], None);
        assert_eq!(subtract(&df1, &[], true).unwrap(), rows(&[("chr1", 5, 15), ("chr2", 1, 2)]));
    }

    #[test]
    fn contig_only_in_df1() {
        let df1 = batch(&[("chrX", 5, 15), ("chr1", 5, 15)], None);
        assert_eq!(subtract(&df1, &[("chr1", 0, 10)], true).unwrap(), rows(&[("chr1", 10, 15), ("chrX", 5, 15)]));
    }

    #[test]
    fn extra_columns_follow_df1_row() {
        let df1 = batch(&[("chr1", 0, 100), ("chr1", 200, 300)], Some(&["a", "b"]));
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let out = subtract_batch(&df1, &index(&[("chr1", 40, 60), ("chr1", 250, 260)], true), &cols, true, &df1.schema()).unwrap();
        let names: Vec<&str> = (0..out.num_rows()).map(|i| out.column(3).as_string::<i32>().value(i)).collect();
        let starts: Vec<i64> = (0..out.num_rows()).map(|i| out.column(1).as_primitive::<Int64Type>().value(i)).collect();
        assert_eq!(names, vec!["a", "a", "b", "b"]);
        assert_eq!(starts, vec![0, 60, 200, 260]);
    }

    #[test]
    fn probe_coordinates_are_borrowed() {
        // As DataFusion reads the databio-8p Parquet files: contig Utf8View, start and end Int32.
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8View, false),
            Field::new("pos_start", DataType::Int32, false),
            Field::new("pos_end", DataType::Int32, false),
        ]));
        let rows = [("chr1", 0, 100), ("chr1", 200, 300), ("chr2", 5, 50)];
        let view = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from_iter_values(rows.iter().map(|r| r.0))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.1))),
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            ],
        )
        .unwrap();
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let (contigs, starts, ends) = probe_columns(&view, &cols).unwrap();
        assert!(matches!(contigs, ContigArray::Utf8View(_)));
        let values = |i: usize| view.column(i).as_primitive::<Int32Type>().values().as_ptr();
        assert!(matches!(starts, Cow::Borrowed(_)) && starts.as_ptr() == values(1));
        assert!(matches!(ends, Cow::Borrowed(_)) && ends.as_ptr() == values(2));
        // The same result as from Utf8 / Int64 columns.
        let wide = batch(&rows.map(|(c, s, e)| (c, i64::from(s), i64::from(e))), None);
        let df2 = [("chr1", 50, 250), ("chr2", 10, 20)];
        let out = subtract_batch(&view, &index(&df2, true), &cols, true, &wide.schema()).unwrap();
        let (c, s, e) = (out.column(0).as_string::<i32>(), out.column(1).as_primitive::<Int64Type>(), out.column(2).as_primitive::<Int64Type>());
        let mut got: Vec<_> = (0..out.num_rows()).map(|i| (c.value(i).to_string(), s.value(i), e.value(i))).collect();
        got.sort();
        assert_eq!(got, subtract(&wide, &df2, true).unwrap());
    }

    #[test]
    fn null_coordinate_is_an_error() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("contig", DataType::Utf8, false),
            Field::new("pos_start", DataType::Int64, true),
            Field::new("pos_end", DataType::Int64, false),
        ]));
        let df1 = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from_iter_values(["chr1"])),
                Arc::new(Int64Array::from(vec![None])),
                Arc::new(Int64Array::from(vec![10])),
            ],
        )
        .unwrap();
        let err = subtract(&df1, &[("chr1", 0, 10)], true).unwrap_err().to_string();
        assert!(err.contains("null"), "{err}");
    }

    #[test]
    fn coordinate_outside_i32_is_an_error() {
        let df1 = batch(&[("chr1", 0, i64::from(i32::MAX) + 1)], None);
        let err = subtract(&df1, &[("chr1", 0, 10)], true).unwrap_err().to_string();
        assert!(err.contains("overflows i32"), "{err}");
    }
}
