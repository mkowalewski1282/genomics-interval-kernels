//! Streaming subtract: df1 minus df2, batch by batch, over a COITree of df2 per chromosome.
//!
//! polars-bio's subtract (`subtract.rs` of datafusion-bio-function-ranges) collects both inputs
//! per chromosome and sweeps them sorted; that needs the whole df1 of a task in memory. Here df2 is
//! the index (built once, `indexed_probe.rs`) and df1 is streamed: for every df1 interval the
//! tree gives the df2 intervals overlapping it, sorted by start, and the uncovered fragments are
//! cut with the kernel's arithmetic (`subtract.rs`, the emit phase):
//!
//! - `strict` (0-based, half-open `[s, e)`): df2 `[rs, re)` overlaps `[ls, le)` when
//!   `rs < le && re > ls`; a fragment ends at `rs`, the cursor resumes at `re`;
//! - weak (1-based, closed): overlap when `rs <= le && re >= ls`; a fragment ends at `rs - 1`,
//!   the cursor resumes at `re + 1`.
//!
//! The trees store df2's raw bounds (`build_coitree_from_batches`) and are queried with the
//! bounds narrowed by one under `strict` (as `interval_tree.rs` does), so the hits are exactly
//! the overlapping intervals - including empty df2 intervals (`rs = re`), which split a df1
//! interval at `rs` as in polars-bio, and overlapping df2 intervals. The tree is on `i32`; a df1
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
use crate::index_file::SubtractIndex;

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
    let mut hits: Vec<(i64, i64)> = Vec::new();
    let mut cached: Option<(&str, Option<&coitrees::COITree<(), u32>>)> = None;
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
        let tree = match cached {
            Some((name, tree)) if name == contig => tree,
            _ => {
                let tree = index.trees.get(contig);
                cached = Some((contig, tree));
                tree
            }
        };
        hits.clear();
        if let Some(tree) = tree {
            // Narrowed under `strict`, so the end-inclusive tree query is the half-open overlap.
            let (qs, qe) = if strict { (qs + 1, qe - 1) } else { (qs, qe) };
            coitrees::IntervalTree::query(tree, qs, qe, |node| {
                let node = coitrees::GenericInterval::<()>::first(node) as i64..=coitrees::GenericInterval::<()>::last(node) as i64;
                hits.push((*node.start(), *node.end()));
            });
            hits.sort_unstable();
        }
        let mut cursor = ls;
        for &(rs, re) in &hits {
            if rs > cursor {
                rows.push(i as u32);
                out_starts.push(cursor);
                out_ends.push(if strict { rs } else { rs - 1 });
            }
            cursor = cursor.max(if strict { re } else { re + 1 });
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

    fn index(df2: &[(&str, i32, i32)]) -> SubtractIndex {
        let rows = RecordBatch::try_new(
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
        .unwrap();
        let trees = if df2.is_empty() {
            AHashMap::new()
        } else {
            build_coitree_from_batches(vec![rows], ("contig", "pos_start", "pos_end"), false).unwrap()
        };
        SubtractIndex { trees }
    }

    fn subtract(df1: &RecordBatch, df2: &[(&str, i32, i32)], strict: bool) -> Result<Vec<(String, i64, i64)>> {
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let out = subtract_batch(df1, &index(df2), &cols, strict, &df1.schema())?;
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
        let out = subtract_batch(&df1, &index(&[("chr1", 40, 60), ("chr1", 250, 260)]), &cols, true, &df1.schema()).unwrap();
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
        let out = subtract_batch(&view, &index(&df2), &cols, true, &wide.schema()).unwrap();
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
