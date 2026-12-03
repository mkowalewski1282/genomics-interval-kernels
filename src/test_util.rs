//! Helpers shared by the unit tests.

use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};

/// A deterministic pseudo-random sequence (LCG) in `0..bound`.
pub fn next(state: &mut u64, bound: u64) -> u64 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*state >> 33) % bound
}

pub fn interval_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("contig", DataType::Utf8, false),
        Field::new("pos_start", DataType::Int32, false),
        Field::new("pos_end", DataType::Int32, false),
    ]))
}

/// `n` random half-open intervals on three chromosomes (and chrA only here when `seed` is odd).
pub fn interval_batch(n: usize, seed: u64) -> RecordBatch {
    let mut state = seed;
    let contigs = ["chr1", "chr2", "chr10", if seed % 2 == 1 { "chrA" } else { "chr1" }];
    let mut c = Vec::with_capacity(n);
    let (mut s, mut e) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        c.push(contigs[next(&mut state, 4) as usize]);
        let start = next(&mut state, 50_000) as i32;
        s.push(start);
        e.push(start + 1 + next(&mut state, 400) as i32);
    }
    RecordBatch::try_new(
        interval_schema(),
        vec![
            Arc::new(StringArray::from(c)),
            Arc::new(Int32Array::from(s)),
            Arc::new(Int32Array::from(e)),
        ],
    )
    .unwrap()
}

/// A directory of four Parquet files with `rows` random intervals in all (`interval_batch`).
pub fn parquet_dir(dir: &std::path::Path, rows: usize, seed: u64) -> String {
    std::fs::create_dir_all(dir).unwrap();
    for part in 0..4u64 {
        let batch = interval_batch(rows / 4, seed + part);
        let file = std::fs::File::create(dir.join(format!("part-{part:05}.parquet"))).unwrap();
        let mut writer = datafusion::parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    dir.to_string_lossy().into_owned()
}
