//! The common parts of the benchmark clients of the engines: the report of a run and its JSON
//! line (the protocol of the benchmark harness), the summary rows of the result modes that leave
//! the result on the workers, and the small helpers of a measured run.

use std::fs::File;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use datafusion::arrow::array::{Array, StringArray, UInt64Array};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::prelude::{ParquetReadOptions, SessionContext};
use futures::StreamExt;

use crate::checksum::Checksum;
use crate::distributed::cli::{Flags, optional, required};
use crate::distributed::scenario::Scenario;
use crate::types::{DistOp, ResultMode};

/// The interval columns when `--cols` is not given (the databio-8p datasets).
pub const DEFAULT_COLS: &str = "contig,pos_start,pos_end";

/// What a benchmark client reports about one run.
pub struct Report {
    pub rows: u64,
    /// `None` in result modes `count`, `parquet` and `stream-count`, and with an external receiver.
    pub checksum: Option<String>,
    /// The `--result-mode` value.
    pub result_mode: &'static str,
    pub t_total_s: f64,
    pub first_batch_s: f64,
    /// Mode stream with the built-in receiver: the last received batch.
    pub last_batch_s: Option<f64>,
    pub checksum_s: f64,
    pub target_partitions: usize,
    pub peak_rss_bytes: u64,
    /// Mode stream only.
    pub stream: Option<StreamReport>,
    /// Mode parquet only: the time of `sync` after the clock (the written files reaching the disk).
    pub sync_s: Option<f64>,
}

pub struct StreamReport {
    /// `rust` (the built-in receiver) or `external`.
    pub receiver: &'static str,
    pub t_submit_unix: f64,
    pub t_done_unix: f64,
    /// The sum of the rows the tasks of the last stage report.
    pub stream_rows: u64,
}

impl Report {
    /// The report of a run whose result stayed with the tasks (`count`, `checksum`, `parquet`):
    /// `total` is the time of the last summary row.
    pub fn of_summary(
        op: DistOp,
        mode: ResultMode,
        totals: &SummaryTotals,
        total: Duration,
        target_partitions: usize,
        peak_rss_bytes: u64,
    ) -> Self {
        Self {
            rows: totals.rows,
            checksum: (mode == ResultMode::Checksum)
                .then(|| Checksum::from_parts(op, totals.rows, totals.checksum_sum).hex()),
            result_mode: mode.as_str(),
            t_total_s: total.as_secs_f64(),
            first_batch_s: totals.first_row.unwrap_or(total).as_secs_f64(),
            last_batch_s: None,
            checksum_s: 0.0,
            target_partitions,
            peak_rss_bytes,
            stream: None,
            sync_s: None,
        }
    }

    /// The JSON line a client prints on stdout: the protocol of the benchmark harness.
    pub fn to_json(&self) -> String {
        let checksum = self.checksum.as_ref().map_or("null".to_string(), |c| format!("\"{c}\""));
        let stream = self.stream.as_ref().map_or(String::new(), |s| {
            format!(
                ", \"receiver\": \"{}\", \"t_submit_unix\": {:.6}, \
                 \"t_done_unix\": {:.6}, \"stream_rows\": {}",
                s.receiver, s.t_submit_unix, s.t_done_unix, s.stream_rows
            )
        });
        let last_batch = self.last_batch_s.map_or(String::new(), |s| format!(", \"last_batch_s\": {s:.6}"));
        let sync = self.sync_s.map_or(String::new(), |s| format!(", \"sync_s\": {s:.6}"));
        format!(
            "{{\"rows\": {}, \"checksum\": {}, \"t_total_s\": {:.6}, \
             \"phases\": {{\"first_batch_s\": {:.6}{}}}, \
             \"extra\": {{\"target_partitions\": {}, \"checksum_s\": {:.9}, \
             \"result_mode\": \"{}\"{}{}}}, \
             \"peak_rss_bytes\": {}}}",
            self.rows, checksum, self.t_total_s, self.first_batch_s, last_batch, self.target_partitions,
            self.checksum_s, self.result_mode, stream, sync, self.peak_rss_bytes
        )
    }
}

/// The summary rows `{rows, checksum}` of a query, added up.
#[derive(Debug, Clone, Copy)]
pub struct SummaryTotals {
    pub rows: u64,
    /// The sum of the partial checksums (null ones skipped).
    pub checksum_sum: u64,
    /// The time of the first summary row since the start of the clock.
    pub first_row: Option<Duration>,
    /// The number of summary rows: one per partition of the last stage.
    pub summary_rows: usize,
}

/// Adds up the summary rows of the partitions of the last stage (result mode A and the modes
/// `stream` and `parquet`); `t0` is the start of the clock.
pub async fn add_up_summary_rows(mut stream: SendableRecordBatchStream, t0: Instant) -> Result<SummaryTotals> {
    let mut totals = SummaryTotals { rows: 0, checksum_sum: 0, first_row: None, summary_rows: 0 };
    while let Some(batch) = stream.next().await {
        let batch = batch?;
        totals.first_row.get_or_insert_with(|| t0.elapsed());
        let column = |i: usize| {
            batch.column(i).as_any().downcast_ref::<UInt64Array>().cloned().ok_or_else(|| {
                DataFusionError::Internal("summary rows: expected UInt64 rows and checksum".into())
            })
        };
        let (part_rows, part_sums) = (column(0)?, column(1)?);
        for i in 0..batch.num_rows() {
            totals.rows += part_rows.value(i);
            if !part_sums.is_null(i) {
                totals.checksum_sum = totals.checksum_sum.wrapping_add(part_sums.value(i));
            }
        }
        totals.summary_rows += batch.num_rows();
    }
    Ok(totals)
}

/// Result mode `full`: holds the whole result until the clock stops at its last batch, then
/// computes the checksum and, with `output`, writes the result to that Parquet file.
pub async fn collect_result(
    mut stream: SendableRecordBatchStream,
    t0: Instant,
    op: DistOp,
    target_partitions: usize,
    output: Option<&str>,
) -> Result<Report> {
    let schema = stream.schema();
    let mut batches = Vec::new();
    let mut first_batch: Option<Duration> = None;
    while let Some(batch) = stream.next().await {
        batches.push(batch?);
        first_batch.get_or_insert_with(|| t0.elapsed());
    }
    let total = t0.elapsed();
    let t = Instant::now();
    let mut checksum = Checksum::new(op);
    for batch in &batches {
        checksum.update(batch)?;
    }
    let checksum_s = t.elapsed().as_secs_f64();
    if let Some(path) = output {
        let mut writer = ArrowWriter::try_new(File::create(path)?, schema, None)?;
        for batch in &batches {
            writer.write(batch)?;
        }
        writer.close()?;
    }
    Ok(Report {
        rows: checksum.rows(),
        checksum: Some(checksum.hex()),
        result_mode: ResultMode::Full.as_str(),
        t_total_s: total.as_secs_f64(),
        first_batch_s: first_batch.unwrap_or(total).as_secs_f64(),
        last_batch_s: None,
        checksum_s,
        target_partitions,
        peak_rss_bytes: peak_rss_bytes()?,
        stream: None,
        sync_s: None,
    })
}

/// The checksum of a Parquet file in the normalized schema, without an engine.
pub async fn checksum_file(op: DistOp, file: &str) -> Result<Checksum> {
    let ctx = SessionContext::new();
    let mut stream = ctx.read_parquet(file, ParquetReadOptions::default()).await?.execute_stream().await?;
    let mut checksum = Checksum::new(op);
    while let Some(batch) = stream.next().await {
        checksum.update(&batch?)?;
    }
    Ok(checksum)
}

/// Resets this process's peak-memory counter (VmHWM := current RSS).
pub fn reset_peak_rss() -> std::io::Result<()> {
    std::fs::write("/proc/self/clear_refs", "5")
}

/// The peak RSS (VmHWM) of this process in bytes.
pub fn peak_rss_bytes() -> std::io::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().strip_suffix(" kB"))
        .and_then(|kb| kb.trim().parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .ok_or_else(|| std::io::Error::other("no VmHWM in /proc/self/status"))
}

/// `sync` after a run of mode `parquet`: the written files reach the disk. Returns its time in
/// seconds.
pub fn sync_files() -> Result<f64> {
    let t = Instant::now();
    let status = std::process::Command::new("sync").status()?;
    if !status.success() {
        return Err(DataFusionError::Execution(format!("sync after the run failed: {status}")));
    }
    Ok(t.elapsed().as_secs_f64())
}

/// `--parquet-dir DIR`: required by `--result-mode parquet` and refused by the other modes; an
/// existing, empty directory (the tasks refuse to overwrite a file, and a file left by another
/// run would be counted with this one's), made absolute for the workers.
pub fn parquet_dir(flags: &Flags, result_mode: ResultMode) -> std::result::Result<Option<PathBuf>, String> {
    let dir = optional::<String>(flags, "--parquet-dir")?;
    match (result_mode, dir) {
        (ResultMode::Parquet, None) => Err("--result-mode parquet needs --parquet-dir DIR".to_string()),
        (ResultMode::Parquet, Some(dir)) => {
            let path = std::path::absolute(&dir).map_err(|e| format!("--parquet-dir {dir}: {e}"))?;
            let mut entries = std::fs::read_dir(&path)
                .map_err(|e| format!("--parquet-dir {}: not a readable directory: {e}", path.display()))?;
            if entries.next().is_some() {
                return Err(format!("--parquet-dir {}: not empty", path.display()));
            }
            Ok(Some(path))
        }
        (_, None) => Ok(None),
        (mode, Some(_)) => Err(format!("--parquet-dir needs --result-mode parquet, not {}", mode.as_str())),
    }
}

/// The scenario of `--left`, `--right` and `--cols` (default: `DEFAULT_COLS`), checked.
pub fn scenario_from_flags(op: DistOp, flags: &Flags) -> std::result::Result<Scenario, String> {
    let cols_raw: String = optional(flags, "--cols")?.unwrap_or_else(|| DEFAULT_COLS.to_string());
    let cols: [String; 3] = cols_raw
        .split(',')
        .map(str::to_string)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| format!("--cols: expected three comma-separated names, got: {cols_raw}"))?;
    if cols.iter().any(String::is_empty) {
        return Err(format!("--cols: empty column name in {cols_raw}"));
    }
    let scenario =
        Scenario { op, left: required(flags, "--left")?, right: optional(flags, "--right")?, cols };
    scenario.validate()?;
    Ok(scenario)
}

/// The raw text of an EXPLAIN result (string columns), without the ASCII frame of
/// `pretty_format_batches`, which would destroy the structure of a multi-line plan.
pub fn explain_text(batches: &[RecordBatch]) -> String {
    let mut out = String::new();
    for column in batches.iter().flat_map(|batch| batch.columns()) {
        if let Some(lines) = column.as_any().downcast_ref::<StringArray>() {
            for line in lines.iter().flatten() {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    out
}

/// Where the kernels of an engine's build come from: `git:<rev>` (the commit pinned in its
/// Cargo.lock, compiled from cargo's checkout of it) or `path:<dir>` (a local copy, e.g. through
/// `cargo --config` with a `[patch]`; the benchmark harness rejects such builds). `lock_source`
/// is the `source` of this package in the engine's Cargo.lock (its build script reads it), empty
/// for a path.
pub fn kernels_source(lock_source: &str) -> String {
    source_of(crate::SOURCE_DIR, lock_source)
}

fn source_of(dir: &str, lock_source: &str) -> String {
    let rev = lock_source.strip_prefix("git+").and_then(|url| url.rsplit_once('#')).map(|(_, rev)| rev);
    match rev {
        Some(rev) if dir.contains("/git/checkouts/") => format!("git:{rev}"),
        _ => format!("path:{dir}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

    use crate::distributed::cli::parse_flags;
    use crate::result_sink::result_mode_schema;

    fn summary_batch(rows: &[u64], checksums: &[Option<u64>]) -> RecordBatch {
        RecordBatch::try_new(
            result_mode_schema(),
            vec![Arc::new(UInt64Array::from(rows.to_vec())), Arc::new(UInt64Array::from(checksums.to_vec()))],
        )
        .unwrap()
    }

    fn stream(batches: Vec<Result<RecordBatch, DataFusionError>>) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(result_mode_schema(), futures::stream::iter(batches)))
    }

    #[tokio::test]
    async fn summary_rows_are_added_up_and_counted() {
        let batches =
            vec![Ok(summary_batch(&[5, 0], &[Some(1), None])), Ok(summary_batch(&[7], &[Some(2)]))];
        let totals = add_up_summary_rows(stream(batches), Instant::now()).await.unwrap();
        assert_eq!((totals.rows, totals.checksum_sum, totals.summary_rows), (12, 3, 3));
        assert!(totals.first_row.is_some());
        // No rows at all: nothing to add up, and the caller sees that no task reported.
        let none = add_up_summary_rows(stream(vec![]), Instant::now()).await.unwrap();
        assert_eq!((none.rows, none.summary_rows, none.first_row), (0, 0, None));
    }

    #[tokio::test]
    async fn an_error_among_the_summary_rows_is_an_error() {
        let batches =
            vec![Ok(summary_batch(&[5], &[None])), Err(DataFusionError::Execution("a task failed".into()))];
        let err = add_up_summary_rows(stream(batches), Instant::now()).await.unwrap_err();
        assert!(err.to_string().contains("a task failed"), "{err}");
    }

    fn report(result_mode: &'static str) -> Report {
        Report {
            rows: 12,
            checksum: None,
            result_mode,
            t_total_s: 1.5,
            first_batch_s: 1.25,
            last_batch_s: None,
            checksum_s: 0.0,
            target_partitions: 4,
            peak_rss_bytes: 1000,
            stream: None,
            sync_s: None,
        }
    }

    #[test]
    fn report_json_is_the_runner_protocol() {
        assert_eq!(
            report("count").to_json(),
            "{\"rows\": 12, \"checksum\": null, \"t_total_s\": 1.500000, \
             \"phases\": {\"first_batch_s\": 1.250000}, \
             \"extra\": {\"target_partitions\": 4, \"checksum_s\": 0.000000000, \"result_mode\": \"count\"}, \
             \"peak_rss_bytes\": 1000}"
        );
        let full = Report { checksum: Some("0x00ff".into()), checksum_s: 0.25, ..report("full") };
        assert_eq!(
            full.to_json(),
            "{\"rows\": 12, \"checksum\": \"0x00ff\", \"t_total_s\": 1.500000, \
             \"phases\": {\"first_batch_s\": 1.250000}, \
             \"extra\": {\"target_partitions\": 4, \"checksum_s\": 0.250000000, \"result_mode\": \"full\"}, \
             \"peak_rss_bytes\": 1000}"
        );
        let parquet = Report { sync_s: Some(0.5), ..report("parquet") };
        assert_eq!(
            parquet.to_json(),
            "{\"rows\": 12, \"checksum\": null, \"t_total_s\": 1.500000, \
             \"phases\": {\"first_batch_s\": 1.250000}, \
             \"extra\": {\"target_partitions\": 4, \"checksum_s\": 0.000000000, \"result_mode\": \"parquet\", \
             \"sync_s\": 0.500000}, \"peak_rss_bytes\": 1000}"
        );
        let stream = Report {
            last_batch_s: Some(1.4),
            stream: Some(StreamReport {
                receiver: "rust",
                t_submit_unix: 10.0,
                t_done_unix: 11.5,
                stream_rows: 12,
            }),
            ..report("stream-count")
        };
        assert_eq!(
            stream.to_json(),
            "{\"rows\": 12, \"checksum\": null, \"t_total_s\": 1.500000, \
             \"phases\": {\"first_batch_s\": 1.250000, \"last_batch_s\": 1.400000}, \
             \"extra\": {\"target_partitions\": 4, \"checksum_s\": 0.000000000, \
             \"result_mode\": \"stream-count\", \"receiver\": \"rust\", \"t_submit_unix\": 10.000000, \
             \"t_done_unix\": 11.500000, \"stream_rows\": 12}, \"peak_rss_bytes\": 1000}"
        );
    }

    #[test]
    fn a_summary_report_has_a_checksum_only_in_mode_checksum() {
        let totals = SummaryTotals {
            rows: 12,
            checksum_sum: 3,
            first_row: Some(Duration::from_millis(500)),
            summary_rows: 3,
        };
        let of = |mode| Report::of_summary(DistOp::Overlap, mode, &totals, Duration::from_secs(1), 4, 1000);
        let checksum = of(ResultMode::Checksum);
        let expected = crate::checksum::Checksum::from_parts(DistOp::Overlap, 12, 3).hex();
        assert_eq!(checksum.checksum, Some(expected));
        assert_eq!((checksum.rows, checksum.result_mode), (12, "checksum"));
        assert_eq!((checksum.t_total_s, checksum.first_batch_s), (1.0, 0.5));
        for mode in [ResultMode::Count, ResultMode::Parquet] {
            assert_eq!((of(mode).checksum, of(mode).result_mode), (None, mode.as_str()));
        }
    }

    fn merge_result() -> (Arc<Schema>, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("chrom", DataType::Utf8, false),
            Field::new("start", DataType::Int32, false),
            Field::new("end", DataType::Int32, false),
            Field::new("n_intervals", DataType::Int32, false),
        ]));
        let ints = |v: [i32; 2]| Arc::new(Int32Array::from(v.to_vec()));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec!["chr1", "chr2"])), ints([1, 2]), ints([3, 4]), ints([1, 1])],
        )
        .unwrap();
        (schema, batch)
    }

    #[tokio::test]
    async fn a_collected_result_is_reported_and_written() {
        let (schema, batch) = merge_result();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&schema),
            futures::stream::iter([Ok(batch.clone()), Ok(batch)]),
        ));
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("out.parquet").to_string_lossy().into_owned();
        let report = collect_result(input, Instant::now(), DistOp::Merge, 4, Some(&file)).await.unwrap();
        assert_eq!((report.rows, report.result_mode, report.target_partitions), (4, "full", 4));
        // The checksum of the file is the checksum of the result.
        let of_file = checksum_file(DistOp::Merge, &file).await.unwrap();
        assert_eq!((of_file.rows(), Some(of_file.hex())), (4, report.checksum));
    }

    fn flags(args: &[&str]) -> Flags {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        parse_flags(&args, &["--left", "--right", "--cols", "--parquet-dir"], &[]).unwrap()
    }

    #[test]
    fn parquet_dir_must_be_an_existing_empty_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_string_lossy().into_owned();
        let given = flags(&["--parquet-dir", &path]);
        assert_eq!(parquet_dir(&given, ResultMode::Parquet).unwrap(), Some(dir.path().to_path_buf()));
        assert_eq!(parquet_dir(&flags(&[]), ResultMode::Count).unwrap(), None);
        let err = parquet_dir(&flags(&[]), ResultMode::Parquet).unwrap_err();
        assert!(err.contains("needs --parquet-dir"), "{err}");
        let err = parquet_dir(&given, ResultMode::Count).unwrap_err();
        assert!(err.contains("needs --result-mode parquet"), "{err}");
        std::fs::write(dir.path().join("old.parquet"), b"x").unwrap();
        let err = parquet_dir(&given, ResultMode::Parquet).unwrap_err();
        assert!(err.contains("not empty"), "{err}");
        let err = parquet_dir(&flags(&["--parquet-dir", "/no/such/dir"]), ResultMode::Parquet).unwrap_err();
        assert!(err.contains("/no/such/dir"), "{err}");
    }

    #[test]
    fn scenario_flags_are_checked() {
        let of = |op, args: &[&str]| scenario_from_flags(op, &flags(args));
        let scenario = of(DistOp::Overlap, &["--left", "a", "--right", "b"]).unwrap();
        assert_eq!(scenario.cols, ["contig", "pos_start", "pos_end"].map(String::from));
        let scenario = of(DistOp::Merge, &["--left", "a", "--cols", "c,s,e"]).unwrap();
        assert_eq!((scenario.cols, scenario.right), (["c", "s", "e"].map(String::from), None));
        for (op, args, message) in [
            (DistOp::Overlap, vec!["--right", "b"], "--left"),
            (DistOp::Overlap, vec!["--left", "a"], "requires --right"),
            (DistOp::Merge, vec!["--left", "a", "--right", "b"], "single table"),
            (DistOp::Merge, vec!["--left", "a", "--cols", "c,s"], "three comma-separated names"),
            (DistOp::Merge, vec!["--left", "a", "--cols", "c,,e"], "empty column name"),
        ] {
            let err = of(op, &args).unwrap_err();
            assert!(err.contains(message), "{args:?}: {err}");
        }
    }

    #[test]
    fn kernels_source_names_the_pinned_commit_or_the_local_copy() {
        // This crate is compiled here from its own directory, not from cargo's git checkout.
        let local = format!("path:{}", crate::SOURCE_DIR);
        assert_eq!(kernels_source("git+https://github.com/x/kernels?rev=abc#abcdef"), local);
        assert_eq!(kernels_source(""), local);
        let checkout = "/home/u/.cargo/git/checkouts/kernels-1/abc";
        assert_eq!(source_of(checkout, "git+https://github.com/x/kernels?rev=abc#abcdef"), "git:abcdef");
        assert_eq!(source_of(checkout, ""), format!("path:{checkout}"));
    }

    #[test]
    fn peak_memory_is_reset_and_read() {
        let block = vec![1u8; 64 << 20];
        assert!(peak_rss_bytes().unwrap() > block.len() as u64);
        drop(block);
        reset_peak_rss().unwrap();
        assert!(peak_rss_bytes().unwrap() > 0);
    }
}
