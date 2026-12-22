//! The bio session of the operations and their data sources.
//!
//! Every engine plans an operation in its own bio session (`bio_session`): the tables of the
//! operation are registered there (`register_source`) and the vendored providers plan the
//! kernels over them. The number of partitions is given explicitly by the engine.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use datafusion::common::{DataFusionError, Result};
use datafusion::config::ConfigOptions;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::{FileScanConfig, ParquetSource};
use datafusion::datasource::source::DataSourceExec;
use datafusion::object_store::local::LocalFileSystem;
use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
use datafusion::prelude::{CsvReadOptions, ParquetReadOptions, SessionConfig, SessionContext};
use datafusion_bio_function_ranges::{BioConfig, BioSessionExt};

use crate::types::TableRef;

/// The configuration of a bio session with `target_partitions` partitions.
///
/// `BioConfig::default()` is registered explicitly, even though `new_with_bio()` does not
/// require it, so that `interval_join_algorithm = Coitrees` and
/// `interval_join_low_memory = false` are written out rather than silently taken from the
/// defaults: the nodes that rebuild an interval join assume exactly these values
/// (`join_config.rs`).
pub fn bio_session_config(target_partitions: usize) -> SessionConfig {
    SessionConfig::from(ConfigOptions::new())
        .with_option_extension(BioConfig::default())
        .with_target_partitions(target_partitions)
}

/// A new bio session with `target_partitions` partitions.
pub fn bio_session(target_partitions: usize) -> Arc<SessionContext> {
    Arc::new(SessionContext::new_with_bio(bio_session_config(target_partitions)))
}

/// `config` with the Parquet string columns read as view types (`Utf8View`, DataFusion's
/// default) or as plain `Utf8` (`enabled = false`): the option
/// `datafusion.execution.parquet.schema_force_view_types`.
pub fn read_view_types(mut config: SessionConfig, enabled: bool) -> SessionConfig {
    config.options_mut().execution.parquet.schema_force_view_types = enabled;
    config
}

/// Registers a table's data source in a session. The format is recognized from the path: a
/// `*.parquet` file or a directory containing `*.parquet` files -> Parquet (the databio-8p
/// datasets), anything else -> CSV (the small test data). A path that does not exist is an
/// error naming it. A name that is already registered (the same table twice in one operation,
/// or a table the engine registered itself) is skipped.
pub async fn register_source(session: &SessionContext, t: &TableRef) -> Result<()> {
    if session.table_exist(t.name.as_str())? {
        return Ok(());
    }
    let path = Path::new(&t.path);
    if !path.exists() {
        return Err(DataFusionError::Plan(format!(
            "no data for table {}: {}",
            t.name, t.path
        )));
    }
    if is_parquet_source(path) {
        session
            .register_parquet(&t.name, &t.path, ParquetReadOptions::default())
            .await
    } else {
        session
            .register_csv(&t.name, &t.path, CsvReadOptions::new())
            .await
    }
}

/// Whether `register_source` reads `path` as Parquet: a `*.parquet` file or a directory with one.
pub fn is_parquet_source(path: &Path) -> bool {
    let is_parquet = |p: &Path| p.extension().is_some_and(|ext| ext == "parquet");
    if path.is_dir() {
        std::fs::read_dir(path)
            .map(|entries| entries.flatten().any(|entry| is_parquet(&entry.path())))
            .unwrap_or(false)
    } else {
        is_parquet(path)
    }
}

/// A file of an input and its row count (from the Parquet footer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRows {
    pub path: String,
    pub rows: u64,
}

/// Row counts of Parquet files, read from their footers only.
pub fn read_file_rows(paths: &[String]) -> Result<Vec<FileRows>> {
    paths
        .iter()
        .map(|path| {
            let file = File::open(path)
                .map_err(|e| DataFusionError::Execution(format!("{path}: {e}")))?;
            let reader = SerializedFileReader::new(file)?;
            let rows = reader.metadata().file_metadata().num_rows();
            Ok(FileRows { path: path.clone(), rows: rows as u64 })
        })
        .collect()
}

/// The scan DataFusion plans for `table` in a bio session with `target_partitions` partitions
/// (file listing, schema, reader options) and its files in path order, each once and whole.
pub async fn planned_scan(
    table: &TableRef,
    target_partitions: usize,
) -> Result<(FileScanConfig, Vec<PartitionedFile>)> {
    let session = SessionContext::new_with_config(bio_session_config(target_partitions));
    register_source(&session, table).await?;
    let provider = session.table_provider(table.name.as_str()).await?;
    let plan = provider.scan(&session.state(), None, &[], None).await?;
    let config = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        .ok_or_else(|| {
            DataFusionError::Internal(format!("planned_scan: {} is not a file scan", table.path))
        })?
        .clone();
    let mut files: Vec<PartitionedFile> =
        config.file_groups.iter().flat_map(|g| g.iter().cloned()).collect();
    files.sort_by(|a, b| a.object_meta.location.cmp(&b.object_meta.location));
    files.dedup_by(|a, b| a.object_meta.location == b.object_meta.location);
    for file in &mut files {
        file.range = None;
    }
    Ok((config, files))
}

/// Row counts of the Parquet files of a scan (footers only).
pub fn parquet_rows(files: &[PartitionedFile]) -> Result<Vec<FileRows>> {
    let local = LocalFileSystem::new();
    let paths = files
        .iter()
        .map(|f| {
            let path = local.path_to_filesystem(&f.object_meta.location)?;
            Ok(path.to_string_lossy().into_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    read_file_rows(&paths)
}

/// Rows of a Parquet table from its footers; `None` for another format (CSV).
pub async fn table_rows(table: &TableRef) -> Result<Option<u64>> {
    let (config, files) = planned_scan(table, 1).await?;
    if !config.file_source().is::<ParquetSource>() {
        return Ok(None);
    }
    Ok(Some(parquet_rows(&files)?.iter().map(|f| f.rows).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_types_can_be_switched_off() {
        let config = read_view_types(bio_session_config(2), false);
        assert!(!config.options().execution.parquet.schema_force_view_types);
        assert_eq!(config.target_partitions(), 2);
        let config = read_view_types(config, true);
        assert!(config.options().execution.parquet.schema_force_view_types);
    }

    #[tokio::test]
    async fn missing_source_is_an_error_naming_the_path() {
        let session = bio_session(1);
        let err = register_source(&session, &TableRef::new("t", "/no/such/dir"))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("/no/such/dir"), "{err}");
    }
}
