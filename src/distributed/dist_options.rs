//! Query options: how the result is delivered and where the index comes from.
//!
//! The options are fixed by the client and travel with every query in its payload
//! (`DistQuery`), so the scheduler and all executors act on the same values. The index options
//! are read from the client's environment (`DistOptions::from_env`):
//!
//! | variable | values | default |
//! |---|---|---|
//! | `BIO_INDEX_MODE` | `shared`, `local` | `shared` |
//! | `BIO_OVERLAP_INDEX_SIDE` | `smaller`, `right` | `smaller` |
//! | `BIO_INDEX_DIR` | a directory shared by all cluster processes | `<cwd>/.bio_index` |
//!
//! The result mode is chosen by the caller (`bench_client --result-mode`), not by SQL: in
//! modes `count`, `checksum` and `stream` the provider's schema is `{rows, checksum}`, so
//! projection pruning cannot drop the result columns the sink needs. In mode `stream` the
//! options also carry the client's Flight endpoint and the token of the run
//! (`StreamEndpoint`), so every task of the last stage knows where to send its batches.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use datafusion::common::{DataFusionError, Result};

use crate::distributed::codec_io::*;
use crate::plan::IndexParams;
pub use crate::types::{IndexMode, OverlapSide, ResultMode};

pub const INDEX_MODE_ENV: &str = "BIO_INDEX_MODE";
pub const OVERLAP_INDEX_SIDE_ENV: &str = "BIO_OVERLAP_INDEX_SIDE";
pub const INDEX_DIR_ENV: &str = "BIO_INDEX_DIR";
/// `BIO_INDEX_DIR` unset or empty -> this subdirectory of the client's working directory (the
/// working directory of the cluster processes in the benchmark harness).
pub const DEFAULT_INDEX_SUBDIR: &str = ".bio_index";

/// What the client's receiver does with the streamed batches (`ReceiveMode`), the client's Flight
/// endpoint (`StreamEndpoint`) and its scheme: the types of the shared transport (`flight_stream`).
pub use crate::flight_stream::{ReceiveMode, StreamEndpoint, STREAM_URL_SCHEME};

/// The `--result-mode` values of `bench_client`: `full`, `count`, `checksum`, and
/// `stream-count` / `stream-checksum` (mode `stream` with the receiver's mode), and `parquet`.
pub fn result_mode_from_cli(s: &str) -> Option<(ResultMode, Option<ReceiveMode>)> {
    Some(match s {
        "full" => (ResultMode::Full, None),
        "count" => (ResultMode::Count, None),
        "checksum" => (ResultMode::Checksum, None),
        "stream-count" => (ResultMode::Stream, Some(ReceiveMode::Count)),
        "stream-checksum" => (ResultMode::Stream, Some(ReceiveMode::Checksum)),
        "parquet" => (ResultMode::Parquet, None),
        _ => return None,
    })
}

/// The tags of the option enums in the encoded query options.
pub trait OptionTag: Sized {
    fn from_tag(tag: u8) -> Result<Self>;
}

impl OptionTag for ResultMode {
    fn from_tag(tag: u8) -> Result<Self> {
        [ResultMode::Full, ResultMode::Count, ResultMode::Checksum, ResultMode::Stream, ResultMode::Parquet]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("result mode", tag))
    }
}

impl OptionTag for IndexMode {
    fn from_tag(tag: u8) -> Result<Self> {
        [IndexMode::Shared, IndexMode::Local, IndexMode::Broadcast]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("index mode", tag))
    }
}

impl OptionTag for OverlapSide {
    fn from_tag(tag: u8) -> Result<Self> {
        [OverlapSide::Smaller, OverlapSide::Right]
            .get(tag as usize)
            .copied()
            .ok_or_else(|| bad_tag("overlap index side", tag))
    }
}

fn bad_tag(what: &str, tag: u8) -> DataFusionError {
    DataFusionError::Internal(format!("query options: invalid {what} tag {tag}"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistOptions {
    /// Unique per query: the name of the index directory and the key of the per-process index
    /// registry. Set by `DistTableFunction::call` for every query (0 until then).
    pub query_id: u128,
    pub result_mode: ResultMode,
    pub index_mode: IndexMode,
    pub overlap_side: OverlapSide,
    pub index_dir: PathBuf,
    /// Mode `stream` only: where the last stage sends the result.
    pub stream_endpoint: Option<StreamEndpoint>,
    /// Mode `parquet` only: the directory every task of the last stage writes its file into
    /// (absolute: the executors run in other working directories).
    pub parquet_dir: Option<PathBuf>,
}

impl DistOptions {
    /// The index options from the environment, result mode `full`.
    pub fn from_env() -> std::result::Result<Self, String> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// As `from_env`, with the variables read through `var` (tests).
    pub fn from_lookup(var: impl Fn(&str) -> Option<String>) -> std::result::Result<Self, String> {
        let value = |key: &str| var(key).filter(|v| !v.is_empty());
        let index_mode = match value(INDEX_MODE_ENV).as_deref() {
            None | Some("shared") => IndexMode::Shared,
            Some("local") => IndexMode::Local,
            Some("broadcast") => IndexMode::Broadcast,
            Some(other) => {
                return Err(format!("{INDEX_MODE_ENV}: expected shared, local or broadcast, got {other:?}"));
            }
        };
        let overlap_side = match value(OVERLAP_INDEX_SIDE_ENV).as_deref() {
            None | Some("smaller") => OverlapSide::Smaller,
            Some("right") => OverlapSide::Right,
            Some(other) => {
                return Err(format!(
                    "{OVERLAP_INDEX_SIDE_ENV}: expected smaller or right, got {other:?}"
                ));
            }
        };
        // Absolute: the executors and the client's cleanup run in other working directories.
        let cwd = || std::env::current_dir().map_err(|e| format!("{INDEX_DIR_ENV}: no working directory: {e}"));
        let index_dir = match value(INDEX_DIR_ENV) {
            Some(dir) if PathBuf::from(&dir).is_absolute() => PathBuf::from(dir),
            Some(dir) => cwd()?.join(dir),
            None => cwd()?.join(DEFAULT_INDEX_SUBDIR),
        };
        Ok(Self {
            query_id: 0,
            result_mode: ResultMode::Full,
            index_mode,
            overlap_side,
            index_dir,
            stream_endpoint: None,
            parquet_dir: None,
        })
    }

    /// The index of the query, as the shared planning takes it.
    pub fn index_params(&self) -> IndexParams {
        IndexParams {
            query_id: self.query_id,
            index_mode: self.index_mode,
            index_dir: self.index_dir.clone(),
            overlap_side: self.overlap_side,
        }
    }

    pub fn with_result_mode(mut self, result_mode: ResultMode) -> Self {
        self.result_mode = result_mode;
        self
    }

    pub fn with_query_id(mut self, query_id: u128) -> Self {
        self.query_id = query_id;
        self
    }

    pub fn with_stream_endpoint(mut self, endpoint: StreamEndpoint) -> Self {
        self.stream_endpoint = Some(endpoint);
        self
    }

    pub fn with_parquet_dir(mut self, dir: PathBuf) -> Self {
        self.parquet_dir = Some(dir);
        self
    }

    /// Mode `stream` needs a `grpc://` endpoint, and only mode `stream` may carry one; mode
    /// `parquet` needs an absolute directory, and only mode `parquet` may carry one.
    pub fn validate(&self) -> Result<()> {
        match (self.result_mode, &self.parquet_dir) {
            (ResultMode::Parquet, None) => {
                return Err(DataFusionError::Plan("result mode parquet needs the parquet directory".into()));
            }
            (ResultMode::Parquet, Some(dir)) if !dir.is_absolute() => {
                return Err(DataFusionError::Plan(format!(
                    "parquet directory: expected an absolute path, got {}",
                    dir.display()
                )));
            }
            (ResultMode::Parquet, Some(_)) | (_, None) => {}
            (mode, Some(_)) => {
                return Err(DataFusionError::Plan(format!(
                    "a parquet directory is only used in result mode parquet, not {}",
                    mode.as_str()
                )));
            }
        }
        match (self.result_mode, &self.stream_endpoint) {
            (ResultMode::Stream, None) => Err(DataFusionError::Plan(
                "result mode stream needs the client's stream endpoint".into(),
            )),
            (ResultMode::Stream, Some(e)) if !e.url.starts_with(STREAM_URL_SCHEME) => {
                Err(DataFusionError::Plan(format!(
                    "stream endpoint: expected {STREAM_URL_SCHEME}<host>:<port>, got {:?}",
                    e.url
                )))
            }
            (ResultMode::Stream, Some(_)) | (_, None) => Ok(()),
            (mode, Some(_)) => Err(DataFusionError::Plan(format!(
                "a stream endpoint is only used in result mode stream, not {}",
                mode.as_str()
            ))),
        }
    }

    pub fn encode(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.query_id.to_le_bytes());
        write_u8(buf, self.result_mode as u8);
        write_u8(buf, self.index_mode as u8);
        write_u8(buf, self.overlap_side as u8);
        write_str(buf, &self.index_dir.to_string_lossy());
        write_bool(buf, self.stream_endpoint.is_some());
        if let Some(endpoint) = &self.stream_endpoint {
            write_str(buf, &endpoint.url);
            write_u64(buf, endpoint.token);
        }
        write_bool(buf, self.parquet_dir.is_some());
        if let Some(dir) = &self.parquet_dir {
            write_str(buf, &dir.to_string_lossy());
        }
    }

    pub fn decode(buf: &[u8], pos: &mut usize) -> Result<Self> {
        let id = buf
            .get(*pos..*pos + 16)
            .ok_or_else(|| DataFusionError::Internal("query options: truncated buffer".into()))?;
        *pos += 16;
        Ok(Self {
            query_id: u128::from_le_bytes(id.try_into().unwrap()),
            result_mode: ResultMode::from_tag(read_u8(buf, pos)?)?,
            index_mode: IndexMode::from_tag(read_u8(buf, pos)?)?,
            overlap_side: OverlapSide::from_tag(read_u8(buf, pos)?)?,
            index_dir: PathBuf::from(read_str(buf, pos)?),
            stream_endpoint: if read_bool(buf, pos)? {
                Some(StreamEndpoint { url: read_str(buf, pos)?, token: read_u64(buf, pos)? })
            } else {
                None
            },
            parquet_dir: if read_bool(buf, pos)? { Some(PathBuf::from(read_str(buf, pos)?)) } else { None },
        })
    }
}

/// A fresh query identifier: time in nanoseconds, the process id and a process-wide counter,
/// in separate bit ranges, so two queries of one client or of two clients started in the same
/// nanosecond still differ.
pub fn fresh_query_id() -> u128 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let pid = u128::from(std::process::id());
    let n = u128::from(COUNTER.fetch_add(1, Ordering::Relaxed));
    (nanos & ((1 << 64) - 1)) ^ (pid << 64) ^ (n << 96)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let vars: HashMap<String, String> =
            vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |key| vars.get(key).cloned()
    }

    #[test]
    fn options_from_env_rejects_unknown_values() {
        let err = DistOptions::from_lookup(lookup(&[(INDEX_MODE_ENV, "global")])).unwrap_err();
        assert!(err.contains(INDEX_MODE_ENV) && err.contains("global"), "{err}");
        let err = DistOptions::from_lookup(lookup(&[(OVERLAP_INDEX_SIDE_ENV, "left")])).unwrap_err();
        assert!(err.contains(OVERLAP_INDEX_SIDE_ENV) && err.contains("left"), "{err}");
    }

    #[test]
    fn options_from_env_defaults_and_values() {
        let defaults = DistOptions::from_lookup(lookup(&[(INDEX_DIR_ENV, "")])).unwrap();
        assert_eq!(defaults.result_mode, ResultMode::Full);
        assert_eq!(defaults.index_mode, IndexMode::Shared);
        assert_eq!(defaults.overlap_side, OverlapSide::Smaller);
        assert_eq!(
            defaults.index_dir,
            std::env::current_dir().unwrap().join(DEFAULT_INDEX_SUBDIR)
        );
        let set = DistOptions::from_lookup(lookup(&[
            (INDEX_MODE_ENV, "local"),
            (OVERLAP_INDEX_SIDE_ENV, "right"),
            (INDEX_DIR_ENV, "/tmp/idx"),
        ]))
        .unwrap();
        assert_eq!(set.index_mode, IndexMode::Local);
        assert_eq!(set.overlap_side, OverlapSide::Right);
        assert_eq!(set.index_dir, std::path::PathBuf::from("/tmp/idx"));
        let broadcast = DistOptions::from_lookup(lookup(&[(INDEX_MODE_ENV, "broadcast")])).unwrap();
        assert_eq!(broadcast.index_mode, IndexMode::Broadcast);
    }

    /// The tags are written into plans: the older modes keep theirs.
    #[test]
    fn index_mode_tags() {
        for (tag, mode) in [IndexMode::Shared, IndexMode::Local, IndexMode::Broadcast].into_iter().enumerate() {
            assert_eq!(mode as usize, tag);
            assert_eq!(IndexMode::from_tag(tag as u8).unwrap(), mode);
        }
        assert!(IndexMode::from_tag(3).is_err());
    }

    #[test]
    fn relative_index_dir_is_made_absolute() {
        // The executors and the client's cleanup resolve the path in other working directories.
        let options = DistOptions::from_lookup(lookup(&[(INDEX_DIR_ENV, "rel/idx")])).unwrap();
        assert_eq!(options.index_dir, std::env::current_dir().unwrap().join("rel/idx"));
    }

    #[test]
    fn cli_result_modes() {
        assert_eq!(result_mode_from_cli("full"), Some((ResultMode::Full, None)));
        assert_eq!(result_mode_from_cli("count"), Some((ResultMode::Count, None)));
        assert_eq!(result_mode_from_cli("checksum"), Some((ResultMode::Checksum, None)));
        assert_eq!(
            result_mode_from_cli("stream-count"),
            Some((ResultMode::Stream, Some(ReceiveMode::Count)))
        );
        assert_eq!(
            result_mode_from_cli("stream-checksum"),
            Some((ResultMode::Stream, Some(ReceiveMode::Checksum)))
        );
        assert_eq!(result_mode_from_cli("parquet"), Some((ResultMode::Parquet, None)));
        assert_eq!(result_mode_from_cli("stream"), None);
        assert_eq!(result_mode_from_cli("rows"), None);
    }

    #[test]
    fn stream_mode_and_endpoint_round_trip() {
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Stream)
            .with_stream_endpoint(StreamEndpoint { url: "grpc://127.0.0.1:4000".into(), token: 0xfeed });
        let mut buf = Vec::new();
        o.encode(&mut buf);
        assert_eq!(DistOptions::decode(&buf, &mut 0).unwrap(), o);
        assert!(o.validate().is_ok());
    }

    #[test]
    fn options_without_endpoint_round_trip() {
        let o = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Checksum);
        let mut buf = Vec::new();
        o.encode(&mut buf);
        let mut pos = 0;
        assert_eq!(DistOptions::decode(&buf, &mut pos).unwrap(), o);
        assert_eq!(pos, buf.len());
        assert!(o.validate().is_ok());
    }

    #[test]
    fn parquet_mode_and_dir_round_trip() {
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Parquet)
            .with_parquet_dir(PathBuf::from("/tmp/bench output/run"));
        let mut buf = Vec::new();
        o.encode(&mut buf);
        let mut pos = 0;
        assert_eq!(DistOptions::decode(&buf, &mut pos).unwrap(), o);
        assert_eq!(pos, buf.len());
        assert!(o.validate().is_ok());
    }

    #[test]
    fn parquet_mode_without_dir_is_a_plan_error() {
        let o = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Parquet);
        let err = o.validate().unwrap_err();
        assert!(matches!(err, DataFusionError::Plan(_)), "{err}");
        assert!(err.to_string().contains("parquet directory"), "{err}");
    }

    #[test]
    fn relative_parquet_dir_is_a_plan_error() {
        // Every executor resolves the path in its own working directory.
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Parquet)
            .with_parquet_dir(PathBuf::from("out/run"));
        let err = o.validate().unwrap_err();
        assert!(err.to_string().contains("absolute"), "{err}");
    }

    #[test]
    fn parquet_dir_outside_parquet_mode_is_a_plan_error() {
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Count)
            .with_parquet_dir(PathBuf::from("/tmp/out"));
        let err = o.validate().unwrap_err();
        assert!(err.to_string().contains("only used in result mode parquet"), "{err}");
    }

    #[test]
    fn stream_mode_without_endpoint_is_a_plan_error() {
        let o = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Stream);
        let err = o.validate().unwrap_err();
        assert!(matches!(err, DataFusionError::Plan(_)), "{err}");
        assert!(err.to_string().contains("stream"), "{err}");
    }

    #[test]
    fn stream_endpoint_must_be_a_grpc_url() {
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Stream)
            .with_stream_endpoint(StreamEndpoint { url: "http://127.0.0.1:4000".into(), token: 1 });
        let err = o.validate().unwrap_err();
        assert!(matches!(err, DataFusionError::Plan(_)), "{err}");
        assert!(err.to_string().contains("grpc://"), "{err}");
    }

    #[test]
    fn stream_endpoint_outside_stream_mode_is_a_plan_error() {
        let o = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Count)
            .with_stream_endpoint(StreamEndpoint { url: "grpc://127.0.0.1:4000".into(), token: 1 });
        assert!(matches!(o.validate().unwrap_err(), DataFusionError::Plan(_)));
    }

    #[test]
    fn returns_summary_covers_mode_a_and_stream() {
        assert!(!ResultMode::Full.returns_summary());
        assert!(ResultMode::Count.returns_summary() && ResultMode::Checksum.returns_summary());
        assert!(ResultMode::Stream.returns_summary());
        assert!(!ResultMode::Stream.is_mode_a());
        assert_eq!(ResultMode::Stream.as_str(), "stream");
        assert_eq!(ResultMode::from_tag(ResultMode::Stream as u8).unwrap(), ResultMode::Stream);
    }

    #[test]
    fn fresh_query_ids_differ() {
        let ids: std::collections::HashSet<u128> = (0..1000).map(|_| fresh_query_id()).collect();
        assert_eq!(ids.len(), 1000);
    }
}
