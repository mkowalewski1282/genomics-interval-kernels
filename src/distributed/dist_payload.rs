//! The logical payload: the complete set of parameters needed to RECREATE a range-operation
//! provider on the other side of the network.
//!
//! The key decision: we do not serialize the provider's state or the plan it will build -
//! only the constructor arguments. The receiver (scheduler/executor) builds its own bio
//! session, registers the same data files and constructs the provider from scratch. This is
//! exactly what a real executor in a separate process must do, since it has no access to the
//! client's memory.
//!
//! A single `enum DistPayload` instead of a separate type per operation - because
//! `SessionConfig` accepts exactly ONE `LogicalExtensionCodec`, so a per-operation
//! variant would mean a delegation chain with as many levels as there are
//! operations.
//!
//! The types themselves (`DistOp`, `DistPayload`, `TableRef`, `Cols`) are data of the shared
//! kernels (`crate::types`); their encoding lives here
//! (`DistOpCodec`, `PayloadCodec`).

use crate::distributed::codec_io::*;
use crate::distributed::dist_options::DistOptions;
use datafusion::common::Result;
pub use crate::types::{Cols, DistOp, DistPayload, TableRef};

/// The operation tag - encoded as a `u8` right after MAGIC, on both sides of the codec - and the
/// name of the operation's SQL table function.
pub trait DistOpCodec: Sized {
    fn tag(self) -> u8;
    fn from_tag(b: u8) -> Option<Self>;
    /// The name of the table function registered in SQL.
    fn udtf_name(self) -> &'static str;
}

impl DistOpCodec for DistOp {
    fn tag(self) -> u8 {
        self as u8
    }

    fn from_tag(b: u8) -> Option<Self> {
        Some(match b {
            0 => DistOp::Overlap,
            1 => DistOp::Merge,
            2 => DistOp::Subtract,
            3 => DistOp::Nearest,
            4 => DistOp::Coverage,
            _ => return None,
        })
    }

    fn udtf_name(self) -> &'static str {
        match self {
            DistOp::Overlap => "dist_overlap",
            DistOp::Merge => "dist_merge",
            DistOp::Subtract => "dist_subtract",
            DistOp::Nearest => "dist_nearest",
            DistOp::Coverage => "dist_coverage",
        }
    }
}

pub const DIST_LOGICAL_MAGIC: u32 = 0xD157_0004;
/// A query: `DistOptions` followed by an encoded `DistPayload`.
pub const DIST_QUERY_MAGIC: u32 = 0xD157_0005;

/// The binary encoding of an operation's parameters.
pub trait PayloadCodec {
    fn encode(&self) -> Vec<u8>;
    /// `None` means "this is not our payload" - the codec should then delegate onwards.
    fn decode(buf: &[u8]) -> Option<Self>
    where
        Self: Sized;
}

impl PayloadCodec for DistPayload {
    fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        write_magic(&mut buf, DIST_LOGICAL_MAGIC);
        write_u8(&mut buf, self.op().tag());
        match self {
            DistPayload::Overlap {
                left,
                right,
                cols,
                strict,
            } => {
                write_table(&mut buf, left);
                write_table(&mut buf, right);
                write_cols(&mut buf, &cols.as_tuple());
                write_bool(&mut buf, *strict);
            }
            DistPayload::Merge {
                table,
                cols,
                min_dist,
                strict,
            } => {
                write_table(&mut buf, table);
                write_cols(&mut buf, &cols.as_tuple());
                write_i64(&mut buf, *min_dist);
                write_bool(&mut buf, *strict);
            }
            DistPayload::Subtract {
                left,
                right,
                lcols,
                rcols,
                strict,
            } => {
                write_table(&mut buf, left);
                write_table(&mut buf, right);
                write_cols(&mut buf, &lcols.as_tuple());
                write_cols(&mut buf, &rcols.as_tuple());
                write_bool(&mut buf, *strict);
            }
            DistPayload::Nearest {
                left,
                right,
                lcols,
                rcols,
                strict,
                k,
                include_overlaps,
                compute_distance,
            } => {
                write_table(&mut buf, left);
                write_table(&mut buf, right);
                write_cols(&mut buf, &lcols.as_tuple());
                write_cols(&mut buf, &rcols.as_tuple());
                write_bool(&mut buf, *strict);
                write_u32(&mut buf, *k);
                write_bool(&mut buf, *include_overlaps);
                write_bool(&mut buf, *compute_distance);
            }
            DistPayload::Coverage {
                left,
                right,
                lcols,
                rcols,
                strict,
                coverage,
            } => {
                write_table(&mut buf, left);
                write_table(&mut buf, right);
                write_cols(&mut buf, &lcols.as_tuple());
                write_cols(&mut buf, &rcols.as_tuple());
                write_bool(&mut buf, *strict);
                write_bool(&mut buf, *coverage);
            }
        }
        buf
    }

    fn decode(buf: &[u8]) -> Option<Self> {
        if !has_magic(buf, DIST_LOGICAL_MAGIC) {
            return None;
        }
        let mut pos = 4usize;
        let op = DistOp::from_tag(read_u8(buf, &mut pos).ok()?)?;
        match op {
            DistOp::Overlap => Some(DistPayload::Overlap {
                left: read_table(buf, &mut pos).ok()?,
                right: read_table(buf, &mut pos).ok()?,
                cols: read_cols_struct(buf, &mut pos).ok()?,
                strict: read_bool(buf, &mut pos).ok()?,
            }),
            DistOp::Merge => Some(DistPayload::Merge {
                table: read_table(buf, &mut pos).ok()?,
                cols: read_cols_struct(buf, &mut pos).ok()?,
                min_dist: read_i64(buf, &mut pos).ok()?,
                strict: read_bool(buf, &mut pos).ok()?,
            }),
            DistOp::Subtract => Some(DistPayload::Subtract {
                left: read_table(buf, &mut pos).ok()?,
                right: read_table(buf, &mut pos).ok()?,
                lcols: read_cols_struct(buf, &mut pos).ok()?,
                rcols: read_cols_struct(buf, &mut pos).ok()?,
                strict: read_bool(buf, &mut pos).ok()?,
            }),
            DistOp::Nearest => Some(DistPayload::Nearest {
                left: read_table(buf, &mut pos).ok()?,
                right: read_table(buf, &mut pos).ok()?,
                lcols: read_cols_struct(buf, &mut pos).ok()?,
                rcols: read_cols_struct(buf, &mut pos).ok()?,
                strict: read_bool(buf, &mut pos).ok()?,
                k: read_u32(buf, &mut pos).ok()?,
                include_overlaps: read_bool(buf, &mut pos).ok()?,
                compute_distance: read_bool(buf, &mut pos).ok()?,
            }),
            DistOp::Coverage => Some(DistPayload::Coverage {
                left: read_table(buf, &mut pos).ok()?,
                right: read_table(buf, &mut pos).ok()?,
                lcols: read_cols_struct(buf, &mut pos).ok()?,
                rcols: read_cols_struct(buf, &mut pos).ok()?,
                strict: read_bool(buf, &mut pos).ok()?,
                coverage: read_bool(buf, &mut pos).ok()?,
            }),
        }
    }
}

/// One query of an operation: what to compute (`payload`) and how (`options`), sent from the
/// client to the scheduler in the logical plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistQuery {
    pub payload: DistPayload,
    pub options: DistOptions,
}

impl DistQuery {
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        write_magic(&mut buf, DIST_QUERY_MAGIC);
        self.options.encode(&mut buf);
        buf.extend_from_slice(&self.payload.encode());
        buf
    }

    /// `None` when `buf` is not a query (another codec's node).
    pub fn decode(buf: &[u8]) -> Option<Self> {
        if !has_magic(buf, DIST_QUERY_MAGIC) {
            return None;
        }
        let mut pos = 4usize;
        let options = DistOptions::decode(buf, &mut pos).ok()?;
        let payload = DistPayload::decode(buf.get(pos..)?)?;
        Some(Self { payload, options })
    }
}

fn write_table(buf: &mut Vec<u8>, t: &TableRef) {
    write_str(buf, &t.name);
    write_str(buf, &t.path);
}

fn read_table(buf: &[u8], pos: &mut usize) -> Result<TableRef> {
    Ok(TableRef {
        name: read_str(buf, pos)?,
        path: read_str(buf, pos)?,
    })
}

fn read_cols_struct(buf: &[u8], pos: &mut usize) -> Result<Cols> {
    let (a, b, c) = read_cols(buf, pos)?;
    Ok(Cols(a, b, c))
}

#[cfg(test)]
mod query_tests {
    use super::*;
    use crate::distributed::dist_options::{DistOptions, IndexMode, OverlapSide, ResultMode, StreamEndpoint};
    use std::path::PathBuf;

    fn payloads() -> Vec<DistPayload> {
        let (a, b) = (TableRef::new("df1", "/data/a"), TableRef::new("df2", "/data/it's b"));
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        vec![
            DistPayload::Overlap { left: a.clone(), right: b.clone(), cols: cols.clone(), strict: true },
            DistPayload::Merge { table: a.clone(), cols: cols.clone(), min_dist: 7, strict: false },
            DistPayload::Subtract {
                left: a.clone(), right: b.clone(), lcols: cols.clone(), rcols: cols.clone(), strict: true,
            },
            DistPayload::Nearest {
                left: b.clone(), right: a.clone(), lcols: cols.clone(), rcols: cols.clone(),
                strict: true, k: 1, include_overlaps: true, compute_distance: true,
            },
            DistPayload::Coverage {
                left: b, right: a, lcols: cols.clone(), rcols: cols, strict: true, coverage: true,
            },
        ]
    }

    #[test]
    fn query_encode_decode_round_trip() {
        let modes = [ResultMode::Full, ResultMode::Count, ResultMode::Checksum, ResultMode::Stream, ResultMode::Parquet];
        let index = [(IndexMode::Shared, OverlapSide::Smaller), (IndexMode::Local, OverlapSide::Right)];
        for payload in payloads() {
            for (mode, (index_mode, overlap_side)) in modes.iter().zip(index.iter().cycle()) {
                let stream_endpoint = (*mode == ResultMode::Stream).then(|| StreamEndpoint {
                    url: "grpc://127.0.0.1:50051".into(),
                    token: u64::MAX - 7,
                });
                let query = DistQuery {
                    payload: payload.clone(),
                    options: DistOptions {
                        query_id: u128::MAX - 12_345,
                        result_mode: *mode,
                        index_mode: *index_mode,
                        overlap_side: *overlap_side,
                        index_dir: PathBuf::from("/tmp/bio index"),
                        stream_endpoint,
                        parquet_dir: (*mode == ResultMode::Parquet).then(|| PathBuf::from("/tmp/bench output")),
                    },
                };
                assert_eq!(DistQuery::decode(&query.encode()), Some(query.clone()));
            }
            // A bare payload (the previous format) is not a query.
            assert_eq!(DistQuery::decode(&payload.encode()), None);
        }
    }
}
