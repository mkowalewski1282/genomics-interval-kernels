//! Binary encoding primitives shared by all codecs of this crate.
//!
//! Conventions (the same ones `physical_codec.rs` already used):
//! - little-endian numbers,
//! - byte sequences and strings prefixed with their `u32` length,
//! - a bool as a single 0/1 byte.
//!
//! The format does not need versioning: the client, scheduler and executor come from the
//! same process and the same binary (Ballista standalone), so a payload lives for
//! exactly one session.

use datafusion::common::{DataFusionError, Result};

pub fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let bytes = buf
        .get(*pos..*pos + 4)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (u32)".into()))?;
    *pos += 4;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

pub fn write_i64(buf: &mut Vec<u8>, v: i64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn read_i64(buf: &[u8], pos: &mut usize) -> Result<i64> {
    let bytes = buf
        .get(*pos..*pos + 8)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (i64)".into()))?;
    *pos += 8;
    Ok(i64::from_le_bytes(bytes.try_into().unwrap()))
}

pub fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

pub fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let bytes = buf
        .get(*pos..*pos + 8)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (u64)".into()))?;
    *pos += 8;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}

pub fn write_bool(buf: &mut Vec<u8>, v: bool) {
    buf.push(v as u8);
}

pub fn read_bool(buf: &[u8], pos: &mut usize) -> Result<bool> {
    let b = *buf
        .get(*pos)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (bool)".into()))?;
    *pos += 1;
    Ok(b != 0)
}

pub fn write_u8(buf: &mut Vec<u8>, v: u8) {
    buf.push(v);
}

pub fn read_u8(buf: &[u8], pos: &mut usize) -> Result<u8> {
    let b = *buf
        .get(*pos)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (u8)".into()))?;
    *pos += 1;
    Ok(b)
}

pub fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    write_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
}

pub fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = read_u32(buf, pos)? as usize;
    let slice = buf
        .get(*pos..*pos + len)
        .ok_or_else(|| DataFusionError::Internal("codec_io: truncated buffer (bytes)".into()))?;
    *pos += len;
    Ok(slice)
}

pub fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_bytes(buf, s.as_bytes());
}

pub fn read_str(buf: &[u8], pos: &mut usize) -> Result<String> {
    let bytes = read_bytes(buf, pos)?;
    String::from_utf8(bytes.to_vec())
        .map_err(|e| DataFusionError::Internal(format!("codec_io: invalid UTF-8: {e}")))
}

/// A triple of column names (contig, start, end) - it recurs in EVERY range operation of
/// datafusion-bio-function-ranges, hence a separate helper.
pub fn write_cols(buf: &mut Vec<u8>, c: &(String, String, String)) {
    write_str(buf, &c.0);
    write_str(buf, &c.1);
    write_str(buf, &c.2);
}

pub fn read_cols(buf: &[u8], pos: &mut usize) -> Result<(String, String, String)> {
    Ok((
        read_str(buf, pos)?,
        read_str(buf, pos)?,
        read_str(buf, pos)?,
    ))
}

/// Checks the MAGIC prefix without advancing the position. Returns `false` also for
/// buffers shorter than 4 bytes - such a payload is certainly not ours.
pub fn has_magic(buf: &[u8], magic: u32) -> bool {
    buf.len() >= 4 && u32::from_le_bytes(buf[0..4].try_into().unwrap()) == magic
}

pub fn write_magic(buf: &mut Vec<u8>, magic: u32) {
    buf.extend_from_slice(&magic.to_le_bytes());
}

// --- Arrow schema ----------------------------------------------------------
//
// We ALWAYS serialize the output schema, through the datafusion-proto protobuf.
// The alternative (reconstructing it on the executor side from the parameters) would mean
// duplicating the constructor logic of the vendored providers - and that logic differs
// for each operation and could silently drift apart from it.

use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion_proto::protobuf;
use prost::Message;
use std::sync::Arc;

pub fn write_schema(buf: &mut Vec<u8>, schema: &Schema) -> Result<()> {
    let proto = protobuf::Schema::try_from(schema)
        .map_err(|e| DataFusionError::Internal(format!("codec_io: schema -> proto: {e}")))?;
    write_bytes(buf, &proto.encode_to_vec());
    Ok(())
}

pub fn read_schema(buf: &[u8], pos: &mut usize) -> Result<SchemaRef> {
    let bytes = read_bytes(buf, pos)?;
    let proto = protobuf::Schema::decode(bytes)
        .map_err(|e| DataFusionError::Internal(format!("codec_io: proto decode: {e}")))?;
    let schema = Schema::try_from(&proto)
        .map_err(|e| DataFusionError::Internal(format!("codec_io: proto -> schema: {e}")))?;
    Ok(Arc::new(schema))
}
