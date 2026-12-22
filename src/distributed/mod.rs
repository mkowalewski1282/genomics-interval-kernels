//! The layer shared by the engines whose tasks are DataFusion physical plans (feature
//! `distributed`): ballista-genomics and datafusion-distributed-genomics. Everything such an
//! engine needs around the kernels and that does not name the engine: the options of a query, the
//! table functions and the provider that plans an operation, the equal split of the probe input
//! into row ranges, the codecs of the plan nodes, and the common parts of the benchmark clients.
//!
//! Module map:
//! - `bench`          - the report of a benchmark client (its JSON line), the summary rows added up
//! - `bio_phys_codec` - `BioRangesPhysicalCodec`: serialization of the range-operation nodes
//! - `cli`            - strict flag parsing shared by the binaries
//! - `codec_io`       - binary encoding primitives shared by the codecs
//! - `config`         - the number of partitions of every session (`BIO_TARGET_PARTITIONS`)
//! - `dist_options`   - `DistOptions`: result mode and index options of a query
//! - `dist_payload`   - `DistQuery` and the encoding of the operations' parameters (`PayloadCodec`)
//! - `dist_provider`  - `DistBioProvider`: a TableProvider planning an operation with the kernels
//! - `dist_udtf`      - registration of the operations as SQL table functions
//! - `physical_codec` - `IntervalJoinPhysicalCodec`: IntervalJoinExec serialization
//! - `row_range`      - equal split of the probe input into row ranges (`RowRangeParquetSource`, `RowRangeProbe`)
//! - `scenario`       - a benchmark scenario -> SQL in the normalized schema

pub mod bench;
pub mod bio_phys_codec;
pub mod cli;
pub mod codec_io;
pub mod config;
pub mod dist_options;
pub mod dist_payload;
pub mod dist_provider;
pub mod dist_udtf;
pub mod physical_codec;
pub mod row_range;
pub mod scenario;

#[cfg(test)]
mod result_mode_tests;
