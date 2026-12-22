# genomics-interval-kernels

Engine-independent code of the genomic interval operations (overlap, nearest, coverage,
subtract, merge), shared by two distributed query engines:

- [ballista-genomics](https://github.com/mkowalewski1282/ballista-genomics) - the operations
  on Apache Ballista, as nodes of its distributed plans;
- [sail-genomics](https://github.com/mkowalewski1282/sail-genomics) - the operations on Sail,
  through `mapInArrow` and a native Python module built on this crate.

**The same code in both engines.** The index (COITrees), the planning of an operation (kernel
templates, result schemas, the bio session), the probe kernels, the streaming subtract, the
two-phase merge, the row count and checksum of result mode A, and the delivery of the result
to the client over Arrow Flight (feature `flight`) or into Parquet files are all here. An engine
provides the probe input, carries the parameters of a query and runs its tasks, so a
difference between the engines' measurements comes from the engines, not from the algorithms.

## Contents

| Module | What |
|---|---|
| `types` | `DistOp`, `DistPayload` (the parameters of an operation), `Cols`, `TableRef`, `ResultMode`, `IndexMode`, `OverlapSide` |
| `session` | the bio session of an operation (explicit number of partitions, view types on or off), registration of Parquet/CSV sources, row counts from Parquet footers |
| `plan` | `plan_operation`: the plan of one query over the engine's probe input (`ProbeSource`); `result_schema`; the indexed side of overlap |
| `indexed_probe` | `IndexedProbeExec`: overlap, nearest, coverage and subtract in one stage with an index built once (`index_builds_in_process` counts the builds) |
| `index_file`, `index_lock`, `index_registry` | the index in a file mapped without a copy (index mode shared), built once per host under a lock file; the per-process registry of the current query's indexes |
| `streaming_subtract` | subtract streamed over the union of the indexed side's intervals (sorted, merged with the touching rule of `strict`; a range lookup per probe row, no per-row tree query or sort; a chromosome with inverted df2 intervals keeps the tree of its raw intervals, as before) |
| `two_phase_merge` | `PartialMergeExec` on every part, `FinalMergeExec` gluing the parts at their seams |
| `result_sink` | `ResultSinkExec`: one row `{rows, checksum}` per partition (result mode A) |
| `checksum` | a row-order-independent checksum of a result |
| `flight_stream` (feature `flight`) | result mode stream: the sender (`send_stream`, one Arrow Flight `do_put` per partition of a task, HTTP/2 flow control), the receiver in Rust (`StreamReceiver`), the end marker of a complete stream, the client's endpoint and token |
| `result_stream` (feature `flight`) | `ResultStreamExec`: at the top of a task's plan, sends the task's result batches (normalized columns) to the client's receiver and returns one row `{rows, checksum = null}` |
| `result_parquet` | `ResultParquetExec` (result mode `parquet`): at the top of a task's plan, writes every partition's result (normalized columns) to its own file `<dir>/part-<task id>-<partition>.parquet` with the benchmark's writer settings (`result_writer_properties`: snappy, row groups of 1,048,576 rows, dictionary encoding, DataFusion's page defaults), closes it, then returns one row `{rows, checksum = null}`; a failed or cancelled partition removes its file; an existing file is an error; the Arrow schema stays in the file's metadata (a reader gets `Utf8View` from Ballista, `Utf8` from Sail; the Parquet types are the same) |

The interval algorithms are those of
[datafusion-bio-function-ranges](https://github.com/biodatageeks/datafusion-bio-functions)
(the engine of polars-bio), vendored in `vendor/` with `coitrees`. Most changes there are
visibility only; the changes of code are listed apart, as **LOGIC PATCHES**, at the top of
[`vendor/PATCH.md`](vendor/PATCH.md), each with the tests that show the results are unchanged.

## Building

Rust from `rust-toolchain.toml`; `.cargo/config.toml` builds x86_64 for `target-cpu=skylake`,
which selects the AVX variant of COITree, as in the polars-bio wheel (`COITREE_VARIANT`). The
engines commit the same flags, so both run the same variant.

```bash
cargo test --locked
```

The engines depend on this repository through git with a pinned `rev`. To build an engine
against a local checkout, pass a config file explicitly (never commit it):

```bash
cat > /tmp/kernels-local.toml <<'TOML'
[patch."https://github.com/mkowalewski1282/genomics-interval-kernels"]
genomics-interval-kernels = { path = "/path/to/genomics-interval-kernels" }
TOML
cargo --config /tmp/kernels-local.toml build
```

## Licence

Apache License 2.0 (`LICENSE`). The vendored crates keep their licences:
`datafusion-bio-function-ranges` (BiodataGeeks Team) the Apache License 2.0
(`vendor/datafusion-bio-function-ranges/LICENSE`), the `superintervals` bundled in it the MIT
licence (`vendor/datafusion-bio-function-ranges/superintervals/LICENSE`), and `coitrees` the MIT
licence (`vendor/coitrees/LICENSE`); their origin is in `vendor/PATCH.md`.
