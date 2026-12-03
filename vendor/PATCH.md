# Local patches: vendored crates

**This is NOT a fork of Ballista or Sail** (the project deliberately avoids forking the
distributed engines). Two helper libraries are vendored locally:

- `datafusion-bio-function-ranges` (biodatageeks, Apache-2.0) - the interval algorithms; two
  **visibility** patches (Patch 1 and 2 below) and the logic patches listed first;
- `coitrees` 0.4.0 (Daniel C. Jones, MIT) - the interval tree used by those algorithms; a
  logic patch (L1).

## LOGIC PATCHES (not visibility-only)

These patches change code, not only visibility, so they are listed first and apart from the
visibility patches. Every place in the code carries the comment
`// LOGIC PATCH (ballista-genomics): <what and why>`. None of them changes an algorithm: the
trees are built and queried by the same code, and each patch has tests that compare the results
with and without it.

### L1. coitrees: fixed node layout, borrowed node storage, export of the nodes

**What.**
- `#[repr(C)]` on `IntervalNode` in the three tree variants (`nosimd.rs`, `avx.rs`,
  `neon.rs`). In `avx.rs` and `neon.rs` the fields are reordered so that the SIMD lanes come
  first - the order the default (`repr(Rust)`) layout already used - so a node keeps its size
  (AVX: 128, 160 and 96 bytes for metadata `u32`, `usize` and `()`; basic: 24, 32 and 20).
- `src/storage.rs` (new): `SliceStorage<T>` holds an array either in an owned `Vec` (as
  upstream; `SliceStorage::owned`) or in a shared read-only buffer
  (`Arc<dyn AsRef<[u8]> + Send + Sync>`, an index file mapped into memory), and dereferences to
  a slice in both cases. Borrowed storage is made only by the `unsafe` `SliceStorage::borrow`,
  which checks bounds and alignment (the variants are private; an empty array is owned). The
  trees keep a `SliceStorage` of nodes instead of a `Vec`; their iterators take a slice instead
  of `&Vec`. `SliceStorage` is public, together with the marker trait `Plain` (types without
  padding and pointers: `()`, `u16`, `i32`, `u32`, `i64`, `u64`, `usize`,
  `Interval<usize | u32 | ()>`) and `plain_bytes()` (the bytes of a slice of plain data, no
  copy), so the arrays of the nearest and count indexes (L3, L4) are kept the same way.
  `Interval` is `#[repr(C)]` (two `i32` and the metadata - no padding and the same size for the
  metadata types used).
- New methods of every tree: `raw_parts()` (node count, interval count, root, height),
  `node_bytes()` (the memory image of the node array, written field by field into zeroed nodes
  so that padding bytes are zeros - a copy, made only when an index file is written; the
  metadata and index types must be `Plain`), the
  `unsafe` constructor `from_borrowed()` (checks bounds, alignment and the root index), and
  `node_size()`/`node_align()`; at the crate root `VARIANT` (`"avx"`, `"neon"` or `"basic"`)
  and `node_size()`/`node_align()` of `COITree<T, I>`.

**Where.** `vendor/coitrees/src/{lib.rs, storage.rs, interval.rs, nosimd.rs, avx.rs, neon.rs}`.

**Why it could not be done otherwise.** A `COITree` has private fields, no serialization, and
is built only from intervals into its own `Vec`. Sharing one built tree between executor
processes on a host without a copy per process requires the tree to read its nodes from a
mapped file: a fixed node layout and a node storage that is not a `Vec`.

**Proof that the algorithm is unchanged.** `borrowed_tree_answers_like_owned` (10 000 random
intervals, 1 000 queries: `query`, `query_count` and `coverage` identical, and the same set of
all intervals, also against a scan of the intervals as an oracle independent of the tree code)
and `borrowed_trees_of_the_kernel_types_round_trip` (the kernel's `COITree<usize, u32>` and
`COITree<(), u32>`, an empty and a one-node tree), in `vendor/coitrees/src/lib.rs`, with the
node sizes checked by `node_layout_is_as_compact_as_before` (NEON: 64, 80 and 48 bytes); run with `cargo test -p coitrees --lib` on the AVX variant and,
with `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=x86-64"`, on the basic
one. The NEON variant has the same changes but compiles only on aarch64; it is not built on the
x86_64 machines of this project.

**Copy.** `coitrees` 0.4.0 from crates.io (checksum
`240f9610db0e586042f50260506972820ef10d5eb9a0e867a00f8cfe0a238be3`), `src/`, `LICENSE` (MIT,
unchanged) and `README.md`; not copied: `tests/`, `examples/`, `bench/` and, in `Cargo.toml`,
the dev-dependencies and profiles (see the comment there). The vendored
`datafusion-bio-function-ranges` and this crate depend on the copy by path (see "Dependency
changes in `Cargo.toml`" below). Known upstream issue, unrelated to the
patch: `AVXCOITreeIterator::size_hint` subtracts with overflow in debug builds (reproduced on
the pristine 0.4.0); the kernel does not iterate trees.

### L2. `IntervalJoinExec` with a prebuilt build side (overlap)

**What.** `PrebuiltBuildSide` (public; wraps the private `JoinLeftData`: the coitrees tree of
every join-key hash and the build-side rows) and three ways to get one: built from a stream of
the left input by `build_prebuilt_build_side()`, put back together from its parts by
`PrebuiltBuildSide::from_parts(keys, trees, batch)` (after an index file is loaded), and taken
apart by `parts()`. `IntervalJoinExec::try_new_with_build_side(...)` makes a join in mode
`CollectLeft` whose `execute()` uses the given build side (through the new
`OnceFut::ready()`) instead of collecting the left child, which is not executed and only gives
the schema. `collect_left_input` is split: reading the left child stays in it, the build from
the stream onwards moves unchanged into `build_left_data`, which `build_prebuilt_build_side`
calls too - the same code, not a copy, and the join's own hash function
(`RandomState::default()`, a fixed seed), so the key hashes agree across processes.
`with_projection`, `with_new_children` and `reset_state` keep the build side (and check that the
new left child still has its schema); EXPLAIN shows `prebuilt_build_rows=N`. The join's
algorithm must be the one the build side was built for (probing follows the build side), and
`from_parts` rejects a different number of keys and trees or repeated keys.

Differences of the prebuilt path that do not change results but matter for measurements: the
build side's memory is not reserved in the task's memory pool (it is built or mapped before
the join runs, once per process); the join's build metrics (`build_input_rows`,
`build_input_batches`, `build_mem_used`, `build_time`) stay 0 and its log line reports 0 rows
(the index build is measured by the code that builds the index); the join's statistics are
estimated from the stand-in left child (empty).

**Where.** `src/physical_planner/joins/interval_join.rs`,
`src/physical_planner/joins/utils.rs` (`OnceFut::ready`), `src/lib.rs` (re-exports).

**Why it could not be done otherwise.** The build side is private (`JoinLeftData`) and built
only inside `execute()` from the left child. A join whose build side is built once per query and
shared by every task - in another process - needs a way to hand the built side to the operator.
The alternative, our own probing loop, would run different code than polars-bio, and
performance differences could not be told apart from differences of the architecture.

**Proof that the algorithm is unchanged.** `join_with_prebuilt_side_equals_collect_left`
(`src/prebuilt_tests.rs`): the join planned by `OverlapProvider` in mode `CollectLeft`, probed
in 3 partitions, gives the same row multiset as the same join with the build side built by
`build_prebuilt_build_side`, and as with that build side taken apart and put back together over
borrowed trees (as after loading an index file).

### L3. `NearestIntervalIndex` over borrowed arrays (nearest)

**What.** The arrays `by_start`, `prefix_max_end` and `by_end` are `coitrees::SliceStorage`
(owned or borrowed) instead of `Vec`; `from_parts(tree, by_start, prefix_max_end, by_end)` and
`parts()` (which computes `by_end` if it was not needed yet, so the file has it and a loaded
index never builds its own copy); `from_parts` rejects arrays of different lengths. The lazy `by_end` uses `to_vec()` of the slice instead of
`Vec::clone`. The queries are not touched: the arrays dereference to the same slices.

**Where.** `src/nearest_index.rs`.

**Why it could not be done otherwise.** The fields are private and the index is built only from
records into its own `Vec`s; for ex-rna as the indexed side the arrays are about 360 MB, so a
copy per executor process would not fit the memory of the validation machine.

**Proof.** `nearest_index_round_trip_answers_like_built` (`src/prebuilt_tests.rs`): the
unchanged `NearestExec` (k = 1 and k = 3 - the latter also queries the tree -, distances, with
and without overlaps) over the indexes put back together from their parts over borrowed memory
gives the same rows as over the indexes built in place.

### L4. `CountOverlapIndex` over borrowed arrays (coverage, count)

**What.** `starts` and `ends` are `coitrees::SliceStorage` instead of `Vec`; `from_parts(starts,
ends)` (equal lengths required) and `parts()`. Counting is not touched.

**Where.** `src/interval_tree.rs`.

**Why it could not be done otherwise.** As L3: private fields, built only into its own `Vec`s.

**Proof.** `count_index_round_trip_answers_like_built` (`src/prebuilt_tests.rs`): the unchanged
`CountOverlapsExec` over the indexes put back together over borrowed memory gives the same rows
as over the indexes built in place; `coverage_trees_round_trip_answer_like_built` does the same
for coverage (`COITree<(), u32>` per chromosome, borrowed - L1).

# Visibility patches: datafusion-bio-function-ranges

## Origin and licence

`datafusion-bio-function-ranges/` is a copy of `datafusion/bio-function-ranges` from
https://github.com/biodatageeks/datafusion-bio-functions, tag `v0.25.0` (commit
`4e81cf5930cd4be9a0da376ba2d7b59c93db1ffe`), authors: BiodataGeeks Team. Licence: Apache
License 2.0 (the `license` field of the upstream workspace `Cargo.toml`; the upstream `LICENSE`
file is the Apache 2.0 text and is copied unchanged as `datafusion-bio-function-ranges/LICENSE`).
Modified: the visibility patches listed below and the `Cargo.toml` with the upstream workspace
inheritance expanded and `coitrees` taken by path (see "Dependency changes in `Cargo.toml`"
below). The bundled `superintervals/` keeps its own licence file.

## Version of the copy

The copy is `datafusion/bio-function-ranges` from tag **v0.25.0** of the
biodatageeks/datafusion-bio-functions repository (DataFusion =55.2.0, the same as Ballista 55).
The copy's `Cargo.toml` has the upstream v0.25.0 workspace inheritance expanded
(`version.workspace` etc.); otherwise it is unchanged. Upstream v0.25.0 still exposes neither
`physical_planner::intervals` nor the physical nodes of the operations, so both patches are
re-applied unchanged - the structs have the same fields as in 0.18.0 and 0.22.2 (updated
15.11.2026).

**Transitional period:** polars-bio 0.37 is built from v0.24.0 (DataFusion 53), while Ballista
uses the v0.25.0 copy (DataFusion 55.2). v0.24.x -> v0.25.0 is only a port to the DataFusion 55
API (plus a deterministic change of the hash function for equality keys in `IntervalJoinExec`),
with no change to the interval algorithms; the genomics-engines-bench test
`tests/test_algorithm_versions.py` (`EQUIVALENT_RANGES`) explicitly allows this equivalence. The asymmetry should disappear with
polars-bio 0.38 (polars-bio's main branch already has DataFusion 55.2 and v0.25.0; there is no
release yet - it may get v0.26.0, which does not change the ranges crate).

The two visibility patches have the same nature: **zero lines of logic, only the word `pub` and
re-exports**. The logic patches L2-L4 (above) are the only other differences. The maintenance
rule is checked against the clean upstream tag:

```bash
git clone -q --depth 1 --branch v0.25.0 https://github.com/biodatageeks/datafusion-bio-functions /tmp/dbf
diff -ru /tmp/dbf/datafusion/bio-function-ranges/src vendor/datafusion-bio-function-ranges/src \
  | grep '^[+-]' | grep -v '^[+-][+-]'
```

If anything other than an added `pub`, a re-export, a comment or a change of L2-L4 (each
marked `// LOGIC PATCH (ballista-genomics)`) shows up in the output, the copy is no longer
"clean" and needs a separate decision. To update the vendored copy, the
patches are the difference between the copy and the clean tag of the previous version
(`diff -ru -x Cargo.toml`, header paths reduced to `a/`/`b/`), applied with `patch -p1` to the
new one; the new copy's `Cargo.toml` is expanded by hand with the values from the new tag's
workspace (last done for v0.22.2 -> v0.25.0).

## Dependency changes in `Cargo.toml` (not a logic patch)

`datafusion-bio-function-ranges/Cargo.toml` depends on the vendored `coitrees` by path
(`coitrees = { path = "../coitrees" }`) instead of `coitrees = "0.4.0"` from crates.io. The
patched tree (L1) must reach the kernels also when this crate is a git dependency of another
crate: `[patch.crates-io]` takes effect only in the manifest of the root crate of a build, so a
patch declared here would be ignored in ballista-genomics and sail-genomics. The path dependency
carries the patch with the crate. No source file changes; the version is the same (0.4.0).

## Patch 1: `pub mod intervals` - `ColIntervals` cannot be named

### What and why

`IntervalJoinExec` (the physical overlap-join operator using COITrees) has a public
constructor `try_new(...)`, but one of its required arguments - `ColIntervals` - is defined in
a module declared as `mod intervals;` (without `pub`) inside `physical_planner/mod.rs`.

In Rust, visibility requires the WHOLE path to a type to be public - `pub struct
ColIntervals { ... }` alone is not enough if the module containing it is private. As a result
`ColIntervals` **cannot be named or constructed from outside the crate at all**, even though it
is itself declared `pub`. This was a fundamental blocker for writing a
`PhysicalExtensionCodec` for `IntervalJoinExec` (distributing the COITree-based operations in
Ballista) - without it, `IntervalJoinExec::try_new()` cannot be called from outside the crate.

### Change (exactly 2 lines)

`src/physical_planner/mod.rs`:
```diff
-mod intervals;
+pub mod intervals;
```

`src/lib.rs` (a convenience, optional, but it makes importing easier):
```diff
+pub use physical_planner::intervals::{ColInterval, ColIntervals, parse as parse_intervals};
```

### Status: ready to submit upstream

This change modifies no logic, only visibility - it is safe, conflict-free and easy to accept
as a separate small PR to
[biodatageeks/datafusion-bio-functions](https://github.com/biodatageeks/datafusion-bio-functions).
If such a PR landed, this `vendor/` directory would no longer be needed - it would be enough to
go back to a regular `git` dependency or a future crates.io version in `Cargo.toml`.

## Patch 2: public physical nodes of the range operations

### Problem

`MergeExec`, `SubtractExec`, `NearestExec` and `CountOverlapsExec` are declared **without
`pub`** and have NO inherent impls - neither constructors nor getters. They are created only as
struct literals inside the `scan()` of the corresponding provider.

From outside the crate they therefore cannot be **named** (`downcast_ref::<MergeExec>()` in
`try_encode`), **read**, or **constructed** (`try_decode`). Without that, a
`PhysicalExtensionCodec` cannot be written, and without it Ballista cannot ship the physical
plan to the executor - so the operation cannot run distributed.

Note: the **modules** themselves (`pub mod merge`, `pub mod nearest`, ...) are already public,
so the problem is one level lower than with Patch 1.

### Change (38x `pub` + 5 re-exports, 0 lines of logic)

| file | item |
|---|---|
| `src/merge.rs` | `MergeExec` + 6 fields |
| `src/subtract.rs` | `SubtractExec` + 9 fields |
| `src/nearest.rs` | `NearestExec` + 11 fields, and `fn build_nearest_indexes` -> `pub fn` |
| `src/count_overlaps.rs` | `CountOverlapsExec` + 6 fields, and `enum CountOverlapsIndex` -> `pub enum` |
| `src/lib.rs` | re-exports of the above + `build_coitree_from_batches`/`build_count_index_from_batches` |

### Why `pub` on the fields rather than a constructor + getters

Rust has no partial literal - to build a `MergeExec` from outside the crate, **all** fields
must be public. `pub` on the fields provides both the constructor and the getters at zero added
code, in line with the "patch = pure visibility" rule adopted for Patch 1.

If this were submitted upstream, a more idiomatic shape would be `pub fn try_new(...)` plus
getters (encapsulating the computation of `cache`). Our code is prepared for such a change:
the whole construction of these nodes is confined to the `build_*_exec()` functions in
`src/bio_phys_codec.rs` of ballista-genomics (the codec of its distributed plans), so swapping
the vendored API shape means editing those few functions, nothing more.

### What the patch does NOT do

It does not turn `cache: Arc<PlanProperties>` into anything serializable - and does not need
to. `with_new_children()` recomputes `cache` deterministically from the `schema` and the
child's partition count, so after decoding the codec recomputes it immediately and gets exactly
what the vendored code would compute (including the correct `EmissionType`). Since DataFusion
55, calling `with_new_children()` directly is deprecated: the codec calls
`recompute_with_children` (`src/plan_props.rs`) -> `replace_children(...,
ChildrenPropertiesMode::Recompute)`, which by default ends up in the vendored node's
`with_new_children()`.

### What the patch was NOT enough for

`coverage` additionally required **our own carrier node** (`DistCoverageExec`,
`src/coverage_node.rs`) - not because of visibility, but because
`CountOverlapsProvider::scan()` materializes the left table, passes it to the index
constructor and **discards** it. The resulting `CountOverlapsExec` stores neither the left
table's data, nor its column names, nor the `coverage` flag, and the index itself cannot be
read (`COITree` has no serde). No visibility patch can fix that - it is a matter of what the
node remembers at all.

Separately: **`cluster` remains non-distributable** and is not covered by the patch.
`ClusterIdCoordinator` (`src/cluster.rs`) is a rendezvous barrier built on a `Vec<Waker>` in a
`Mutex`, working only within a single process. After distribution each executor would get its
own copy, so the plan would either hang or silently duplicate the cluster IDs. This is a
**semantic** blocker, not a visibility one.

### Status: ready to submit upstream

Like Patch 1 - zero logic changes, so a natural candidate for one small PR ("expose the
physical nodes of the range operations so that a `PhysicalExtensionCodec` can be written for
them").

## Why vendored locally rather than as a GitHub fork

Vendoring (a copy in the repository, not a fork maintained separately) was chosen deliberately:
it needs no extra repository and no remote fork to keep in sync - the whole change fits in this
one file, so it is fully transparent and easy to verify in the commit diff.
