//! Tests of the logic patches in the vendored `datafusion-bio-function-ranges` (vendor/PATCH.md,
//! "LOGIC PATCHES"): a build side, a nearest index and a count index taken apart into their
//! parts, put back together over borrowed memory (as after loading an index file) and used by
//! the unchanged kernels give exactly the result of the ones built in place.

use std::sync::Arc;

use ahash::AHashMap;
use coitrees::{BorrowedParts, COITree, IntWithMax, IntervalTree, Plain, SliceStorage};
use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::catalog::TableProvider;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::source::DataSourceExec;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::joins::PartitionMode;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, execute_stream};
use datafusion::prelude::SessionContext;
use datafusion_bio_function_ranges::interval_tree::CountOverlapIndex;
use datafusion_bio_function_ranges::nearest_index::NearestIntervalIndex;
use datafusion_bio_function_ranges::{
    Algorithm, BioSessionExt, CountOverlapsExec, CountOverlapsIndex, FilterOp, IntervalJoinExec,
    NearestExec, OverlapProvider, PrebuiltBuildSide, build_coitree_from_batches,
    build_count_index_from_batches, build_nearest_indexes, build_prebuilt_build_side,
};
use futures::TryStreamExt;

use crate::plan_props::{placeholder_props, recompute_with_children};
use crate::test_util::{interval_batch, interval_schema};

/// A byte buffer aligned to 64 bytes, as the buffers of an index file mapped into memory.
struct AlignedBuf {
    chunks: Vec<Chunk>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Chunk([u8; 64]);

impl AlignedBuf {
    fn shared(bytes: &[u8]) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        let mut chunks = vec![Chunk([0; 64]); bytes.len().div_ceil(64).max(1)];
        let base = chunks.as_mut_ptr() as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len()) };
        Arc::new(Self { chunks, len: bytes.len() })
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.chunks.as_ptr() as *const u8, self.len) }
    }
}

/// A copy of `values` in its own buffer, used as borrowed memory.
fn borrowed_slice<T: Plain>(values: &[T]) -> SliceStorage<T> {
    let buf = AlignedBuf::shared(coitrees::plain_bytes(values));
    unsafe { SliceStorage::borrow(buf, 0, values.len()) }.unwrap()
}

/// A copy of `tree` over borrowed node bytes.
fn borrowed_tree<T: Clone + Copy + Default + Plain, I: IntWithMax + Plain>(tree: &COITree<T, I>) -> COITree<T, I> {
    let buf = AlignedBuf::shared(&tree.node_bytes());
    unsafe { COITree::from_borrowed(BorrowedParts { buf, offset: 0, parts: tree.raw_parts() }) }.unwrap()
}

/// The rows of `batches` as text, sorted: a row multiset independent of batch boundaries.
pub(crate) fn row_multiset(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| array_value_to_string(c, row).unwrap())
                .collect();
            rows.push(cells.join("|"));
        }
    }
    rows.sort();
    rows
}

async fn run_partitions(plan: Arc<dyn ExecutionPlan>, ctx: Arc<TaskContext>) -> Vec<RecordBatch> {
    let mut out = Vec::new();
    for p in 0..plan.output_partitioning().partition_count() {
        out.extend(plan.execute(p, Arc::clone(&ctx)).unwrap().try_collect::<Vec<_>>().await.unwrap());
    }
    out
}

/// The interval join that the overlap provider plans for tables `a` (left, built) and `b`
/// (right), in mode `CollectLeft` with the right side split into 3 partitions.
async fn planned_join(ctx: &SessionContext) -> Arc<IntervalJoinExec> {
    let a = interval_batch(2_000, 1);
    let b = interval_batch(3_000, 2);
    let third = b.num_rows() / 3;
    let parts = vec![
        vec![b.slice(0, third)],
        vec![b.slice(third, third)],
        vec![b.slice(2 * third, b.num_rows() - 2 * third)],
    ];
    ctx.register_table("a", Arc::new(MemTable::try_new(interval_schema(), vec![vec![a]]).unwrap()))
        .unwrap();
    ctx.register_table("b", Arc::new(MemTable::try_new(interval_schema(), parts).unwrap()))
        .unwrap();
    let cols = vec!["contig".to_string(), "pos_start".to_string(), "pos_end".to_string()];
    let provider = OverlapProvider::new(
        Arc::new(ctx.clone()),
        "a".into(),
        "b".into(),
        interval_schema().as_ref().clone(),
        interval_schema().as_ref().clone(),
        cols.clone(),
        cols,
        FilterOp::Strict,
    );
    let plan = provider.scan(&ctx.state(), None, &[], None).await.unwrap();
    let mut found = None;
    plan.apply(|node| {
        if let Some(j) = node.downcast_ref::<IntervalJoinExec>() {
            found = Some((Arc::clone(&j.right), node.clone()));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    let (planned_right, node) = found.expect("no IntervalJoinExec in the overlap plan");
    // The probe side in 3 partitions (its rows, in memory), so that 3 partitions share one
    // build side; a memory source can be executed again for every join below.
    let rows = datafusion::physical_plan::collect(planned_right, ctx.task_ctx()).await.unwrap();
    let rows = datafusion::arrow::compute::concat_batches(&rows[0].schema(), &rows).unwrap();
    let right = memory_plan(rows, 3);
    let mut join = None;
    node.apply(|node| {
        if let Some(j) = node.downcast_ref::<IntervalJoinExec>() {
            join = Some(Arc::new(
                IntervalJoinExec::try_new(
                    Arc::clone(&j.left),
                    Arc::clone(&right),
                    j.on.clone(),
                    j.filter.clone(),
                    j.intervals.clone(),
                    &j.join_type,
                    j.projection.clone(),
                    PartitionMode::CollectLeft,
                    j.null_equals_null,
                    Algorithm::Coitrees,
                    false,
                )
                .unwrap(),
            ));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    join.expect("no IntervalJoinExec in the overlap plan")
}

#[tokio::test]
async fn join_with_prebuilt_side_equals_collect_left() {
    let ctx = SessionContext::new_with_bio(crate::session::bio_session_config(4));
    let join = planned_join(&ctx).await;
    assert_eq!(join.right.output_partitioning().partition_count(), 3);
    let expected = row_multiset(&run_partitions(join.clone(), ctx.task_ctx()).await);
    assert!(!expected.is_empty());

    // The build side built once from the left input, taken apart and put back together over
    // borrowed trees - what a process does after mapping the index file.
    let on_left = join.on.iter().map(|(l, _)| Arc::clone(l)).collect::<Vec<_>>();
    let input = execute_stream(Arc::clone(&join.left), ctx.task_ctx()).unwrap();
    let built =
        build_prebuilt_build_side(input, on_left, join.intervals.left_interval.clone(), Algorithm::Coitrees)
            .await
            .unwrap();
    let (entries, batch) = built.parts().unwrap();
    let keys = entries.iter().map(|(k, _)| *k).collect();
    let trees = entries.iter().map(|(_, t)| borrowed_tree(t)).collect();
    let loaded = Arc::new(PrebuiltBuildSide::from_parts(keys, trees, batch.clone()).unwrap());

    for side in [Arc::new(built), loaded] {
        let prebuilt = IntervalJoinExec::try_new_with_build_side(
            Arc::new(EmptyExec::new(join.left.schema())),
            Arc::clone(&join.right),
            join.on.clone(),
            join.filter.clone(),
            join.intervals.clone(),
            &join.join_type,
            join.projection.clone(),
            join.null_equals_null,
            Algorithm::Coitrees,
            false,
            side,
        )
        .unwrap();
        let got = row_multiset(&run_partitions(Arc::new(prebuilt), ctx.task_ctx()).await);
        assert_eq!(got, expected);
    }
}

#[tokio::test]
async fn prebuilt_side_must_match_the_join_algorithm() {
    let ctx = SessionContext::new_with_bio(crate::session::bio_session_config(4));
    let join = planned_join(&ctx).await;
    let on_left = join.on.iter().map(|(l, _)| Arc::clone(l)).collect::<Vec<_>>();
    let input = execute_stream(Arc::clone(&join.left), ctx.task_ctx()).unwrap();
    let built = Arc::new(
        build_prebuilt_build_side(input, on_left, join.intervals.left_interval.clone(), Algorithm::Coitrees)
            .await
            .unwrap(),
    );
    for algorithm in [Algorithm::CoitreesCountOverlaps, Algorithm::CoitreesNearest, Algorithm::Lapper] {
        let err = IntervalJoinExec::try_new_with_build_side(
            Arc::new(EmptyExec::new(join.left.schema())),
            Arc::clone(&join.right),
            join.on.clone(),
            join.filter.clone(),
            join.intervals.clone(),
            &join.join_type,
            join.projection.clone(),
            join.null_equals_null,
            algorithm,
            false,
            Arc::clone(&built),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("algorithm"), "{algorithm:?}: {err}");
    }
    // A different left schema than the build side's rows is rejected too, also on a copy of
    // the join with new children.
    let narrow = Arc::new(Schema::new(vec![Field::new("contig", DataType::Utf8, false)]));
    let ok = Arc::new(
        IntervalJoinExec::try_new_with_build_side(
            Arc::new(EmptyExec::new(join.left.schema())),
            Arc::clone(&join.right),
            join.on.clone(),
            join.filter.clone(),
            join.intervals.clone(),
            &join.join_type,
            join.projection.clone(),
            join.null_equals_null,
            Algorithm::Coitrees,
            false,
            Arc::clone(&built),
        )
        .unwrap(),
    );
    let replaced = recompute_with_children(
        ok,
        vec![Arc::new(EmptyExec::new(narrow)), Arc::clone(&join.right)],
    );
    assert!(replaced.is_err());
}

#[test]
fn from_parts_reject_inconsistent_parts() {
    let tree: COITree<usize, u32> = COITree::new([coitrees::Interval::new(1, 5, 0usize)].iter());
    let batch = interval_batch(1, 1);
    let trees = || vec![borrowed_tree(&tree), borrowed_tree(&tree)];
    assert!(PrebuiltBuildSide::from_parts(vec![1], trees(), batch.clone()).is_err());
    assert!(PrebuiltBuildSide::from_parts(vec![7, 7], trees(), batch.clone()).is_err());
    assert!(PrebuiltBuildSide::from_parts(vec![7, 8], trees(), batch).is_ok());
    let interval = coitrees::Interval::new(1, 5, 0usize);
    let nearest = NearestIntervalIndex::from_parts(
        borrowed_tree(&tree),
        SliceStorage::owned(vec![interval]),
        SliceStorage::owned(vec![5, 6]),
        SliceStorage::owned(vec![interval]),
    );
    assert!(nearest.is_err());
    assert!(CountOverlapIndex::from_parts(SliceStorage::owned(vec![1, 2]), SliceStorage::owned(vec![3])).is_err());
}

fn nearest_exec(
    left: &RecordBatch,
    indexes: AHashMap<String, NearestIntervalIndex>,
    right: Arc<dyn ExecutionPlan>,
    k: usize,
    include_overlaps: bool,
) -> Arc<dyn ExecutionPlan> {
    let cols = Arc::new(("contig".to_string(), "pos_start".to_string(), "pos_end".to_string()));
    let mut fields: Vec<Field> = left
        .schema()
        .fields()
        .iter()
        .map(|f| Field::new(format!("left_{}", f.name()), f.data_type().clone(), true))
        .collect();
    fields.extend(
        right.schema().fields().iter().map(|f| Field::new(format!("right_{}", f.name()), f.data_type().clone(), true)),
    );
    fields.push(Field::new("distance", DataType::Int64, true));
    let schema = Arc::new(Schema::new(fields));
    let exec = NearestExec {
        schema: Arc::clone(&schema),
        left_batch: Arc::new(left.clone()),
        indexes: Arc::new(indexes),
        right: Arc::clone(&right),
        columns_1: Arc::clone(&cols),
        columns_2: cols,
        filter_op: FilterOp::Strict,
        include_overlaps,
        k,
        compute_distance: true,
        cache: placeholder_props(schema),
    };
    recompute_with_children(Arc::new(exec), vec![right]).unwrap()
}

/// `batch` split into `parts` partitions of a memory source (executable any number of times).
fn memory_plan(batch: RecordBatch, parts: usize) -> Arc<dyn ExecutionPlan> {
    let size = batch.num_rows().div_ceil(parts);
    let partitions = (0..parts)
        .map(|p| {
            let offset = (p * size).min(batch.num_rows());
            vec![batch.slice(offset, size.min(batch.num_rows() - offset))]
        })
        .collect::<Vec<_>>();
    DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, batch.schema(), None).unwrap())
}

#[tokio::test]
async fn nearest_index_round_trip_answers_like_built() {
    let ctx = SessionContext::new();
    let left = interval_batch(1_500, 3);
    let right = interval_batch(2_500, 4);
    // k = 1 reads the sorted arrays; k = 3 with overlaps also queries the tree.
    for (k, include_overlaps) in [(1, true), (1, false), (3, true), (3, false)] {
        let built = build_nearest_indexes(&left, ("contig", "pos_start", "pos_end")).unwrap();
        let loaded = built
            .iter()
            .map(|(contig, index)| {
                let (tree, by_start, prefix_max_end, by_end) = index.parts();
                let index = NearestIntervalIndex::from_parts(
                    borrowed_tree(tree),
                    borrowed_slice(by_start),
                    borrowed_slice(prefix_max_end),
                    borrowed_slice(by_end),
                )
                .unwrap();
                (contig.clone(), index)
            })
            .collect::<AHashMap<_, _>>();
        let expected = row_multiset(
            &run_partitions(nearest_exec(&left, built, memory_plan(right.clone(), 3), k, include_overlaps), ctx.task_ctx())
                .await,
        );
        let got = row_multiset(
            &run_partitions(nearest_exec(&left, loaded, memory_plan(right.clone(), 3), k, include_overlaps), ctx.task_ctx())
                .await,
        );
        assert!(!expected.is_empty());
        assert_eq!(got, expected, "k={k}, include_overlaps={include_overlaps}");
    }
}

fn count_exec(index: AHashMap<String, CountOverlapIndex>, right: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    overlaps_exec(CountOverlapsIndex::Count(Arc::new(index)), "count", right)
}

fn overlaps_exec(index: CountOverlapsIndex, column: &str, right: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let mut fields: Vec<Field> = right.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    fields.push(Field::new(column, DataType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    let exec = CountOverlapsExec {
        schema: Arc::clone(&schema),
        index,
        right: Arc::clone(&right),
        columns_2: Arc::new(("contig".to_string(), "pos_start".to_string(), "pos_end".to_string())),
        filter_op: FilterOp::Strict,
        cache: placeholder_props(schema),
    };
    recompute_with_children(Arc::new(exec), vec![right]).unwrap()
}

#[tokio::test]
async fn count_index_round_trip_answers_like_built() {
    let ctx = SessionContext::new();
    let left = interval_batch(1_500, 5);
    let right = interval_batch(2_500, 6);
    let built = build_count_index_from_batches(vec![left], ("contig", "pos_start", "pos_end")).unwrap();
    let loaded = built
        .iter()
        .map(|(contig, index)| {
            let (starts, ends) = index.parts();
            (contig.clone(), CountOverlapIndex::from_parts(borrowed_slice(starts), borrowed_slice(ends)).unwrap())
        })
        .collect::<AHashMap<_, _>>();
    let expected = row_multiset(&run_partitions(count_exec(built, memory_plan(right.clone(), 3)), ctx.task_ctx()).await);
    let got = row_multiset(&run_partitions(count_exec(loaded, memory_plan(right, 3)), ctx.task_ctx()).await);
    assert_eq!(got.len(), 2_500);
    assert_eq!(got, expected);
}

#[tokio::test]
async fn coverage_trees_round_trip_answer_like_built() {
    let ctx = SessionContext::new();
    let left = interval_batch(1_500, 7);
    let right = interval_batch(2_500, 8);
    let built = build_coitree_from_batches(vec![left], ("contig", "pos_start", "pos_end"), true).unwrap();
    let loaded = built.iter().map(|(contig, tree)| (contig.clone(), borrowed_tree(tree))).collect();
    let run = |index| {
        let plan = overlaps_exec(CountOverlapsIndex::Coverage(Arc::new(index)), "coverage", memory_plan(right.clone(), 3));
        run_partitions(plan, ctx.task_ctx())
    };
    let expected = row_multiset(&run(built).await);
    let got = row_multiset(&run(loaded).await);
    assert_eq!(got.len(), 2_500);
    assert_eq!(got, expected);
}
