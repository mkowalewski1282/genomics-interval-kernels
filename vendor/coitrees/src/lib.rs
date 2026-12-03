//! # COITrees
//! `coitrees` implements a fast static interval tree data structure with genomic
//! data in mind.
//!
//! The data structure used a fairly standard interval tree, but with nodes stored
//! in van Emde Boas layout, which improves average cache locality, and thus
//! query performance. The downside is that building the tree is more expensive
//! so a relatively large number of queries needs to made for it to break even.
//!
//! The data structure `COITree` is constructed with an array of `IntervalNode`
//! structs which store integer, end-inclusive intervals along with associated
//! metadata. The tree can be queried directly for coverage or overlaps, or
//! through the intermediary `SortedQuerenty` which keeps track of some state
//! to accelerate overlaping queries.

mod interval;
pub use interval::*;

// LOGIC PATCH (ballista-genomics): node storage owned or borrowed from a mapped index file,
// and the export of a tree's nodes (storage.rs, vendor/PATCH.md).
mod storage;
pub use storage::{plain_bytes, BorrowError, BorrowedParts, Plain, RawParts, SliceStorage};

mod nosimd;
pub use nosimd::*;

#[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
mod avx;
#[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
pub use avx::*;

#[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
mod neon;
#[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
pub use neon::*;

// These are necessary mutually exclusive
#[cfg(all(
    not(feature = "nosimd"),
    not(target_feature = "avx2"),
    not(target_feature = "neon")
))]
pub type COITree<T, I> = BasicCOITree<T, I>;
#[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
pub type COITree<T, I> = AVXCOITree<T, I>;
#[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
pub type COITree<T, I> = NeonCOITree<T, I>;

#[cfg(all(
    not(feature = "nosimd"),
    not(target_feature = "avx2"),
    not(target_feature = "neon")
))]
pub type COITreeSortedQuerent<'a, T, I> = BasicSortedQuerent<'a, T, I>;
#[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
pub type COITreeSortedQuerent<'a, T, I> = AVXSortedQuerent<'a, T, I>;
#[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
pub type COITreeSortedQuerent<'a, T, I> = NeonSortedQuerent<'a, T, I>;

// LOGIC PATCH (ballista-genomics): the tree variant compiled in, recorded in index files (a
// file written by one variant cannot be used by another), and the size and alignment of the
// nodes of `COITree<T, I>`.
#[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
pub const VARIANT: &str = "avx";
#[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
pub const VARIANT: &str = "neon";
#[cfg(not(all(any(target_feature = "avx2", target_feature = "neon"), not(feature = "nosimd"))))]
pub const VARIANT: &str = "basic";

#[cfg(not(feature = "nosimd"))]
pub fn node_size<T: Clone + Copy + Default, I: IntWithMax>() -> usize {
    COITree::<T, I>::node_size()
}

#[cfg(not(feature = "nosimd"))]
pub fn node_align<T: Clone + Copy + Default, I: IntWithMax>() -> usize {
    COITree::<T, I>::node_align()
}

// LOGIC PATCH (ballista-genomics): tests of the raw-parts export and of the borrowed node
// storage: a tree loaded from its node bytes answers every query like the tree it came from.
#[cfg(test)]
mod borrowed_storage_tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    struct Chunk([u8; 64]);

    /// A byte buffer aligned to 64 bytes (an index file mapped at a page boundary is too).
    struct AlignedBuf {
        chunks: Vec<Chunk>,
        len: usize,
    }

    impl AlignedBuf {
        fn new(bytes: &[u8], offset: usize) -> Self {
            let len = offset + bytes.len();
            let mut chunks = vec![Chunk([0; 64]); len.div_ceil(64).max(1)];
            let base = chunks.as_mut_ptr() as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(offset), bytes.len()) };
            Self { chunks, len }
        }
    }

    impl AsRef<[u8]> for AlignedBuf {
        fn as_ref(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.chunks.as_ptr() as *const u8, self.len) }
        }
    }

    fn next(state: &mut u64, bound: u64) -> u64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) % bound
    }

    fn intervals(n: usize, seed: u64) -> Vec<Interval<u32>> {
        let mut state = seed;
        (0..n as u32)
            .map(|i| {
                let first = next(&mut state, 1_000_000) as i32;
                let len = 1 + next(&mut state, 2_000) as i32;
                Interval::new(first, first + len - 1, i)
            })
            .collect()
    }

    fn load<T: Clone + Copy + Default + Plain, I: IntWithMax + Plain>(
        tree: &COITree<T, I>,
        offset: usize,
    ) -> Result<COITree<T, I>, BorrowError> {
        let buf: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(AlignedBuf::new(&tree.node_bytes(), offset));
        unsafe { COITree::from_borrowed(BorrowedParts { buf, offset, parts: tree.raw_parts() }) }
    }

    fn hits(tree: &COITree<u32, u32>, first: i32, last: i32) -> Vec<u32> {
        let mut out = Vec::new();
        tree.query(first, last, |node| out.push(*node.metadata()));
        out.sort_unstable();
        out
    }

    #[test]
    fn borrowed_tree_answers_like_owned() {
        let owned: COITree<u32, u32> = COITree::new(intervals(10_000, 1).iter());
        let borrowed = load(&owned, 0).unwrap();
        assert_eq!(borrowed.len(), owned.len());
        let mut state = 7u64;
        for _ in 0..1000 {
            let first = next(&mut state, 1_002_000) as i32 - 1_000;
            let last = first + next(&mut state, 5_000) as i32;
            assert_eq!(hits(&borrowed, first, last), hits(&owned, first, last));
            assert_eq!(borrowed.query_count(first, last), owned.query_count(first, last));
            assert_eq!(borrowed.coverage(first, last), owned.coverage(first, last));
        }
        // Every interval, through a query over the whole domain (`iter()` of the AVX variant
        // overflows in `size_hint` in debug builds - an upstream bug of 0.4.0, also without the
        // patch; the kernel does not iterate trees).
        let all = |t: &COITree<u32, u32>| {
            let mut v = Vec::new();
            t.query(i32::MIN + 1, i32::MAX - 1, |n| {
                v.push((
                    GenericInterval::<u32>::first(n),
                    GenericInterval::<u32>::last(n),
                    *GenericInterval::<u32>::metadata(n),
                ))
            });
            v.sort_unstable();
            v
        };
        assert_eq!(all(&borrowed).len(), 10_000);
        assert_eq!(all(&borrowed), all(&owned));
        // An oracle independent of the tree code: a scan of the intervals (end-inclusive).
        let input = intervals(10_000, 1);
        let mut state = 11u64;
        for _ in 0..200 {
            let first = next(&mut state, 1_002_000) as i32 - 1_000;
            let last = first + next(&mut state, 5_000) as i32;
            let mut naive: Vec<u32> =
                input.iter().filter(|i| i.first <= last && i.last >= first).map(|i| i.metadata).collect();
            naive.sort_unstable();
            assert_eq!(hits(&borrowed, first, last), naive);
        }
    }

    #[test]
    fn borrowed_trees_of_the_kernel_types_round_trip() {
        // The kernel's trees: COITree<usize, u32> (overlap, nearest) and COITree<(), u32>
        // (coverage, subtract); also an empty tree and a single node.
        let wide: Vec<Interval<usize>> =
            intervals(3_000, 2).iter().map(|i| Interval::new(i.first, i.last, i.metadata as usize * 3)).collect();
        let unit: Vec<Interval<()>> = intervals(3_000, 3).iter().map(|i| Interval::new(i.first, i.last, ())).collect();
        let wide_tree: COITree<usize, u32> = COITree::new(wide.iter());
        let unit_tree: COITree<(), u32> = COITree::new(unit.iter());
        let wide_loaded = load(&wide_tree, 64).unwrap();
        let unit_loaded = load(&unit_tree, 128).unwrap();
        let mut state = 13u64;
        let mut queries = vec![(0, 10), (500_000, 501_000), (-5, 2_000_000), (999_000, 999_999)];
        for _ in 0..100 {
            let first = next(&mut state, 1_000_000) as i32;
            queries.push((first, first + next(&mut state, 20_000) as i32));
        }
        for (first, last) in queries {
            let collect = |t: &COITree<usize, u32>| {
                let mut v: Vec<usize> = Vec::new();
                t.query(first, last, |n| v.push(*n.metadata()));
                v.sort_unstable();
                v
            };
            assert_eq!(collect(&wide_loaded), collect(&wide_tree));
            assert_eq!(unit_loaded.coverage(first, last), unit_tree.coverage(first, last));
            assert_eq!(unit_loaded.query_count(first, last), unit_tree.query_count(first, last));
        }
        let empty: COITree<u32, u32> = COITree::new(Vec::<Interval<u32>>::new().iter());
        let empty_loaded = load(&empty, 0).unwrap();
        assert!(empty_loaded.is_empty() && empty_loaded.query_count(0, 100) == 0);
        let one: COITree<u32, u32> = COITree::new([Interval::new(5, 9, 42u32)].iter());
        assert_eq!(hits(&load(&one, 0).unwrap(), 0, 100), vec![42]);
    }

    #[test]
    fn misaligned_buffer_is_rejected() {
        let tree: COITree<u32, u32> = COITree::new(intervals(100, 4).iter());
        let align = node_align::<u32, u32>();
        assert!(matches!(load(&tree, 1), Err(BorrowError::Misaligned { .. })), "align {align}");
        let buf: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(AlignedBuf::new(&tree.node_bytes()[..8], 0));
        let short = unsafe { COITree::<u32, u32>::from_borrowed(BorrowedParts { buf, offset: 0, parts: tree.raw_parts() }) };
        assert!(matches!(short, Err(BorrowError::OutOfBounds { .. })));
        let buf: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(AlignedBuf::new(&tree.node_bytes(), 0));
        let parts = RawParts { root_idx: tree.raw_parts().node_count, ..tree.raw_parts() };
        let bad_root = unsafe { COITree::<u32, u32>::from_borrowed(BorrowedParts { buf, offset: 0, parts }) };
        assert!(matches!(bad_root, Err(BorrowError::BadRoot { .. })));
    }

    #[test]
    fn empty_borrow_at_the_end_of_a_buffer_is_fine() {
        let buf: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(AlignedBuf::new(&[1, 2, 3], 0));
        let empty = unsafe { SliceStorage::<u64>::borrow(buf, 3, 0) }.unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn variant_constant_matches_cfg() {
        #[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
        assert_eq!(VARIANT, "avx");
        #[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
        assert_eq!(VARIANT, "neon");
        #[cfg(not(all(any(target_feature = "avx2", target_feature = "neon"), not(feature = "nosimd"))))]
        assert_eq!(VARIANT, "basic");
        assert_eq!(node_size::<u32, u32>() % node_align::<u32, u32>(), 0);
    }

    #[test]
    fn node_layout_is_as_compact_as_before() {
        // repr(C) with the SIMD lanes first keeps the size the default layout gave the nodes.
        #[cfg(all(target_feature = "avx2", not(feature = "nosimd")))]
        assert_eq!(
            (node_size::<u32, u32>(), node_size::<usize, u32>(), node_size::<(), u32>()),
            (128, 160, 96)
        );
        #[cfg(all(target_feature = "neon", not(feature = "nosimd")))]
        assert_eq!(
            (node_size::<u32, u32>(), node_size::<usize, u32>(), node_size::<(), u32>()),
            (64, 80, 48)
        );
        #[cfg(not(any(target_feature = "avx2", target_feature = "neon")))]
        assert_eq!(
            (node_size::<u32, u32>(), node_size::<usize, u32>(), node_size::<(), u32>()),
            (24, 32, 20)
        );
    }
}
