// LOGIC PATCH (ballista-genomics): this whole module is an addition to coitrees 0.4.0 (see
// vendor/PATCH.md, "LOGIC PATCHES"). A tree's nodes are held either in an owned `Vec` (as
// upstream) or in a shared, read-only byte buffer - an index file mapped into memory and used
// by every task of a process without a copy. The tree algorithms receive the nodes as a slice
// `&[IntervalNode]` in both cases and are not changed. `SliceStorage` and `Plain` are public:
// the nearest and count indexes of datafusion-bio-function-ranges keep their arrays the same way.

use std::fmt;
use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::Deref;
use std::sync::Arc;

/// An array owned (built in this process) or borrowed from a shared buffer; dereferences to a
/// slice either way. Borrowed storage is made only by the checked `borrow`:
///
/// ```compile_fail
/// use std::sync::Arc;
/// let buf: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(Vec::<u8>::new());
/// let bad: coitrees::SliceStorage<u32> =
///     coitrees::SliceStorage::Borrowed { _buf: buf, ptr: 8 as *const u32, len: 1000 };
/// ```
pub struct SliceStorage<N>(Inner<N>);

/// Private, so that a borrowed pointer cannot be made without the checks of `borrow`.
enum Inner<N> {
    Owned(Vec<N>),
    Borrowed {
        /// Keeps the bytes alive; never written.
        _buf: Arc<dyn AsRef<[u8]> + Send + Sync>,
        ptr: *const N,
        len: usize,
    },
}

impl<N> SliceStorage<N> {
    /// An owned array (as upstream's `Vec`).
    pub fn owned(values: Vec<N>) -> Self {
        SliceStorage(Inner::Owned(values))
    }
}

impl<N> From<Vec<N>> for SliceStorage<N> {
    fn from(values: Vec<N>) -> Self {
        SliceStorage::owned(values)
    }
}

impl<N> Deref for SliceStorage<N> {
    type Target = [N];

    #[inline(always)]
    fn deref(&self) -> &[N] {
        match &self.0 {
            Inner::Owned(nodes) => nodes,
            // SAFETY: `borrow` checked that `len` values starting at `ptr` lie inside the
            // buffer and that `ptr` is aligned; `_buf` keeps the buffer alive and immutable.
            Inner::Borrowed { ptr, len, .. } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl<N: Clone> Clone for SliceStorage<N> {
    fn clone(&self) -> Self {
        SliceStorage(match &self.0 {
            Inner::Owned(nodes) => Inner::Owned(nodes.clone()),
            Inner::Borrowed { _buf, ptr, len } => Inner::Borrowed { _buf: Arc::clone(_buf), ptr: *ptr, len: *len },
        })
    }
}

// SAFETY: borrowed nodes are only read, and the buffer that holds them is `Send + Sync`.
unsafe impl<N: Send + Sync> Send for SliceStorage<N> {}
unsafe impl<N: Send + Sync> Sync for SliceStorage<N> {}

/// The shape of a tree next to its node bytes (`node_bytes`): enough to use the bytes as the
/// tree again (`from_borrowed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawParts {
    /// Nodes in the node array.
    pub node_count: usize,
    /// Intervals in the tree.
    pub len: usize,
    pub root_idx: usize,
    pub height: usize,
}

/// Node bytes inside a shared buffer: `parts.node_count` nodes starting at `offset`.
#[derive(Clone)]
pub struct BorrowedParts {
    /// The buffer must return the same bytes on every call and outlive every tree built on it
    /// (the tree keeps a reference).
    pub buf: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub offset: usize,
    pub parts: RawParts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BorrowError {
    /// The nodes would start at an address not aligned for the node type (an Arrow IPC reader
    /// without `require_alignment`, a wrong offset).
    Misaligned { address: usize, align: usize },
    /// The buffer is shorter than the nodes.
    OutOfBounds { needed: usize, available: usize },
    /// The root index is outside the node array.
    BadRoot { root_idx: usize, node_count: usize },
}

impl fmt::Display for BorrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BorrowError::Misaligned { address, align } => {
                write!(f, "tree nodes at address {address:#x} are not aligned to {align} bytes")
            }
            BorrowError::OutOfBounds { needed, available } => {
                write!(f, "tree nodes need {needed} bytes, the buffer has {available}")
            }
            BorrowError::BadRoot { root_idx, node_count } => {
                write!(f, "tree root {root_idx} outside {node_count} nodes")
            }
        }
    }
}

impl std::error::Error for BorrowError {}

impl<N> SliceStorage<N> {
    /// `len` values of type `N` at `offset` in `buf`, after checking bounds and alignment.
    ///
    /// # Safety
    /// The bytes must be valid values of `N` (written by `plain_bytes` or `node_bytes` from
    /// values of the same type on the same platform); `buf` must return the same bytes on every
    /// call.
    pub unsafe fn borrow(
        buf: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
        len: usize,
    ) -> Result<Self, BorrowError> {
        if len == 0 {
            // Nothing to read: no bounds or alignment to check (an empty array may sit at the
            // very end of a buffer, where the end pointer need not be aligned).
            return Ok(SliceStorage::owned(Vec::new()));
        }
        let bytes: &[u8] = (*buf).as_ref();
        let needed = len
            .checked_mul(size_of::<N>())
            .and_then(|n| n.checked_add(offset))
            .unwrap_or(usize::MAX);
        if needed > bytes.len() {
            return Err(BorrowError::OutOfBounds { needed, available: bytes.len() });
        }
        let ptr = bytes[offset..].as_ptr();
        if (ptr as usize) % align_of::<N>() != 0 {
            return Err(BorrowError::Misaligned { address: ptr as usize, align: align_of::<N>() });
        }
        Ok(SliceStorage(Inner::Borrowed { _buf: buf, ptr: ptr as *const N, len }))
    }
}

/// Borrowed storage of a tree's nodes, after checking bounds, alignment and the root.
pub(crate) fn borrow_nodes<N>(parts: BorrowedParts) -> Result<SliceStorage<N>, BorrowError> {
    let count = parts.parts.node_count;
    if count > 0 && parts.parts.root_idx >= count {
        return Err(BorrowError::BadRoot { root_idx: parts.parts.root_idx, node_count: count });
    }
    // SAFETY: the caller of `from_borrowed` vouches for the bytes being a node image.
    unsafe { SliceStorage::borrow(parts.buf, parts.offset, count) }
}

/// Plain data: every byte of a value is part of a field (no padding) and every bit pattern
/// read back from those bytes is a valid value, so a slice of it can be written as bytes and
/// borrowed back.
///
/// # Safety
/// Implement only for types with no padding and no pointers.
pub unsafe trait Plain: Copy + Send + Sync + 'static {}

unsafe impl Plain for () {}
unsafe impl Plain for u16 {}
unsafe impl Plain for i32 {}
unsafe impl Plain for u32 {}
unsafe impl Plain for i64 {}
unsafe impl Plain for u64 {}
unsafe impl Plain for usize {}
// `Interval` is `#[repr(C)]` (interval.rs): two `i32` and the metadata, no padding when the
// metadata is 4 or 8 bytes wide or zero-sized.
unsafe impl Plain for crate::Interval<usize> {}
unsafe impl Plain for crate::Interval<u32> {}
unsafe impl Plain for crate::Interval<()> {}

/// The bytes of a slice of plain data (no copy). A tree's node bytes need plain metadata too -
/// a tuple has padding:
///
/// ```compile_fail
/// use coitrees::{COITree, Interval, IntervalTree};
/// let tree: COITree<(u8, u32), u32> = COITree::new([Interval::new(1, 2, (0u8, 0u32))].iter());
/// let _ = tree.node_bytes();
/// ```
pub fn plain_bytes<T: Plain>(values: &[T]) -> &[u8] {
    // SAFETY: `T: Plain` has no padding, so every byte of the slice is initialized.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

/// The memory image of `nodes`: each node is written field by field (`image`) into a zeroed
/// node, so the padding bytes between fields are zeros rather than uninitialized memory, and
/// then copied out. A copy, made only when an index is written.
pub(crate) fn image_bytes<N>(nodes: &[N], image: impl Fn(&N, *mut N)) -> Vec<u8> {
    let size = size_of::<N>();
    let mut out = vec![0u8; nodes.len() * size];
    for (node, chunk) in nodes.iter().zip(out.chunks_exact_mut(size.max(1))) {
        let mut img = MaybeUninit::<N>::zeroed();
        image(node, img.as_mut_ptr());
        // SAFETY: every byte of `img` is initialized: zeroed first, then fields written over.
        unsafe { std::ptr::copy_nonoverlapping(img.as_ptr() as *const u8, chunk.as_mut_ptr(), size) };
    }
    out
}
