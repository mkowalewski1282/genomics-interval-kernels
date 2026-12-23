//! The types shared by the engines: the operations and their parameters, the result modes and
//! the index options. Data only - how an engine carries them (a codec, a request dictionary) is
//! the engine's business.

/// An interval operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistOp {
    Overlap = 0,
    Merge = 1,
    Subtract = 2,
    Nearest = 3,
    Coverage = 4,
}

impl DistOp {
    pub const ALL: [DistOp; 5] = [
        DistOp::Overlap,
        DistOp::Merge,
        DistOp::Subtract,
        DistOp::Nearest,
        DistOp::Coverage,
    ];

    /// The operation named as on the command line of the benchmark (`overlap`, `merge`, ...).
    pub fn from_cli(s: &str) -> Option<Self> {
        Some(match s {
            "overlap" => DistOp::Overlap,
            "merge" => DistOp::Merge,
            "subtract" => DistOp::Subtract,
            "nearest" => DistOp::Nearest,
            "coverage" => DistOp::Coverage,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DistOp::Overlap => "overlap",
            DistOp::Merge => "merge",
            DistOp::Subtract => "subtract",
            DistOp::Nearest => "nearest",
            DistOp::Coverage => "coverage",
        }
    }
}

/// A table of an operation: a logical name + a path (a Parquet file, a directory of Parquet
/// files, or a CSV file for the small test data).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableRef {
    pub name: String,
    pub path: String,
}

impl TableRef {
    pub fn new(name: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
        }
    }
}

/// A triple of column names (contig, start, end).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cols(pub String, pub String, pub String);

impl Cols {
    pub fn as_tuple(&self) -> (String, String, String) {
        (self.0.clone(), self.1.clone(), self.2.clone())
    }

    pub fn as_refs(&self) -> (&str, &str, &str) {
        (&self.0, &self.1, &self.2)
    }

    pub fn as_vec(&self) -> Vec<String> {
        vec![self.0.clone(), self.1.clone(), self.2.clone()]
    }
}

/// The parameters of an operation - the constructor arguments of the vendored providers.
///
/// Conventions (those of the vendored providers): in nearest and coverage `left` is the indexed
/// table (df2 of a benchmark scenario) and `right` the probed one (df1); in overlap and subtract
/// `left` is df1 and `right` df2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DistPayload {
    Overlap {
        left: TableRef,
        right: TableRef,
        cols: Cols,
        strict: bool,
    },
    Merge {
        table: TableRef,
        cols: Cols,
        min_dist: i64,
        strict: bool,
    },
    Subtract {
        left: TableRef,
        right: TableRef,
        lcols: Cols,
        rcols: Cols,
        strict: bool,
    },
    Nearest {
        left: TableRef,
        right: TableRef,
        lcols: Cols,
        rcols: Cols,
        strict: bool,
        k: u32,
        include_overlaps: bool,
        compute_distance: bool,
    },
    Coverage {
        left: TableRef,
        right: TableRef,
        lcols: Cols,
        rcols: Cols,
        strict: bool,
        coverage: bool,
    },
}

impl DistPayload {
    pub fn op(&self) -> DistOp {
        match self {
            DistPayload::Overlap { .. } => DistOp::Overlap,
            DistPayload::Merge { .. } => DistOp::Merge,
            DistPayload::Subtract { .. } => DistOp::Subtract,
            DistPayload::Nearest { .. } => DistOp::Nearest,
            DistPayload::Coverage { .. } => DistOp::Coverage,
        }
    }

    /// The interval columns. The engines take one triple for both inputs, so `lcols` and
    /// `rcols` are always equal.
    pub fn cols(&self) -> &Cols {
        match self {
            DistPayload::Overlap { cols, .. } | DistPayload::Merge { cols, .. } => cols,
            DistPayload::Subtract { lcols, .. }
            | DistPayload::Nearest { lcols, .. }
            | DistPayload::Coverage { lcols, .. } => lcols,
        }
    }

    /// All the tables the operation reads.
    pub fn tables(&self) -> Vec<&TableRef> {
        match self {
            DistPayload::Overlap { left, right, .. } => vec![left, right],
            DistPayload::Merge { table, .. } => vec![table],
            DistPayload::Subtract { left, right, .. } => vec![left, right],
            DistPayload::Nearest { left, right, .. } => vec![left, right],
            DistPayload::Coverage { left, right, .. } => vec![left, right],
        }
    }
}

/// What the last stage hands to the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultMode {
    /// The whole result (correctness tests, writing the result out).
    Full,
    /// Result mode A, measured runs: one row per partition with its row count.
    Count,
    /// Result mode A, validation runs: the row count and the additive checksum of the partition.
    Checksum,
    /// The result is streamed to the client while it is computed; every partition returns one
    /// row with its row count.
    Stream,
    /// Every partition of the last stage writes its part of the result to its own Parquet file
    /// (`result_parquet`) and returns one row with its row count. Kept last: the position of a
    /// mode is its tag in encoded query options.
    Parquet,
}

impl ResultMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ResultMode::Full => "full",
            ResultMode::Count => "count",
            ResultMode::Checksum => "checksum",
            ResultMode::Stream => "stream",
            ResultMode::Parquet => "parquet",
        }
    }

    /// Modes `count` and `checksum`: the result stays with the data (`ResultSinkExec`).
    pub fn is_mode_a(self) -> bool {
        matches!(self, ResultMode::Count | ResultMode::Checksum)
    }

    /// The query returns one summary row `{rows, checksum}` per partition of the last stage
    /// instead of the result: mode A, mode `stream` and mode `parquet`.
    pub fn returns_summary(self) -> bool {
        self != ResultMode::Full
    }
}

/// Where the tasks get the index from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexMode {
    /// Built once per query, written to a file in the index directory, mapped by every process.
    Shared,
    /// Built by every process on its own, in memory.
    Local,
    /// Built once per query by a node of its own (`IndexBuildExec`) and sent by the engine to every
    /// host, which keeps it in a file in the index directory, mapped by its processes. Kept last:
    /// the position of a mode is its tag in encoded query options.
    Broadcast,
}

impl IndexMode {
    pub fn as_str(self) -> &'static str {
        match self {
            IndexMode::Shared => "shared",
            IndexMode::Local => "local",
            IndexMode::Broadcast => "broadcast",
        }
    }
}

/// The indexed side of overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapSide {
    /// The input with fewer rows (a tie -> df2).
    Smaller,
    /// Always df2, as polars-bio does.
    Right,
}

impl OverlapSide {
    pub fn as_str(self) -> &'static str {
        match self {
            OverlapSide::Smaller => "smaller",
            OverlapSide::Right => "right",
        }
    }
}
