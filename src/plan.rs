//! Planning of an operation, shared by the engines.
//!
//! An engine registers the tables of an operation in its bio session (`session.rs`), and
//! `plan_operation` builds the plan of one query: the indexed operations (overlap, nearest,
//! coverage, subtract) as one `IndexedProbeExec` over the probe input, merge as the two-phase
//! merge over it. Where the probe input comes from is the engine's part (`ProbeSource`): equal
//! row ranges of the files in Ballista, the batches a Sail task receives in Sail. The schema of
//! the result is the one of the vendored provider of the operation (`result_schema`), and the
//! kernels are the vendored ones - the algorithms (COITrees) are not reimplemented.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion::datasource::TableProvider;
use datafusion::error::{DataFusionError, Result};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::projection::ProjectionExpr;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::prelude::SessionContext;
use datafusion_bio_function_ranges::{
    CountOverlapsProvider, FilterOp, IntervalJoinExec, MergeProvider, NearestProvider,
    OverlapProvider, SubtractProvider,
};

use crate::indexed_probe::{IndexedProbeExec, ProbeOp};
use crate::plan_props::recompute_with_children;
use crate::session::{register_source, table_rows};
use crate::two_phase_merge::two_phase_merge;
use crate::types::{Cols, DistPayload, IndexMode, OverlapSide, TableRef};

/// The index of a query: its identifier (the key of the per-process index registry and the
/// name of the index directory), the index mode, the root of the index directories, and the
/// indexed side of overlap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexParams {
    pub query_id: u128,
    pub index_mode: IndexMode,
    pub index_dir: PathBuf,
    pub overlap_side: OverlapSide,
}

/// Where an engine's probe input comes from: the plan whose partitions are the parts of the
/// probe input, one per task (the interval columns `cols` are those of the operation).
#[async_trait]
pub trait ProbeSource: Send + Sync {
    async fn probe_plan(&self, table: &TableRef, cols: &Cols) -> Result<Arc<dyn ExecutionPlan>>;
}

fn filter_op(strict: bool) -> FilterOp {
    if strict { FilterOp::Strict } else { FilterOp::Weak }
}

/// The vendored provider of the operation over the tables of `payload`, registered in `session`
/// (`register_source`; tables the engine registered itself under the same names are kept).
/// The plan of an operation is `plan_operation`; the provider gives its result schema and, for
/// overlap, the kernel template.
pub async fn vendored_provider(
    session: &Arc<SessionContext>,
    payload: &DistPayload,
) -> Result<Arc<dyn TableProvider>> {
    for t in payload.tables() {
        register_source(session, t).await?;
    }
    let schema_of = |name: &str| {
        let session = Arc::clone(session);
        let name = name.to_string();
        async move { Ok::<_, DataFusionError>(session.table(&name).await?.schema().as_arrow().clone()) }
    };
    Ok(match payload {
        DistPayload::Overlap { left, right, cols, strict } => Arc::new(OverlapProvider::new(
            Arc::clone(session),
            left.name.clone(),
            right.name.clone(),
            schema_of(&left.name).await?,
            schema_of(&right.name).await?,
            cols.as_vec(),
            cols.as_vec(),
            filter_op(*strict),
        )),
        DistPayload::Merge { table, cols, min_dist, strict } => Arc::new(MergeProvider::new(
            Arc::clone(session),
            table.name.clone(),
            cols.as_tuple(),
            *min_dist,
            filter_op(*strict),
        )),
        DistPayload::Subtract { left, right, lcols, rcols, strict } => Arc::new(SubtractProvider::new(
            Arc::clone(session),
            left.name.clone(),
            right.name.clone(),
            lcols.as_tuple(),
            rcols.as_tuple(),
            filter_op(*strict),
            schema_of(&left.name).await?,
        )),
        DistPayload::Nearest {
            left,
            right,
            lcols,
            rcols,
            strict,
            k,
            include_overlaps,
            compute_distance,
        } => Arc::new(NearestProvider::new(
            Arc::clone(session),
            left.name.clone(),
            right.name.clone(),
            schema_of(&left.name).await?,
            schema_of(&right.name).await?,
            lcols.as_vec(),
            rcols.as_vec(),
            filter_op(*strict),
            *include_overlaps,
            *k as usize,
            *compute_distance,
        )),
        // Only its schema is used (the plan is `IndexedProbeExec`): the right table's columns
        // and the coverage/count column.
        DistPayload::Coverage { left, right, lcols, rcols, strict, coverage } => {
            Arc::new(CountOverlapsProvider::new(
                Arc::clone(session),
                left.name.clone(),
                right.name.clone(),
                schema_of(&right.name).await?,
                lcols.as_vec(),
                rcols.as_vec(),
                filter_op(*strict),
                *coverage,
            ))
        }
    })
}

/// The schema of the operation's result (the schema of its vendored provider).
pub async fn result_schema(session: &Arc<SessionContext>, payload: &DistPayload) -> Result<SchemaRef> {
    Ok(vendored_provider(session, payload).await?.schema())
}

/// The plan of one query of `payload` (without a result sink): see the module documentation.
/// `session` is the engine's bio session (the tables of `payload` are registered in it if they
/// are not yet), `state` the state the overlap template is planned with.
pub async fn plan_operation(
    session: &Arc<SessionContext>,
    state: &dyn Session,
    payload: &DistPayload,
    probe: &dyn ProbeSource,
    index: &IndexParams,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = result_schema(session, payload).await?;
    let planner = Planner { session, state, probe, index, schema };
    match payload {
        DistPayload::Overlap { left, right, cols, strict } => planner.overlap(left, right, cols, *strict).await,
        // The provider's convention: `left` is indexed (df2 of the scenario), `right` probed.
        DistPayload::Nearest { left, right, lcols, rcols, strict, k, include_overlaps, compute_distance } => {
            let op = ProbeOp::Nearest {
                k: *k,
                include_overlaps: *include_overlaps,
                compute_distance: *compute_distance,
                strict: *strict,
            };
            planner.indexed(op, left, lcols, right, rcols, false).await
        }
        DistPayload::Coverage { left, right, lcols, rcols, strict, coverage } => {
            let op = ProbeOp::Coverage { coverage: *coverage, strict: *strict };
            planner.indexed(op, left, lcols, right, rcols, true).await
        }
        DistPayload::Merge { table, cols, min_dist, strict } => {
            let input = probe.probe_plan(table, cols).await?;
            two_phase_merge(input, cols.clone(), *min_dist, *strict)
        }
        // Here `left` is df1 (probed, streamed) and `right` df2 (indexed).
        DistPayload::Subtract { left, right, lcols, rcols, strict } => {
            let op = ProbeOp::Subtract { strict: *strict };
            planner.indexed(op, right, rcols, left, lcols, true).await
        }
    }
}

/// The parameters of one `plan_operation` call.
struct Planner<'a> {
    session: &'a Arc<SessionContext>,
    state: &'a dyn Session,
    probe: &'a dyn ProbeSource,
    index: &'a IndexParams,
    schema: SchemaRef,
}

impl Planner<'_> {
    fn node(
        &self,
        op: ProbeOp,
        indexed: &TableRef,
        indexed_cols: &Cols,
        probe: Arc<dyn ExecutionPlan>,
        probe_cols: &Cols,
        template: Arc<dyn ExecutionPlan>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(IndexedProbeExec::try_new(
            op,
            self.index.query_id,
            self.index.index_mode,
            self.index.index_dir.clone(),
            indexed.clone(),
            indexed_cols.clone(),
            probe,
            probe_cols.clone(),
            Arc::clone(&self.schema),
            template,
        )?))
    }

    /// nearest, coverage or subtract in one stage (`indexed_probe.rs`): `indexed` is the index,
    /// its scan the node's template (only the interval columns when `intervals_only`: coverage
    /// and subtract keep no rows of it); `probe` is the probe input of the engine.
    async fn indexed(
        &self,
        op: ProbeOp,
        indexed: &TableRef,
        indexed_cols: &Cols,
        probe: &TableRef,
        probe_cols: &Cols,
        intervals_only: bool,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let table = self.session.table(&indexed.name).await?;
        let table = if intervals_only {
            table.select_columns(&[&indexed_cols.0, &indexed_cols.1, &indexed_cols.2])?
        } else {
            table
        };
        let template = table.create_physical_plan().await?;
        let probe_plan = self.probe.probe_plan(probe, probe_cols).await?;
        self.node(op, indexed, indexed_cols, probe_plan, probe_cols, template)
    }

    /// Overlap in one stage (`indexed_probe.rs`): the indexed side chosen by
    /// `IndexParams::overlap_side`, the other side is the probe input of the engine.
    async fn overlap(&self, df1: &TableRef, df2: &TableRef, cols: &Cols, strict: bool) -> Result<Arc<dyn ExecutionPlan>> {
        let swapped = overlap_indexes_df1(self.index.overlap_side, df1, df2).await?;
        let (indexed, probe) = if swapped { (df1, df2) } else { (df2, df1) };
        let probe_plan = self.probe.probe_plan(probe, cols).await?;
        let template = overlap_template(
            self.session,
            self.state,
            indexed,
            probe,
            cols,
            filter_op(strict),
            swapped,
            &self.schema,
            &probe_plan.schema(),
        )
        .await?;
        self.node(ProbeOp::Overlap { swapped, strict }, indexed, cols, probe_plan, cols, template)
    }
}

/// `plan` restricted to the columns `projection` selects (`TableProvider::scan` must return
/// the projected schema). Selecting columns does not copy data.
pub fn project_columns(
    plan: Arc<dyn ExecutionPlan>,
    projection: Option<&Vec<usize>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let Some(indices) = projection else {
        return Ok(plan);
    };
    let schema = plan.schema();
    if indices.iter().copied().eq(0..schema.fields().len()) {
        return Ok(plan);
    }
    let exprs = indices.iter().map(|&i| {
        let name = schema.field(i).name();
        ProjectionExpr::new(Arc::new(Column::new(name, i)), name.clone())
    });
    Ok(Arc::new(ProjectionExec::try_new(exprs, plan)?))
}

/// Overlap with the indexed side chosen by `side`: the smaller input (by the row counts in the
/// Parquet footers; a tie or an input without footers, e.g. CSV, -> df2) or always df2.
pub async fn overlap_indexes_df1(side: OverlapSide, df1: &TableRef, df2: &TableRef) -> Result<bool> {
    if side == OverlapSide::Right {
        return Ok(false);
    }
    Ok(match (table_rows(df1).await?, table_rows(df2).await?) {
        (Some(rows1), Some(rows2)) => rows1 < rows2,
        _ => false,
    })
}

/// A kernel template runs per task on the task's part of the probe input, so it may only
/// project columns above the kernel, and the kernel's probe input must be the empty stand-in
/// with exactly the schema of the probe plan (the kernel's expressions refer to its columns by
/// position). A repartition, coalesce or merge on that path would remix or merge the parts.
fn check_template(template: &Arc<dyn ExecutionPlan>, probe_schema: &SchemaRef) -> Result<()> {
    let mut node = template;
    while node.downcast_ref::<ProjectionExec>().is_some() {
        node = node.children()[0];
    }
    let join = node.downcast_ref::<IntervalJoinExec>().ok_or_else(|| {
        DataFusionError::Internal(format!("kernel template: {} above the kernel", node.name()))
    })?;
    check_probe_path(&join.right, probe_schema)
}

/// The probe side of a kernel template must be the empty stand-in with exactly the schema of
/// the probe plan (see `check_template`).
pub fn check_probe_path(plan: &Arc<dyn ExecutionPlan>, probe_schema: &SchemaRef) -> Result<()> {
    if plan.downcast_ref::<EmptyExec>().is_none() {
        return Err(DataFusionError::Internal(format!(
            "kernel template: {} between the kernel and the probe input",
            plan.name()
        )));
    }
    if plan.schema().fields() != probe_schema.fields() {
        return Err(DataFusionError::Internal(format!(
            "kernel template: the probe stand-in has schema {:?}, the probe input {:?}",
            plan.schema(),
            probe_schema
        )));
    }
    Ok(())
}

/// The template of the overlap kernel (see `indexed_probe.rs`): the plan `OverlapProvider`
/// makes with `indexed` as the build side of the interval join, the probe side replaced by an
/// empty stand-in, and - when df1 is indexed - a projection that puts the columns back in the
/// order and under the names of the result (`left_*` = df1, `right_*` = df2). Selecting and
/// renaming columns does not copy data.
#[allow(clippy::too_many_arguments)]
async fn overlap_template(
    session: &Arc<SessionContext>,
    state: &dyn Session,
    indexed: &TableRef,
    probe: &TableRef,
    cols: &Cols,
    filter_op: FilterOp,
    swapped: bool,
    result_schema: &SchemaRef,
    probe_schema: &SchemaRef,
) -> Result<Arc<dyn ExecutionPlan>> {
    let schema_of = |name: &str| {
        let session = Arc::clone(session);
        let name = name.to_string();
        async move { Ok::<_, DataFusionError>(session.table(&name).await?.schema().as_arrow().clone()) }
    };
    // OverlapProvider(left = a, right = b) builds on b (its SQL reads `FROM b, a`).
    let provider = OverlapProvider::new(
        Arc::clone(session),
        probe.name.clone(),
        indexed.name.clone(),
        schema_of(&probe.name).await?,
        schema_of(&indexed.name).await?,
        cols.as_vec(),
        cols.as_vec(),
        filter_op,
    );
    let plan = provider.scan(state, None, &[], None).await?;
    let template = plan
        .transform_up(|node| {
            let Some(join) = node.downcast_ref::<IntervalJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            let stand_in: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(join.right.schema()));
            let left = Arc::clone(&join.left);
            Ok(Transformed::yes(recompute_with_children(node, vec![left, stand_in])?))
        })
        .data()?;
    let template = if swapped {
        // The provider named the probe side (df2) `left_*` and the indexed side (df1) `right_*`.
        let from = template.schema();
        let exprs = result_schema
            .fields()
            .iter()
            .map(|field| {
                let name = field.name();
                let source = match name.strip_prefix("left_") {
                    Some(rest) => format!("right_{rest}"),
                    None => format!("left_{}", name.strip_prefix("right_").unwrap_or(name)),
                };
                let index = from.index_of(&source)?;
                Ok(ProjectionExpr::new(Arc::new(Column::new(&source, index)), name.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Arc::new(ProjectionExec::try_new(exprs, template)?) as Arc<dyn ExecutionPlan>
    } else {
        template
    };
    check_template(&template, probe_schema)?;
    if template.schema().fields() != result_schema.fields() {
        return Err(DataFusionError::Internal(format!(
            "overlap template schema {:?} differs from the result schema {:?}",
            template.schema(),
            result_schema
        )));
    }
    Ok(template)
}

#[cfg(test)]
mod template_tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_expr::Partitioning;
    use datafusion::physical_plan::repartition::RepartitionExec;

    fn schema(names: &[&str]) -> SchemaRef {
        Arc::new(Schema::new(names.iter().map(|n| Field::new(*n, DataType::Int32, true)).collect::<Vec<_>>()))
    }

    #[test]
    fn template_must_probe_a_stand_in_of_the_probe_schema() {
        let probe = schema(&["a", "b"]);
        let ok: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&probe)));
        check_probe_path(&ok, &probe).unwrap();
        let other: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema(&["b", "a"])));
        assert!(check_probe_path(&other, &probe).is_err());
        // A repartition between the kernel and the probe would remix the task's part.
        let mixed: Arc<dyn ExecutionPlan> =
            Arc::new(RepartitionExec::try_new(Arc::clone(&ok), Partitioning::RoundRobinBatch(4)).unwrap());
        let err = check_probe_path(&mixed, &probe).unwrap_err().to_string();
        assert!(err.contains("RepartitionExec"), "{err}");
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::session::bio_session;
    use crate::test_util::parquet_dir;
    use crate::two_phase_merge::{FinalMergeExec, PartialMergeExec};
    use crate::types::DistOp;
    use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;

    /// A probe source that hands out an empty leaf with the table's schema and remembers it.
    struct StubProbe {
        session: Arc<SessionContext>,
        given: Mutex<Vec<(String, Arc<dyn ExecutionPlan>)>>,
    }

    #[async_trait]
    impl ProbeSource for StubProbe {
        async fn probe_plan(&self, table: &TableRef, _cols: &Cols) -> Result<Arc<dyn ExecutionPlan>> {
            let schema = self.session.table(&table.name).await?.schema().as_arrow().clone();
            let leaf: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(schema)));
            self.given.lock().unwrap().push((table.name.clone(), Arc::clone(&leaf)));
            Ok(leaf)
        }
    }

    /// Every operation reads its probe input from the engine's `ProbeSource`: the indexed ones
    /// as the child of one `IndexedProbeExec`, merge under `FinalMerge(SortPreservingMerge(PartialMerge))`.
    #[tokio::test]
    async fn plan_operation_uses_the_probe_source() {
        let tmp = tempfile::tempdir().unwrap();
        let a = parquet_dir(&tmp.path().join("a"), 400, 1);
        let b = parquet_dir(&tmp.path().join("b"), 800, 2);
        let cols = Cols("contig".into(), "pos_start".into(), "pos_end".into());
        let (df1, df2) = (TableRef::new("df1", &a), TableRef::new("df2", &b));
        let pair = |l: &TableRef, r: &TableRef| (l.clone(), r.clone(), cols.clone(), cols.clone());
        let cases = [
            // (payload, overlap side, the probed table, overlap swapped)
            (DistPayload::Overlap { left: df1.clone(), right: df2.clone(), cols: cols.clone(), strict: true }, OverlapSide::Right, "df1", false),
            // df1 has fewer rows: it is indexed, df2 probed.
            (DistPayload::Overlap { left: df1.clone(), right: df2.clone(), cols: cols.clone(), strict: true }, OverlapSide::Smaller, "df2", true),
            {
                let (left, right, lcols, rcols) = pair(&df2, &df1);
                (DistPayload::Nearest { left, right, lcols, rcols, strict: true, k: 1, include_overlaps: true, compute_distance: true }, OverlapSide::Right, "df1", false)
            },
            {
                let (left, right, lcols, rcols) = pair(&df2, &df1);
                (DistPayload::Coverage { left, right, lcols, rcols, strict: true, coverage: true }, OverlapSide::Right, "df1", false)
            },
            {
                let (left, right, lcols, rcols) = pair(&df1, &df2);
                (DistPayload::Subtract { left, right, lcols, rcols, strict: true }, OverlapSide::Right, "df1", false)
            },
            (DistPayload::Merge { table: df1.clone(), cols: cols.clone(), min_dist: 0, strict: true }, OverlapSide::Right, "df1", false),
        ];
        for (payload, overlap_side, probed, swapped) in cases {
            let session = bio_session(4);
            let probe = StubProbe { session: Arc::clone(&session), given: Mutex::new(Vec::new()) };
            let index = IndexParams {
                query_id: 7,
                index_mode: IndexMode::Local,
                index_dir: tmp.path().join("index"),
                overlap_side,
            };
            let plan = plan_operation(&session, &session.state(), &payload, &probe, &index).await.unwrap();
            let given = probe.given.lock().unwrap();
            assert_eq!(given.len(), 1, "{:?}: one probe plan", payload.op());
            let (name, leaf) = &given[0];
            assert_eq!(name, probed, "{:?}/{overlap_side:?}", payload.op());
            if payload.op() == DistOp::Merge {
                let last = plan.downcast_ref::<FinalMergeExec>().expect("merge ends with FinalMergeExec");
                let sorted = last.children()[0];
                assert!(sorted.downcast_ref::<SortPreservingMergeExec>().is_some(), "{}", sorted.name());
                let partial = sorted.children()[0];
                assert!(partial.downcast_ref::<PartialMergeExec>().is_some(), "{}", partial.name());
                assert!(Arc::ptr_eq(partial.children()[0], leaf));
            } else {
                let node = plan.downcast_ref::<IndexedProbeExec>().expect("one IndexedProbeExec");
                assert!(Arc::ptr_eq(node.children()[0], leaf), "{:?}", payload.op());
                if let ProbeOp::Overlap { swapped: s, .. } = node.op {
                    assert_eq!(s, swapped);
                }
                assert_eq!(node.query_id, 7);
                assert_eq!(node.index_mode, IndexMode::Local);
            }
        }
    }
}
