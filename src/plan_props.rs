//! Plan properties of the kernel nodes built with a struct literal (the vendored crate provides
//! no constructors for them, see vendor/PATCH.md, Patch 2).

use std::sync::Arc;

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::Result;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::{
    ChildrenPropertiesMode, ExecutionPlan, PlanProperties, ReplaceChildrenOptions,
};

/// Placeholder properties for a node built with a struct literal: right after building it,
/// `recompute_with_children()` recomputes them EXACTLY as the vendored code would (including
/// the correct `EmissionType`), so the caller does not need to know whether an operation is
/// `Incremental` or `Final`, and a locally built node cannot have a state that a node built
/// elsewhere (e.g. by a distributed executor) would not have.
pub fn placeholder_props(schema: SchemaRef) -> Arc<PlanProperties> {
    Arc::new(PlanProperties::new(
        EquivalenceProperties::new(schema),
        Partitioning::UnknownPartitioning(1),
        EmissionType::Incremental,
        Boundedness::Bounded,
    ))
}

/// Replacing the children with a recomputation of the plan properties - the counterpart of the
/// former `with_new_children()` (deprecated in DataFusion 55): `replace_children` with
/// `ChildrenPropertiesMode::Recompute` ends up in the vendored nodes' `with_new_children()`
/// for them, so the result is the same.
pub fn recompute_with_children(
    plan: Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    plan.replace_children(
        children,
        ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
    )
}
