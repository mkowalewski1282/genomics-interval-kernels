//! The label of a task in the names of what it leaves behind (result files, result streams).
//!
//! An engine whose `TaskContext` carries a task id needs nothing (Ballista: `TID job/stage.attempt/
//! task.attempt`; sail-genomics numbers its tasks). An engine that does not set one
//! (datafusion-distributed) puts a `TaskLabel` into the session of the task; without it every task
//! of a query would be `local`, and the tasks would name their files alike.

use datafusion::execution::TaskContext;

/// The label of a task, an extension of its session's configuration (`SessionConfig::with_extension`);
/// unique among the tasks of a stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskLabel(pub String);

/// The label of the task `context` belongs to: its `TaskLabel`, without one its task id.
pub fn task_label(context: &TaskContext) -> Option<String> {
    match context.session_config().get_extension::<TaskLabel>() {
        Some(label) => Some(label.0.clone()),
        None => context.task_id(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use datafusion::prelude::{SessionConfig, SessionContext};

    /// A task context as an engine builds it: with a task id, with a label, with both, with neither.
    fn context(task_id: Option<&str>, label: Option<&str>) -> TaskContext {
        let mut config = SessionConfig::new();
        if let Some(label) = label {
            config = config.with_extension(Arc::new(TaskLabel(label.into())));
        }
        let session = SessionContext::new().task_ctx();
        TaskContext::new(
            task_id.map(String::from),
            "session".into(),
            config,
            Default::default(),
            Default::default(),
            Default::default(),
            Default::default(),
            session.runtime_env(),
        )
    }

    #[test]
    fn label_of_the_session_wins_over_the_task_id() {
        assert_eq!(task_label(&context(Some("TID 7"), Some("label"))).as_deref(), Some("label"));
        assert_eq!(task_label(&context(None, Some("label"))).as_deref(), Some("label"));
    }

    #[test]
    fn task_id_is_used_without_a_label() {
        assert_eq!(task_label(&context(Some("TID 7"), None)).as_deref(), Some("TID 7"));
        assert_eq!(task_label(&context(None, None)), None);
    }
}
