//! Building an index once per host: the lock-file protocol of index modes `shared` and
//! `broadcast` (there "building" is writing the received index to the file).
//!
//! Every task of a query that needs the index calls `build_or_wait` on the same directory
//! (`BIO_INDEX_DIR/<query_id>/<kind>`, shared by all cluster processes on the host):
//!
//! 1. `index.arrow` exists -> it is loaded.
//! 2. Otherwise the task tries to create `index.lock` atomically (`create_new`). The one that
//!    succeeds builds the index into a temporary file and renames it to `index.arrow` (so the
//!    file appears complete); if the build fails it writes the error to `index.error`.
//! 3. The others wait for `index.arrow` or `index.error`, polling, at most `timeout`; a
//!    builder that dies before finishing leaves only the lock, and its waiters fail with a
//!    message after the timeout instead of hanging.
//!
//! `create_new` and `rename` are atomic on a local file system, so this works for the processes
//! of one host. Several hosts would need an atomic create on shared storage (e.g. a conditional
//! write to object storage) - not supported.

use std::fs::OpenOptions;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use datafusion::common::{DataFusionError, Result};

pub const LOCK_FILE: &str = "index.lock";
pub const INDEX_FILE: &str = "index.arrow";
pub const ERROR_FILE: &str = "index.error";
/// How long a task waits for another task's index build.
pub const DEFAULT_INDEX_WAIT: Duration = Duration::from_secs(600);
const POLL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildOutcome {
    /// This task built the index.
    Built,
    /// Another task built it.
    Loaded,
}

/// The path of the index file in `dir`, built by `build` in exactly one of the tasks that call
/// this on `dir` (see the module documentation). `build` writes the index to the path it is
/// given (a temporary file, renamed into place afterwards).
pub async fn build_or_wait<F, Fut>(dir: &Path, build: F, timeout: Duration) -> Result<(PathBuf, BuildOutcome)>
where
    F: FnOnce(PathBuf) -> Fut,
    Fut: Future<Output = Result<()>>,
{
    std::fs::create_dir_all(dir)?;
    let index = dir.join(INDEX_FILE);
    if index.exists() {
        return Ok((index, BuildOutcome::Loaded));
    }
    match OpenOptions::new().write(true).create_new(true).open(dir.join(LOCK_FILE)) {
        Ok(_) => {
            let building = dir.join(format!("{INDEX_FILE}.building"));
            // If this future is dropped before the build ends (a cancelled task), the waiters
            // learn it from the error file instead of waiting for the timeout.
            let mut guard = ErrorOnDrop { dir, armed: true };
            let result = build(building.clone()).await.and_then(|()| Ok(std::fs::rename(&building, &index)?));
            guard.armed = false;
            match result {
                Ok(()) => Ok((index, BuildOutcome::Built)),
                Err(e) => {
                    write_error(dir, &e.to_string());
                    let _ = std::fs::remove_file(&building);
                    Err(e)
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            // In index mode `broadcast` it owns this task's stream of the index, and the sender keeps
            // every chunk in memory for a stream that is open and not read.
            drop(build);
            wait_for(dir, &index, timeout).await.map(|path| (path, BuildOutcome::Loaded))
        }
        Err(e) => Err(e.into()),
    }
}

async fn wait_for(dir: &Path, index: &Path, timeout: Duration) -> Result<PathBuf> {
    let deadline = Instant::now() + timeout;
    loop {
        if index.exists() {
            return Ok(index.to_path_buf());
        }
        let error = dir.join(ERROR_FILE);
        if error.exists() {
            let message = std::fs::read_to_string(&error).unwrap_or_default();
            return Err(DataFusionError::Execution(format!(
                "building the index in {} failed in another task: {message}",
                dir.display()
            )));
        }
        if Instant::now() >= deadline {
            return Err(DataFusionError::Execution(format!(
                "timed out after {timeout:?} waiting for the index in {}: {LOCK_FILE} is there, \
                 but neither {INDEX_FILE} nor {ERROR_FILE} appeared (the building task may have died)",
                dir.display()
            )));
        }
        tokio::time::sleep(POLL).await;
    }
}

/// Writes the error file through a temporary file, so a waiter never reads half of it.
fn write_error(dir: &Path, message: &str) {
    let tmp = dir.join(format!("{ERROR_FILE}.tmp"));
    if std::fs::write(&tmp, message).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join(ERROR_FILE));
    }
}

struct ErrorOnDrop<'a> {
    dir: &'a Path,
    armed: bool,
}

impl Drop for ErrorOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            write_error(self.dir, "the task building the index stopped before it finished");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn one_builder_among_concurrent_tasks() {
        let dir = tempfile::tempdir().unwrap();
        let builds = Arc::new(AtomicUsize::new(0));
        let tasks: Vec<_> = (0..16)
            .map(|_| {
                let (dir, builds) = (dir.path().join("q").join("overlap"), Arc::clone(&builds));
                tokio::spawn(async move {
                    build_or_wait(
                        &dir,
                        |path| async move {
                            builds.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            std::fs::write(&path, b"index")?;
                            Ok(())
                        },
                        Duration::from_secs(10),
                    )
                    .await
                })
            })
            .collect();
        let mut outcomes = Vec::new();
        for task in tasks {
            outcomes.push(task.await.unwrap().unwrap());
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert_eq!(outcomes.iter().filter(|(_, o)| *o == BuildOutcome::Built).count(), 1);
        assert_eq!(outcomes.iter().filter(|(_, o)| *o == BuildOutcome::Loaded).count(), 15);
        let path = &outcomes[0].0;
        assert!(outcomes.iter().all(|(p, _)| p == path));
        assert_eq!(std::fs::read(path).unwrap(), b"index");
        // A task after the build only loads.
        let (_, outcome) =
            build_or_wait(path.parent().unwrap(), |_| async { unreachable!() }, Duration::from_secs(1))
                .await
                .unwrap();
        assert_eq!(outcome, BuildOutcome::Loaded);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn builder_error_propagates_to_waiters() {
        let dir = tempfile::tempdir().unwrap();
        let tasks: Vec<_> = (0..8)
            .map(|_| {
                let dir = dir.path().to_path_buf();
                tokio::spawn(async move {
                    build_or_wait(
                        &dir,
                        |_| async {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            Err(DataFusionError::Execution("boom while building".into()))
                        },
                        Duration::from_secs(10),
                    )
                    .await
                })
            })
            .collect();
        for task in tasks {
            let err = task.await.unwrap().unwrap_err().to_string();
            assert!(err.contains("boom while building"), "{err}");
        }
    }

    /// In index mode `broadcast` the builder owns a stream of the index: a task that waits must let
    /// go of it at once, or the sender keeps the whole index in memory for it.
    #[tokio::test]
    async fn waiting_task_drops_its_builder_before_it_waits() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LOCK_FILE), b"").unwrap();
        let owned = Arc::new(());
        let held = Arc::clone(&owned);
        let build = move |_| async move {
            drop(held);
            Ok(())
        };
        let mut waiting = std::pin::pin!(build_or_wait(dir.path(), build, Duration::from_secs(10)));
        assert!(futures::poll!(&mut waiting).is_pending());
        assert_eq!(Arc::strong_count(&owned), 1);
    }

    #[tokio::test]
    async fn stale_lock_times_out() {
        // A builder that died before writing the index leaves only the lock file.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LOCK_FILE), b"").unwrap();
        let t0 = Instant::now();
        let err = build_or_wait(dir.path(), |_| async { unreachable!() }, Duration::from_millis(200))
            .await
            .unwrap_err()
            .to_string();
        let waited = t0.elapsed();
        assert!(waited >= Duration::from_millis(200) && waited < Duration::from_secs(5), "{waited:?}");
        assert!(err.contains(LOCK_FILE) && err.contains("timed out"), "{err}");
    }
}
