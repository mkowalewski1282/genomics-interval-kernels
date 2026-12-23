//! The per-process index registry.
//!
//! The tasks of a query in one executor process share one index per kind: the first task
//! loads it (mode `shared`) or builds it (mode `local`), the others wait for it and get the same
//! `Arc`. The registry holds the indexes of one query - the current one. When a task of another
//! query arrives, the previous query's entries are dropped (their memory is freed once its last
//! task drops its `Arc`), so memory does not grow from query to query. The index files are not
//! removed here: another process may still be building or reading them (queries interleaved
//! across executors); the engine that issued a query removes its directory when the query ends.
//! Tasks of two queries interleaved in one process
//! evict each other's in-memory index and load it again (correct, but slower).

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use datafusion::common::Result;
use tokio::sync::OnceCell;

use crate::index_file::{IndexData, IndexKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexKey {
    pub query_id: u128,
    pub kind: IndexKind,
}

/// The index directory of a query: `index_dir/<query_id as 32 hex digits>`.
pub fn query_dir(index_dir: &Path, query_id: u128) -> PathBuf {
    index_dir.join(format!("{query_id:032x}"))
}

#[derive(Default)]
pub struct IndexRegistry {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    query_id: Option<u128>,
    entries: HashMap<IndexKind, Arc<OnceCell<Arc<IndexData>>>>,
}

impl State {
    /// Makes `query_id` the current query: the entries of another one are dropped.
    fn enter(&mut self, query_id: u128) {
        if self.query_id != Some(query_id) {
            self.query_id = Some(query_id);
            self.entries.clear();
        }
    }
}

impl IndexRegistry {
    /// Lets go of the index of the previous query before a task of `query_id` gets its own (index
    /// mode `broadcast` receives it before it asks for the entry).
    pub fn enter(&self, query_id: u128) {
        self.state.lock().unwrap().enter(query_id);
    }

    /// The index for `key`, made by `init` in the first task that asks for it; the second
    /// element is true in that task.
    pub async fn get_or_init<F, Fut>(&self, key: IndexKey, _index_dir: &Path, init: F) -> Result<(Arc<IndexData>, bool)>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<IndexData>>,
    {
        let cell = {
            let mut state = self.state.lock().unwrap();
            state.enter(key.query_id);
            Arc::clone(state.entries.entry(key.kind).or_default())
        };
        let initialized_here = AtomicBool::new(false);
        let data = cell
            .get_or_try_init(|| async {
                initialized_here.store(true, Ordering::Relaxed);
                init().await.map(Arc::new)
            })
            .await?;
        Ok((Arc::clone(data), initialized_here.load(Ordering::Relaxed)))
    }

    /// Entries of the current query.
    pub fn len(&self) -> usize {
        self.state.lock().unwrap().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The registry of this process.
pub fn global_registry() -> &'static IndexRegistry {
    static REGISTRY: OnceLock<IndexRegistry> = OnceLock::new();
    REGISTRY.get_or_init(IndexRegistry::default)
}

/// `IndexRegistry::get_or_init` on the registry of this process.
pub async fn registry_get_or_init<F, Fut>(key: IndexKey, index_dir: &Path, init: F) -> Result<(Arc<IndexData>, bool)>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<IndexData>>,
{
    global_registry().get_or_init(key, index_dir, init).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use ahash::AHashMap;

    fn count_index() -> IndexData {
        IndexData::Count(Arc::new(AHashMap::new()))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn registry_evicts_previous_query() {
        let registry = IndexRegistry::default();
        let dir = tempfile::tempdir().unwrap();
        let inits = Arc::new(AtomicUsize::new(0));
        let get = |query_id: u128| {
            let (registry, dir, inits) = (&registry, dir.path(), Arc::clone(&inits));
            async move {
                registry
                    .get_or_init(IndexKey { query_id, kind: IndexKind::Count }, dir, || async move {
                        inits.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        Ok(count_index())
                    })
                    .await
                    .unwrap()
            }
        };
        // Concurrent tasks of one query: one initialization, the same index for all.
        let results = futures::future::join_all((0..8).map(|_| get(1))).await;
        assert_eq!(inits.load(Ordering::SeqCst), 1);
        assert_eq!(results.iter().filter(|(_, here)| *here).count(), 1);
        assert!(results.iter().all(|(data, _)| Arc::ptr_eq(data, &results[0].0)));
        // Another kind of the same query is a separate entry.
        registry
            .get_or_init(IndexKey { query_id: 1, kind: IndexKind::Coverage }, dir.path(), || async {
                Ok(count_index())
            })
            .await
            .unwrap();
        assert_eq!(registry.len(), 2);
        // A new query replaces the entries of the previous one.
        let (_, here) = get(2).await;
        assert!(here);
        assert_eq!(registry.len(), 1);
        let (_, here) = get(1).await;
        assert!(here, "the previous query's index was not evicted");
        assert_eq!(inits.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn registry_eviction_keeps_index_dirs() {
        let registry = IndexRegistry::default();
        let index_dir = tempfile::tempdir().unwrap();
        let old = query_dir(index_dir.path(), 0xAB);
        std::fs::create_dir_all(old.join("coverage")).unwrap();
        std::fs::write(old.join("coverage").join("index.arrow"), b"x").unwrap();
        let key = |query_id| IndexKey { query_id, kind: IndexKind::Coverage };
        registry.get_or_init(key(0xAB), index_dir.path(), || async { Ok(count_index()) }).await.unwrap();
        assert!(old.exists());
        registry.get_or_init(key(0xCD), index_dir.path(), || async { Ok(count_index()) }).await.unwrap();
        // The files belong to the client that issued the query (it removes them when the query
        // ends): another query may still be using them - e.g. building on another executor.
        assert!(old.join("coverage").join("index.arrow").exists());
        assert_eq!(registry.len(), 1);
    }
}
