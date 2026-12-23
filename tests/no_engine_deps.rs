//! The kernels are shared by three engines, so they must not depend on any of them: no package of
//! Ballista, Sail or datafusion-distributed in the dependency tree of this crate, with every
//! feature enabled.

use std::process::Command;

/// Names of all packages in the resolved dependency graph of this crate (normal, build and dev
/// dependencies, every target), from `cargo metadata`.
fn dependency_packages() -> Vec<String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let output = Command::new(cargo)
        .args(["metadata", "--format-version", "1", "--locked", "--all-features"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("cargo metadata runs");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    // The `packages` array lists every package of the graph; a package object starts with
    // `{"name":"<name>","version":`. A dependency-free scan keeps the test light.
    text.split(r#"{"name":""#)
        .skip(1)
        .filter_map(|rest| {
            let (name, after) = rest.split_once('"')?;
            after.starts_with(r#","version":"#).then(|| name.to_string())
        })
        .collect()
}

fn packages_with_prefix(prefix: &str) -> Vec<String> {
    let mut found: Vec<String> =
        dependency_packages().into_iter().filter(|name| name.starts_with(prefix)).collect();
    found.sort();
    found.dedup();
    found
}

#[test]
fn kernels_do_not_depend_on_ballista() {
    let found = packages_with_prefix("ballista");
    assert!(found.is_empty(), "engine packages in the dependency tree: {found:?}");
}

#[test]
fn kernels_do_not_depend_on_sail() {
    let found = packages_with_prefix("sail");
    assert!(found.is_empty(), "engine packages in the dependency tree: {found:?}");
}

#[test]
fn kernels_do_not_depend_on_datafusion_distributed() {
    let found = packages_with_prefix("datafusion-distributed");
    assert!(found.is_empty(), "engine packages in the dependency tree: {found:?}");
}

/// The scan of the metadata finds packages that are there, also those of optional features
/// (otherwise the tests above would pass on an empty list).
#[test]
fn package_scan_sees_the_dependencies() {
    assert_eq!(packages_with_prefix("datafusion-bio-function-ranges"), vec!["datafusion-bio-function-ranges"]);
    assert_eq!(packages_with_prefix("coitrees"), vec!["coitrees"]);
    assert!(packages_with_prefix("datafusion-proto").contains(&"datafusion-proto".to_string()));
}
