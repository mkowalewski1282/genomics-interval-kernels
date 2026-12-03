//! Content guard: the text of the repository (README, Rust sources, the vendored crates and their
//! notes) is in English and free of references to internal working notes. The patterns are those
//! of the guards of ballista-genomics and sail-genomics (`tests/test_no_workshop_refs.py`); the
//! Polish letters are written as escapes.

use std::fs;
use std::path::{Path, PathBuf};

const POLISH_LETTERS: &[char] = &[
    '\u{105}', '\u{107}', '\u{119}', '\u{142}', '\u{144}', '\u{f3}', '\u{15b}', '\u{17a}', '\u{17c}',
    '\u{104}', '\u{106}', '\u{118}', '\u{141}', '\u{143}', '\u{d3}', '\u{15a}', '\u{179}', '\u{17b}',
];
const POLISH_WORDS: &[&str] = &[
    "jest", "oraz", "przez", "ktory", "ktora", "gdy", "tylko", "wiec", "czyli", "albo", "zeby", "dlatego",
];

/// The lines of `text` with Polish text or a reference to a working document.
fn line_hits(text: &str) -> Vec<(usize, String)> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| {
            let lower = line.to_lowercase();
            let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
            let followed_by_number = |word: &str| {
                words.windows(2).any(|w| w[0] == word && w[1].chars().all(|c| c.is_ascii_digit()))
            };
            line.contains(POLISH_LETTERS)
                || words.iter().any(|w| POLISH_WORDS.contains(w))
                || lower.contains("specyfikacj")
                || words.iter().any(|w| *w == "spec" || *w == "specification")
                || followed_by_number("task")
                || words.windows(2).any(|w| w[0] == "phase" && w[1].len() == 1 && ("a"..="h").contains(&w[1]))
        })
        .map(|(n, line)| (n + 1, line.trim().to_string()))
        .collect()
}

fn scanned_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy();
        if path.is_dir() {
            if name != "target" && (!name.starts_with('.') || dir.ends_with(".github")) {
                scanned_files(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs" || e == "md" || e == "toml" || e == "yml") {
            out.push(path);
        }
    }
}

#[test]
fn patterns_catch_polish_and_working_note_references() {
    assert!(!line_hits("// liczba w\u{105}tk\u{f3}w").is_empty());
    assert!(!line_hits("// to jest test").is_empty());
    assert!(!line_hits(&format!("// see the {} for details", "spec")).is_empty());
    assert!(!line_hits(&format!("// done in {} 3", "task")).is_empty());
    assert!(line_hits("// the number of threads; see README.md").is_empty());
}

#[test]
fn repository_has_no_polish_or_working_note_references() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let this = root.join("tests").join("english_only.rs");
    let mut files: Vec<PathBuf> = ["README.md", "Cargo.toml", "rust-toolchain.toml", ".gitignore", ".cargo/config.toml"]
        .iter()
        .map(|name| root.join(name))
        .collect();
    scanned_files(&root.join(".github"), &mut files);
    for dir in ["src", "tests", "vendor"] {
        scanned_files(&root.join(dir), &mut files);
    }
    let hits: Vec<String> = files
        .iter()
        .filter(|path| **path != this)
        .flat_map(|path| {
            let text = fs::read_to_string(path).unwrap_or_default();
            let rel = path.strip_prefix(root).unwrap().display().to_string();
            line_hits(&text).into_iter().map(move |(n, line)| format!("{rel}:{n}: {line}"))
        })
        .collect();
    assert!(hits.is_empty(), "{} lines with Polish text or working-note references:\n{}", hits.len(), hits.join("\n"));
}
