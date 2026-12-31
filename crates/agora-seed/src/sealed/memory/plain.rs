//! The plain files with a whole state of the agent's, beside its sealed
//! history: archives, rescued saves, saves cut short, and what an erase moved
//! aside. Which of them is **a copy of a version**, and which holds a state
//! that is in none: that one is the only copy there is, and is never deleted
//! unless the operator was shown it as that and typed its name.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::state::storage::{AgentSeal, SEALED_DIR, as_reloaded, plaintext_hash};
use agora_agentkit::state::verify::HeadRef;
use chrono::{DateTime, NaiveDateTime, Utc};

use super::erase::DIR;
use crate::sealed::records::Records;

/// What [`aside_name`] ends with.
const MOVED: &str = ".copy";

/// A state's hashes, as it is and read back once more: agentkit compares both,
/// for a float may change.
pub fn hashes(state: &serde_json::Value) -> Vec<Sha256Hex> {
    let mut out = vec![plaintext_hash(state)];
    if let Ok(again) = as_reloaded(state) {
        out.push(plaintext_hash(&again));
    }
    out
}

/// Which versions hold which state, by [`hashes`].
#[derive(Default)]
pub struct States(HashMap<Sha256Hex, Vec<HeadRef>>);

impl States {
    /// What the records here say: also of versions that don't open any more.
    pub fn recorded(seal: &AgentSeal) -> Self {
        let mut out = Self::default();
        for item in Records::all(seal).items {
            if let Some(hash) = item.plaintext_sha256
                && item.entry.entry.kind == StateEntryKind::Snapshot
            {
                let head = HeadRef {
                    entry_hash: item.entry.entry_hash(),
                    seq: item.entry.entry.seq,
                };
                out.add([hash], head);
            }
        }
        out
    }

    pub fn add(&mut self, hashes: impl IntoIterator<Item = Sha256Hex>, head: HeadRef) {
        for hash in hashes {
            let heads = self.0.entry(hash).or_default();
            if !heads.contains(&head) {
                heads.push(head);
            }
        }
    }

    pub fn extend(&mut self, other: &Self) {
        for (hash, heads) in &other.0 {
            for head in heads {
                self.add([*hash], *head);
            }
        }
    }

    pub fn knows(&self, version: &Sha256Hex) -> bool {
        let mut heads = self.0.values().flatten();
        heads.any(|h| h.entry_hash == *version)
    }

    /// The versions that hold what `file` does.
    pub fn of(&self, file: &File) -> Vec<HeadRef> {
        let hashes = file.state.iter().flatten();
        let mut out: Vec<HeadRef> = hashes
            .filter_map(|h| self.0.get(h))
            .flatten()
            .copied()
            .collect();
        out.sort_by_key(|h| (h.seq, h.entry_hash.to_hex()));
        out.dedup();
        out
    }
}

/// A plain file.
pub struct File {
    /// Where it is, in the agent's directory.
    pub at: PathBuf,
    /// Where it belongs: another place where an erase moved it.
    pub was: PathBuf,
    /// Its state's hashes, or why it can't be read as one.
    pub state: Result<Vec<Sha256Hex>, String>,
    pub written: DateTime<Utc>,
}

impl File {
    /// Whether an erase moved it, and nothing took it from there.
    pub fn is_aside(&self) -> bool {
        self.at != self.was
    }

    fn read(agent_dir: &Path, at: PathBuf, was: PathBuf) -> Self {
        let path = agent_dir.join(&at);
        Self {
            state: crate::sealed::enroll::envelope_state(&path)
                .map(|(_, state)| hashes(&state))
                .map_err(|e| e.to_string()),
            written: written(&path, &was),
            at,
            was,
        }
    }
}

/// When it was written: what its name says, else the file.
fn written(path: &Path, was: &Path) -> DateTime<Utc> {
    let name = was.file_name().unwrap_or_default().to_string_lossy();
    let stamp = name.split('.').nth(1).unwrap_or_default();
    NaiveDateTime::parse_and_remainder(stamp, "%Y%m%dT%H%M%S")
        .map(|(at, _)| at.and_utc())
        .or_else(|_| std::fs::metadata(path)?.modified().map(Into::into))
        .unwrap_or_else(|_: std::io::Error| Utc::now())
}

/// The name of a file moved to `sealed/erase/`: where it belongs is in it, so
/// that it is known without the list too, and two files stay two. One of an
/// earlier erase that is there still keeps its own.
pub fn aside_name(dir: &Path, was: &Path) -> String {
    let base = was.to_string_lossy().replace('/', "%");
    (0..)
        .map(|n| match n {
            0 => format!("{base}{MOVED}"),
            n => format!("{base}~{n}{MOVED}"),
        })
        .find(|name| !dir.join(name).exists())
        .expect("some number is free")
}

fn belongs(name: &str) -> Option<PathBuf> {
    let base = name.strip_suffix(MOVED)?;
    let base = match base.rsplit_once('~') {
        Some((base, n)) if n.parse::<u32>().is_ok() => base,
        _ => base,
    };
    Some(PathBuf::from(base.replace('%', "/")))
}

fn names(dir: &Path) -> std::io::Result<Vec<String>> {
    let files = match std::fs::read_dir(dir) {
        Ok(files) => files,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut out = files
        .map(|f| Ok(f?.file_name().to_string_lossy().into_owned()))
        .collect::<std::io::Result<Vec<_>>>()?;
    out.sort();
    Ok(out)
}

/// The states beside the history: whatever agentkit or the runner calls one,
/// with whatever a rename put after it; not `state.json`.
pub fn beside(agent_dir: &Path) -> std::io::Result<Vec<File>> {
    Ok(names(agent_dir)?
        .into_iter()
        .filter(|n| (n.starts_with("state.") || n.starts_with("unsaved.")) && n != "state.json")
        .filter(|n| agent_dir.join(n).is_file())
        .map(|n| File::read(agent_dir, n.clone().into(), n.into()))
        .collect())
}

/// What an erase moved to `sealed/erase/`.
pub fn aside(agent_dir: &Path) -> std::io::Result<Vec<File>> {
    let dir = Path::new(SEALED_DIR).join(DIR);
    Ok(names(&agent_dir.join(&dir))?
        .into_iter()
        .filter_map(|n| Some(File::read(agent_dir, dir.join(&n), belongs(&n)?)))
        .collect())
}

/// Whether `file` is a notice's, not a state's.
pub fn is_notice(was: &Path) -> bool {
    was.starts_with(SEALED_DIR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_file_says_where_it_belongs() {
        let root = crate::sealed::TestDir::new("aside");
        for was in ["state.20260101T000000Z.json", "sealed/notice.shown.x.json"] {
            let was = Path::new(was);
            let first = aside_name(&root, was);
            std::fs::write(root.join(&first), b"1").unwrap();
            let second = aside_name(&root, was);
            assert_ne!(first, second);
            assert_eq!(belongs(&first).unwrap(), was);
            assert_eq!(belongs(&second).unwrap(), was);
        }
        assert_eq!(belongs("pending.json"), None);
    }
}
