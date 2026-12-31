//! An agent's entry records in `sealed/`, read one by one, so that one that
//! doesn't parse is named rather than failing whatever asked.
//!
//! agentkit reads them all or not at all, and refuses where a record that
//! doesn't parse could be of an erase (`SealError::UnreadableRecord`). That
//! is right for a command that would leave a tombstone behind; the operator
//! is then told which file it is and what to do about it ([`with_remedy`]).
//! Nothing here writes, moves or deletes a record.

use std::path::{Path, PathBuf};

use agora_agentkit::ids::AgentId;
use agora_agentkit::state::storage::{AgentSeal, HeadFile, OutboxItem, ReopenError, SealError};

/// Beside an agent's state: where an operator puts a record that can't be
/// read. Nothing reads it.
pub const ASIDE: &str = "unreadable-records";

/// The records of the line and what waits: `sent/` and `outbox/`.
pub const LINE: &[(&str, &str)] = &[("sent", "json"), ("outbox", "json")];

/// [`LINE`], and what a fork, a rebase or a loss set aside there.
const NUMBERED: &[(&str, &str)] = &[
    ("sent", "json"),
    ("sent", "lost"),
    ("outbox", "json"),
    ("outbox", "displaced"),
];

/// Records read, and those that couldn't be.
#[derive(Default)]
pub struct Records {
    pub items: Vec<OutboxItem>,
    pub unread: Vec<Unread>,
}

/// A record (or a directory of them) that couldn't be read, and why: a
/// parse error's kind only, never its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unread {
    pub path: PathBuf,
    pub error: String,
}

impl Records {
    /// The records in `sealed/`'s `dirs`, by directory and extension.
    pub fn numbered(seal: &AgentSeal, dirs: &[(&str, &str)]) -> Self {
        let mut out = Self::default();
        for (sub, ext) in dirs {
            let dir = seal.dir().join(sub);
            for path in out.files(&dir) {
                if path.extension().is_some_and(|x| x == *ext) {
                    out.read(&path, |bytes| Ok(vec![serde_json::from_slice(bytes)?]));
                }
            }
        }
        out
    }

    /// Every one agentkit reads to find a tombstone: [`NUMBERED`], and
    /// `lost/`'s at any depth, by the same names (`storage::lost_records`).
    pub fn all(seal: &AgentSeal) -> Self {
        let mut out = Self::numbered(seal, NUMBERED);
        let mut dirs = vec![seal.dir().join("lost")];
        while let Some(dir) = dirs.pop() {
            for path in out.files(&dir) {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if path.is_dir() {
                    if name != "blobs" {
                        dirs.push(path.clone());
                    }
                } else if name == "INTENT" || name == "DONE" || name.ends_with(".json") {
                    out.read(&path, listed);
                }
            }
        }
        out
    }

    fn files(&mut self, dir: &Path) -> Vec<PathBuf> {
        let read = std::fs::read_dir(dir).and_then(|d| {
            d.map(|e| e.map(|e| e.path()))
                .collect::<Result<Vec<_>, _>>()
        });
        match read {
            Ok(mut files) => {
                files.sort();
                files
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                self.unread.push(Unread {
                    path: dir.to_path_buf(),
                    error: e.to_string(),
                });
                Vec::new()
            }
        }
    }

    fn read(
        &mut self,
        path: &Path,
        parse: impl Fn(&[u8]) -> Result<Vec<OutboxItem>, serde_json::Error>,
    ) {
        let error = match std::fs::read(path) {
            Ok(bytes) => match parse(&bytes) {
                Ok(items) => return self.items.extend(items),
                Err(e) => format!("doesn't parse ({:?})", e.classify()),
            },
            Err(e) => e.to_string(),
        };
        self.unread.push(Unread {
            path: path.to_path_buf(),
            error,
        });
    }

    /// Log each record that couldn't be read, and what goes on without it.
    pub fn log_unread(&self, id: AgentId, without: &str) {
        for u in &self.unread {
            tracing::error!(
                event_type = "sealed_state_record_unread",
                agent_id = %id,
                path = %u.path.display(),
                error = %u.error,
                without,
                "a record of the agent's sealed history couldn't be read"
            );
        }
    }
}

/// The items a file under `lost/` holds: one, a list of them, or none (a
/// head's file).
fn listed(bytes: &[u8]) -> Result<Vec<OutboxItem>, serde_json::Error> {
    #[derive(serde::Deserialize)]
    struct Listed {
        items: Vec<OutboxItem>,
    }
    if let Ok(item) = serde_json::from_slice::<OutboxItem>(bytes) {
        return Ok(vec![item]);
    }
    if serde_json::from_slice::<HeadFile>(bytes).is_ok() {
        return Ok(Vec::new());
    }
    Ok(serde_json::from_slice::<Listed>(bytes)?.items)
}

/// Whether `e` is of a record that couldn't be read.
fn is_unread(e: &anyhow::Error) -> bool {
    let seal = |e: &SealError| matches!(e, SealError::Json(_) | SealError::UnreadableRecord(_));
    e.chain().any(|e| {
        e.is::<serde_json::Error>()
            || e.downcast_ref::<SealError>().is_some_and(seal)
            || matches!(e.downcast_ref::<ReopenError>(), Some(ReopenError::Seal(e)) if seal(e))
    })
}

/// `e`, from a command that stopped at a record it couldn't read, with which
/// files those are and what the operator can do. Any other error as it is.
pub fn with_remedy(seal: &AgentSeal, e: anyhow::Error) -> anyhow::Error {
    if !is_unread(&e) {
        return e;
    }
    match remedy(seal, &Records::all(seal).unread) {
        Some(remedy) => e.context(remedy),
        None => e,
    }
}

/// What to do about `unread`: from a backup, or out of the way and kept.
/// Copied first are the sealed files, which the runner deletes once no
/// record names them.
fn remedy(seal: &AgentSeal, unread: &[Unread]) -> Option<String> {
    let first = unread.first()?;
    let aside = seal.dir().parent().unwrap_or(seal.dir()).join(ASIDE);
    let lost = seal.dir().join("lost");
    let steps: Vec<String> = unread
        .iter()
        .map(|u| {
            let from = u.path.display();
            match u.path.strip_prefix(&lost) {
                Ok(rest) => {
                    let name = rest.to_string_lossy().replace('/', "-");
                    format!("mv '{from}' '{}'", aside.join(name).display())
                }
                // Its number has to stay, or the start finds a gap
                Err(_) => format!("mv '{from}' '{from}.unread'"),
            }
        })
        .collect();
    Some(format!(
        "a record of the agent's sealed history couldn't be read, and an erase could be on record \
         only there, so this stopped: {}{}. Put it back from a backup of the agent's directory if \
         there is one. If there is none, set it aside, never delete it, and run this again: \
         `mkdir -p '{}' && cp -a '{}' '{}/' && {}`. An erase on record only there is then not \
         written again",
        first.path.display(),
        match unread.len() {
            1 => String::new(),
            n => format!(" (and {} more, below)", n - 1),
        },
        aside.display(),
        seal.dir().join("blobs").display(),
        aside.display(),
        steps.join(" && ")
    ))
}
