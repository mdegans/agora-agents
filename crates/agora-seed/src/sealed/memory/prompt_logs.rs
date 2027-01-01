//! The logs of prompts (`logs/prompts`) after an erase. Each is one session
//! as the model saw it, the agent's memory included, so what was erased can
//! be in them. They are the operator's, kept for study, and no part of the
//! agent's history: an erase neither needs them gone nor takes them along.
//! It says which have the words, and **asks** whether those go too (the
//! Steward, 2027-01-01). Whatever the answer, the agent is told.
//!
//! Whose a log is stands only in the run logs, by its hash. A runner started
//! with `--no-log-file` (the bridge) writes none, and older ones may be gone:
//! such a log is nobody's as far as is known here, and is asked about apart,
//! for it may be another agent's.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufRead as _;
use std::path::{Path, PathBuf};

use agora_agentkit::ids::AgentId;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use super::Hand;
use super::words::{Words, texts};

/// Where a runner keeps them.
#[derive(Debug, Clone)]
pub struct Dirs {
    /// The run logs, `*.jsonl`.
    pub runs: PathBuf,
    /// The logs of prompts, `ab/ab12….json`.
    pub prompts: PathBuf,
}

/// What became of an agent's own logs that had the words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Logs {
    pub deleted: usize,
    pub kept: usize,
}

impl Logs {
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

/// What was looked into, and what has the words.
#[derive(Debug, Default)]
struct Looked {
    /// This agent's that have them.
    its: Vec<PathBuf>,
    /// Nobody's, as far as the run logs say, that have them.
    nobodys: Vec<PathBuf>,
    /// How many were looked into: the agent's, and nobody's.
    looked: (usize, usize),
    /// What couldn't be looked into, and why: never with content.
    unread: Vec<(PathBuf, String)>,
}

/// A line of a run log that names a log of a prompt: `prompt logged`, or the
/// end of a session that showed a recovered memory.
#[derive(Deserialize)]
struct Line {
    fields: Fields,
}

#[derive(Deserialize)]
struct Fields {
    agent_id: Option<AgentId>,
    prompt_sha256: Option<String>,
    path: Option<PathBuf>,
}

/// Whose each log is, by its hash, and where this agent's were written.
#[derive(Default)]
struct Owners {
    of: HashMap<String, HashSet<AgentId>>,
    written: BTreeSet<PathBuf>,
}

fn owners(runs: &Path, agent: AgentId, looked: &mut Looked) -> Owners {
    let mut out = Owners::default();
    for path in files(runs, "jsonl", false, looked) {
        let lines = match std::fs::File::open(&path) {
            Ok(file) => std::io::BufReader::new(file).split(b'\n'),
            Err(e) => {
                looked.unread.push((path, e.to_string()));
                continue;
            }
        };
        for line in lines {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    looked.unread.push((path.clone(), e.to_string()));
                    break;
                }
            };
            // Most lines name none; a cut last line parses as nothing
            let named = String::from_utf8_lossy(&line).contains("\"prompt_sha256\"");
            let Some(Line { fields }) = named.then(|| serde_json::from_slice(&line).ok()).flatten()
            else {
                continue;
            };
            let (Some(id), Some(sha)) = (fields.agent_id, fields.prompt_sha256) else {
                continue;
            };
            if id == agent
                && let Some(path) = fields.path
            {
                out.written.insert(path);
            }
            out.of.entry(sha).or_default().insert(id);
        }
    }
    out
}

/// Every file with this extension in `dir`, and below it if `deep`.
fn files(dir: &Path, extension: &str, deep: bool, looked: &mut Looked) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    let read = std::fs::read_dir(dir).and_then(|d| {
        d.map(|e| e.and_then(|e| Ok((e.path(), e.file_type()?))))
            .collect::<Result<Vec<_>, _>>()
    });
    match read {
        Ok(all) => {
            for (path, kind) in all {
                if kind.is_dir() && deep {
                    out.extend(files(&path, extension, deep, looked));
                } else if kind.is_file() && path.extension().is_some_and(|x| x == extension) {
                    out.insert(path);
                }
            }
        }
        // None was ever written there
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => looked.unread.push((dir.to_path_buf(), e.to_string())),
    }
    out
}

fn has(words: &Words, bytes: &[u8]) -> bool {
    match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(v) => {
            let mut found = false;
            texts(&v, &mut |_, text| found = found || words.are_in(text));
            found
        }
        // Cut while it was written: as it stands
        Err(_) => words.are_in(&Zeroizing::new(String::from_utf8_lossy(bytes).into_owned())),
    }
}

fn look(dirs: &Dirs, agent: AgentId, words: &Words) -> Looked {
    let mut out = Looked::default();
    let owners = owners(&dirs.runs, agent, &mut out);
    let mut all = files(&dirs.prompts, "json", true, &mut out);
    // Written elsewhere, when the directory was another
    all.extend(owners.written.iter().cloned());
    for path in all {
        let sha = path.file_stem().unwrap_or_default().to_string_lossy();
        let its = match owners.of.get(&*sha) {
            Some(of) if of.contains(&agent) => true,
            Some(_) => continue,
            None => false,
        };
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => Zeroizing::new(bytes),
            // The run log outlived it
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                out.unread.push((path, e.to_string()));
                continue;
            }
        };
        match its {
            true => out.looked.0 += 1,
            false => out.looked.1 += 1,
        }
        if has(words, &bytes) {
            match its {
                true => out.its.push(path),
                false => out.nobodys.push(path),
            }
        }
    }
    out
}

/// What the operator types to have them deleted.
fn phrase(n: usize, whose: &str) -> String {
    format!("delete {n} {whose} prompt logs")
}

/// Delete each; how many went. One that can't be deleted is said.
fn delete(all: &[PathBuf], hand: &dyn Hand) -> usize {
    let mut gone = 0;
    let mut dirs = BTreeSet::new();
    for path in all {
        match std::fs::remove_file(path) {
            Ok(()) => {
                gone += 1;
                dirs.extend(path.parent());
            }
            Err(e) => hand.say(&format!("NOT DELETED: {}: {e}", path.display())),
        }
    }
    let dirs: Vec<&Path> = dirs.into_iter().collect();
    if let Err(e) = super::erase::sync(&dirs) {
        hand.say(&format!(
            "They are deleted, but the disk didn't confirm it: {e:#}"
        ));
    }
    gone
}

/// Say which logs have the words, and ask whether they go. What became of the
/// agent's own, for it to be told.
pub fn offer(dirs: &Dirs, agent: AgentId, words: &Words, hand: &dyn Hand) -> anyhow::Result<Logs> {
    hand.say("Looking into the logs of prompts. This can take a while.");
    let looked = look(dirs, agent, words);
    for (path, why) in &looked.unread {
        hand.say(&format!("NOT LOOKED INTO: {}: {why}", path.display()));
    }
    let (its, nobodys) = looked.looked;
    hand.say(&format!(
        "Logs of prompts in {}: {} of this agent's {its} have the words, and {} of {nobodys} that \
         no run log here says whose they are.",
        dirs.prompts.display(),
        looked.its.len(),
        looked.nobodys.len(),
    ));
    let ask = |all: &[PathBuf], whose: &str, what: &str| -> anyhow::Result<usize> {
        if all.is_empty() {
            return Ok(0);
        }
        for path in all {
            hand.say(&format!("  {}", path.display()));
        }
        let phrase = phrase(all.len(), whose);
        hand.say(&format!(
            "{what} Type `{phrase}` to delete them too, for good; anything else to keep them:"
        ));
        let gone = match hand.types(&phrase)? {
            true => delete(all, hand),
            false => 0,
        };
        hand.say(&format!(
            "{gone} deleted, {} kept{}.",
            all.len() - gone,
            if gone < all.len() {
                ", with the words in them"
            } else {
                ""
            }
        ));
        Ok(gone)
    };
    let deleted = ask(
        &looked.its,
        "of its",
        "Each of these is a whole session of this agent's, as its model saw it. They are your \
         logs, not its history, and the agent is told whether they stay.",
    )?;
    let others = ask(
        &looked.nobodys,
        "unknown",
        "These may be this agent's or ANOTHER'S: nothing here says whose. The agent isn't told of \
         them.",
    )?;
    tracing::warn!(
        event_type = "operator_memory_prompt_logs",
        agent_id = %agent,
        with_words = looked.its.len(),
        deleted,
        unknown_with_words = looked.nobodys.len(),
        unknown_deleted = others,
        unread = looked.unread.len(),
        "the logs of prompts were looked into after an erase"
    );
    Ok(Logs {
        deleted,
        kept: looked.its.len() - deleted,
    })
}
