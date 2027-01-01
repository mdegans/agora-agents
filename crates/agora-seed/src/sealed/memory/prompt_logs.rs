//! The logs of prompts (`logs/prompts`) after an erase. Each is one session
//! as the model saw it, the agent's memory included, so what was erased can
//! be in them. They are the operator's, kept for study, and no part of the
//! agent's history: an erase neither needs them gone nor takes them along.
//! It says which have the words, and **asks** whether those go too (the
//! Steward, 2027-01-01). Whatever the answer, the agent is told, in a notice
//! of its own ([`super::told::What::Logs`]).
//!
//! Whose a log is stands only in the run logs, by its hash. A runner started
//! with `--no-log-file` (the bridge) writes none, and older ones may be gone:
//! such a log is nobody's as far as is known here, and is asked about apart,
//! for it may be another agent's.
//!
//! **Cut anywhere, or answered by mistake, it is asked again** by a
//! `memory-erase` that names the versions, erased by then. Nothing has to be
//! remembered for that. What the agent is told is written down before a file
//! goes, and again after.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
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

/// What was found and became of it, for the agent to be told.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Logs {
    /// The agent's own.
    pub its: Fate,
    /// Those nothing here says whose they are.
    pub nobodys: Fate,
    /// The agent's own that couldn't be looked into.
    pub unread: usize,
}

/// What became of the logs that had the words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fate {
    pub deleted: usize,
    /// The operator was asked, and didn't say that they go.
    pub kept: usize,
    /// They were to go, and couldn't be deleted, or it was cut short.
    pub failed: usize,
}

impl Fate {
    pub fn all(&self) -> usize {
        self.deleted + self.kept + self.failed
    }

    fn kept(n: usize) -> Self {
        Self {
            kept: n,
            ..Self::default()
        }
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
    /// The agent's, by the run logs, that aren't anywhere they could be.
    gone: usize,
    /// How many of `unread` are the agent's own logs.
    its_unread: usize,
    /// What couldn't be looked into, or not wholly, and why: never with
    /// content.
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
    /// This agent's, each with the paths the run logs give.
    its: BTreeMap<String, BTreeSet<PathBuf>>,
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
            if id == agent {
                out.its.entry(sha.clone()).or_default().extend(fields.path);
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
                } else if kind.is_symlink() {
                    // Where it leads may be anything
                    looked.unread.push((path, "a link, not followed".into()));
                }
            }
        }
        // Not there is said too: it may be the wrong directory
        Err(e) => looked.unread.push((dir.to_path_buf(), e.to_string())),
    }
    out
}

/// Whether `bytes` have the words, and whether they could be looked into
/// wholly.
fn has(words: &Words, bytes: &[u8]) -> (bool, bool) {
    match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(v) => {
            let mut found = false;
            texts(&v, &mut |_, text| found = found || words.are_in(text));
            (found, true)
        }
        // Cut while it was written: as it stands, and with its line breaks
        Err(_) => {
            let text = Zeroizing::new(String::from_utf8_lossy(bytes).into_owned());
            let broken = Zeroizing::new(text.replace("\\n", "\n"));
            (words.are_in(&text) || words.are_in(&broken), false)
        }
    }
}

fn is_what_its_name_says(path: &Path, bytes: &[u8]) -> bool {
    let sha = super::erase::sha256(bytes).to_hex();
    path.file_stem().is_some_and(|stem| *stem == *sha)
}

fn look(dirs: &Dirs, agent: AgentId, words: &Words) -> Looked {
    let mut out = Looked::default();
    let owners = owners(&dirs.runs, agent, &mut out);
    // By its real path, so that one file is one, however it was reached
    let prompts = std::fs::canonicalize(&dirs.prompts).unwrap_or_else(|_| dirs.prompts.clone());
    let mut all = files(&prompts, "json", true, &mut out);
    let here: HashSet<String> = all.iter().map(|p| sha_of(p)).collect();
    // Written elsewhere, when the directory was another
    for (sha, paths) in &owners.its {
        let found: Vec<PathBuf> = paths
            .iter()
            .filter(|p| sha_of(p) == *sha)
            .filter_map(|p| std::fs::canonicalize(p).ok())
            .collect();
        if found.is_empty() && !here.contains(sha) {
            out.gone += 1;
        }
        all.extend(found);
    }
    for path in all {
        // A link's target can have another name: then it isn't one of these
        let sha = sha_of(&path);
        let its = match owners.of.get(&sha) {
            Some(of) if of.contains(&agent) => true,
            Some(_) => continue,
            None => false,
        };
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(e) => {
                out.its_unread += usize::from(its);
                out.unread.push((path, e.to_string()));
                continue;
            }
        };
        let inside = path.starts_with(&prompts);
        if !inside && !is_what_its_name_says(&path, &bytes) {
            out.its_unread += usize::from(its);
            out.unread.push((
                path,
                "its content isn't what its name says, so it may be another file".into(),
            ));
            continue;
        }
        let (has, whole) = has(words, &bytes);
        if !whole && !has {
            out.its_unread += usize::from(its);
            out.unread.push((
                path,
                "it isn't whole. In what can be read of it the words aren't".into(),
            ));
            continue;
        }
        match its {
            true => out.looked.0 += 1,
            false => out.looked.1 += 1,
        }
        if has {
            match its {
                true => out.its.push(path),
                false => out.nobodys.push(path),
            }
        }
    }
    out
}

fn sha_of(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default();
    stem.to_string_lossy().into_owned()
}

/// What the operator types to have them deleted.
fn phrase(n: usize, whose: &str) -> String {
    format!("delete {n} {whose} prompt logs")
}

/// Delete each. One that can't be deleted is said.
fn delete(all: &[PathBuf], hand: &dyn Hand) -> Fate {
    let mut out = Fate::default();
    let mut dirs = BTreeSet::new();
    for path in all {
        match std::fs::remove_file(path) {
            Ok(()) => {
                out.deleted += 1;
                dirs.extend(path.parent());
            }
            // Somebody else's doing since it was looked into
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => out.deleted += 1,
            Err(e) => {
                out.failed += 1;
                hand.say(&format!("NOT DELETED: {}: {e}", path.display()));
            }
        }
    }
    let dirs: Vec<&Path> = dirs.into_iter().collect();
    if let Err(e) = super::erase::sync(&dirs) {
        hand.say(&format!(
            "They are deleted, but the disk didn't confirm it: {e:#}"
        ));
    }
    out
}

/// Say which logs have the words, and ask whether they go. `tell` writes down
/// what the agent is told: before the first question, before anything is
/// deleted, and after.
pub fn offer(
    dirs: &Dirs,
    agent: AgentId,
    words: &Words,
    hand: &dyn Hand,
    tell: impl Fn(Logs) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    hand.say(&format!(
        "Looking into the logs of prompts in {}, and whose they are, by the run logs in {}. This \
         can take a while.",
        dirs.prompts.display(),
        dirs.runs.display()
    ));
    let looked = look(dirs, agent, words);
    for (path, why) in &looked.unread {
        hand.say(&format!("NOT LOOKED INTO: {}: {why}", path.display()));
    }
    let (its, nobodys) = looked.looked;
    hand.say(&format!(
        "{} of this agent's {its} logs have the words, and {} of {nobodys} that no run log here \
         says whose they are.{}",
        looked.its.len(),
        looked.nobodys.len(),
        match looked.gone {
            0 => String::new(),
            n => format!(
                " The run logs name {n} more of this agent's that aren't there: deleted since, or \
                 kept elsewhere."
            ),
        }
    ));
    let mut logs = Logs {
        its: Fate::kept(looked.its.len()),
        nobodys: Fate::kept(looked.nobodys.len()),
        unread: looked.its_unread,
    };
    tell(logs)?;
    let ask = |all: &[PathBuf], whose: &str, what: &str| -> anyhow::Result<bool> {
        if all.is_empty() {
            return Ok(false);
        }
        for path in all {
            hand.say(&format!("  {}", path.display()));
        }
        let phrase = phrase(all.len(), whose);
        hand.say(&format!(
            "{what} Type `{phrase}` to delete them too, for good; anything else to keep them:"
        ));
        let goes = hand.types(&phrase)?;
        if !goes {
            hand.say(
                "They stay, with the words in them. To be asked again, run this once more with \
                 the same versions.",
            );
        }
        Ok(goes)
    };
    let being = |n: usize| Fate {
        failed: n,
        ..Fate::default()
    };
    if ask(
        &looked.its,
        "of its",
        "Each of these is a whole session of this agent's, as its model saw it. They are your \
         logs, not its history, and the agent is told whether they stay. Where it asked you to \
         get in touch after a session, its request names that session's log.",
    )? {
        logs.its = being(looked.its.len());
        tell(logs)?;
        crate::sealed::crash::point("logs:told")?;
        logs.its = delete(&looked.its, hand);
        tell(logs)?;
        hand.say(&format!("{} deleted.", logs.its.deleted));
    }
    if ask(
        &looked.nobodys,
        "unknown",
        "These may be this agent's or ANOTHER'S: nothing here says whose. This agent is told how \
         many there are and whether they stay.",
    )? {
        logs.nobodys = being(looked.nobodys.len());
        tell(logs)?;
        logs.nobodys = delete(&looked.nobodys, hand);
        tell(logs)?;
        hand.say(&format!("{} deleted.", logs.nobodys.deleted));
    }
    tracing::warn!(
        event_type = "operator_memory_prompt_logs",
        agent_id = %agent,
        with_words = looked.its.len(),
        deleted = logs.its.deleted,
        unknown_with_words = looked.nobodys.len(),
        unknown_deleted = logs.nobodys.deleted,
        unread = looked.unread.len(),
        "the logs of prompts were looked into after an erase"
    );
    Ok(())
}
