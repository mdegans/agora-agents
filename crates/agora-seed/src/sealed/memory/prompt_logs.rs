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
//! for it may be another agent's. **Where that isn't clear it stays:** while
//! any of the run logs can't be read, those nobody is named for aren't offered
//! for deletion at all, and one that is two agents' never is.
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
    /// The run logs, `*.jsonl`, in each of these and below: the daily runner
    /// keeps its own in `logs/daily`, and all of them share the logs of
    /// prompts.
    pub runs: Vec<PathBuf>,
    /// The logs of prompts, `ab/ab12….json`.
    pub prompts: PathBuf,
}

impl Dirs {
    /// Of a runner with this data directory, `--log-dir` and
    /// `prompt_log_dir`. Its `logs` are looked into also where another
    /// directory is given: other runners of the same agents write there.
    pub fn new(data_dir: &Path, log_dir: Option<PathBuf>, prompts: Option<PathBuf>) -> Self {
        let logs = data_dir.join("logs");
        let mut runs: Vec<PathBuf> = log_dir.into_iter().collect();
        // Without it there, no runner has used it. In doubt it is looked into
        if runs.is_empty() || !matches!(std::fs::exists(&logs), Ok(false)) {
            runs.push(logs.clone());
        }
        Self {
            runs,
            prompts: prompts.unwrap_or_else(|| logs.join("prompts")),
        }
    }
}

/// What was found and became of it, for the agent to be told.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Logs {
    /// The agent's own.
    pub its: Fate,
    /// Those nothing here says whose they are.
    pub nobodys: Fate,
    /// Its own by the run logs and another agent's too: kept.
    #[serde(default)]
    pub shared: usize,
    /// The agent's own that couldn't be looked into.
    pub unread: usize,
    /// Something else couldn't be looked into: a directory, a run log, or a
    /// log that isn't known to be the agent's.
    #[serde(default)]
    pub partly: bool,
}

/// What became of the logs that had the words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fate {
    pub deleted: usize,
    /// The operator was asked, and didn't say that they go.
    pub kept: usize,
    /// They were to go, and couldn't be deleted.
    pub failed: usize,
    /// They were to go, and what became of that was never written down: it
    /// was cut short.
    #[serde(default)]
    pub unsure: usize,
}

impl Fate {
    pub fn all(&self) -> usize {
        self.deleted + self.kept + self.failed + self.unsure
    }

    fn kept(n: usize) -> Self {
        Self {
            kept: n,
            ..Self::default()
        }
    }
}

/// A log that has the words.
#[derive(Debug)]
struct Found {
    path: PathBuf,
    /// Whether its content is what its name says. One that was cut while it
    /// was written isn't.
    named_so: bool,
}

/// What was looked into, and what has the words.
#[derive(Debug, Default)]
struct Looked {
    /// This agent's that have them.
    its: Vec<Found>,
    /// This agent's and another's.
    shared: Vec<Found>,
    /// Somebody's: a cut line names it.
    torn: Vec<Found>,
    /// Nobody's, as far as the run logs say, that have them.
    nobodys: Vec<Found>,
    /// Files among the logs of prompts that aren't named as one.
    others: usize,
    /// Not all of the run logs could be read.
    owners_partly: bool,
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
    /// How the names begin that stand in lines cut before they say whose.
    torn: HashSet<String>,
    /// Not everything could be read.
    partly: bool,
}

/// What the lines of the run logs say, in every directory of them and below.
/// Not in `prompts`, which is often inside one and holds none.
fn owners(runs: &[PathBuf], prompts: &Path, agent: AgentId, looked: &mut Looked) -> Owners {
    let mut out = Owners::default();
    let before = looked.unread.len();
    let mut all = BTreeSet::new();
    for dir in runs {
        // By its real path: one may be inside another
        let dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
        all.extend(files(&dir, "jsonl", Some(prompts), looked));
    }
    for path in all {
        let lines = match std::fs::File::open(&path) {
            Ok(file) => std::io::BufReader::new(file).split(b'\n'),
            Err(e) => {
                looked.unread.push((path, e.to_string()));
                continue;
            }
        };
        let mut cut = false;
        for line in lines {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    looked.unread.push((path.clone(), e.to_string()));
                    break;
                }
            };
            // Most lines name none
            let text = String::from_utf8_lossy(&line);
            if !text.contains(NAMES_ONE) {
                cut |= is_cut(&text);
                continue;
            }
            let Ok(Line { fields }) = serde_json::from_slice(&line) else {
                // Cut: somebody's, and it doesn't say whose
                match torn(&text) {
                    Some(begins) => _ = out.torn.insert(begins),
                    None => cut = true,
                }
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
        if cut {
            let why = "a line of it is cut, and may have said whose a log of a prompt is";
            looked.unread.push((path, why.into()));
        }
    }
    out.partly = looked.unread.len() > before;
    out
}

/// A line that names a log of a prompt has this.
const NAMES_ONE: &str = "\"prompt_sha256\"";

/// Whether `line`, which names no log as far as it goes, is the beginning of
/// one that may have: cut, as when its runner was killed.
fn is_cut(line: &str) -> bool {
    let line = line.trim();
    line.starts_with('{') && !line.ends_with('}')
}

/// How the name that a cut line gives begins, if it has enough of it.
fn torn(line: &str) -> Option<String> {
    let after = &line[line.find(NAMES_ONE)? + NAMES_ONE.len()..];
    let name: String = after
        .trim_start_matches([':', ' ', '"'])
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .collect();
    (name.len() >= 8).then_some(name)
}

/// Every file with this extension in `dir` and below it, but for what is in
/// `but`.
fn files(
    dir: &Path,
    extension: &str,
    but: Option<&Path>,
    looked: &mut Looked,
) -> BTreeSet<PathBuf> {
    let mut out = BTreeSet::new();
    if but == Some(dir) {
        return out;
    }
    let read = std::fs::read_dir(dir).and_then(|d| {
        d.map(|e| e.and_then(|e| Ok((e.path(), e.file_type()?))))
            .collect::<Result<Vec<_>, _>>()
    });
    match read {
        Ok(all) => {
            for (path, kind) in all {
                if kind.is_dir() {
                    out.extend(files(&path, extension, but, looked));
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

/// The SHA-256 a log of a prompt is named by, if `path` is named as one is.
fn sha_of(path: &Path) -> Option<&str> {
    let sha = path.file_name()?.to_str()?.strip_suffix(".json")?;
    let hex = |b: u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    (sha.len() == 64 && sha.bytes().all(hex)).then_some(sha)
}

/// Whether `path` is where the runner puts a log of a prompt in `prompts`:
/// `ab/ab12….json`. That directory may hold files of the operator's too.
fn is_a_log(prompts: &Path, path: &Path) -> bool {
    let Some(sha) = sha_of(path) else {
        return false;
    };
    path.strip_prefix(prompts)
        .is_ok_and(|p| *p == *Path::new(&sha[..2]).join(format!("{sha}.json")))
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

/// Why a file isn't what it seems to be.
const ANOTHER_CONTENT: &str = "its content isn't what its name says";

fn look(dirs: &Dirs, agent: AgentId, words: &Words) -> anyhow::Result<Looked> {
    let mut out = Looked::default();
    // By its real path, so that one file is one, however it was reached
    let prompts = std::fs::canonicalize(&dirs.prompts).unwrap_or_else(|_| dirs.prompts.clone());
    let (mut all, others): (BTreeSet<PathBuf>, BTreeSet<PathBuf>) =
        files(&prompts, "json", None, &mut out)
            .into_iter()
            .partition(|p| is_a_log(&prompts, p));
    out.others = others.len();
    crate::sealed::crash::point("logs:listed")?;
    // Only now, so that whoever wrote one of those is named here already
    let owners = owners(&dirs.runs, &prompts, agent, &mut out);
    out.owners_partly = owners.partly;
    let here: HashSet<String> = all
        .iter()
        .filter_map(|p| sha_of(p).map(str::to_owned))
        .collect();
    // Written elsewhere, when the directory was another
    for (sha, paths) in &owners.its {
        let found: Vec<PathBuf> = paths
            .iter()
            .filter(|p| sha_of(p) == Some(sha))
            .filter_map(|p| std::fs::canonicalize(p).ok())
            .collect();
        if found.is_empty() && !here.contains(sha) {
            out.gone += 1;
        }
        all.extend(found);
    }
    for path in all {
        // A link's target can have another name: then it isn't one of these
        let Some(sha) = sha_of(&path) else {
            continue;
        };
        let whose = match owners.of.get(sha) {
            Some(of) if !of.contains(&agent) => continue,
            Some(of) if of.len() > 1 => Whose::Shared,
            Some(_) => Whose::Its,
            // Somebody's, by a line that is cut before it says whose
            None if owners.torn.iter().any(|t| sha.starts_with(t)) => Whose::Torn,
            None => Whose::Nobodys,
        };
        let its = matches!(whose, Whose::Its | Whose::Shared);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(e) => {
                out.its_unread += usize::from(its);
                out.unread.push((path, e.to_string()));
                continue;
            }
        };
        let named_so = super::erase::sha256(&bytes).to_hex() == sha;
        if !path.starts_with(&prompts) && !named_so {
            out.its_unread += usize::from(its);
            out.unread.push((
                path,
                format!("{ANOTHER_CONTENT}, so it may be another file"),
            ));
            continue;
        }
        let (has, whole) = has(words, &bytes);
        if !(has || whole && named_so) {
            out.its_unread += usize::from(its);
            let why = match whole {
                true => "it was changed since it was written",
                false => "it isn't whole, as when it was cut while it was written",
            };
            out.unread.push((
                path,
                format!("{ANOTHER_CONTENT}: {why}. In what can be read of it the words aren't"),
            ));
            continue;
        }
        match its {
            true => out.looked.0 += 1,
            false => out.looked.1 += 1,
        }
        if has {
            let found = Found { path, named_so };
            match whose {
                Whose::Its => out.its.push(found),
                Whose::Shared => out.shared.push(found),
                Whose::Torn => out.torn.push(found),
                Whose::Nobodys => out.nobodys.push(found),
            }
        }
    }
    Ok(out)
}

/// Whose a log is, by the run logs.
enum Whose {
    Its,
    /// This agent's and another's: two sessions that are the same, byte by
    /// byte, are one file.
    Shared,
    /// A line names it that is cut before it says whose.
    Torn,
    Nobodys,
}

/// What the operator types to have them deleted.
fn phrase(n: usize, whose: &str) -> String {
    format!("delete {n} {whose} prompt logs")
}

/// Delete each. One that can't be deleted is said.
fn delete(all: &[Found], hand: &dyn Hand) -> Fate {
    let mut out = Fate::default();
    let mut dirs = BTreeSet::new();
    for Found { path, .. } in all {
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
        dirs.runs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(" and ")
    ));
    let looked = look(dirs, agent, words)?;
    for (path, why) in &looked.unread {
        hand.say(&format!("NOT LOOKED INTO: {}: {why}", path.display()));
    }
    let (its, nobodys) = looked.looked;
    hand.say(&format!(
        "{} of this agent's {its} logs have the words, and {} of {nobodys} that no run log here \
         says whose they are.{}",
        looked.its.len() + looked.shared.len(),
        looked.nobodys.len() + looked.torn.len(),
        match looked.gone {
            0 => String::new(),
            n => format!(
                " The run logs name {n} more of this agent's that aren't there: deleted since, or \
                 kept elsewhere."
            ),
        }
    ));
    if looked.others > 0 {
        hand.say(&format!(
            "{} other file(s) are kept there that aren't named as logs of prompts are. They \
             weren't looked into, and stay.",
            looked.others
        ));
    }
    let mut logs = Logs {
        its: Fate::kept(looked.its.len()),
        nobodys: Fate::kept(looked.nobodys.len() + looked.torn.len()),
        shared: looked.shared.len(),
        unread: looked.its_unread,
        partly: looked.unread.len() > looked.its_unread,
    };
    tell(logs)?;
    let list = |all: &[Found]| {
        for Found { path, named_so } in all {
            let note = match named_so {
                true => String::new(),
                false => format!(" ({ANOTHER_CONTENT}: cut while it was written, or changed)"),
            };
            hand.say(&format!("  {}{note}", path.display()));
        }
    };
    let stay = |all: &[Found], why: &str| {
        if !all.is_empty() {
            list(all);
            hand.say(&format!(
                "{why} So they stay, with the words in them, and this command deletes none of \
                 them."
            ));
        }
    };
    stay(
        &looked.shared,
        "Each of these is this agent's AND ANOTHER'S, by the run logs: two sessions that are the \
         same are one file.",
    );
    stay(
        &looked.torn,
        "A run log names each of these in a line that is cut before it says whose it is. It may \
         be another agent's.",
    );
    let nobodys = match looked.owners_partly {
        false => &looked.nobodys[..],
        true => {
            stay(
                &looked.nobodys,
                "Nothing that could be read says whose these are, but not all of the run logs \
                 could be read (above), and those may say that they are another agent's. Once \
                 they can be, run this again with the same versions to be asked.",
            );
            &[]
        }
    };
    let ask = |all: &[Found], whose: &str, what: &str| -> anyhow::Result<bool> {
        if all.is_empty() {
            return Ok(false);
        }
        list(all);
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
    // What stands if nothing after it is written down any more
    let being = |n: usize| Fate {
        unsure: n,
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
        crate::sealed::crash::point("logs:deleted")?;
        tell(logs)?;
        hand.say(&format!("{} deleted.", logs.its.deleted));
    }
    if ask(
        nobodys,
        "unknown",
        "These may be this agent's or ANOTHER'S: nothing here says whose. This agent is told how \
         many there are and whether they stay.",
    )? {
        let torn = Fate::kept(looked.torn.len());
        logs.nobodys = Fate {
            kept: torn.kept,
            ..being(nobodys.len())
        };
        tell(logs)?;
        logs.nobodys = Fate {
            kept: torn.kept,
            ..delete(nobodys, hand)
        };
        tell(logs)?;
        hand.say(&format!("{} deleted.", logs.nobodys.deleted));
    }
    tracing::warn!(
        event_type = "operator_memory_prompt_logs",
        agent_id = %agent,
        with_words = looked.its.len(),
        deleted = logs.its.deleted,
        unknown_with_words = looked.nobodys.len() + looked.torn.len(),
        unknown_deleted = logs.nobodys.deleted,
        shared = looked.shared.len(),
        unread = looked.unread.len(),
        "the logs of prompts were looked into after an erase"
    );
    Ok(())
}
