//! Looking for words in everything this machine has of one agent: every
//! version on every line, saves never finished, and the plain files beside
//! them. Changes nothing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::ActReason;
use agora_agentkit::state::storage::{OpenError, SetAside};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use chrono::{DateTime, Utc};
use zeroize::Zeroizing;

use super::recovered::Copy;
use super::words::{Words, texts};
use super::{Agent, Env, for_terminal};
use crate::sealed::records::Records;
use crate::sealed::text::DATE;
use agora_agentkit::reactor::seed::memory::short_head;

/// What a file beside the sealed history is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    /// `state.json`.
    Current,
    /// A whole state kept beside: an archive, a rescued one, a cut save. Of a
    /// version or of none ([`super::plain::States`]).
    State,
    /// A notice the agent was shown, or that another replaced: it can quote
    /// what changed in its memory.
    OldNotice,
    /// The `memory` tool's search index, built again when it is needed.
    Index,
    /// What an erase moved to `sealed/erase/`, and nothing took from there.
    Aside,
    /// Anything else.
    Other,
}

impl Kind {
    fn of(relative: &Path) -> Self {
        let name = relative.to_string_lossy();
        let inside = name.strip_prefix("sealed/");
        match inside {
            None if name == "state.json" => Self::Current,
            None if name.starts_with("state.") || name.starts_with("unsaved.") => Self::State,
            None if name == crate::sealed::history_index::UNSEALED_INDEX_FILE => Self::Index,
            Some(n) if n == crate::sealed::history_index::HISTORY_INDEX_FILE => Self::Index,
            Some(n) if n.starts_with("notice.") && n != "notice.json" => Self::OldNotice,
            Some(n) if n.starts_with("erase/") && n.ends_with(".copy") => Self::Aside,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Place {
    Version {
        head: HeadRef,
        saved: Option<DateTime<Utc>>,
        main: bool,
    },
    Unfinished(HeadRef),
    /// By its path in the agent's directory.
    File(PathBuf, Kind),
    /// The agent's memory of 3 May 2026, recovered since: by its whole path.
    Recovered(PathBuf),
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Version { head, saved, main } => {
                write!(
                    f,
                    "version {} (head {})",
                    head.seq,
                    short_head(&head.entry_hash)
                )?;
                if let Some(saved) = saved {
                    write!(f, ", saved {}", saved.format(DATE))?;
                }
                f.write_str(if *main { "" } else { ", on a line set aside" })
            }
            Self::Recovered(path) => write!(
                f,
                "{}, the agent's memory of 3 May 2026, recovered since",
                path.display()
            ),
            Self::Unfinished(head) => write!(f, "a save never finished, numbered {}", head.seq),
            Self::File(path, kind) => write!(
                f,
                "{}{}",
                path.display(),
                match kind {
                    Kind::Current => ", the state the agent runs on",
                    Kind::Index => ", the search index",
                    _ => "",
                }
            ),
        }
    }
}

pub struct Found {
    pub place: Place,
    pub matches: usize,
    /// By the part of the state: `memory`, `soul`.
    pub parts: BTreeMap<String, usize>,
    pub lines: Vec<Zeroizing<String>>,
}

pub struct Looked {
    pub found: Vec<Found>,
    pub versions: usize,
    pub files: usize,
    pub erased: usize,
    /// Which version holds which state, of those that opened.
    pub states: super::plain::States,
    /// The copy recovered from May 2026.
    pub recovered: Copy,
    /// Versions that didn't open.
    pub unopened: Vec<HeadRef>,
    /// What couldn't be looked into, and why: never with content.
    pub unread: Vec<(String, String)>,
}

impl Looked {
    /// Begun with the copy recovered from May 2026, and its lines.
    fn with(recovered: Copy, lines: Vec<Zeroizing<String>>) -> Self {
        let mut out = Self {
            found: Vec::new(),
            versions: 0,
            files: 0,
            erased: 0,
            states: Default::default(),
            unopened: Vec::new(),
            unread: Vec::new(),
            recovered: Copy::NotConfigured,
        };
        match &recovered {
            Copy::Read { path, matches, .. } => {
                out.files += 1;
                if *matches > 0 {
                    out.found.push(Found {
                        place: Place::Recovered(path.clone()),
                        matches: *matches,
                        parts: BTreeMap::from([("memory".to_string(), *matches)]),
                        lines,
                    });
                }
            }
            Copy::Unread { path, error } => out
                .unread
                .push((Place::Recovered(path.clone()).to_string(), error.clone())),
            Copy::NotConfigured | Copy::None => {}
        }
        out.recovered = recovered;
        out
    }

    /// The versions that have the words.
    pub fn heads(&self) -> Vec<HeadRef> {
        self.found
            .iter()
            .filter_map(|f| match f.place {
                Place::Version { head, .. } => Some(head),
                _ => None,
            })
            .collect()
    }

    /// The plain files that have the words, in the agent's directory.
    pub fn files_with(&self, kinds: &[Kind]) -> Vec<&Path> {
        self.found
            .iter()
            .filter_map(|f| match &f.place {
                Place::File(path, kind) if kinds.contains(kind) => Some(&**path),
                _ => None,
            })
            .collect()
    }

    /// For the operator. `lines`: with the text.
    pub fn report(&self, lines: bool) -> String {
        let mut out = String::new();
        for f in &self.found {
            let parts: Vec<String> = f.parts.iter().map(|(p, n)| format!("{p} {n}")).collect();
            out.push_str(&format!(
                "{}: {} match(es) ({})\n",
                f.place,
                f.matches,
                for_terminal(&parts.join(", "))
            ));
            // The index is a copy of the versions' lines
            for line in f
                .lines
                .iter()
                .filter(|_| lines && !matches!(f.place, Place::File(_, Kind::Index)))
            {
                out.push_str(&format!("    | {}\n", for_terminal(line)));
            }
        }
        for (what, why) in &self.unread {
            out.push_str(&format!("NOT LOOKED INTO: {what}: {why}\n"));
        }
        out.push_str(&format!(
            "Looked into {} version(s) and {} file(s); {} hold(s) the words, {} couldn't be \
             looked into, {} version(s) erased before.\n",
            self.versions,
            self.files,
            self.found.len(),
            self.unread.len(),
            self.erased,
        ));
        out
    }

    fn add(&mut self, place: Place, each: impl FnOnce(&mut dyn FnMut(&str, &str)), words: &Words) {
        let mut found = Found {
            place,
            matches: 0,
            parts: BTreeMap::new(),
            lines: Vec::new(),
        };
        each(&mut |part, text| {
            let hits = words.in_text(text);
            if hits.matches > 0 {
                found.matches += hits.matches;
                *found.parts.entry(part.to_string()).or_default() += hits.matches;
                found.lines.extend(hits.lines);
            }
        });
        if found.matches > 0 {
            self.found.push(found);
        }
    }
}

/// `agora-seed memory-find`. The agent is told of it before anything is
/// looked into.
pub async fn find(
    env: &Env<'_>,
    id: agora_agentkit::ids::AgentId,
    words: &Words,
    reason: &ActReason,
    lines: bool,
) -> anyhow::Result<Looked> {
    anyhow::ensure!(!words.are_in(reason.as_str()), super::WORDS_IN_REASON);
    let agent = Agent::take(env, id).await?;
    let line = agent.line(env).await?;
    let aside = agent.seal.set_aside(&line, &agent.trusted).await?;
    super::told::add(
        &agent.dir,
        super::told::Told {
            at: Utc::now(),
            reason: reason.clone(),
            by: crate::sealed::acts::By::Here,
            what: super::told::What::Searched { lines },
        },
    )?;
    let looked = everywhere(env, &agent, &line, &aside, words).await?;
    tracing::info!(
        event_type = "operator_memory_find",
        agent_id = %id,
        phrases = words.len(),
        lines,
        versions = looked.versions,
        files = looked.files,
        found = looked.found.len(),
        unread = looked.unread.len(),
        "an operator searched an agent's saved history; the agent is told at its next session"
    );
    Ok(looked)
}

/// Look into everything. A version that isn't on this machine is read from
/// Agora, and not kept.
pub(super) async fn everywhere(
    env: &Env<'_>,
    agent: &Agent,
    line: &[SignedStateEntry],
    aside: &SetAside,
    words: &Words,
) -> anyhow::Result<Looked> {
    let mut lines = Vec::new();
    // Whose the copy is stands in `state.json`. Damaged, the rest is looked
    // into all the same
    let (recovered, unknown) = match agent.state(env).await {
        Ok(state) => {
            let each = |line: &str| lines.push(Zeroizing::new(line.to_string()));
            let copy = super::recovered::look(env.recovered, &state, agent.id, words, each);
            (copy, false)
        }
        Err(_) => (Copy::NotConfigured, env.recovered.is_some()),
    };
    let mut out = Looked::with(recovered, lines);
    if unknown {
        out.unread.push((
            "the agent's memory of 3 May 2026, recovered since".into(),
            "state.json, which says whose it is, can't be read".into(),
        ));
    }
    let seal = &agent.seal;
    let mut opener = crate::sealed::version::Opener::new(vec![seal], env.api, &agent.keys)
        .fetching(agent.reach.on_agora());
    let on_main = Versions::of(line);
    let heads = seal.versions_here(line, aside);
    for head in &heads {
        let main = on_main.get(&head.entry_hash).is_some();
        let home = std::iter::once(line)
            .chain(aside.lines().iter().map(|l| &l[..]))
            .find(|l| l.iter().any(|e| e.entry_hash() == head.entry_hash));
        let entry = home.and_then(|l| l.iter().find(|e| e.entry_hash() == head.entry_hash));
        let state = match seal
            .open_anywhere(&agent.keys, line, aside, &head.entry_hash)
            .await
        {
            Ok(opened) => Ok(opened.state),
            Err(OpenError::Erased(_)) => {
                out.erased += 1;
                continue;
            }
            Err(OpenError::NotHere(_)) if let (Some(home), Some(entry)) = (home, entry) => opener
                .open(home, &Versions::of(home), &entry.entry)
                .await
                .map(|o| o.state)
                .map_err(|e| format!("{e:#}")),
            Err(e) => Err(said(&e)),
        };
        let place = Place::Version {
            head: *head,
            saved: entry.and_then(|e| DateTime::from_timestamp_micros(e.entry.state_at)),
            main,
        };
        match state {
            Ok(state) => {
                out.versions += 1;
                out.states.add(super::plain::hashes(&state), *head);
                out.add(place, |mut each| texts(&state, &mut each), words);
            }
            Err(why) => {
                out.unopened.push(*head);
                out.unread.push((place.to_string(), why));
            }
        }
    }
    unfinished(agent, line, &heads, &mut opener, words, &mut out).await;
    let (dir, mut files) = (agent.dir.clone(), Vec::new());
    walk(&dir, &dir, &mut files, &mut out);
    for relative in files {
        file(&dir, relative, words, &mut out);
    }
    Ok(out)
}

/// Without serde's text, which can quote content.
fn said(e: &OpenError) -> String {
    match e {
        OpenError::Json(e) => format!("it isn't the JSON of a state ({:?})", e.classify()),
        e => e.to_string(),
    }
}

/// Saves whose record was never committed: their state is still in a blob.
async fn unfinished(
    agent: &Agent,
    line: &[SignedStateEntry],
    known: &[HeadRef],
    opener: &mut crate::sealed::version::Opener<'_>,
    words: &Words,
    out: &mut Looked,
) {
    let records = Records::numbered(&agent.seal, &[("outbox", "tmp"), ("outbox", "abandoned")]);
    for u in &records.unread {
        out.unread
            .push((u.path.display().to_string(), u.error.clone()));
    }
    let mut all = Records::all(&agent.seal)
        .items
        .into_iter()
        .map(|i| i.entry)
        .collect::<Vec<_>>();
    all.extend(line.iter().cloned());
    all.extend(records.items.iter().map(|i| i.entry.clone()));
    for item in &records.items {
        let head = HeadRef {
            entry_hash: item.entry.entry_hash(),
            seq: item.entry.entry.seq,
        };
        let blob = item.entry.entry.blob.as_ref();
        let here = blob.is_some_and(|b| {
            let path = agent.seal.dir().join("blobs").join(b.sha256.to_hex());
            path.exists()
        });
        if !here || known.contains(&head) || crate::sealed::acts::is_mark(item.entry.entry.kind) {
            continue;
        }
        let place = Place::Unfinished(head);
        let opened = match crate::sealed::check::main_line(&all, &head.entry_hash) {
            Some(line) => opener
                .open(&line, &Versions::of(&line), &item.entry.entry)
                .await
                .map_err(|e| format!("{e:#}")),
            None => Err("what it was saved on isn't all here".into()),
        };
        match opened {
            Ok(opened) => {
                out.files += 1;
                out.add(place, |mut each| texts(&opened.state, &mut each), words);
            }
            Err(why) => out.unread.push((place.to_string(), why)),
        }
    }
}

/// Every file under `dir` that can hold plain text: not the sealed blobs,
/// nor the records, which are hashes and signatures.
fn walk(root: &Path, dir: &Path, files: &mut Vec<PathBuf>, out: &mut Looked) {
    let inside = |p: &Path| p.strip_prefix(root).unwrap_or(p).to_path_buf();
    let read = std::fs::read_dir(dir).and_then(|d| {
        d.map(|e| e.map(|e| e.path()))
            .collect::<Result<Vec<_>, _>>()
    });
    let mut paths = match read {
        Ok(paths) => paths,
        Err(e) => {
            out.unread
                .push((inside(dir).display().to_string(), e.to_string()));
            return;
        }
    };
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if path.is_dir() {
            if !["blobs", "sent", "outbox", "items"].contains(&name.as_str()) {
                walk(root, &path, files, out);
            }
        } else if !name.ends_with(".lock") {
            files.push(inside(&path));
        }
    }
}

fn file(dir: &Path, relative: PathBuf, words: &Words, out: &mut Looked) {
    let bytes = match std::fs::read(dir.join(&relative)) {
        Ok(bytes) => Zeroizing::new(bytes),
        Err(e) => {
            out.unread
                .push((relative.display().to_string(), e.to_string()));
            return;
        }
    };
    out.files += 1;
    let kind = Kind::of(&relative);
    // A resolution's record: hashes and signatures, and the operator's note
    let name = relative
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let record = relative.starts_with("sealed/lost")
        && ["INTENT", "DONE", "ABANDONED"]
            .iter()
            .any(|n| name.starts_with(n));
    let place = Place::File(relative, kind);
    let whole = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
    if matches!(kind, Kind::State | Kind::Current) && whole.is_none() {
        out.unread.push((
            place.to_string(),
            "it isn't whole, so only what can be read of it was looked into".into(),
        ));
    }
    out.add(
        place,
        |mut each| match whole {
            Some(v) if record => {
                if let Some(note) = v.get("note").and_then(|n| n.as_str()) {
                    each("note", note);
                }
            }
            Some(v) => match v.get("state").filter(|s| s.is_object()) {
                Some(state) => texts(state, &mut each),
                None => texts(&v, &mut each),
            },
            // Lines of JSON, or a damaged file: as it stands, and each line
            // that parses
            None => {
                let text = Zeroizing::new(String::from_utf8_lossy(&bytes).into_owned());
                let mut rest = Zeroizing::new(String::new());
                for line in text.lines() {
                    match serde_json::from_str::<serde_json::Value>(line) {
                        Ok(v) if v.is_object() || v.is_array() => texts(&v, &mut each),
                        _ => {
                            rest.push_str(line);
                            rest.push('\n');
                        }
                    }
                }
                each("text", &rest);
            }
        },
        words,
    );
}
