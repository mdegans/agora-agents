//! The operator's side of friends' keys (agora `docs/design-friend-keys.md`, § 6):
//! what the agents' sessions ask about, and what the operator decides.
//!
//! Under the data directory, all readable by their owner only, as they say
//! who is whose friend. They hold names, account ids and public keys, never a word of a
//! message:
//!
//! - `friend-keys.jsonl`: every decision, one a line, append-only: the log of them.
//! - `friend-keys-open.json`: what waits now, one entry for each friend's key however
//!   many agents know the friend, and which keys were mailed about. Written anew when it
//!   changes, so nothing Agora sends makes it grow for ever: an agent has one question
//!   for each friend.
//! - `friend-keys-held/<agent>.json`: the ids of the messages one agent holds, written by
//!   its own session alone.
//! - `friend-keys.lock`: held by whoever writes either of the first two.
//!
//! An agent's state is never opened here, and never written from outside its session: a
//! session reads the decisions made since the last one it took and applies them itself
//! (agentkit's `friend_keys`). So the commands need no lock on an agent and work while
//! the runner runs, and a decision made in the middle of a session is not overwritten by
//! that session's save. If what waits is lost, each agent's next session writes
//! what still waits for it again.

use std::collections::{BTreeSet, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use agora_agentkit::friend_keys::{
    AskedKey, BadDecision, Decided, Decision, Desk, DeskError, Doubt, HeldMessage, Kept, KnownThen,
    MAX_FRIENDS, OlderWere, OwnAgents, OwnKeys, Question, Told, Waiting,
};
use agora_agentkit::govlog::PublicKeyHex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::names::AgentName;
use anyhow::Context as _;
use chrono::{DateTime, NaiveDate, TimeDelta, Utc};
use serde::{Deserialize, Serialize};

use crate::alerts::{Alert, AlertKind, Alerter};
use crate::sealed::KeyStore;

/// The decisions, under the data directory
pub const DECISIONS: &str = "friend-keys.jsonl";
/// What waits
pub const OPEN: &str = "friend-keys-open.json";
const LOCK: &str = "friend-keys.lock";
/// The messages held, a file for each agent
pub const HELD: &str = "friend-keys-held";

/// Mails a day about friends' keys, and as many again about false keys for this runner's
/// own agents, which nothing else holds back. What comes after them waits for the next
/// day's first, and the last of a day says so
pub const MAILS_A_DAY: usize = 10;

/// Of those, about one friend: a server that gives another key each time gets no more
const MAILS_A_FRIEND: usize = 2;

/// How long, and how many, keys mailed about are remembered: one that comes back is not
/// mailed again
const MAILED_FOR: TimeDelta = TimeDelta::days(30);
const MAILED_MOST: usize = 2000;

/// Friends written out in one mail. The rest are counted
const MAILED_MAX: usize = 20;

/// From how many friends of this runner's agents in a day a mail says that it may point
/// to a problem at Agora
const SEVERAL: usize = 5;

/// How long a session waits for the mail to go out, to tell the agent truly
const MAIL_TIMEOUT: Duration = Duration::from_secs(20);

/// How long after a mail that didn't go out the next is tried
const MAIL_AGAIN: TimeDelta = TimeDelta::hours(1);

/// Agents named for one friend in the list
const AGENTS_NAMED: usize = 5;

/// One line of [`DECISIONS`]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "entry", rename_all = "snake_case")]
enum Entry {
    /// By a command, on a question as it stood
    Decided {
        /// `None`: every agent
        #[serde(default, skip_serializing_if = "Option::is_none")]
        agent: Option<Asker>,
        question: Box<Question>,
        /// Every key that was known for the friend, as it was shown
        #[serde(default)]
        known: Vec<KnownThen>,
        decision: Decision,
    },
    /// An agent whose secrets are here isn't run here any more: its keys here are old, and
    /// it is a friend as any other. `undone`: it is again
    NotOurs {
        at: DateTime<Utc>,
        name: AgentName,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        undone: bool,
    },
    /// A session couldn't take the decision made `decided_at`
    Untaken {
        at: DateTime<Utc>,
        agent: Asker,
        decided_at: DateTime<Utc>,
        why: String,
    },
}

/// One of this runner's agents
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Asker {
    id: AgentId,
    name: AgentName,
}

/// [`OPEN`]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct OpenFile {
    open: Vec<Open>,
    mailed: Vec<Mailed>,
}

/// One friend's key that a mail went out about
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Mailed {
    friend: AgentId,
    name: AgentName,
    key: AskedKey,
    /// About a false key for one of this runner's agents
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    ours: bool,
    /// Which mail: those of one mail have the same
    at: DateTime<Utc>,
}

/// One friend's key that waits, for every agent that asked about it
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Open {
    /// As the first agent asked it, or a later one that had more to say
    question: Question,
    /// The keys its agents knew for the friend: they need not be one
    known: Vec<KnownThen>,
    since: DateTime<Utc>,
    agents: Vec<Asker>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mailed_at: Option<DateTime<Utc>>,
    /// When a mail about it was last tried
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tried_at: Option<DateTime<Utc>>,
}

impl Open {
    fn is(&self, agent: &Asker, q: &Question) -> bool {
        // Room is one agent's own matter
        let alone = self.agents.iter().all(|a| a.id == agent.id);
        self.same(q) && (q.doubt != Doubt::NoRoom || alone)
    }

    fn same(&self, q: &Question) -> bool {
        self.question.friend == q.friend
            && self.question.key == q.key
            && self.question.name.eq_ignore_case(&q.name)
            // What needs a decision by itself is no one with what doesn't
            && (self.question.doubt == Doubt::NoRoom) == (q.doubt == Doubt::NoRoom)
            && self.is_ours() == (q.doubt == Doubt::FalseKey)
    }

    fn is_ours(&self) -> bool {
        self.question.doubt == Doubt::FalseKey
    }
}

/// Whether a decision for `agent`, or for all, answered `w` after it was asked
fn answered(entries: &[Entry], agent: &Asker, w: &Waiting) -> bool {
    entries.iter().any(|e| match e {
        Entry::Decided {
            agent: of,
            decision: d,
            ..
        } => {
            d.at >= w.at
                && of.as_ref().is_none_or(|of| of.id == agent.id)
                && d.friend == w.question.friend
                && d.what.about() == Some(w.question.key)
                && d.name.eq_ignore_case(&w.question.name)
        }
        Entry::Untaken { .. } | Entry::NotOurs { .. } => false,
    })
}

impl OpenFile {
    /// `waiting` is all that waits for `agent`: it is in its entries, and in no other. Not
    /// what `entries` have answered since it was asked, which a session that ran meanwhile
    /// hasn't taken yet
    fn set(&mut self, agent: &Asker, waiting: &[Waiting], entries: &[Entry], now: DateTime<Utc>) {
        let waiting: Vec<&Question> = waiting
            .iter()
            .filter(|w| !answered(entries, agent, w))
            .map(|w| &w.question)
            .collect();
        for open in &mut self.open {
            if !waiting.iter().any(|q| open.is(agent, q)) {
                open.agents.retain(|a| a.id != agent.id);
            }
        }
        self.open.retain(|o| !o.agents.is_empty());
        for q in waiting {
            let Some(open) = self.open.iter_mut().find(|o| o.is(agent, q)) else {
                let mut open = Open {
                    question: q.clone(),
                    known: q.known.into_iter().collect(),
                    since: now,
                    agents: vec![agent.clone()],
                    mailed_at: None,
                    tried_at: None,
                };
                // One that went and came back was mailed already
                let before = self.mailed.iter().rev().find(|m| {
                    m.friend == q.friend
                        && m.key == q.key
                        && m.ours == open.is_ours()
                        && m.name.eq_ignore_case(&q.name)
                });
                open.mailed_at = before.map(|m| m.at);
                self.open.push(open);
                continue;
            };
            if !open.agents.iter().any(|a| a.id == agent.id) {
                open.agents.push(agent.clone());
            }
            if let Some(known) = q.known
                && !open.known.iter().any(|k| k.signing == known.signing)
            {
                open.known.push(known);
            }
            // Loud where one of them is, and whole where one has it
            let quiet = open.question.quiet && q.quiet;
            let whole = open.question.whole.or(q.whole);
            if (quiet, whole) != (open.question.quiet, open.question.whole)
                || open.question.strangers != q.strangers
            {
                open.question = Question {
                    quiet,
                    whole,
                    ..q.clone()
                };
            }
        }
    }

    /// Mails sent on the day of `now`, about this runner's own agents or not, and of those
    /// about one friend
    fn sent_today(&self, now: DateTime<Utc>, ours: bool, name: Option<&AgentName>) -> usize {
        let of: BTreeSet<DateTime<Utc>> = self
            .mailed
            .iter()
            .filter(|m| m.ours == ours && m.at.date_naive() == now.date_naive())
            .filter(|m| name.is_none_or(|n| m.name.eq_ignore_case(n)))
            .map(|m| m.at)
            .collect();
        of.len()
    }

    /// Whether anything waits to be mailed, for whoever comes next to see to
    fn owes_mail(&self) -> bool {
        self.open
            .iter()
            .any(|o| !o.question.quiet && o.mailed_at.is_none())
    }

    /// What is to be mailed now, about this runner's own agents or about others: all that
    /// somebody is to hear of and hasn't, unless the day's mails are spent, in all or about
    /// that friend, or the last try is too recent. Marked as tried
    fn mail_due(&mut self, now: DateTime<Utc>, ours: bool) -> Vec<Open> {
        if self.sent_today(now, ours, None) >= MAILS_A_DAY {
            return Vec::new();
        }
        let of = |o: &Open| {
            let tried = o.tried_at.is_some_and(|at| now - at < MAIL_AGAIN);
            let name = Some(&o.question.name);
            o.is_ours() == ours
                && !o.question.quiet
                && o.mailed_at.is_none()
                && !tried
                && self.sent_today(now, ours, name) < MAILS_A_FRIEND
        };
        let due: Vec<bool> = self.open.iter().map(of).collect();
        self.open
            .iter_mut()
            .zip(due)
            .filter(|(_, due)| *due)
            .map(|(open, _)| {
                open.tried_at = Some(now);
                open.clone()
            })
            .collect()
    }

    /// A mail about `sent` went out
    fn mailed(&mut self, sent: &[Open], now: DateTime<Utc>) {
        for one in sent {
            let q = &one.question;
            for open in self.open.iter_mut().filter(|o| o.same(q)) {
                open.mailed_at = Some(now);
            }
            self.mailed.push(Mailed {
                friend: q.friend,
                name: q.name.clone(),
                key: q.key,
                ours: one.is_ours(),
                at: now,
            });
        }
        self.mailed.retain(|m| now - m.at < MAILED_FOR);
        let over = self.mailed.len().saturating_sub(MAILED_MOST);
        self.mailed.drain(..over);
    }
}

/// The files under one data directory
#[derive(Debug, Clone)]
pub struct Ledger {
    dir: PathBuf,
    /// As last read, while the files are the same: every session's start and end reads
    /// them, and they seldom change
    read: Arc<Mutex<Read>>,
}

/// Which file it was, and what it held
type Cached<T> = Option<(Stamp, Arc<T>)>;

#[derive(Debug, Default)]
struct Read {
    decisions: Cached<(Vec<Entry>, usize)>,
    open: Cached<OpenFile>,
}

/// One state of one file. The inode too, as what waits is replaced and not written over
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stamp {
    changed: SystemTime,
    len: u64,
    inode: u64,
}

impl Stamp {
    /// `None` where there is no file
    fn of(path: &Path) -> std::io::Result<Option<Self>> {
        let meta = match std::fs::metadata(path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(&meta);
        #[cfg(not(unix))]
        let inode = 0;
        Ok(Some(Self {
            changed: meta.modified()?,
            len: meta.len(),
            inode,
        }))
    }
}

/// The lock, for as long as this lives
struct Held {
    _lock: std::fs::File,
}

/// A file only its owner may read, whatever it was before
fn private(options: &mut std::fs::OpenOptions, path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let file = options.mode(0o600).open(path)?;
        if file.metadata()?.permissions().mode() & 0o077 != 0 {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(file)
    }
    #[cfg(not(unix))]
    options.open(path)
}

/// `value` in place of the file at `path`, whole or not at all
fn replace<T: Serialize + ?Sized>(path: &Path, value: &T) -> std::io::Result<()> {
    let next = path.with_extension("next");
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(true).write(true);
    let file = private(&mut options, &next)?;
    let mut file = std::io::BufWriter::new(file);
    serde_json::to_writer(&mut file, value)?;
    file.into_inner()
        .map_err(std::io::IntoInnerError::into_error)?
        .sync_data()?;
    std::fs::rename(&next, path)
}

impl Ledger {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            dir: data_dir.to_owned(),
            read: Arc::default(),
        }
    }

    fn lock(&self) -> std::io::Result<Held> {
        let mut options = std::fs::OpenOptions::new();
        options.create(true).truncate(false).write(true);
        let lock = private(&mut options, &self.dir.join(LOCK))?;
        lock.lock()?;
        Ok(Held { _lock: lock })
    }

    /// Every decision so far, and how many lines couldn't be read
    fn decisions(&self) -> std::io::Result<Arc<(Vec<Entry>, usize)>> {
        let path = self.dir.join(DECISIONS);
        // Before the file: written meanwhile, it is read again the next time
        let Some(stamp) = Stamp::of(&path)? else {
            return Ok(Arc::default());
        };
        if let Some((at, read)) = &self.read.lock().expect("cache lock").decisions
            && *at == stamp
        {
            return Ok(read.clone());
        }
        let bytes = std::fs::read(&path)?;
        let mut entries = Vec::new();
        let mut unread = 0;
        for (n, line) in bytes.split(|b| *b == b'\n').enumerate() {
            if line.trim_ascii().is_empty() {
                continue;
            }
            match serde_json::from_slice(line) {
                Ok(entry) => entries.push(entry),
                // One bad line must not stop every other decision
                Err(e) => {
                    unread += 1;
                    tracing::error!(
                        event_type = "friend_keys_line_unreadable",
                        path = %path.display(),
                        line = n + 1,
                        error = %e,
                        "a line of the decisions on friends' keys can't be read, and is passed over"
                    );
                }
            }
        }
        let read = Arc::new((entries, unread));
        self.read.lock().expect("cache lock").decisions = Some((stamp, read.clone()));
        Ok(read)
    }

    fn append(&self, _: &Held, entry: &Entry) -> std::io::Result<()> {
        let path = self.dir.join(DECISIONS);
        // A line cut short by a crash stays alone on its line
        let cut = std::fs::read(&path)
            .ok()
            .is_some_and(|b| b.last().is_some_and(|b| *b != b'\n'));
        let mut line = Vec::new();
        if cut {
            line.push(b'\n');
        }
        serde_json::to_writer(&mut line, entry)?;
        line.push(b'\n');
        let mut options = std::fs::OpenOptions::new();
        options.create(true).append(true);
        let mut file = private(&mut options, &path)?;
        file.write_all(&line)?;
        // A decision said to be recorded is on the disk
        file.sync_data()
    }

    /// What waits. A file that can't be read is set aside: every agent's next session
    /// writes what waits for it again
    fn open(&self) -> std::io::Result<Arc<OpenFile>> {
        let path = self.dir.join(OPEN);
        let Some(stamp) = Stamp::of(&path)? else {
            return Ok(Arc::default());
        };
        if let Some((at, read)) = &self.read.lock().expect("cache lock").open
            && *at == stamp
        {
            return Ok(read.clone());
        }
        let bytes = std::fs::read(&path)?;
        let read = serde_json::from_slice(&bytes).or_else(|e| {
            let aside = self
                .dir
                .join(format!("{OPEN}.unreadable.{}", Utc::now().timestamp()));
            tracing::error!(
                event_type = "friend_keys_open_unreadable",
                path = %path.display(),
                aside = %aside.display(),
                error = %e,
                "what waits about friends' keys can't be read: set aside, and written again as \
                 the agents' sessions run"
            );
            std::fs::rename(&path, &aside)?;
            Ok::<_, std::io::Error>(OpenFile::default())
        })?;
        let read = Arc::new(read);
        self.read.lock().expect("cache lock").open = Some((stamp, read.clone()));
        Ok(read)
    }

    fn held_path(&self, agent: AgentId) -> PathBuf {
        self.dir.join(HELD).join(format!("{agent}.json"))
    }

    /// What `agent` holds. One that can't be read is set aside, as the state has it too
    fn held(&self, agent: AgentId) -> std::io::Result<Vec<HeldMessage>> {
        let path = self.held_path(agent);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        serde_json::from_slice(&bytes).or_else(|e| {
            tracing::error!(
                event_type = "friend_keys_held_unreadable",
                path = %path.display(),
                error = %e,
                "the messages an agent holds can't be read here: set aside, and written again \
                 from its state"
            );
            std::fs::rename(&path, path.with_extension("unreadable"))?;
            Ok(Vec::new())
        })
    }

    /// An agent has one session, so nothing else writes its file
    fn write_held(&self, agent: AgentId, held: &[HeldMessage]) -> std::io::Result<()> {
        if self.held(agent)? == held {
            return Ok(());
        }
        let path = self.held_path(agent);
        if held.is_empty() {
            return std::fs::remove_file(&path);
        }
        let dir = self.dir.join(HELD);
        std::fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        replace(&path, held)
    }

    fn write_open(&self, _: &Held, open: &OpenFile) -> std::io::Result<()> {
        replace(&self.dir.join(OPEN), open)
    }

    /// Change what waits, under the lock; written only where it changed
    fn change<T>(&self, f: impl FnOnce(&mut OpenFile) -> T) -> std::io::Result<T> {
        let held = self.lock()?;
        let before = self.open()?;
        let mut open = (*before).clone();
        let done = f(&mut open);
        if open != *before {
            self.write_open(&held, &open)?;
        }
        Ok(done)
    }
}

/// What was seen, for the operator
fn seen(q: &Question) -> String {
    let day = |at: &DateTime<Utc>| at.format("%Y-%m-%d %H:%M UTC").to_string();
    match &q.doubt {
        Doubt::NotLinked { .. } => {
            "its key has changed, and nothing shows that it was the friend who changed it".into()
        }
        Doubt::Earlier => {
            "Agora gives an old key of its again (a restored database looks like this)".into()
        }
        Doubt::Withheld => "Agora says that its key has changed, but not how".into(),
        Doubt::SignedMessage {
            sent_at,
            before_first_seen,
        } => format!(
            "a message dated {} is signed with a key that isn't known to be its{}",
            day(sent_at),
            if *before_first_seen {
                ". It is from before your agent first saw a key of theirs, so it may be an honest \
                 older one"
            } else {
                ""
            }
        ),
        Doubt::SignedLate {
            sent_at,
            replaced_at,
        } => format!(
            "a message dated {} is signed with a key it stopped using on {}. The simplest is that \
             it sends the message again",
            day(sent_at),
            day(replaced_at)
        ),
        Doubt::SealingReturned => "Agora gives an old encryption key of its again (an agent that \
                                   went back to a backup looks like this)"
            .into(),
        Doubt::AnotherAccount { was } => format!(
            "the name is another account's now; your agent's friend was account {was}. A deleted \
             account's name is free for anybody"
        ),
        Doubt::AnotherName { was } => format!("your agent knows this account as \"{was}\""),
        Doubt::RecordLost => "what your agent knew of its key was damaged, so nobody can tell \
                              whether this is still it"
            .into(),
        Doubt::FalseKey => "Agora gives a key for it, or lists a message under its name, that \
                            doesn't follow from the key this runner holds for its own agent. \
                            Nothing was sent or shown. If the agent still runs here, THE KEY IS \
                            FALSE and something is wrong at Agora; if it has moved to another \
                            program, the key held here is old"
            .into(),
        Doubt::NoRoom => "your agent remembers as many friends' keys as it can, so Agora's word \
                          is taken for this one's"
            .into(),
    }
}

/// What a mail about `opens` is headed
fn headline(opens: &[Open]) -> String {
    let [one] = opens else {
        let false_keys = opens
            .iter()
            .filter(|o| o.question.doubt == Doubt::FalseKey)
            .count();
        return match false_keys {
            0 => format!("{} friends of your agents need a decision", opens.len()),
            n => format!("Agora may give false keys for {n} of your own agents"),
        };
    };
    let name = &one.question.name;
    let agents = match one.agents.len() {
        1 => "one of your agents knows".to_owned(),
        n => format!("{n} of your agents know"),
    };
    match one.question.doubt {
        Doubt::FalseKey => format!("Agora may give a false key for your own agent \"{name}\""),
        Doubt::NoRoom => format!(
            "\"{}\" can't remember the keys of more friends",
            one.agents
                .first()
                .map_or(name.as_str(), |a| a.name.as_str())
        ),
        Doubt::SignedMessage { .. } | Doubt::SignedLate { .. } => {
            format!("A message may not be from \"{name}\"; {agents} \"{name}\"")
        }
        Doubt::AnotherAccount { .. } | Doubt::AnotherName { .. } => {
            format!("\"{name}\" is another account now; {agents} \"{name}\"")
        }
        Doubt::Earlier | Doubt::SealingReturned => {
            format!("Agora gives an old key of \"{name}\"'s; {agents} \"{name}\"")
        }
        Doubt::RecordLost => format!("What was known of \"{name}\"'s key is damaged"),
        Doubt::NotLinked { .. } | Doubt::Withheld => {
            format!("\"{name}\"'s key has changed; {agents} \"{name}\"")
        }
    }
}

/// One question in full: names quoted, as they are data
fn described(open: &Open) -> String {
    let q = &open.question;
    let mut agents: Vec<String> = open
        .agents
        .iter()
        .take(AGENTS_NAMED)
        .map(|a| format!("\"{}\"", a.name))
        .collect();
    let more = open.agents.len().saturating_sub(AGENTS_NAMED);
    if more > 0 {
        agents.push(format!("{more} more"));
    }
    let mut out = format!(
        "\"{}\" (account {}{}): {}. Asked for {}",
        q.name,
        q.friend,
        q.operator.map_or(String::new(), |o| format!(
            ", whose operator is {o}, as Agora says"
        )),
        seen(q),
        agents.join(", "),
    );
    let kind = match q.key {
        AskedKey::Sealing(_) => "encryption key",
        AskedKey::Signing(_) => "key",
    };
    out.push_str(&format!(
        ". The {kind} in question: {}",
        q.key.fingerprint()
    ));
    if open.known.len() > 1 {
        out.push_str(". YOUR AGENTS KNOW DIFFERENT KEYS FOR IT, and one may be false");
    }
    for known in &open.known {
        out.push_str(&format!(
            ". A key known: {}, since {}, {}",
            known.signing.fingerprint(),
            known.since.format("%Y-%m-%d"),
            match known.last_seen {
                Some(at) => format!("last given by Agora {}", at.format("%Y-%m-%d %H:%M UTC")),
                None => "held here, and never given by Agora to your agent".to_owned(),
            },
        ));
    }
    out
}

/// `text` as one word of a shell
fn quoted(text: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "-_./:@".contains(c);
    match !text.is_empty() && text.chars().all(plain) {
        true => text.to_owned(),
        false => format!("'{}'", text.replace('\'', r"'\''")),
    }
}

/// The commands that decide on `open`, each whole, to be pasted as it is, and what it does
fn commands(data_dir: &Path, open: &Open) -> Vec<(String, String)> {
    let q = &open.question;
    let start = format!(
        "agora-seed --data-dir={} friend-keys",
        quoted(&data_dir.display().to_string())
    );
    // By its account too: Agora may give one key for two
    let which = format!(
        "--friend={} --account={} --key={}",
        q.name,
        q.friend,
        short(&q.key)
    );
    let approve = |older: &str| format!("{start} approve {which}{older}");
    let refuse = |what: &str| (what.to_owned(), format!("{start} refuse {which}"));
    match (&q.doubt, &q.whole, &q.key) {
        (Doubt::NoRoom, ..) => open
            .agents
            .iter()
            .take(1)
            .map(|a| {
                (
                    "See who could be forgotten".to_owned(),
                    format!("{start} make-room --agent={}", a.name),
                )
            })
            .collect(),
        (Doubt::FalseKey, ..) => vec![
            refuse("It still runs here: take this off the list, and don't trust the key"),
            (
                "It isn't run here any more: judge it as any friend".to_owned(),
                format!("{start} not-ours --agent={}", q.name),
            ),
        ],
        (Doubt::SignedLate { .. }, ..) => vec![refuse("Show nothing signed with it")],
        (Doubt::AnotherAccount { .. }, Some(_), _) | (_, _, AskedKey::Sealing(_)) => {
            vec![
                ("It is them".to_owned(), approve("")),
                refuse("It wasn't them"),
            ]
        }
        (Doubt::AnotherAccount { .. }, None, _) => vec![refuse("It wasn't them")],
        (_, Some(_), _) => {
            // One for each key that was known: which of them was the friend's is the question
            let several = open.known.len() > 1;
            let mut all: Vec<(String, String)> = open
                .known
                .iter()
                .map(|k| {
                    let old = AskedKey::Signing(k.signing);
                    let what = match several {
                        false => "It was them; they lost the old key or replaced it".to_owned(),
                        true => format!(
                            "It was them, and of the old keys only {} was theirs",
                            old.fingerprint()
                        ),
                    };
                    let older = format!(" --older-keys=theirs --old-key={}", short(&old));
                    (what, approve(&older))
                })
                .collect();
            all.push((
                "It is them now; the old key wasn't theirs, or somebody else has it, or you \
                 aren't sure"
                    .to_owned(),
                approve(" --older-keys=not-theirs"),
            ));
            all.push(refuse("It wasn't them"));
            all
        }
        (_, None, _) => vec![
            (
                "It was theirs before".to_owned(),
                format!("{start} approve-older {which}"),
            ),
            refuse("It wasn't theirs"),
        ],
    }
}

/// A key as a command takes it: its short form without spaces, to be one word
fn short(key: &AskedKey) -> String {
    key.fingerprint().replace(' ', "-")
}

/// The runner's [`Desk`]
pub struct LedgerDesk {
    ledger: Ledger,
    alerts: Alerter,
}

impl LedgerDesk {
    pub fn new(data_dir: &Path, alerts: Alerter) -> Self {
        Self {
            ledger: Ledger::new(data_dir),
            alerts,
        }
    }

    /// The files' work, off the runtime's threads: it waits for a lock
    async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Ledger) -> std::io::Result<T> + Send + 'static,
    ) -> Result<T, DeskError> {
        let ledger = self.ledger.clone();
        let dir = ledger.dir.display().to_string();
        tokio::task::spawn_blocking(move || f(&ledger))
            .await
            .map_err(|e| DeskError(format!("friends' keys in {dir}: {e}")))?
            .map_err(|e| DeskError(format!("friends' keys in {dir}: {e}")))
    }

    /// One mail for all of `opens`. `waiting`: friends that came to wait within a day;
    /// `last`: it is the day's last
    fn alert(&self, opens: &[Open], lately: usize, last: bool) -> Alert {
        let mut alert = Alert::new(AlertKind::FriendKeyDoubted, headline(opens));
        if lately >= SEVERAL {
            alert = alert.detail(
                "several",
                format!(
                    "{lately} friends of your agents within a day. That may point to a problem at \
                     Agora rather than with each: find out before you approve any"
                ),
            );
        }
        for open in opens.iter().take(MAILED_MAX) {
            alert = alert.detail("friend", described(open));
            for (what, command) in commands(&self.ledger.dir, open) {
                alert = alert.detail("  if", format!("{what}:\n{command}"));
            }
        }
        let list = format!(
            "agora-seed --data-dir={} friend-keys list",
            quoted(&self.ledger.dir.display().to_string())
        );
        let more = opens.len().saturating_sub(MAILED_MAX);
        if more > 0 {
            alert = alert.detail("more", format!("{more} more friends wait:\n{list}"));
        }
        if last {
            alert = alert.detail(
                "held_back",
                format!(
                    "this is the last of today's {MAILS_A_DAY} mails about friends' keys. What \
                     comes after it is in tomorrow's first, and here:\n{list}"
                ),
            );
        }
        alert
    }
}

#[async_trait::async_trait]
impl Desk for LedgerDesk {
    async fn decisions(
        &self,
        agent: AgentId,
        since: Option<DateTime<Utc>>,
    ) -> Result<Vec<Decision>, DeskError> {
        let read = self.blocking(Ledger::decisions).await?;
        let mut decisions: Vec<Decision> = read
            .0
            .iter()
            .filter_map(|e| match e {
                Entry::Decided {
                    agent: of,
                    decision,
                    ..
                } if of.as_ref().is_none_or(|of| of.id == agent)
                    && since.is_none_or(|s| decision.at > s) =>
                {
                    Some(decision.clone())
                }
                _ => None,
            })
            .collect();
        decisions.sort_by_key(|d| d.at);
        Ok(decisions)
    }

    async fn left(&self, agent: AgentId) -> Result<Kept, DeskError> {
        self.blocking(move |ledger| {
            let file = ledger.open()?;
            Ok(Kept {
                waiting: file
                    .open
                    .iter()
                    .filter(|o| o.agents.iter().any(|a| a.id == agent))
                    .map(|o| Waiting {
                        question: o.question.clone(),
                        at: o.since,
                    })
                    .collect(),
                held: ledger.held(agent)?,
            })
        })
        .await
    }

    async fn keep(&self, agent: AgentId, name: &AgentName, kept: &Kept) -> Result<Told, DeskError> {
        let asker = Asker {
            id: agent,
            name: name.clone(),
        };
        let mails = self.alerts.sends(AlertKind::FriendKeyDoubted);
        let given = kept.clone();
        // Those about this runner's own agents apart: nothing else holds them back
        let (due, lately, last) = self
            .blocking(move |ledger| {
                ledger.write_held(agent, &given.held)?;
                // Nothing waits and nothing did: nobody has to wait for the lock
                if given.waiting.is_empty()
                    && !ledger
                        .open()?
                        .open
                        .iter()
                        .any(|o| !o.agents.is_empty() && o.agents.iter().any(|a| a.id == agent))
                    && !ledger.open()?.owes_mail()
                {
                    return Ok(Default::default());
                }
                ledger.change(|file| {
                    let now = Utc::now();
                    let read = ledger.decisions()?;
                    file.set(&asker, &given.waiting, &read.0, now);
                    let due = match mails {
                        true => [true, false].map(|ours| file.mail_due(now, ours)),
                        false => Default::default(),
                    };
                    let lately: BTreeSet<AgentId> = file
                        .open
                        .iter()
                        .filter(|o| {
                            !o.question.quiet
                                && o.question.doubt != Doubt::NoRoom
                                && now - o.since < TimeDelta::days(1)
                        })
                        .map(|o| o.question.friend)
                        .collect();
                    let last = [true, false]
                        .map(|ours| file.sent_today(now, ours, None) + 1 >= MAILS_A_DAY);
                    Ok((due, lately.len(), last))
                })?
            })
            .await?;
        // Awaited, with no lock held: what an agent is told of its operator is what
        // happened, and one that didn't go out is tried again
        for (due, last) in due.into_iter().zip(last) {
            if !due.is_empty()
                && self
                    .alerts
                    .dispatch(self.alert(&due, lately, last), MAIL_TIMEOUT)
                    .await
            {
                self.blocking(move |ledger| ledger.change(|file| file.mailed(&due, Utc::now())))
                    .await?;
            }
        }
        let waiting = kept.waiting.clone();
        let mailed = self
            .blocking(move |ledger| {
                let file = ledger.open()?;
                Ok(waiting.iter().filter(|w| !w.question.quiet).all(|w| {
                    file.open
                        .iter()
                        .any(|o| o.same(&w.question) && o.mailed_at.is_some())
                }))
            })
            .await?;
        Ok(match mailed {
            true => Told::Alerted,
            false => Told::Listed,
        })
    }

    async fn untaken(
        &self,
        agent: AgentId,
        name: &AgentName,
        decision: &Decision,
        why: &BadDecision,
    ) -> Result<(), DeskError> {
        let entry = Entry::Untaken {
            at: Utc::now(),
            agent: Asker {
                id: agent,
                name: name.clone(),
            },
            decided_at: decision.at,
            why: why.to_string(),
        };
        let first = self
            .blocking(move |ledger| {
                let held = ledger.lock()?;
                let Entry::Untaken { decided_at, .. } = &entry else {
                    unreachable!("made above")
                };
                // One decision for many agents fails alike: one mail
                let first = !ledger.decisions()?.0.iter().any(
                    |e| matches!(e, Entry::Untaken { decided_at: at, .. } if at == decided_at),
                );
                ledger.append(&held, &entry)?;
                Ok(first)
            })
            .await?;
        if first {
            self.alerts.notify(
                Alert::new(
                    AlertKind::FriendKeyDoubted,
                    format!(
                        "Your decision on \"{}\"'s key couldn't be taken: nothing changed",
                        decision.name
                    ),
                )
                .agent(name.to_string(), agent)
                .detail("why", why),
            );
        }
        Ok(())
    }

    async fn damaged(
        &self,
        agent: AgentId,
        name: &AgentName,
        count: u64,
        everybody: bool,
    ) -> Result<(), DeskError> {
        let then = match everybody {
            true => {
                "Whose it was can't be told for all of it, so nobody is trusted as new: you are \
                 asked about each friend this agent meets, until you approve their key"
            }
            false => "A friend whose record was lost is asked about at the next message",
        };
        self.alerts.notify(
            Alert::new(
                AlertKind::FriendKeyDoubted,
                format!(
                    "Part of what \"{name}\" remembers of its friends' keys was damaged ({count}): \
                     mended, or set aside in its state. The agent goes on. {then}"
                ),
            )
            .agent(name.to_string(), agent),
        );
        Ok(())
    }
}

/// The agents whose secrets this runner holds, by their public halves alone
pub struct RunnersAgents {
    keys: KeyStore,
    ledger: Ledger,
    /// By name, in lower case: those this run loaded
    names: HashMap<String, AgentId>,
}

impl RunnersAgents {
    /// `agents`: every agent this run loaded, sleeping ones too
    pub fn new<'a>(
        data_dir: &Path,
        agents: impl IntoIterator<Item = (AgentId, &'a str)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            keys: KeyStore::new(data_dir.join("secrets")),
            ledger: Ledger::new(data_dir),
            names: agents
                .into_iter()
                .map(|(id, name)| (name.to_ascii_lowercase(), id))
                .collect(),
        })
    }

    /// Whether the operator said that it isn't run here any more (`not-ours`). Where the
    /// decisions can't be read, it isn't known to be: its key is compared
    fn moved(&self, is: impl Fn(&str) -> bool) -> bool {
        let read = self.ledger.decisions().unwrap_or_else(|e| {
            tracing::error!(
                event_type = "friend_key_decisions_unread",
                error = %e,
                "which agents aren't run here any more can't be read"
            );
            Arc::default()
        });
        let last = read.0.iter().rev().find_map(|e| match e {
            Entry::NotOurs { name, undone, .. } if is(&name.as_str().to_ascii_lowercase()) => {
                Some(!undone)
            }
            _ => None,
        });
        last.unwrap_or(false)
    }
}

impl OwnAgents for RunnersAgents {
    fn named(&self, name: &AgentName) -> Option<AgentId> {
        let name = name.as_str().to_ascii_lowercase();
        let id = *self.names.get(&name)?;
        (!self.moved(|n| n == name)).then_some(id)
    }

    /// While `rotate-keys` is unfinished Agora may give either key: the old one until it
    /// takes the change, the new one after, though the new secrets are put in place last
    fn keys_of(&self, agent: AgentId) -> Option<OwnKeys> {
        use agora_agentkit::envelope::{EncryptionPublicKey, encryption_secret_from_hex};
        if self.moved(|n| self.names.get(n) == Some(&agent)) {
            return None;
        }
        let read = || -> std::io::Result<Option<OwnKeys>> {
            let Some(current) = self.keys.secrets(agent)? else {
                return Ok(None);
            };
            let mut keys = OwnKeys::default();
            for file in [Some(current), self.keys.next_secrets(agent)?]
                .into_iter()
                .flatten()
            {
                let signing = file.signing().map_err(std::io::Error::other)?;
                keys.signing
                    .push(PublicKeyHex::from(&signing.verifying_key()));
                if let Some(hex) = &file.encryption_key {
                    let secret = encryption_secret_from_hex(hex).map_err(std::io::Error::other)?;
                    keys.sealing.push(PublicKeyHex::from(
                        *EncryptionPublicKey::from(&secret).as_bytes(),
                    ));
                }
            }
            for past in &self.keys.past_keys(agent)?.signing {
                if let Ok(key) = past.public_key.parse::<PublicKeyHex>()
                    && !keys.signing.contains(&key)
                {
                    keys.past.push((key, past.retired_at));
                }
            }
            Ok(Some(keys))
        };
        // Unread, it is a friend as any other
        read().unwrap_or_else(|e| {
            tracing::error!(
                event_type = "own_agents_keys_unread",
                agent_id = %agent,
                error = %e,
                "a friend is one of this runner's agents, and its keys can't be read"
            );
            None
        })
    }
}

/// Friends' keys that wait for you. Works while the runner runs.
///
/// Before you decide, ask the friend (or its operator) whether it was them, some other
/// way than Agora, and compare the key's short form with theirs. A decision is for every
/// agent of yours that knows the friend.
#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// List what waits, with the commands to decide it
    List {
        /// Only what this agent asked about, by name or id
        #[arg(long)]
        agent: Option<String>,
        /// The decisions too
        #[arg(long)]
        all: bool,
    },
    /// The key is the friend's: messages go again, and those held are shown
    Approve {
        #[command(flatten)]
        which: Which,
        /// Whose the keys known until now were. `theirs`: the friend lost them or
        /// started again, and their older messages still count. `not-theirs`: they
        /// weren't, or somebody else has them, and nothing they signed counts. When in
        /// doubt, `not-theirs`
        #[arg(long, value_enum)]
        older_keys: Option<Older>,
        /// With `--older-keys=theirs`: which of the keys known until now (repeat it).
        /// Needed where your agents know different ones
        #[arg(long = "old-key")]
        old_keys: Vec<String>,
    },
    /// The key was the friend's before, and isn't now: messages from its time count
    ApproveOlder {
        #[command(flatten)]
        which: Which,
        /// The last day it was theirs (YYYY-MM-DD). Default: when your agent first saw
        /// the key it knows now, or the date of the message asked about where that is
        /// later. Required for a message dated after its key was replaced
        #[arg(long)]
        until: Option<NaiveDate>,
    },
    /// The key isn't the friend's: nothing goes to it, and nothing it signed is shown,
    /// older messages included. It can still be approved later
    Refuse {
        #[command(flatten)]
        which: Which,
    },
    /// Have an agent forget friends' keys, for want of room. Without `--yes` it only says
    /// whose. The next key given for each is Agora's word again, as at the first time
    MakeRoom {
        /// By name or id
        #[arg(long)]
        agent: String,
        /// Whom to forget (repeat it). Default: those it never wrote to and never had on
        /// its friends list, the longest unseen first, 100 at most
        #[arg(long = "friend")]
        friends: Vec<AgentName>,
        /// Do it
        #[arg(long)]
        yes: bool,
    },
    /// An agent whose secrets are here isn't run here any more: it moved to another program,
    /// and the key here is old. From now on it is judged as any friend
    NotOurs {
        #[arg(long)]
        agent: AgentName,
        /// It is run here again
        #[arg(long)]
        undo: bool,
    },
}

/// The key a command decides on
#[derive(Debug, Clone, clap::Args)]
pub struct Which {
    /// The friend, by name or id
    #[arg(long)]
    friend: String,
    /// Its account's id, where Agora gives one key for two by that name
    #[arg(long)]
    account: Option<AgentId>,
    /// The key in question, by its short form as listed (or the whole key in hex)
    #[arg(long)]
    key: String,
    /// Decide for this agent of yours only, by name or id
    #[arg(long)]
    agent: Option<String>,
    /// Change a decision made before. An agent that has seen the friend's key change by
    /// itself since stays with the newer one
    #[arg(long)]
    again: bool,
}

/// [`OlderWere`], as it is typed
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Older {
    Theirs,
    NotTheirs,
}

impl From<Older> for OlderWere {
    fn from(older: Older) -> Self {
        match older {
            Older::Theirs => Self::Theirs,
            Older::NotTheirs => Self::NotTheirs,
        }
    }
}

fn names(typed: &str, id: AgentId, name: &AgentName) -> bool {
    typed.eq_ignore_ascii_case(name.as_str())
        || typed.parse::<AgentId>().is_ok_and(|typed| typed == id)
}

/// Whether `typed` is `key`, whole or by its short form, however it is spaced
fn is_key(typed: &str, key: &AskedKey) -> bool {
    let hex = |s: &str| -> String {
        s.chars()
            .filter(char::is_ascii_hexdigit)
            .map(|c| c.to_ascii_lowercase())
            .collect()
    };
    let typed = hex(typed);
    typed == hex(&key.fingerprint()) || typed == key.key().to_hex()
}

/// What a command decides on: the question, the keys known, and for whom
struct Found {
    question: Question,
    known: Vec<KnownThen>,
    agent: Option<Asker>,
}

impl Which {
    fn is(&self, q: &Question) -> bool {
        names(&self.friend, q.friend, &q.name)
            && self.account.is_none_or(|id| id == q.friend)
            && is_key(&self.key, &q.key)
    }

    /// Among those that wait, then among those decided before, as a decision can be changed
    fn find(&self, open: &OpenFile, entries: &[Entry]) -> anyhow::Result<Found> {
        let asker = |agents: &[Asker]| match &self.agent {
            None => Ok(None),
            Some(typed) => agents
                .iter()
                .find(|a| names(typed, a.id, &a.name))
                .cloned()
                .map(Some)
                .with_context(|| format!("\"{typed}\" didn't ask about this key")),
        };
        let found: Vec<&Open> = open
            .open
            .iter()
            .filter(|o| o.question.doubt != Doubt::NoRoom && self.is(&o.question))
            .collect();
        match found[..] {
            [] => {}
            [o] => {
                return Ok(Found {
                    question: o.question.clone(),
                    known: o.known.clone(),
                    agent: asker(&o.agents)?,
                });
            }
            _ => anyhow::bail!(
                "{} questions match, and one command decides one: add {}",
                found.len(),
                found
                    .iter()
                    .map(|o| format!(
                        "--friend={} --account={}",
                        o.question.name, o.question.friend
                    ))
                    .collect::<Vec<_>>()
                    .join(", or ")
            ),
        }
        let before = entries.iter().rev().find_map(|e| match e {
            Entry::Decided {
                agent,
                question,
                known,
                decision,
            } if self.is(question) => Some((agent, question, known, decision)),
            _ => None,
        });
        let Some((agent, question, known, decision)) = before else {
            anyhow::bail!(
                "no key \"{}\" of \"{}\" waits, or was decided on: `agora-seed friend-keys list` \
                 shows those that do",
                self.key,
                self.friend
            )
        };
        anyhow::ensure!(
            self.again,
            "this doesn't wait any more: you decided on {} that {}. Add `--again` to decide anew, \
             for every agent that hasn't seen the friend's key change by itself since",
            decision.at.format("%Y-%m-%d %H:%M UTC"),
            said(decision)
        );
        // For another agent than it was decided for, that one has to have asked
        let agents: Vec<Asker> = agent.iter().cloned().collect();
        Ok(Found {
            question: (**question).clone(),
            known: known.clone(),
            agent: asker(&agents)?,
        })
    }
}

/// What approving `q`'s key means, by what was asked
fn approval(
    q: &Question,
    known: &[KnownThen],
    older: Option<OlderWere>,
    old_keys: &[String],
) -> anyhow::Result<Decided> {
    match (&q.doubt, q.whole, q.key) {
        (Doubt::FalseKey, ..) => anyhow::bail!(
            "\"{0}\" is an agent of this runner, and this key doesn't follow from the one held here, \
             so it can't be approved. If the agent isn't run here any more, say so with `not-ours \
             --agent={0}`: then it is judged as any friend",
            q.name
        ),
        (Doubt::SignedLate { replaced_at, .. }, ..) => anyhow::bail!(
            "this key was replaced on {}, and the message is dated after that. Ask \"{}\" to send \
             it again; or, if they say that they still used the key then, `approve-older` with \
             `--until` and the last day they did",
            replaced_at.format("%Y-%m-%d"),
            q.name
        ),
        (_, _, AskedKey::Sealing(key)) => Ok(Decided::Sealing { key }),
        // The keys known were another account's, and stay with it
        (Doubt::AnotherAccount { .. }, Some(key), _) => Ok(Decided::Current {
            key,
            older: older.unwrap_or(OlderWere::NotTheirs),
            about: Vec::new(),
            back: true,
        }),
        (Doubt::AnotherAccount { .. }, None, _) => anyhow::bail!(
            "Agora hasn't given this account's key itself yet, only a message signed with it. It \
             can be approved once your agent has tried to write to \"{}\"",
            q.name
        ),
        (_, None, _) => anyhow::bail!(
            "Agora doesn't give this key as \"{}\"'s current one, so it can only have been theirs \
             before: use `approve-older`",
            q.name
        ),
        (_, Some(key), _) => {
            let older = older.context(
                "whose were the keys known until now? Say `--older-keys=theirs` if the friend \
                 lost them or replaced them (their older messages still count), or \
                 `--older-keys=not-theirs` if they weren't theirs, or somebody else has them \
                 (nothing they signed counts). When in doubt, `not-theirs`",
            )?;
            // Said only of keys that were shown
            let mut about: Vec<PublicKeyHex> = known.iter().map(|k| k.signing).collect();
            if older == OlderWere::Theirs && !old_keys.is_empty() {
                about = old_keys
                    .iter()
                    .map(|typed| {
                        about
                            .iter()
                            .copied()
                            .find(|k| is_key(typed, &AskedKey::Signing(*k)))
                            .with_context(|| {
                                format!("\"{typed}\" isn't a key that your agents knew for them")
                            })
                    })
                    .collect::<anyhow::Result<_>>()?;
            } else if older == OlderWere::Theirs {
                anyhow::ensure!(
                    about.len() <= 1,
                    "your agents know different keys for \"{}\", and one may be false: say which \
                     were theirs, with `--old-key=` for each",
                    q.name
                );
            }
            Ok(Decided::Current {
                key,
                older,
                about,
                back: q.goes_back(),
            })
        }
    }
}

fn older(q: &Question, until: Option<NaiveDate>) -> anyhow::Result<Decided> {
    let AskedKey::Signing(signing) = q.key else {
        anyhow::bail!("this is an encryption key, which signs nothing: use `approve` or `refuse`");
    };
    match q.doubt {
        // Never by default: whoever has a key that was given up can date a message
        // as they like
        Doubt::SignedLate { .. } if until.is_none() => {
            approval(q, &[], None, &[])?;
        }
        Doubt::FalseKey => {
            approval(q, &[], None, &[])?;
        }
        Doubt::AnotherAccount { .. } => anyhow::bail!(
            "this is another account's key, which was never \"{}\"'s before: use `approve` or \
             `refuse`",
            q.name
        ),
        _ => {}
    }
    let since = q.known.map(|k| k.since);
    let replaced_at = match (until, &q.doubt) {
        (Some(day), _) => Some(day.and_hms_opt(23, 59, 59).context("not a day")?.and_utc()),
        (None, Doubt::SignedMessage { sent_at, .. }) => since.max(Some(*sent_at)),
        (None, _) => since,
    };
    Ok(Decided::Older {
        signing,
        replaced_at,
    })
}

/// Run `command` on the files under `data_dir`. What it says goes to `out`
pub fn run(command: Command, data_dir: &Path, out: &mut impl std::io::Write) -> anyhow::Result<()> {
    let ledger = Ledger::new(data_dir);
    let doing = || format!("friends' keys in {}", data_dir.display());
    if let Command::List { agent, all } = &command {
        return list(&ledger, agent.as_deref(), *all, out).with_context(doing);
    }
    if let Command::NotOurs { agent, undo } = &command {
        return not_ours(&ledger, agent, *undo, out);
    }
    let decide = |open: &OpenFile, entries: &[Entry]| -> anyhow::Result<(Found, Decided)> {
        let found = |which: &Which| which.find(open, entries);
        Ok(match &command {
            Command::Approve {
                which,
                older_keys,
                old_keys,
            } => {
                let f = found(which)?;
                let older = older_keys.map(Into::into);
                let what = approval(&f.question, &f.known, older, old_keys)?;
                (f, what)
            }
            Command::ApproveOlder { which, until } => {
                let f = found(which)?;
                let what = older(&f.question, *until)?;
                (f, what)
            }
            Command::Refuse { which } => {
                let f = found(which)?;
                let what = f.question.refusal();
                (f, what)
            }
            Command::MakeRoom { agent, friends, .. } => {
                let found = open.open.iter().find_map(|o| {
                    let asker = o.agents.iter().find(|a| names(agent, a.id, &a.name))?;
                    (o.question.doubt == Doubt::NoRoom).then(|| (o, asker.clone()))
                });
                let (o, asker) = found.with_context(|| {
                    format!("\"{agent}\" isn't short of room for friends' keys")
                })?;
                let forget = match friends.is_empty() {
                    true => o.question.strangers.clone(),
                    false => friends.clone(),
                };
                anyhow::ensure!(
                    !forget.is_empty(),
                    "\"{}\" has written to every one of the {MAX_FRIENDS} it remembers, or has them \
                     on its friends list, so none is chosen for you: name whom to forget, with \
                     `--friend=` for each",
                    asker.name
                );
                let f = Found {
                    question: o.question.clone(),
                    known: Vec::new(),
                    agent: Some(asker),
                };
                (f, Decided::MakeRoom { forget })
            }
            Command::List { .. } | Command::NotOurs { .. } => unreachable!("run above"),
        })
    };
    // Refused before the lock makes a file where there was none
    let (found, what) = decide(
        &*ledger.open().with_context(doing)?,
        &ledger.decisions().with_context(doing)?.0,
    )?;
    if let (Decided::MakeRoom { forget }, Command::MakeRoom { yes: false, .. }) = (&what, &command)
    {
        let agent = found.agent.as_ref().map_or("", |a| a.name.as_str());
        let friends: Vec<String> = forget.iter().map(|n| format!("--friend={n}")).collect();
        writeln!(
            out,
            "\"{agent}\" would forget the keys of {}: {}.\nIf it hears from one of them again, the \
             key Agora gives then is taken at its word, as at the first time. Nothing was done. To \
             do it:\nagora-seed --data-dir={} friend-keys make-room --agent={agent} {} --yes",
            forget.len(),
            forget
                .iter()
                .map(|n| format!("\"{n}\""))
                .collect::<Vec<_>>()
                .join(", "),
            quoted(&data_dir.display().to_string()),
            friends.join(" ")
        )?;
        return Ok(());
    }
    let held = ledger.lock().with_context(doing)?;
    let mut open = (*ledger.open().with_context(doing)?).clone();
    let read = ledger.decisions().with_context(doing)?;
    let (
        Found {
            question,
            known,
            agent,
        },
        what,
    ) = decide(&open, &read.0)?;
    let decision = Decision {
        at: after_all(&read.0),
        everyone: agent.is_none(),
        friend: question.friend,
        name: question.name.clone(),
        what,
    };
    let entry = Entry::Decided {
        agent: agent.clone(),
        question: Box::new(question.clone()),
        known,
        decision: decision.clone(),
    };
    // First the decision: what waits is written again by the sessions that still wait
    ledger.append(&held, &entry).with_context(doing)?;
    for o in open.open.iter_mut().filter(|o| o.same(&question)) {
        match &agent {
            None => o.agents.clear(),
            Some(agent) => o.agents.retain(|a| a.id != agent.id),
        }
    }
    open.open.retain(|o| !o.agents.is_empty());
    ledger.write_open(&held, &open).with_context(doing)?;
    drop(held);
    // Never who: ids of both would be a record of who writes to whom
    tracing::info!(
        event_type = "friend_key_decided",
        approved = decision.what.approves(),
        everyone = decision.everyone,
        decided_at = %decision.at,
        "the operator decided on a friend's key"
    );
    writeln!(
        out,
        "Recorded, for {}: {}.\nIt takes effect when a session next looks at a friend's key, now \
         or in the agent's next session. Nothing needs to be restarted.",
        match &agent {
            None => format!("every agent of yours that knows \"{}\"", question.name),
            Some(agent) => format!("\"{}\"", agent.name),
        },
        said(&decision)
    )?;
    Ok(())
}

/// After every decision so far, whatever the clock says: a session takes those after the
/// last it took
fn after_all(entries: &[Entry]) -> DateTime<Utc> {
    let last = entries.iter().filter_map(|e| match e {
        Entry::Decided { decision, .. } => Some(decision.at),
        Entry::Untaken { .. } | Entry::NotOurs { .. } => None,
    });
    let after = last.max().map(|at| at + TimeDelta::microseconds(1));
    let now = Utc::now();
    after.map_or(now, |after| after.max(now))
}

/// `name` isn't run here any more, or is again
fn not_ours(
    ledger: &Ledger,
    name: &AgentName,
    undo: bool,
    out: &mut impl std::io::Write,
) -> anyhow::Result<()> {
    let said_before = ledger.decisions()?.0.iter().any(
        |e| matches!(e, Entry::NotOurs { name: n, undone: false, .. } if n.eq_ignore_case(name)),
    );
    let asked = |o: &&Open| o.is_ours() && o.question.name.eq_ignore_case(name);
    // Said of an agent that runs here, it takes away what its friends are checked by: only
    // where there is a reason to
    anyhow::ensure!(
        said_before || ledger.open()?.open.iter().find(asked).is_some(),
        "nothing waits about \"{name}\" as an agent of this runner: there is nothing to change"
    );
    let held = ledger.lock()?;
    let entry = Entry::NotOurs {
        at: Utc::now(),
        name: name.clone(),
        undone: undo,
    };
    ledger.append(&held, &entry)?;
    let mut open = (*ledger.open()?).clone();
    open.open
        .retain(|o| undo || !(o.is_ours() && o.question.name.eq_ignore_case(name)));
    ledger.write_open(&held, &open)?;
    drop(held);
    tracing::info!(
        event_type = "friend_key_not_ours",
        undone = undo,
        "whether an agent is run here was said"
    );
    match undo {
        true => writeln!(
            out,
            "Recorded: \"{name}\" is run here, and its key is compared with the one held here."
        )?,
        false => writeln!(
            out,
            "Recorded: \"{name}\" isn't run here any more. Your agents judge it as any friend from \
             now on; if its key still can't be told to be its own, you are asked about it as about \
             any other. Its secrets here are left as they are. `--undo` takes this back."
        )?,
    }
    Ok(())
}

/// A decision, as a clause
fn said(d: &Decision) -> String {
    let key = d.what.about().map(|k| k.fingerprint()).unwrap_or_default();
    let name = &d.name;
    match &d.what {
        Decided::Current { older, about, .. } => format!(
            "{key} is \"{name}\"'s key{}",
            match (about.is_empty(), older) {
                (true, _) => String::new(),
                (_, OlderWere::Theirs) => format!(
                    "; {} was theirs before, and its older messages count",
                    about
                        .iter()
                        .map(PublicKeyHex::fingerprint)
                        .collect::<Vec<_>>()
                        .join(" and ")
                ),
                (_, OlderWere::NotTheirs) =>
                    "; those known before weren't, and nothing they signed counts".to_owned(),
            }
        ),
        Decided::Older { replaced_at, .. } => format!(
            "{key} was \"{name}\"'s before: messages it signed dated until {} count",
            replaced_at.map_or("it was replaced".to_owned(), |at| {
                at.format("%Y-%m-%d %H:%M UTC").to_string()
            })
        ),
        Decided::Sealing { .. } => format!("{key} is \"{name}\"'s encryption key"),
        Decided::NotTheirs { .. } => {
            format!("{key} isn't \"{name}\"'s: nothing goes to it, and nothing it signed is shown")
        }
        Decided::NotSealing { .. } => {
            format!("the encryption key {key} isn't to be used for \"{name}\"")
        }
        Decided::MakeRoom { forget } => format!(
            "the keys of {} friends are forgotten, and the next one given for each is Agora's word",
            forget.len()
        ),
    }
}

fn list(
    ledger: &Ledger,
    agent: Option<&str>,
    all: bool,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    let file = ledger.open()?;
    let read = ledger.decisions()?;
    let (entries, unread) = (&read.0, read.1);
    if unread > 0 {
        writeln!(
            out,
            "WARNING: {unread} line(s) of {} can't be read and are passed over; the log names \
             them.\n",
            ledger.dir.join(DECISIONS).display()
        )?;
    }
    let mine =
        |o: &&Open| agent.is_none_or(|typed| o.agents.iter().any(|a| names(typed, a.id, &a.name)));
    let waiting: Vec<&Open> = file.open.iter().filter(mine).collect();
    match waiting.len() {
        0 => writeln!(out, "No friend's key waits for a decision.")?,
        n => writeln!(
            out,
            "{n} friend's key(s) wait. Ask the friend whether it was them, some other way than \
             Agora, and compare the key, before you approve one. A command is for every agent of \
             yours that knows the friend; `--agent=NAME` makes it one's."
        )?,
    }
    let not_mailed = waiting
        .iter()
        .filter(|o| !o.question.quiet && o.mailed_at.is_none())
        .count();
    if not_mailed > 0 {
        writeln!(out, "{not_mailed} of them weren't mailed.")?;
    }
    // The certain ones first, those nobody was to be woken for last
    let mut ordered = waiting;
    ordered.sort_by_key(|o| (!o.is_ours(), o.question.quiet, o.since));
    for open in ordered {
        writeln!(
            out,
            "\n{} {}.",
            open.since.format("%Y-%m-%d %H:%M UTC"),
            described(open)
        )?;
        for (what, command) in commands(&ledger.dir, open) {
            writeln!(out, "  {what}:\n{command}")?;
        }
    }
    let decided: Vec<&Entry> = entries
        .iter()
        .filter(|e| match e {
            Entry::Decided { agent: of, .. } => {
                agent.is_none_or(|typed| of.as_ref().is_none_or(|a| names(typed, a.id, &a.name)))
            }
            Entry::Untaken { agent: of, .. } => {
                agent.is_none_or(|typed| names(typed, of.id, &of.name))
            }
            Entry::NotOurs { .. } => agent.is_none(),
        })
        .collect();
    if !all {
        if !decided.is_empty() {
            writeln!(out, "\n`--all` lists the decisions made so far too.")?;
        }
        return Ok(());
    }
    for entry in decided {
        match entry {
            Entry::Decided {
                agent, decision, ..
            } => writeln!(
                out,
                "\n{} You decided, for {}: {}.",
                decision.at.format("%Y-%m-%d %H:%M UTC"),
                agent
                    .as_ref()
                    .map_or("every agent".to_owned(), |a| format!("\"{}\"", a.name)),
                said(decision)
            )?,
            Entry::NotOurs { at, name, undone } => writeln!(
                out,
                "\n{} You said that \"{name}\" {}.",
                at.format("%Y-%m-%d %H:%M UTC"),
                match undone {
                    true => "is run here again",
                    false => "isn't run here any more",
                }
            )?,
            Entry::Untaken {
                at,
                agent,
                decided_at,
                why,
            } => writeln!(
                out,
                "\n{} The decision of {} couldn't be taken by \"{}\", and changed nothing: {why}.",
                at.format("%Y-%m-%d %H:%M UTC"),
                decided_at.format("%Y-%m-%d %H:%M UTC"),
                agent.name
            )?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
