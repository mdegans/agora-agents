//! `agora-seed memory-erase`: erase whole versions of an agent's saved
//! history, for good, each with a tombstone and the operator's reason.
//!
//! **In this order:**
//!
//! 1. What waits is sent, and the line here must be Agora's
//!    (`AgentSeal::erase_ready`). Everything is looked at: the words on every
//!    line and in every plain file, the versions with the same state, what
//!    doesn't verify. The operator reads what goes and what stays, types it
//!    out, and signs. Agora is asked. A refusal, or no answer, ends it there:
//!    **nothing is written**.
//! 2. [`Pending`] says which plain copies go with which version, and
//!    `AgentSeal::prepare_erase` seals the erase into `sealed/erasing.json`.
//!    Until that is finished nothing of the agent is sealed, so its session
//!    must not run ([`at_start`]).
//! 3. The plain copies are **moved** to `sealed/erase/`, where nothing reads
//!    them: after the tombstone nobody could tell which version one held.
//! 4. `AgentSeal::finish_erase`: Agora takes each entry, and only then is it
//!    written here. Then the content goes.
//! 5. [`settle`]: the plain copies of what was erased are deleted, those of
//!    what wasn't are put back, and the agent is told.
//! 6. The records are checked, Agora is asked for each file, and the words are
//!    looked for again. "Done" is said only if all of that is clean.
//!
//! **Cut short,** the command run again goes on with the same act; the words
//! are asked for again, for they are written nowhere. The runner's next start
//! doesn't go on: what Agora took stands, and the rest is dropped.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::{FsStorage, Storage as _};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActReason, Deed};
use agora_agentkit::state::storage::{
    AgentSeal, Erase, EraseApi, EraseCheck, EraseError, Erased, ReopenError, Said, SealError,
    SetAside, plaintext_hash,
};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

use super::look::{Kind, Looked, Place, everywhere};
use super::plain::{self, States};
use super::recovered::{Copy, Standing};
use super::told::{Files, Told, What};
use super::words::Words;
use super::{
    Agent, Env, Hand, Here, Note, Operator, VersionName, WORDS_IN_REASON, heads_of, listed,
};
use crate::sealed::KeyStore;
use crate::sealed::acts::{
    Erasure, KEYS_NEEDED, KEYS_NOT_LISTED, Order, Signers, erasure_of, no_words,
};
use crate::sealed::api::SealedApi;
use crate::sealed::records::Records;
use crate::sealed::version::Reach;

/// `sealed/erase/`: [`Pending`], the plain copies that wait to go, and what
/// the finished erases left.
pub(super) const DIR: &str = "erase";
const PENDING: &str = "pending.json";

/// What no command here reaches.
pub const STAYS: &str = "What stays, out of this command's reach:
  - backups of this machine, and of Agora's store, until they expire
  - this runner's logs of prompts (logs/prompts): each is a whole session, the
    memory in it included. Once the erase is finished, this command looks for
    the words in them and asks whether those that have them go too
  - its run logs, which hold no memory text, and what a program that drove a
    session from outside (the bridge) kept of it
  - what the model's provider keeps of past sessions
  - other agents' states, and whatever the agent posted or sent
  - any copy of a memory kept elsewhere. The one recovered from May 2026 is
    looked into only where `[memory_restore]` is in the configuration given
    with `--config`
";

/// Agora doesn't take erases yet.
pub const OFF: &str = "Agora doesn't take erases yet (its operator has `AGORA_STATE_ERASURES` \
     off), so nothing was written here either. Try again once it does";

/// Why not, for an agent that stopped uploading.
const STOPPED: &str = "its uploads are stopped, and Agora still holds part of its history. What is \
     erased goes only once Agora took the erase, and nothing of it is sent while uploads are off, \
     so the content would stay, here and there. How to erase for such an agent isn't decided yet. \
     Nothing was changed";

/// What the operator wants erased.
pub struct Request {
    pub agent: AgentId,
    pub versions: Vec<VersionName>,
    /// Damaged records and files the operator goes on without: by a head's
    /// first digits, a number, or a file's name.
    pub without: Vec<String>,
}

/// How it ended.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Everything that was to go is gone, and the words are nowhere.
    pub done: bool,
    /// The erase itself is finished, whatever else still has the words.
    pub closed: bool,
    /// What is left, and why.
    pub left: Vec<String>,
    /// To be said beside it: what the operator went on without.
    pub besides: Vec<String>,
    /// The reason an erase was signed for, where it is known.
    reason: Option<ActReason>,
}

/// `sealed/erase/pending.json`: beside agentkit's `erasing.json`, what that
/// doesn't know of. No reason and no words.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Pending {
    at: DateTime<Utc>,
    versions: Vec<HeadRef>,
    accepted: Vec<HeadRef>,
    accepted_files: Vec<String>,
    files: Vec<Plain>,
    /// Written at a start, for erases it found and didn't begin.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    found: bool,
    /// Only files go, of versions erased before: what the agent is told once
    /// they are gone. Its reason is in the clear, as in that notice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clears: Option<Told>,
    /// What this erase says of the copy recovered from May 2026. `None`:
    /// nobody looked into it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recovered: Option<Standing>,
}

/// A plain file that goes with an erase.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Plain {
    /// Where it belongs, in the agent's directory.
    was: PathBuf,
    /// Its name in `sealed/erase/` ([`plain::aside_name`]).
    to: String,
    sha256: Sha256Hex,
    of: Of,
    /// It was in `sealed/erase/` before, and is never put back.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    stays_aside: bool,
}

/// What a plain file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Of {
    /// A copy of this version: it goes where that has a tombstone.
    Version(Sha256Hex),
    /// A state in no version, the only one there is. The operator typed its
    /// name to have it deleted.
    NeverSaved {
        written: DateTime<Utc>,
        /// Not every version could be compared with it.
        unsure: bool,
    },
    /// An old notice of the runner's that quotes the words.
    Notice,
    /// The copy recovered from May 2026, outside the agent's directory: as
    /// [`Self::NeverSaved`], only by its name.
    Recovered,
}

impl Plain {
    fn moved(&self, seal: &AgentSeal) -> PathBuf {
        dir(seal).join(&self.to)
    }

    /// Delete it, wherever it is by now, if it is still that file.
    fn delete(&self, seal: &AgentSeal, agent_dir: &Path) -> anyhow::Result<()> {
        if self.of == Of::Recovered {
            return self.delete_recovered();
        }
        // Still in its place where it was cut before the move
        let was = (!self.stays_aside).then(|| agent_dir.join(&self.was));
        for path in std::iter::once(self.moved(seal)).chain(was) {
            match std::fs::read(&path) {
                Ok(bytes) if sha256(&bytes) == self.sha256 => std::fs::remove_file(&path)
                    .with_context(|| format!("deleting {}", path.display()))?,
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
            }
        }
        Ok(())
    }
}

impl Plain {
    /// It never was moved. Only the file that was shown, and no link's target.
    fn delete_recovered(&self) -> anyhow::Result<()> {
        let path = &self.was;
        match std::fs::read(path) {
            Ok(bytes) if sha256(&bytes) == self.sha256 => {
                std::fs::remove_file(path)
                    .with_context(|| format!("deleting {}", path.display()))?;
                sync(&[path.parent().unwrap_or(path)])
            }
            Ok(_) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }
}

/// How many of each kind of `files` go.
fn counted<'a>(files: impl IntoIterator<Item = &'a Plain>) -> Files {
    let mut out = Files::default();
    for f in files {
        match f.of {
            Of::Version(_) => out.copies += 1,
            Of::Notice => out.notices += 1,
            Of::Recovered => out.recovered = true,
            Of::NeverSaved { written, unsure } => {
                out.never_saved.push(written);
                out.unsure |= unsure;
            }
        }
    }
    out
}

pub(super) fn dir(seal: &AgentSeal) -> PathBuf {
    seal.dir().join(DIR)
}

/// Whether an erase the operator began waits to be finished or settled.
pub fn is_pending(seal: &AgentSeal) -> std::io::Result<bool> {
    std::fs::exists(dir(seal).join(PENDING))
}

impl Pending {
    fn load(seal: &AgentSeal) -> anyhow::Result<Option<Self>> {
        let path = dir(seal).join(PENDING);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                anyhow::anyhow!("{} doesn't parse ({:?})", path.display(), e.classify())
            })?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    fn save(&self, seal: &AgentSeal) -> anyhow::Result<()> {
        crate::sealed::write_private(&dir(seal).join(PENDING), &serde_json::to_vec_pretty(self)?)
            .context("writing down the erase before it is begun")
    }

    fn hashes(&self) -> Vec<Sha256Hex> {
        self.versions.iter().map(|h| h.entry_hash).collect()
    }

    /// Move the plain copies to where no reader looks. One that changed since
    /// is left, and found again by the last look.
    fn move_away(&self, seal: &AgentSeal, agent_dir: &Path) -> anyhow::Result<()> {
        for f in self.files.iter().filter(|f| f.of != Of::Recovered) {
            let from = agent_dir.join(&f.was);
            match std::fs::read(&from) {
                Ok(bytes) if sha256(&bytes) == f.sha256 => std::fs::rename(&from, f.moved(seal))
                    .with_context(|| format!("moving {} away", from.display()))?,
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("reading {}", from.display())),
            }
        }
        sync(&[&dir(seal), agent_dir])
    }
}

pub(super) fn sync(dirs: &[&Path]) -> anyhow::Result<()> {
    for d in dirs {
        if std::fs::exists(d)? {
            std::fs::File::open(d)?.sync_all()?;
        }
    }
    Ok(())
}

/// Erase, or go on with an erase that was cut short. `reason`: for a new one
/// only.
pub async fn run(
    env: &Env<'_>,
    request: Request,
    words: &Words,
    reason: Option<&ActReason>,
    operator: &Operator<'_>,
    hand: &dyn Hand,
) -> anyhow::Result<Report> {
    // Held until the logs are seen to: the agent is told of both at once
    let agent = Agent::take(env, request.agent).await?;
    let report = erase(env, &agent, request, words, reason, operator, hand).await?;
    if env.logs.is_some() && !report.closed {
        hand.say(
            "The logs of prompts weren't looked into for the words, because the erase isn't done. \
             Settle what is left (above), then run this again with the same versions \
             (`--version`): it looks into them once nothing is left.",
        );
    }
    if let Some(dirs) = env.logs.filter(|_| report.closed) {
        let reason = report.reason.as_ref().or(reason);
        let reason = reason.context("the erase is finished, and its reason can't be read here")?;
        let at = Utc::now();
        let tell = |logs| -> anyhow::Result<()> {
            let (by, reason) = (crate::sealed::acts::By::Here, reason.clone());
            let what = What::Logs { logs };
            Ok(super::told::set_logs(
                &agent.dir,
                Told {
                    at,
                    reason,
                    by,
                    what,
                },
            )?)
        };
        super::prompt_logs::offer(dirs, agent.id, words, hand, tell).context(
            "the erase itself is finished. The logs of prompts weren't all seen to: run this again \
             with the same versions (`--version`) to be asked about them again",
        )?;
    }
    Ok(report)
}

async fn erase(
    env: &Env<'_>,
    agent: &Agent,
    request: Request,
    words: &Words,
    reason: Option<&ActReason>,
    operator: &Operator<'_>,
    hand: &dyn Hand,
) -> anyhow::Result<Report> {
    let id = agent.id;
    anyhow::ensure!(agent.reach != Reach::Stopped, "agent {id}: {STOPPED}");
    let signers = Signers::of(env.api);
    if !signers.are_known() {
        hand.say(KEYS_NOT_LISTED);
    }
    agent.mended(env, hand).await?;
    let erases = agent.erases(env)?;
    let agora = erases.as_ref().map(|a| &**a as &dyn EraseApi);
    let pending = if let Some(command) = super::under_way(&agent.seal).await? {
        anyhow::ensure!(
            command != super::RESTORE,
            "an earlier version of agent {id} is being brought back, and that was cut short: \
             `{command}` finishes it. Nothing was changed"
        );
        let pending = Pending::load(&agent.seal)?.with_context(|| {
            format!(
                "erases of agent {id} are being written again on a line that changed, and that was \
                 cut short: `sealed-accept --rebase` (or `--keep`) finishes it. Nothing was changed"
            )
        })?;
        for v in &request.versions {
            v.among(&pending.versions).map_err(|_| {
                anyhow::anyhow!(
                    "version {v} isn't among those of the erase under way ({}). Finish that one \
                     first: run this without --version",
                    listed(&pending.versions)
                )
            })?;
        }
        anyhow::ensure!(
            reason.is_none() && request.without.is_empty(),
            "an erase is under way, with the reason it was signed for. Finish it first: run this \
             without --version, --reason-file and --go-on-without"
        );
        hand.say(&format!(
            "Going on with the erase of {} begun on {}.",
            listed(&pending.versions),
            pending.at.format("%Y-%m-%d %H:%M UTC")
        ));
        agent.recovered(env).await?;
        pending
    } else {
        // Cut before it was sealed, or after it was finished
        agent.agora_says(env, agora).await?;
        let h = agent.here(env);
        let before = settle(&h).await?;
        let mut notes = Vec::new();
        if let Some(back) = super::bring_back::settle(&h, &mut notes).await? {
            notes.push(back.said().into());
        }
        agent.tell(&notes, hand)?;
        if request.versions.is_empty() {
            let Some(before) = before.filter(|b| !b.erased.is_empty()) else {
                anyhow::bail!(
                    "no erase of agent {id} is under way: name the versions to erase. Nothing was \
                     changed"
                );
            };
            return report(env, agent, agora, before, None, words, hand).await;
        }
        let reason = reason.context("a reason is needed: the agent reads it")?;
        let begun = begin(
            env, agent, agora, &request, words, reason, operator, &signers, hand,
        );
        match begun.await? {
            Begun::Erase(pending) => *pending,
            Begun::Cleared(report) => return Ok(report),
        }
    };
    pending.move_away(&agent.seal, &agent.dir)?;
    crate::sealed::crash::point("erase:files")?;
    let done = agent
        .seal
        .finish_erase(
            &agent.keys,
            agora,
            &agent.trusted,
            signers.operator(),
            &mut FsStorage::new(env.state_dir),
            true,
        )
        .await;
    let done = match done {
        Ok(done) => done,
        Err(e) if agent.seal.is_erasing().await? => {
            return Err(super::unfinished(e, super::ERASE));
        }
        // What Agora took is recorded; something here stops the rest
        Err(e) => {
            settle(&agent.here(env)).await?;
            agent.rostered(env).await?;
            return Err(anyhow::Error::new(e).context(
                "the erase stopped at something on this machine. Settle that, then erase the same \
                 versions again",
            ));
        }
    };
    crate::sealed::crash::point("erase:finished")?;
    let settled = settle(&agent.here(env))
        .await?
        .context("what was to be erased is no longer written down")?;
    crate::sealed::crash::point("erase:settled")?;
    agent.rostered(env).await?;
    report(env, agent, agora, settled, Some(done), words, hand).await
}

/// Sort what the operator goes on without into heads and files.
fn accept(pending: &mut Pending, without: &[String], known: &[HeadRef]) -> anyhow::Result<()> {
    for w in without {
        match w.parse::<VersionName>() {
            Ok(name) => {
                let head = name.among(known)?;
                if !pending.accepted.contains(&head) {
                    pending.accepted.push(head);
                }
            }
            Err(_) => pending.accepted_files.push(w.clone()),
        }
    }
    Ok(())
}

/// The versions typed out, as [`typed`] wants them.
fn phrase(versions: &[HeadRef]) -> String {
    let all: Vec<String> = versions.iter().map(|v| v.seq.to_string()).collect();
    format!("erase {}", all.join(", "))
}

fn typed(hand: &dyn Hand, versions: &[HeadRef]) -> anyhow::Result<()> {
    let phrase = phrase(versions);
    hand.say(&format!("Type `{phrase}` to go on, anything else to stop:"));
    anyhow::ensure!(hand.types(&phrase)?, "not confirmed. Nothing was changed");
    Ok(())
}

/// What to do about the newest version, which can't be erased.
const CURRENT: &str = "the state the agent has now, which can't be erased: it would only save it \
     again. First it has to have another. Either the agent takes it out itself (ask it with \
     `memory-ask`; the version saved by the session after the one that rewrites it is the first \
     without it, because a version also holds what was in that session), or you go back to an \
     earlier version without it (`memory-restore`). Then run this again and name this version too. \
     Nothing was changed";

/// What [`begin`] came to.
enum Begun {
    Erase(Box<Pending>),
    /// The versions were erased before: only files beside them were left.
    Cleared(Report),
}

/// Everything up to the first change: send, look, say, have it typed and
/// signed, ask Agora; then seal the erase.
#[allow(clippy::too_many_arguments)]
async fn begin(
    env: &Env<'_>,
    agent: &Agent,
    agora: Option<&dyn EraseApi>,
    request: &Request,
    words: &Words,
    reason: &ActReason,
    operator: &Operator<'_>,
    signers: &Signers,
    hand: &dyn Hand,
) -> anyhow::Result<Begun> {
    let id = agent.id;
    anyhow::ensure!(!words.are_in(reason.as_str()), WORDS_IN_REASON);
    anyhow::ensure!(agora.is_some() || signers.are_known(), KEYS_NEEDED);
    agent.settled(env).await?;
    // Before anybody types or touches anything. Also for an agent whose saves
    // stay here: erases are switched on for all or for none
    if agora.is_none() {
        hand.say(
            "Asking Agora whether erases are switched on. That names the agent, whose history is \
             kept only here; nothing of the history is sent.",
        );
    }
    {
        let takes = env.api.takes_acts(id, &agent.signing).await;
        let takes = takes.map_err(|e| {
            anyhow::anyhow!(
                "Agora couldn't be asked whether it takes erases, so nothing is begun: {e}"
            )
        })?;
        anyhow::ensure!(takes, OFF);
    }
    {
        let lock = agent.seal.lock().await?;
        agent.saved(env, &lock).await?;
    }
    if agora.is_some() {
        agent.all_sent(env).await?;
    }
    let ready = agent.ready(env, agora, hand).await?;
    let line = &ready.line;
    let mut pending = Pending {
        at: Utc::now(),
        ..Pending::default()
    };
    let all = agent.seal.versions_here(line, &ready.aside);
    let mut acceptable = ready.aside.not_believed().to_vec();
    acceptable.extend(&all);
    accept(&mut pending, &request.without, &acceptable)?;
    let aside = &ready.aside.clone().go_on_without(&pending.accepted);
    anyhow::ensure!(
        aside.not_believed().is_empty(),
        "{} record(s) of agent {id}'s history don't verify, so what an erase does to them can't be \
         known: {}. Put them back from a backup, or name each with `--go-on-without`: a version \
         among them may then not open afterwards. Nothing was changed",
        aside.not_believed().len(),
        listed(aside.not_believed())
    );
    for name in &request.versions {
        let head = name.among(&all)?;
        anyhow::ensure!(
            !pending.versions.contains(&head),
            "version {name} is named twice. Nothing was changed"
        );
        pending.versions.push(head);
    }
    pending
        .versions
        .sort_by_key(|h| (h.seq, h.entry_hash.to_hex()));
    let hashes = pending.hashes();
    let on_main = Versions::of(line);
    let newest = on_main.newest().map(|v| v.head);
    if let Some(newest) = newest.filter(|n| hashes.contains(&n.entry_hash)) {
        anyhow::bail!("version {} is {}", newest.seq, CURRENT);
    }
    let (mut before, mut not) = (Vec::new(), Vec::new());
    for v in &pending.versions {
        match agent.erasure(signers, line, aside, v).await {
            Erasure::Ordered(_) => before.push(*v),
            Erasure::Not => not.push(*v),
            Erasure::NotOrdered { why, .. } => anyhow::bail!(
                "version {} has an erase on it already that doesn't count here as yours: {why}. A \
                 version takes only one, so what is left of it on this machine stays. If that \
                 erase was yours, list the key that signed it (`[operator] public_keys` in the \
                 runner's configuration, given with `--config`): the next start then finishes it \
                 here too. Nothing was changed",
                listed(&[*v])
            ),
        }
    }
    anyhow::ensure!(
        before.is_empty() || not.is_empty(),
        "{} erased before, and {} not. Name the ones to erase now; or only the others, to have \
         what is left beside the history of those deleted. Nothing was changed",
        listed(&before),
        listed(&not)
    );
    if agora.is_some() {
        let lock = agent.seal.lock().await?;
        crate::sealed::acts::bring_here(&agent.seal, &lock, &agent.keys, env.api, line, aside)
            .await?;
    }
    // Every other version with the same state holds the same text
    let same = agent
        .seal
        .same_state(&agent.keys, line, aside, &hashes)
        .await?;
    if let Some(newest) = newest.filter(|n| same.contains(n)) {
        anyhow::bail!(
            "what is to be erased is the same as version {}, which is {}",
            newest.seq,
            CURRENT
        );
    }
    anyhow::ensure!(
        same.is_empty(),
        "these versions hold the same state as one you named, so they have to go with it: {}. \
         Name them too. Nothing was changed",
        listed(&same)
    );
    let looked = everywhere(env, agent, line, aside, words).await?;
    if looked.found.iter().any(|f| match &f.place {
        Place::File(_, Kind::Current) => true,
        Place::Version { head, .. } => Some(*head) == newest,
        _ => false,
    }) {
        anyhow::bail!("the words are in {CURRENT}");
    }
    let sorted = sort(agent, &pending, signers, line, aside, &looked).await?;
    let clears = !before.is_empty();
    pending.recovered = sorted.standing(agent, &looked, reason, clears);
    let withheld = super::recovered::withheld(&agent.dir);
    // It hasn't these words, and waits for somebody to say so
    let waits = match (&looked.recovered, &withheld) {
        (
            Copy::Read {
                path, matches: 0, ..
            },
            Some(_),
        ) if clears => Some(path.clone()),
        _ => None,
    };
    if clears && sorted.goes.is_empty() && sorted.only.is_empty() && waits.is_none() {
        if looked.recovered == Copy::None && withheld.is_some() {
            // There is none to hold back
            super::recovered::set(&agent.dir, &Standing::Free)?;
        }
        let none = format!(
            "{} erased before, and nothing beside the history has the words or is a copy of it",
            listed(&before)
        );
        anyhow::ensure!(env.logs.is_some(), "{none}. Nothing was changed");
        hand.say(&format!("{none}. What is left is the logs of prompts."));
        return Ok(Begun::Cleared(Report {
            done: true,
            closed: true,
            ..Report::default()
        }));
    }
    pending.files = sorted.goes.clone();
    hand.say(&statement(
        agent, &pending, reason, &looked, &sorted, clears,
    ));
    for f in &sorted.only {
        let phrase = format!("delete {}", f.was.display());
        hand.say(&format!(
            "Type `{phrase}` to have that one deleted too, anything else to keep it:"
        ));
        if hand.types(&phrase)? {
            pending.files.push(f.clone());
            continue;
        }
        hand.say(&format!("{} stays.", f.was.display()));
        if f.of == Of::Recovered {
            let phrase = format!("show {}", f.was.display());
            hand.say(&format!(
                "It is held back from the agent, who may have asked to see it, and is told why. \
                 Type `{phrase}` to have it shown all the same, with the words in it, anything \
                 else to hold it back:"
            ));
            if hand.types(&phrase)? {
                pending.recovered = Some(Standing::Free);
            }
        }
    }
    if let Some(path) = waits {
        let phrase = format!("show {}", path.display());
        hand.say(&format!(
            "The agent's memory of 3 May 2026, recovered since, hasn't these words, and is held \
             back since an erase. Were they the words of that erase? Then type `{phrase}` to have \
             it offered and shown to the agent again, anything else to hold it back:"
        ));
        if hand.types(&phrase)? {
            pending.recovered = Some(Standing::Free);
        }
    }
    let before = super::recovered::standing(&agent.dir);
    let stands = pending.recovered.is_some() && pending.recovered != before;
    if clears && pending.files.is_empty() && !stands {
        let none = "nothing is to be deleted beside the history";
        anyhow::ensure!(env.logs.is_some(), "{none}. Nothing was changed");
        hand.say(&format!("So {none}. What is left is the logs of prompts."));
        return Ok(Begun::Cleared(Report {
            closed: true,
            left: vec!["files that you chose to keep".into()],
            ..Report::default()
        }));
    }
    typed(hand, &pending.versions)?;
    let deed = Deed::Erase { versions: hashes };
    let act = operator.sign(id, deed, reason, signers).await?;
    let by = signers.accept(act.signed()).map_err(anyhow::Error::msg)?;
    if let Some(agora) = agora {
        match agora.ask(act.signed()).await {
            Ok(Said::Yes) => {}
            Ok(Said::No(why)) => anyhow::bail!(
                "Agora wouldn't take it: {}. Nothing was changed",
                no_words(why)
            ),
            Ok(Said::Moved) | Err(_) => anyhow::bail!(
                "Agora didn't say whether it would take the erase, and nothing is begun without \
                 its yes. Nothing was changed"
            ),
        }
    }
    if clears {
        pending.clears = Some(Told {
            at: pending.at,
            reason: act.reason().clone(),
            by,
            what: What::Cleared {
                act: act.act().reason_sha256,
                versions: pending.versions.clone(),
                files: counted(&pending.files),
            },
        });
        pending.save(&agent.seal)?;
        crate::sealed::crash::point("clear:pending")?;
        settle_cleared(&agent.here(env)).await?;
        let report = cleared(env, agent, &pending, words, hand).await?;
        return Ok(Begun::Cleared(report));
    }
    pending.save(&agent.seal)?;
    crate::sealed::crash::point("erase:pending")?;
    let prepared = {
        let lock = agent.seal.lock().await?;
        let what = Erase::By(&act);
        agent
            .seal
            .prepare_erase(
                &lock,
                &agent.keys,
                &ready,
                &pending.accepted,
                what,
                signers.site(),
            )
            .await
    };
    if let Err(e) = prepared {
        settle(&agent.here(env)).await?;
        return Err(anyhow::Error::new(e).context("nothing was erased"));
    }
    tracing::warn!(
        event_type = "operator_memory_erase_begun",
        agent_id = %id,
        versions = pending.versions.len(),
        files = pending.files.len(),
        "an operator erases versions of an agent's saved history"
    );
    crate::sealed::crash::point("erase:prepared")?;
    Ok(Begun::Erase(Box::new(pending)))
}

/// Finish what deletes only files, of versions erased before: nothing of it
/// goes to Agora or into the history. It was signed, and checked, before it was
/// written down, so whoever comes next finishes it, a start too: **the agent
/// is told once the files are gone**. What the operator is to know.
pub(super) async fn settle_cleared(h: &Here<'_>) -> anyhow::Result<Option<Note>> {
    let Ok(Some(pending)) = Pending::load(h.seal) else {
        return Ok(None);
    };
    let Some(told) = pending.clears.clone() else {
        return Ok(None);
    };
    let _lock = h.seal.lock().await?;
    for f in &pending.files {
        f.delete(h.seal, h.agent_dir)?;
    }
    sync(&[&dir(h.seal), h.agent_dir])?;
    crate::sealed::history_index::remove(h.agent_dir)?;
    crate::sealed::crash::point("clear:deleted")?;
    keep_standing(h.agent_dir, &pending, true)?;
    if !pending.files.is_empty() {
        super::told::add(h.agent_dir, told)?;
    }
    crate::sealed::crash::point("clear:told")?;
    std::fs::remove_file(dir(h.seal).join(PENDING))?;
    sync(&[&dir(h.seal)])?;
    Ok(Some(
        format!(
            "What was left beside the history of versions erased before ({}) is deleted: {} \
             file(s)",
            listed(&pending.versions),
            pending.files.len()
        )
        .into(),
    ))
}

/// Write down what an erase says of the copy recovered from May 2026. `gone`:
/// what the operator typed to have deleted is.
fn keep_standing(agent_dir: &Path, pending: &Pending, gone: bool) -> anyhow::Result<()> {
    let typed = pending.files.iter().any(|f| f.of == Of::Recovered);
    let standing = match &pending.recovered {
        _ if typed && gone => Standing::Free,
        Some(standing) => standing.clone(),
        // Not looked into. What an earlier erase said of it stands
        None => match super::recovered::standing(agent_dir) {
            Some(held @ Standing::Held { .. }) => held,
            _ => Standing::NotLooked {
                at: pending.at,
                told: false,
            },
        },
    };
    super::recovered::set(agent_dir, &standing)
}

/// What [`settle_cleared`] came to, for whoever gave the command.
async fn cleared(
    env: &Env<'_>,
    agent: &Agent,
    pending: &Pending,
    words: &Words,
    hand: &dyn Hand,
) -> anyhow::Result<Report> {
    let settled = Settled {
        pending: pending.clone(),
        erased: Vec::new(),
        strange: Vec::new(),
        known: false,
        notes: Vec::new(),
    };
    let line = agent.line(env).await?;
    let mut report = Report {
        closed: true,
        ..Report::default()
    };
    still_there(env, agent, &line, words, &mut report).await?;
    report.done = report.left.is_empty();
    keep_record(agent, &settled, &report)?;
    tracing::warn!(
        event_type = "operator_memory_cleared",
        agent_id = %agent.id,
        files = pending.files.len(),
        done = report.done,
        "an operator deleted what was left beside an agent's history of erased versions"
    );
    let mut said = format!(
        "{} {} file(s) left of what was erased before.\n",
        if report.done {
            "Done: deleted"
        } else {
            "NOT DONE. Deleted"
        },
        pending.files.len()
    );
    report.add_to(&mut said);
    said.push_str(STAYS);
    said.push_str("The agent is told at its next session.");
    hand.say(&said);
    Ok(report)
}

/// What came of the versions of a [`Pending`].
struct Settled {
    pending: Pending,
    erased: Vec<HeadRef>,
    /// Those with a tombstone that isn't the operator's, as far as known here.
    strange: Vec<HeadRef>,
    /// The agent was told of every one before, and no file was left of them:
    /// written again on another line, say.
    known: bool,
    /// What the operator is to know of it.
    notes: Vec<Note>,
}

/// After agentkit's part, or a cut before it: do with the plain files as
/// became of their versions, tell the agent, and forget [`Pending`]. `None`
/// if there is none. Each step can be done again.
async fn settle(h: &Here<'_>) -> anyhow::Result<Option<Settled>> {
    let (seal, agent_dir) = (h.seal, h.agent_dir);
    let Some(pending) = Pending::load(seal)? else {
        return Ok(None);
    };
    let line = h.line().await?;
    let _lock = seal.lock().await?;
    let aside = seal.set_aside(&line, h.trusted).await?;
    let signers = Signers::of(h.api);
    let mut notes: Vec<Note> = Vec::new();
    let mut orders: Vec<(HeadRef, Order)> = Vec::new();
    let mut strange = Vec::new();
    for v in &pending.versions {
        match erasure_of(seal, h.k, &signers, &line, &aside, &v.entry_hash).await {
            Erasure::Ordered(order) => orders.push((*v, *order)),
            Erasure::Not => {}
            Erasure::NotOrdered {
                tombstone,
                unread,
                why,
            } => {
                strange.push(*v);
                // Each said once: the second may follow the first
                notes.push(Note::about(
                    if unread { "unread" } else { "not-ordered" },
                    &tombstone.entry_hash,
                    format!(
                        "The history says that version {} was erased, but that doesn't count here \
                         as an order of yours: {why}. So its files on this machine stay, and the \
                         agent isn't told that it was you",
                        listed(&[*v])
                    ),
                ));
            }
        }
    }
    let erased: Vec<HeadRef> = orders.iter().map(|(v, _)| *v).collect();
    let all = !erased.is_empty() && erased.len() == pending.versions.len();
    // Whatever names a version as erased, believed or not
    let named = named_as_erased(seal).await?;
    let mut gone: Vec<&Plain> = Vec::new();
    for f in &pending.files {
        let goes = match &f.of {
            // One erased before may be another than those of this erase
            Of::Version(v) => {
                erased.iter().any(|e| e.entry_hash == *v)
                    || matches!(
                        erasure_of(seal, h.k, &signers, &line, &aside, v).await,
                        Erasure::Ordered(_)
                    )
            }
            Of::NeverSaved { .. } | Of::Notice | Of::Recovered => all,
        };
        let (moved, was) = (f.moved(seal), agent_dir.join(&f.was));
        if goes {
            f.delete(seal, agent_dir)?;
            gone.push(f);
        } else if !f.stays_aside && f.of != Of::Recovered && std::fs::exists(&moved)? {
            // **Never a copy of what was erased,** however sure the line is
            let why = if matches!(&f.of, Of::Version(v) if named.contains(v)) {
                Some("a record here says that its version was erased")
            } else if std::fs::exists(&was)? {
                Some("another file is in its place")
            } else {
                None
            };
            match why {
                None => std::fs::rename(&moved, &was)
                    .with_context(|| format!("putting {} back", was.display()))?,
                Some(why) => notes.push(
                    format!(
                        "{} stays in {}: {why}. A `memory-erase` that names its version shows it, \
                         and can delete it",
                        f.was.display(),
                        moved.display()
                    )
                    .into(),
                ),
            }
        }
    }
    sync(&[&dir(seal), agent_dir])?;
    crate::sealed::crash::point("erase:files-settled")?;
    if !erased.is_empty() {
        crate::sealed::history_index::remove(agent_dir)?;
    }
    // One act may have erased several, and a start may find several acts
    let told = super::told::acts(agent_dir)?;
    let mut acts: Vec<(Order, Vec<HeadRef>)> = Vec::new();
    let mut dealt = Vec::new();
    for (v, order) in orders {
        dealt.push(order.tombstone.entry_hash);
        let hash = order.act.act().reason_sha256;
        match acts
            .iter_mut()
            .find(|(o, _)| o.act.act().reason_sha256 == hash)
        {
            Some((_, versions)) => versions.push(v),
            None => acts.push((order, vec![v])),
        }
    }
    let mut others = true;
    let mut known = gone.is_empty();
    for (Order { act, by, .. }, versions) in acts {
        let of_these = |f: &&&Plain| match f.of {
            Of::Version(of) => versions.iter().any(|v| v.entry_hash == of),
            // Said once, with the first
            Of::NeverSaved { .. } | Of::Notice | Of::Recovered => others,
        };
        let files = counted(gone.iter().filter(of_these).copied());
        others = false;
        let hash = act.act().reason_sha256;
        if told.contains(&hash) {
            continue;
        }
        known = false;
        super::told::add(
            agent_dir,
            Told {
                at: DateTime::from_timestamp(act.act().signed_at, 0).unwrap_or(pending.at),
                reason: act.reason().clone(),
                by,
                what: What::Erased {
                    act: hash,
                    versions,
                    files,
                },
            },
        )?;
    }
    if !erased.is_empty() && !(pending.found && known) {
        let typed = gone.iter().any(|f| f.of == Of::Recovered);
        keep_standing(agent_dir, &pending, typed)?;
    }
    crate::sealed::crash::point("erase:told")?;
    mark_settled(seal, &dealt)?;
    std::fs::remove_file(dir(seal).join(PENDING))?;
    sync(&[&dir(seal)])?;
    Ok(Some(Settled {
        pending,
        erased,
        strange,
        known,
        notes,
    }))
}

/// The last steps of an erase that another command finds undone: what the
/// operator is to know of it.
pub(super) async fn settle_before(h: &Here<'_>) -> anyhow::Result<Option<Vec<Note>>> {
    Ok(settle(h).await?.map(|s| said_at_start(&s, None)))
}

/// Every version that a tombstone recorded here names, whether or not that
/// verifies.
async fn named_as_erased(seal: &AgentSeal) -> anyhow::Result<HashSet<Sha256Hex>> {
    let known = crate::sealed::check::known_entries(seal)
        .await
        .map_err(anyhow::Error::msg)?;
    let recorded = Records::all(seal).items.into_iter().map(|i| i.entry);
    let all = known.into_iter().chain(recorded);
    let tombstones = all.filter(|e| e.entry.kind == StateEntryKind::Deleted);
    Ok(tombstones.filter_map(|e| e.entry.target).collect())
}

/// `sealed/erase/settled.json`: the tombstones whose plain copies and notice
/// were seen to.
const SETTLED: &str = "settled.json";

fn settled_marks(seal: &AgentSeal) -> HashSet<Sha256Hex> {
    // Unreadable: seen to once more, which finds nothing
    std::fs::read(dir(seal).join(SETTLED))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

fn mark_settled(seal: &AgentSeal, tombstones: &[Sha256Hex]) -> anyhow::Result<()> {
    let mut all = settled_marks(seal);
    let before = all.len();
    all.extend(tombstones);
    if all.len() == before {
        return Ok(());
    }
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_by_key(|h| h.to_hex());
    crate::sealed::write_private(&dir(seal).join(SETTLED), &serde_json::to_vec_pretty(&all)?)
        .context("writing down which erases were seen to")
}

/// Whether `line` has an erase nobody saw to here: another machine's, or one
/// whose record was lost.
pub fn has_unsettled(seal: &AgentSeal, line: &[SignedStateEntry]) -> bool {
    let mut marks = line
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted)
        .peekable();
    if marks.peek().is_none() {
        return false;
    }
    let settled = settled_marks(seal);
    marks.any(|e| !settled.contains(&e.entry_hash()))
}

/// A damaged list, or notice for the agent, is set aside, and what the history
/// says is gone on from. `notes`: what the operator is to know, each once, also
/// where a later step fails.
pub(super) async fn mend(h: &Here<'_>, notes: &mut Vec<Note>) -> anyhow::Result<()> {
    if let Some(name) = super::told::set_aside_damaged(h.agent_dir)? {
        // Every erase is looked at again, for those the agent wasn't told of
        match std::fs::remove_file(dir(h.seal).join(SETTLED)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        let note = format!(
            "What agent {} was still to be told of yours couldn't be read. It is kept as \
             sealed/{name}. An erase or a restore is told from the history. A search, or files \
             deleted beside the history, that it wasn't told of yet are not: tell it yourself",
            h.id
        );
        notes.push(note.into());
    }
    let prepared = prepared(h.seal);
    notes.extend(super::bring_back::mend(h, &prepared).await?.map(Note::from));
    if !is_pending(h.seal)? || Pending::load(h.seal).is_ok() {
        return Ok(());
    }
    let targets: Vec<Sha256Hex> = prepared
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted)
        .filter_map(|e| e.entry.target)
        .collect();
    let found = find(h, &[], &targets).await?;
    let (mut pending, waits) = (found.pending, found.unmatched_aside);
    pending.found = targets.is_empty();
    // Only once there is another to put in its place
    let name = super::set_aside(&dir(h.seal).join(PENDING))?;
    pending.save(h.seal)?;
    let mut note = format!(
        "The list of plain files that go with an erase of agent {} couldn't be read. It is kept \
         as sealed/erase/{name}, and the history says which versions are erased.",
        h.id
    );
    if !waits.is_empty() {
        note.push_str(&format!(
            " These files wait in sealed/erase/, where the agent's tools don't look, and aren't \
             known to be a copy of any version: {}. The next `memory-erase` for this agent (it \
             may name a version erased before) shows them, and deletes those whose names you type",
            waits.join(", ")
        ));
    }
    notes.push(note.into());
    Ok(())
}

/// The entries of an erase or a restore that is prepared, from agentkit's
/// file. Only read where the runner's own list of it is damaged.
fn prepared(seal: &AgentSeal) -> Vec<SignedStateEntry> {
    #[derive(Deserialize)]
    struct Item {
        entry: SignedStateEntry,
    }
    #[derive(Deserialize)]
    struct File {
        items: Vec<Item>,
    }
    std::fs::read(seal.dir().join("erasing.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<File>(&b).ok())
        .map(|f| f.items.into_iter().map(|i| i.entry).collect())
        .unwrap_or_default()
}

/// What [`find`] found.
struct FoundErases {
    pending: Pending,
    /// Versions with no state to compare a file with any more.
    unsure: Vec<HeadRef>,
    /// Files beside the history that are of no version known here.
    unmatched: Vec<String>,
    /// The same in `sealed/erase/`.
    unmatched_aside: Vec<String>,
}

/// The erases nobody saw to here, on the line, set aside or among `elsewhere`
/// (Agora's entries), and those about to be of `targets`; and the plain copies
/// of their versions, looked for **while those still open**. It has no words
/// to look for, so a file in no version is only named.
async fn find(
    h: &Here<'_>,
    elsewhere: &[SignedStateEntry],
    targets: &[Sha256Hex],
) -> anyhow::Result<FoundErases> {
    let line = h.line().await?;
    let aside = h.seal.set_aside(&line, h.trusted).await?;
    let known: Vec<SignedStateEntry> = line
        .iter()
        .chain(aside.lines().iter().flat_map(|l| l.iter()))
        .chain(elsewhere)
        .cloned()
        .collect();
    let settled = settled_marks(h.seal);
    let mut wanted: Vec<Sha256Hex> = targets.to_vec();
    let marks = known
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted && !settled.contains(&e.entry_hash()));
    wanted.extend(marks.filter_map(|e| e.entry.target));
    let mut versions: Vec<HeadRef> = known
        .iter()
        .filter(|e| wanted.contains(&e.entry_hash()))
        .map(|e| HeadRef {
            entry_hash: e.entry_hash(),
            seq: e.entry.seq,
        })
        .collect();
    versions.sort_by_key(|v| (v.seq, v.entry_hash.to_hex()));
    versions.dedup();
    let mut states = States::recorded(h.seal);
    for v in &versions {
        if let Ok(opened) = h
            .seal
            .open_anywhere(h.k, &line, &aside, &v.entry_hash)
            .await
        {
            states.add(plain::hashes(&opened.state), *v);
        }
    }
    let unsure = versions
        .iter()
        .filter(|v| !states.knows(&v.entry_hash))
        .copied()
        .collect();
    let mut out = FoundErases {
        pending: Pending {
            at: Utc::now(),
            found: true,
            ..Pending::default()
        },
        unsure,
        unmatched: Vec::new(),
        unmatched_aside: Vec::new(),
    };
    let files = plain::beside(h.agent_dir)?;
    for f in files.iter().chain(&plain::aside(h.agent_dir)?) {
        let of = states.of(f);
        let goes = of.iter().find(|v| versions.contains(v));
        match goes.or(of.first().filter(|_| f.is_aside())) {
            Some(v) => out.pending.files.push(Plain::new(
                h.seal,
                h.agent_dir,
                f,
                Of::Version(v.entry_hash),
            )?),
            None if !of.is_empty() => {}
            None => match f.is_aside() {
                true => out.unmatched_aside.push(f.at.display().to_string()),
                false => out.unmatched.push(f.at.display().to_string()),
            },
        }
    }
    out.pending.versions = versions;
    Ok(out)
}

impl Plain {
    fn new(seal: &AgentSeal, agent_dir: &Path, f: &plain::File, of: Of) -> anyhow::Result<Self> {
        let path = agent_dir.join(&f.at);
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        Ok(Self {
            to: match f.is_aside() {
                true => path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                false => plain::aside_name(&dir(seal), &f.was),
            },
            stays_aside: f.is_aside() && !matches!(of, Of::Version(_)),
            was: f.was.clone(),
            sha256: sha256(&bytes),
            of,
        })
    }
}

/// What a start does about an agent's erase, before its session.
#[derive(Debug)]
pub enum AtStart {
    /// Nothing was to do.
    Nothing,
    /// Something was: what is known of the agent's history is out of date.
    /// With what the operator is to know of it and wasn't told yet: each is
    /// said once ([`super::mark_said`]).
    Settled(Vec<Note>),
    /// The same, and erased content stays here all the same, for what the notes
    /// say: a record that doesn't verify, or an erase that isn't the
    /// operator's. `changed`: something was done besides.
    HeldUp { changed: bool, notes: Vec<Note> },
    /// What was begun met an error that doesn't end by itself, and is given
    /// up: what it was, and why. Said once, for it is no longer begun.
    Dropped(String),
    /// Agora has an erase that this agent's operator didn't order, as far as
    /// can be told here: why. Nothing of it was taken over.
    NotOrdered(String),
    /// A command of the operator's is at work on the agent: it has no session
    /// now, and nothing is wrong.
    Busy,
    /// It isn't finished, and can't be now. **Its session must not run**:
    /// nothing it saved would be sealed.
    Unfinished(String),
}

/// `AgentSeal::finish_erase` without going on: what Agora took of a cut erase
/// or restore stands, the rest is dropped, and what only Agora has is taken over. With
/// `evidence` false only what a command left here is looked for, which asks
/// nobody: the caller sets it where the start check found Agora ahead, content
/// that should be gone, or an erase nobody saw to ([`has_unsettled`]). `held`:
/// the caller has the agent's session lock. `besides`: what the operator is to
/// know although nothing else came of it (a damaged file set aside, and then an
/// error): it can't be found again.
pub async fn at_start(
    state_dir: &Path,
    keys: &KeyStore,
    api: &dyn SealedApi,
    id: AgentId,
    evidence: bool,
    held: bool,
    besides: &mut Vec<Note>,
) -> AtStart {
    let agent_dir = state_dir.join(id.to_string());
    let seal = AgentSeal::new(&agent_dir, id);
    // Unreadable counts as there
    let begun = seal.is_erasing().await.unwrap_or(true);
    if !evidence && !super::left_something(&seal).await {
        return AtStart::Nothing;
    }
    let what = begun_here(&seal);
    let mut notes: Vec<Note> = Vec::new();
    let mut work = async || -> anyhow::Result<(bool, bool)> {
        let _session = match held {
            true => None,
            false => Some(crate::sealed::session::agent_lock(state_dir, id)?),
        };
        // Whatever command was at work on it isn't any more
        super::end_work(&agent_dir);
        let k = keys
            .seal_keys(id)
            .context("no sealing keys for the agent")?;
        let signing = keys.signing(id).context("no signing key for the agent")?;
        let trusted = keys.trusted(id)?.context("no signing key to verify with")?;
        let agora = match crate::sealed::version::reach(&agent_dir, keys, id).on_agora() {
            true => Some(api.erases(id, &signing).map_err(anyhow::Error::msg)?),
            false => None,
        };
        let agora = agora.as_ref().map(|a| &**a as &dyn EraseApi);
        let h = Here {
            id,
            state_dir,
            agent_dir: &agent_dir,
            seal: &seal,
            k: &k,
            trusted: &trusted,
            keys,
            api,
        };
        // A save that was cut comes first. The state may be another than the
        // last sealed one, which an unfinished restore is about to write
        let mut local = FsStorage::new(state_dir);
        let state = local.load_raw(id).await.ok();
        let state = state.map(|s| plaintext_hash(&s.value));
        seal.recover(state.as_ref()).await?;
        mend(&h, &mut notes).await?;
        let looks = evidence || !notes.is_empty();
        let cleared = settle_cleared(&h).await?;
        let did = cleared.is_some();
        notes.extend(cleared);
        if !begun && !looks && !super::left_something(&seal).await {
            return Ok((did, false));
        }
        let before = seal.head().await?.map(|h| h.head);
        // The plain copies of what is erased elsewhere are known only while
        // those versions open
        let mut found = None;
        if looks && !is_pending(&seal)? {
            let there = match agora {
                // Not reached: the next step says so
                Some(agora) => agora.chain().await.unwrap_or_default(),
                None => Vec::new(),
            };
            let f = find(&h, &there, &[]).await?;
            if !f.pending.versions.is_empty() {
                f.pending.save(&seal)?;
                found = Some(f);
            }
        }
        let signers = Signers::of(api);
        let done = seal
            .finish_erase(&k, agora, &trusted, signers.operator(), &mut local, false)
            .await;
        let mut held_up = false;
        let done = match done {
            Ok(done) => done,
            Err(EraseError::Reopen(ReopenError::Seal(SealError::NotBelieved(heads))))
                if !seal.is_erasing().await? =>
            {
                tracing::error!(
                    event_type = "operator_memory_erase_blocked",
                    agent_id = %id,
                    records = %listed(&heads),
                    "records that don't verify: what is still here of erased versions stays until \
                     a `memory-erase` goes on without them"
                );
                held_up = true;
                for r in heads {
                    notes.push(Note::about(
                        "record",
                        &r.entry_hash,
                        format!(
                            "Record {} (head {}) doesn't verify, and may be of a copy of an \
                             erased version, so the sealed content of erased versions is still on \
                             this machine. Put it back from a backup of the agent's directory, \
                             and the next start removes the content; or go on without it at the \
                             next `memory-erase` (`--go-on-without`)",
                            r.seq,
                            r.entry_hash.to_hex()
                        ),
                    ));
                }
                Erased::default()
            }
            // Recorded as far as Agora took it, and no longer in the way
            Err(e @ EraseError::Reopen(_)) if !seal.is_erasing().await? => {
                tracing::error!(
                    event_type = "operator_memory_erase_stopped",
                    agent_id = %id,
                    error = %e,
                    "what is still here of erased versions stays: something on this machine \
                     stops its removal. Settle that, or name it with `--go-on-without` at the next \
                     `memory-erase`: no start removes anything before"
                );
                Erased::default()
            }
            Err(e) => {
                // Nothing of it was taken over: found again at the next start
                if found.is_some() && !seal.is_erasing().await? {
                    std::fs::remove_file(dir(&seal).join(PENDING))?;
                }
                return Err(e.into());
            }
        };
        let head = seal.head().await?.map(|h| h.head);
        if let Some(head) = head.filter(|_| head != before) {
            crate::sealed::roster::replace_for(state_dir, id, Some(head)).await?;
        }
        let settled = settle(&h).await?;
        let back = super::bring_back::settle(&h, &mut notes).await?;
        if let Some(s) = &settled {
            held_up |= !s.strange.is_empty();
            notes.extend(said_at_start(s, found.as_ref()));
        }
        if let Some(b) = &back {
            notes.push(b.said().into());
        }
        if !done.removed.not_ordered.is_empty() {
            tracing::error!(
                event_type = "operator_memory_erase_not_ordered",
                agent_id = %id,
                versions = done.removed.not_ordered.len(),
                "erases on Agora's line with no act of the operator's that opens here: what is \
                 here of those versions stays"
            );
        }
        let erased = settled.as_ref().map_or(0, |s| s.erased.len());
        notes.retain(|n| !super::was_said(&agent_dir, n));
        let changed = begun
            || did
            || head != before
            || done.removed.blobs > 0
            || done.fetched > 0
            || settled.is_some_and(|s| !s.erased.is_empty())
            || back.is_some()
            || !notes.is_empty();
        if changed {
            tracing::warn!(
                event_type = "operator_memory_erase_settled",
                agent_id = %id,
                erased,
                not_erased = done.not_erased.len(),
                taken_over = done.taken_over,
                blobs = done.removed.blobs,
                brought_back = back.map(|b| b.from.seq),
                "an erase or a restore that was cut short was settled at the start: what Agora \
                 took stands"
            );
        }
        Ok((changed, held_up))
    };
    let worked = work().await;
    if worked.is_err() {
        besides.extend(notes.drain(..).filter(|n| !super::was_said(&agent_dir, n)));
    }
    match worked {
        Ok((changed, true)) => AtStart::HeldUp { changed, notes },
        Ok((true, false)) => AtStart::Settled(notes),
        Ok((false, false)) => AtStart::Nothing,
        // Nothing was begun here: whoever has the agent is the claim's to find
        Err(e) if e.is::<crate::sealed::session::Busy>() => {
            match super::left_something(&seal).await {
                true => AtStart::Busy,
                false => AtStart::Nothing,
            }
        }
        Err(e) if seal.is_erasing().await.unwrap_or(true) => AtStart::Unfinished(format!("{e:#}")),
        Err(e) => {
            if let Some(e @ EraseError::NotOrdered { .. }) = e.downcast_ref() {
                tracing::error!(
                    event_type = "operator_memory_erase_not_ordered",
                    agent_id = %id,
                    error = %e,
                    "an erase that this agent's operator didn't order was found on Agora"
                );
                return AtStart::NotOrdered(e.to_string());
            }
            if begun {
                tracing::error!(
                    event_type = "operator_memory_erase_dropped",
                    agent_id = %id,
                    error = %format!("{e:#}"),
                    "an erase or a restore that was begun met an error that doesn't end by \
                     itself, and was given up"
                );
                return AtStart::Dropped(dropped(what, &e));
            }
            // Nothing holds up its saves; the check says what it finds
            tracing::warn!(
                event_type = "operator_memory_erase_not_settled",
                agent_id = %id,
                error = %format!("{e:#}"),
                "what an erase left couldn't be settled at the start; the next start tries again"
            );
            match besides.is_empty() {
                true => AtStart::Nothing,
                // A file was set aside: what is known of it is out of date
                false => AtStart::Settled(Vec::new()),
            }
        }
    }
}

/// What the operator is to know of an erase that a start finished, which no
/// command reports.
fn said_at_start(s: &Settled, found: Option<&FoundErases>) -> Vec<Note> {
    let mut out = s.notes.clone();
    if s.pending.versions.is_empty() || (s.pending.found && s.known) {
        return out;
    }
    let not: Vec<HeadRef> = s
        .pending
        .versions
        .iter()
        .filter(|v| !s.erased.contains(v) && !s.strange.contains(v))
        .copied()
        .collect();
    if s.erased.is_empty() && not.is_empty() {
        return out;
    }
    let mut note = match s.pending.found {
        false => "An erase that was cut short is settled.".to_string(),
        true => "An erase that nobody had seen to here was found, and is done here too.".into(),
    };
    if !s.erased.is_empty() {
        note.push_str(&format!(
            " Erased: {}. The runner's logs of prompts weren't looked into: a `memory-erase` that \
             names those versions does that, and asks whether those with the words go.",
            listed(&s.erased)
        ));
    }
    if !not.is_empty() {
        note.push_str(&format!(
            " Not erased, and as before: {}. Give the command again for those",
            listed(&not)
        ));
    }
    if let Some(f) = found {
        if !f.unsure.is_empty() {
            note.push_str(&format!(
                " These can't be opened here any more, so whether a plain file beside the history \
                 is a copy of one isn't known: {}.",
                listed(&f.unsure)
            ));
        }
        if !f.unmatched.is_empty() {
            note.push_str(&format!(
                " These files hold a state that is in no version known here, and stay: {}.",
                f.unmatched.join(", ")
            ));
        }
        if !f.unsure.is_empty() || !f.unmatched.is_empty() {
            note.push_str(
                " A start doesn't know the words: look with `memory-find`. A `memory-erase` that \
                 names a version erased before deletes such files, if you type their names",
            );
        }
    }
    out.push(note.into());
    out
}

/// What was begun here, for the operator.
fn begun_here(seal: &AgentSeal) -> String {
    if let Ok(Some(p)) = Pending::load(seal) {
        return format!("The erase of versions {}", listed(&p.versions));
    }
    match super::bring_back::begun(seal) {
        Some(from) => format!("Bringing back version {from}"),
        None => "Writing its erases again on a line that changed".into(),
    }
}

fn dropped(what: String, e: &anyhow::Error) -> String {
    format!(
        "{what}, begun by you, was given up here, so that the agent can save again: {e:#}. What \
         Agora had taken of it by then isn't known here. A start finds out as soon as Agora \
         answers: what it took is then done here too, and what it didn't take is as it was before \
         (until then, plain files that go with an erase wait in sealed/erase/, where the agent's \
         tools don't look). Once Agora answers this agent again, look with `memory-find`, and give \
         the command again if it is still needed"
    )
}

/// Check everything, look again, and say how it ended.
async fn report(
    env: &Env<'_>,
    agent: &Agent,
    agora: Option<&dyn EraseApi>,
    settled: Settled,
    done: Option<Erased>,
    words: &Words,
    hand: &dyn Hand,
) -> anyhow::Result<Report> {
    let id = agent.id;
    let pending = &settled.pending;
    let hashes = pending.hashes();
    let mut report = Report::default();
    let line = agent.line(env).await?;
    if let Some(done) = done.as_ref().filter(|d| !d.not_erased.is_empty()) {
        let not = heads_of(&pending.versions, &done.not_erased);
        report.left.push(format!(
            "not erased, and as it was, here and on Agora: {}{}",
            listed(&not),
            match done.said {
                Some(Said::No(why)) => format!(": {}", no_words(why)),
                Some(Said::Moved) => ": Agora's history of the agent went on meanwhile".into(),
                _ => String::new(),
            }
        ));
    }
    let signers = Signers::of(env.api);
    let check = agent
        .seal
        .check_erase(
            &agent.keys,
            &line,
            &agent.trusted,
            signers.operator(),
            &pending.accepted,
            &hashes,
        )
        .await?;
    // Another run may have settled it: then only the line says
    let told = done.as_ref().is_some_and(|d| !d.not_erased.is_empty());
    said(&check, pending, told, &mut report);
    if let Some(agora) = agora {
        gone_there(agora, &line, &settled.erased, &mut report).await;
    }
    let closed = check.is_done() && report.left.is_empty();
    report.closed = closed;
    if let Some(v) = settled.erased.first() {
        let aside = agent.seal.set_aside(&line, &agent.trusted).await?;
        if let Erasure::Ordered(order) = agent.erasure(&signers, &line, &aside, v).await {
            report.reason = Some(order.act.reason().clone());
        }
    }
    let before = report.left.len();
    still_there(env, agent, &line, words, &mut report).await?;
    report.done = closed && report.left.len() == before;
    for note in &settled.notes {
        report.besides.push(note.text.clone());
        super::mark_said(&agent.dir, note)?;
    }
    keep_record(agent, &settled, &report)?;
    tracing::warn!(
        event_type = "operator_memory_erase",
        agent_id = %id,
        versions = pending.versions.len(),
        erased = settled.erased.len(),
        files = pending.files.len(),
        blobs = done.as_ref().map_or(0, |d| d.removed.blobs),
        done = report.done,
        closed = report.closed,
        left = report.left.len(),
        "an operator's erase in an agent's saved history"
    );
    hand.say(&report.text(&settled, agora.is_some()));
    Ok(report)
}

/// The words, in everything that opens and every file: what is left of them,
/// and which kind of thing has them.
async fn still_there(
    env: &Env<'_>,
    agent: &Agent,
    line: &[SignedStateEntry],
    words: &Words,
    report: &mut Report,
) -> anyhow::Result<()> {
    let aside = agent.seal.set_aside(line, &agent.trusted).await?;
    let looked = everywhere(env, agent, line, &aside, words).await?;
    let states = known_states(agent, &looked);
    let files = plain::beside(&agent.dir)?;
    for f in &looked.found {
        let what = match &f.place {
            Place::File(path, Kind::State) => {
                let file = files.iter().find(|f| f.at == *path);
                let of = file.map(|f| states.of(f)).unwrap_or_default();
                match &of[..] {
                    [] => format!(
                        ": a state that is in no version of its history{}. It stays unless you \
                         type its name",
                        unsure(&looked, &states)
                    ),
                    of => format!(", a copy of version {}", listed(of)),
                }
            }
            Place::Recovered(_) => match super::recovered::withheld(&agent.dir) {
                Some(_) => ". It stays, and is held back from the agent".into(),
                None => ". It stays, and may be shown to the agent".into(),
            },
            Place::File(_, Kind::Aside) => {
                ", moved there by an erase before this one: the next `memory-erase` shows it".into()
            }
            _ => String::new(),
        };
        report
            .left
            .push(format!("the words are still in {}{what}", f.place));
    }
    for (what, why) in &looked.unread {
        report
            .besides
            .push(format!("not looked into: {what}: {why}"));
    }
    Ok(())
}

/// Which version holds which state, of all that opened or are recorded.
fn known_states(agent: &Agent, looked: &Looked) -> States {
    let mut states = States::recorded(&agent.seal);
    states.extend(&looked.states);
    states
}

/// Versions that couldn't be compared with a file, and may hold what it does.
fn unsure(looked: &Looked, states: &States) -> String {
    let not: Vec<HeadRef> = looked
        .unopened
        .iter()
        .filter(|v| !states.knows(&v.entry_hash))
        .copied()
        .collect();
    match not.is_empty() {
        true => String::new(),
        false => format!(" that could be compared (not {})", listed(&not)),
    }
}

/// The plain files, by what an erase does with them.
struct Sorted {
    /// Copies of the versions named, or of others erased before, and old
    /// notices that quote the words.
    goes: Vec<Plain>,
    /// States in no version, with the words, or left aside by an earlier
    /// erase. **The only ones there are**: each goes only if its name is typed.
    only: Vec<Plain>,
    /// Copies, with the words, of versions that stay.
    stay: Vec<(PathBuf, Vec<HeadRef>)>,
    unsure: String,
}

impl Sorted {
    /// What this erase says of the copy recovered from May 2026, before the
    /// operator says anything of it.
    fn standing(
        &self,
        agent: &Agent,
        looked: &Looked,
        reason: &ActReason,
        clears: bool,
    ) -> Option<Standing> {
        let before = super::recovered::standing(&agent.dir);
        let held = || Standing::Held {
            at: Utc::now(),
            reason: reason.clone(),
            told: false,
        };
        match &looked.recovered {
            Copy::NotConfigured | Copy::Unread { .. } => None,
            Copy::None => Some(Standing::Free),
            Copy::Read { matches: 1.., .. } => Some(match before {
                // The same erase's, named again: the agent knows
                Some(was @ Standing::Held { .. }) if clears => was,
                _ => held(),
            }),
            // Not these words. What an earlier erase said of others stands
            // until the operator says otherwise: these may be other words
            Copy::Read { .. } => Some(match before {
                None => Standing::Free,
                Some(Standing::Unread(_)) => Standing::NotLooked {
                    at: Utc::now(),
                    told: false,
                },
                Some(was) => was,
            }),
        }
    }
}

async fn sort(
    agent: &Agent,
    pending: &Pending,
    signers: &Signers,
    line: &[SignedStateEntry],
    aside: &SetAside,
    looked: &Looked,
) -> anyhow::Result<Sorted> {
    let states = known_states(agent, looked);
    let with = looked.files_with(&[Kind::State, Kind::OldNotice, Kind::Aside]);
    let unsure = unsure(looked, &states);
    let mut out = Sorted {
        goes: Vec::new(),
        only: Vec::new(),
        stay: Vec::new(),
        unsure,
    };
    let new = |f: &plain::File, of| Plain::new(&agent.seal, &agent.dir, f, of);
    let files = plain::beside(&agent.dir)?;
    for f in files.iter().chain(&plain::aside(&agent.dir)?) {
        let of = states.of(f);
        let has = with.contains(&&*f.at);
        let mut goes = None;
        for v in &of {
            if pending.versions.contains(v)
                || matches!(
                    agent.erasure(signers, line, aside, v).await,
                    Erasure::Ordered(_)
                )
            {
                goes = Some(v);
                break;
            }
        }
        if let Some(v) = goes {
            out.goes.push(new(f, Of::Version(v.entry_hash))?);
        } else if !of.is_empty() {
            if has {
                out.stay.push((f.at.clone(), of));
            }
        } else if f.is_aside() && plain::is_notice(&f.was) {
            out.goes.push(new(f, Of::Notice)?);
        } else if has || f.is_aside() {
            let written = f.written;
            let unsure = !out.unsure.is_empty() || f.state.is_err();
            out.only.push(new(f, Of::NeverSaved { written, unsure })?);
        } else if let Err(error) = &f.state {
            let name = f.at.display().to_string();
            anyhow::ensure!(
                pending.accepted_files.contains(&name),
                "{} can't be read, so whether it holds what is to go isn't known ({error}). Look \
                 at it yourself, and then remove it or name it with `--go-on-without {name}`. \
                 Nothing was changed",
                agent.dir.join(&f.at).display(),
            );
        }
    }
    for path in looked.files_with(&[Kind::OldNotice]) {
        let bytes = std::fs::read(agent.dir.join(path))
            .with_context(|| format!("reading {}", path.display()))?;
        out.goes.push(Plain {
            was: path.to_path_buf(),
            to: plain::aside_name(&dir(&agent.seal), path),
            sha256: sha256(&bytes),
            of: Of::Notice,
            stays_aside: false,
        });
    }
    if let Copy::Read {
        path,
        matches: 1..,
        its_own: true,
        ..
    } = &looked.recovered
    {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        out.only.push(Plain {
            was: path.clone(),
            to: String::new(),
            sha256: sha256(&bytes),
            of: Of::Recovered,
            stays_aside: true,
        });
    }
    Ok(out)
}

pub(super) fn sha256(bytes: &[u8]) -> Sha256Hex {
    let hash: [u8; 32] = sha2::Sha256::digest(bytes).into();
    Sha256Hex::from(hash)
}

/// What will go and what will stay, before anybody signs. `clears`: the
/// versions were erased before, and only files go.
fn statement(
    agent: &Agent,
    pending: &Pending,
    reason: &ActReason,
    looked: &Looked,
    sorted: &Sorted,
    clears: bool,
) -> String {
    let n = pending.versions.len();
    let with = looked.heads();
    let mut out = match clears {
        true => format!(
            "Version(s) {} of agent {} were erased before. This deletes what is left of them \
             beside its history, for good. Its history isn't changed by it.\n",
            listed(&pending.versions),
            agent.id
        ),
        false => format!(
            "This erases {n} version(s) of agent {}'s saved history, for good:\n",
            agent.id
        ),
    };
    for v in pending.versions.iter().filter(|_| !clears) {
        out.push_str(&format!(
            "  version {}{}\n",
            listed(std::slice::from_ref(v)),
            if with.contains(v) {
                ""
            } else {
                ": THE WORDS AREN'T IN IT"
            }
        ));
    }
    if !clears {
        out.push_str(
            "In each one's place its history will say that you erased it, when, and why. The rest \
             of its history stays, and says what it said.\n",
        );
    }
    let mut files = |title: &str, which: &dyn Fn(&Of) -> bool| {
        let mut of = sorted.goes.iter().filter(|f| which(&f.of)).peekable();
        if of.peek().is_some() {
            out.push_str(title);
            for f in of {
                out.push_str(&format!("  {}\n", f.was.display()));
            }
        }
    };
    files(
        "Deleted with them, because each is a copy of an erased version:\n",
        &|of| matches!(of, Of::Version(_)),
    );
    files(
        "Deleted with them, old notices of the runner's that quote the words:\n",
        &|of| *of == Of::Notice,
    );
    if !sorted.only.is_empty() {
        out.push_str(&format!(
            "IN NO VERSION of its history{}. Each of these files is the only one with what it \
             holds, so once deleted it is gone, and the history won't say that it ever was. They \
             stay, unless you type their names below:\n",
            sorted.unsure
        ));
        for f in &sorted.only {
            out.push_str(&match f.of {
                Of::NeverSaved { written, .. } => format!(
                    "  {}, written {}\n",
                    f.was.display(),
                    written.format("%Y-%m-%d %H:%M UTC")
                ),
                _ => format!(
                    "  {}, the agent's memory of 3 May 2026, recovered since. Kept, it is held \
                     back from the agent unless you say otherwise\n",
                    f.was.display()
                ),
            });
        }
    }
    out.push_str(&format!(
        "The agent reads this reason, with the day, at its next session:\n  {}\n",
        super::for_terminal(&reason.shown().replace('\n', " "))
    ));
    let not_named: Vec<HeadRef> = with
        .into_iter()
        .filter(|h| !pending.versions.contains(h))
        .collect();
    if !not_named.is_empty() {
        out.push_str(&format!(
            "NOT NAMED, SO THEY STAY, and the words are in them too: versions {}\n",
            listed(&not_named)
        ));
    }
    match &looked.recovered {
        Copy::Read {
            path,
            matches: 1..,
            its_own: false,
            ..
        } => out.push_str(&format!(
            "The words are in {}, recovered from May 2026, which isn't this agent's alone or \
             isn't an ordinary file: it stays, and is held back from the agent\n",
            path.display()
        )),
        Copy::NotConfigured => out.push_str(
            "Not looked into: whether a memory of the agent recovered from May 2026 is kept \
             elsewhere. If one is, it is held back from the agent until somebody looks\n",
        ),
        _ => {}
    }
    for (path, of) in &sorted.stay {
        out.push_str(&format!(
            "{} stays with version {}, whose copy it is, and has the words\n",
            path.display(),
            listed(of)
        ));
    }
    for f in &looked.found {
        if let Place::File(_, Kind::Other) | Place::Unfinished(_) = f.place {
            out.push_str(&format!("The words are also in {}, which stays\n", f.place));
        }
    }
    for (what, why) in &looked.unread {
        out.push_str(&format!("Not looked into: {what}: {why}\n"));
    }
    for h in &pending.accepted {
        out.push_str(&format!(
            "You go on without record {}, which can't be checked\n",
            listed(std::slice::from_ref(h))
        ));
    }
    out.push_str(STAYS);
    out.push_str("It can't be undone, by you or by Agora.");
    out
}

/// What the records say is left, in words.
fn said(check: &EraseCheck, pending: &Pending, told: bool, report: &mut Report) {
    let mut left = |n: bool, text: String| {
        if n {
            report.left.push(text);
        }
    };
    let l = &check.left;
    let without = heads_of(&pending.versions, &check.without_tombstone);
    left(
        !told && !check.without_tombstone.is_empty(),
        format!("not erased yet: {}", listed(&without)),
    );
    left(
        !check.owed.is_empty(),
        format!(
            "{} erase(s) recorded on a line set aside are missing on the main one: \
             `sealed-accept --rebase` (or `--keep`) writes them",
            check.owed.len()
        ),
    );
    left(!l.brought_back.is_empty() || !l.same_state.is_empty(), {
        let mut all = l.brought_back.clone();
        all.extend(l.same_state.iter().filter(|h| !l.brought_back.contains(h)));
        format!(
            "versions that hold the same state as an erased one, to be erased too: {}",
            listed(&all)
        )
    });
    left(
        !l.state_unknown.is_empty(),
        format!(
            "versions that can't be opened here to compare, so whether one holds the same isn't \
             known (`--go-on-without` each, if that doesn't matter): {}",
            listed(&l.state_unknown)
        ),
    );
    left(
        !l.unfinished.is_empty(),
        format!(
            "{} save(s) never finished still have a state in a file: the agent's next save \
             settles them",
            l.unfinished.len()
        ),
    );
    left(
        !l.not_ordered.is_empty(),
        format!(
            "the content of versions whose erase holds no order of yours that can be read and \
             checked here: it stays on this machine: {}",
            listed(&l.not_ordered)
        ),
    );
    left(
        !l.not_believed.is_empty(),
        format!(
            "records that don't verify, one of which could be of a copy: {}",
            listed(&l.not_believed)
        ),
    );
    left(
        !l.kept.is_empty(),
        format!(
            "{} sealed file(s) kept, because another version needs them",
            l.kept.len()
        ),
    );
    left(
        !check.still_here.is_empty() && l.kept.is_empty(),
        format!(
            "{} sealed file(s) of erased versions are still here",
            check.still_here.len()
        ),
    );
    left(
        !check.stranded.is_empty(),
        format!(
            "versions that were not to go and can't be read any more: {}. Put this agent's \
             directory back from a backup in another place, and compare",
            listed(&check.stranded)
        ),
    );
    if !check.not_here.is_empty() {
        report.besides.push(format!(
            "not on this machine, so not looked into: {}",
            listed(&check.not_here)
        ));
    }
    if !l.accepted.is_empty() {
        report.besides.push(format!(
            "you went on without these, which could hold it too: {}",
            listed(&l.accepted)
        ));
    }
    for f in &pending.accepted_files {
        report.besides.push(format!(
            "you went on without the file {f}, which couldn't be read"
        ));
    }
}

/// Whether Agora still has a file of an erased version.
async fn gone_there(
    agora: &dyn EraseApi,
    line: &[SignedStateEntry],
    erased: &[HeadRef],
    report: &mut Report,
) {
    let versions = Versions::of(line);
    let blobs: Vec<Sha256Hex> = erased
        .iter()
        .filter_map(|v| versions.get(&v.entry_hash))
        .flat_map(|v| v.blobs().collect::<Vec<_>>())
        .collect();
    let (mut there, mut unasked) = (0, None);
    for sha in &blobs {
        match agora.blob(sha).await {
            Ok(None) => {}
            Ok(Some(_)) => there += 1,
            Err(e) => unasked = Some(e),
        }
    }
    if there > 0 {
        report.left.push(format!(
            "Agora still serves {there} file(s) of what was erased"
        ));
    }
    if let Some(e) = unasked {
        report.left.push(format!(
            "whether Agora's files are gone couldn't be asked: {e}"
        ));
    }
}

/// What nothing sealed says: what the operator went on without, and what was
/// left. No reason and no words.
fn keep_record(agent: &Agent, settled: &Settled, report: &Report) -> anyhow::Result<()> {
    #[derive(Serialize)]
    struct Record<'a> {
        begun: DateTime<Utc>,
        finished: DateTime<Utc>,
        erased: &'a [HeadRef],
        files: Vec<&'a Path>,
        accepted: &'a [HeadRef],
        accepted_files: &'a [String],
        left: &'a [String],
        besides: &'a [String],
    }
    let (now, pending) = (Utc::now(), &settled.pending);
    let record = Record {
        begun: pending.at,
        finished: now,
        erased: &settled.erased,
        files: pending.files.iter().map(|f| &*f.was).collect(),
        accepted: &pending.accepted,
        accepted_files: &pending.accepted_files,
        left: &report.left,
        besides: &report.besides,
    };
    let name = format!("finished.{}.json", now.format(crate::sealed::STAMP_FORMAT));
    crate::sealed::write_private(
        &dir(&agent.seal).join(name),
        &serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}

impl Report {
    fn add_to(&self, out: &mut String) {
        for l in &self.left {
            out.push_str(&format!("  LEFT: {l}\n"));
        }
        for b in &self.besides {
            out.push_str(&format!("  BESIDES: {b}\n"));
        }
    }

    fn text(&self, settled: &Settled, on_agora: bool) -> String {
        let erased = match &settled.erased[..] {
            [] => "nothing".to_string(),
            some => listed(some),
        };
        let mut out = match (self.done, self.closed) {
            (true, _) => format!(
                "Done: erased {erased}. Nothing this command looks into on this machine has the \
                 words{}.\n",
                if on_agora {
                    ", and Agora serves no file of what was erased"
                } else {
                    ""
                }
            ),
            (false, true) => {
                format!("Erased {erased}. NOT DONE: the words are in other places too.\n")
            }
            (false, false) => format!("NOT DONE. Erased: {erased}.\n"),
        };
        self.add_to(&mut out);
        out.push_str(STAYS);
        if !settled.erased.is_empty() {
            out.push_str("The agent is told at its next session.");
        }
        out
    }
}
