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

use std::path::{Path, PathBuf};

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::{FsStorage, Storage as _};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActReason, Deed};
use agora_agentkit::state::storage::{
    AgentSeal, Erase, EraseApi, EraseCheck, EraseError, Erased, ReopenError, Said, SealError,
    SealKeys, SetAside, plaintext_hash,
};
use agora_agentkit::state::verify::{HeadRef, TrustedKeys};
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::Digest as _;

use super::look::{Kind, Looked, Place, everywhere};
use super::told::{Told, What};
use super::words::Words;
use super::{Agent, Env, Hand, Operator, VersionName, WORDS_IN_REASON, heads_of, listed};
use crate::sealed::KeyStore;
use crate::sealed::acts::{no_words, signed_by_anyone, site_or_none};
use crate::sealed::api::SealedApi;
use crate::sealed::version::Reach;

/// `sealed/erase/`: [`Pending`], the plain copies that wait to go, and what
/// the finished erases left.
const DIR: &str = "erase";
const PENDING: &str = "pending.json";

/// What no command here reaches.
pub const STAYS: &str = "What stays, out of this command's reach:
  - backups of this machine, and of Agora's store, until they expire
  - this runner's logs of prompts (logs/prompts) and its run logs
  - what the model's provider keeps of past sessions
  - other agents' states, and whatever the agent posted or sent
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
}

/// `sealed/erase/pending.json`: beside agentkit's `erasing.json`, what that
/// doesn't know of. No reason and no words.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pending {
    at: DateTime<Utc>,
    versions: Vec<HeadRef>,
    accepted: Vec<HeadRef>,
    accepted_files: Vec<String>,
    files: Vec<Plain>,
}

/// A plain copy that goes with a version.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Plain {
    /// Where it is, in the agent's directory.
    was: PathBuf,
    sha256: Sha256Hex,
    /// The version whose state it is; `None`: it has the words, and goes once
    /// every version is erased.
    of: Option<Sha256Hex>,
}

impl Plain {
    fn moved(&self, seal: &AgentSeal) -> PathBuf {
        dir(seal).join(format!("{}.copy", self.sha256))
    }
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
                anyhow::anyhow!(
                    "{} doesn't parse ({:?}). It says which plain copies of the agent's state go \
                     with an erase that isn't finished: put it back from a backup",
                    path.display(),
                    e.classify()
                )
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
        for f in &self.files {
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
    let agent = Agent::take(env, request.agent).await?;
    let id = agent.id;
    anyhow::ensure!(agent.reach != Reach::Stopped, "agent {id}: {STOPPED}");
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
        let before = settle(&agent.dir, &agent.seal, &agent.keys, &agent.trusted).await?;
        if request.versions.is_empty() {
            let Some(before) = before.filter(|b| !b.erased.is_empty()) else {
                anyhow::bail!(
                    "no erase of agent {id} is under way: name the versions to erase. Nothing was \
                     changed"
                );
            };
            return report(env, &agent, agora, before, None, words, hand).await;
        }
        let reason = reason.context("a reason is needed: the agent reads it")?;
        begin(env, &agent, agora, &request, words, reason, operator, hand).await?
    };
    pending.move_away(&agent.seal, &agent.dir)?;
    let site = site_or_none(env.api.passkey_site());
    crate::sealed::crash::point("erase:files")?;
    let done = agent
        .seal
        .finish_erase(
            &agent.keys,
            agora,
            &agent.trusted,
            signed_by_anyone(&site),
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
            settle(&agent.dir, &agent.seal, &agent.keys, &agent.trusted).await?;
            agent.rostered(env).await?;
            return Err(anyhow::Error::new(e).context(
                "the erase stopped at something on this machine. Settle that, then erase the same \
                 versions again",
            ));
        }
    };
    crate::sealed::crash::point("erase:finished")?;
    let settled = settle(&agent.dir, &agent.seal, &agent.keys, &agent.trusted)
        .await?
        .context("what was to be erased is no longer written down")?;
    crate::sealed::crash::point("erase:settled")?;
    agent.rostered(env).await?;
    report(env, &agent, agora, settled, Some(done), words, hand).await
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
    hand: &dyn Hand,
) -> anyhow::Result<Pending> {
    let id = agent.id;
    anyhow::ensure!(!words.are_in(reason.as_str()), WORDS_IN_REASON);
    agent.settled(env).await?;
    if agora.is_some() {
        // Before anybody types or touches anything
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
    let ready = agent
        .seal
        .erase_ready(agora, &agent.trusted)
        .await
        .context("nothing was changed")?;
    let line = &ready.line;
    let mut pending = Pending {
        at: Utc::now(),
        versions: Vec::new(),
        accepted: Vec::new(),
        accepted_files: Vec::new(),
        files: Vec::new(),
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
    if let Some(gone) = pending
        .versions
        .iter()
        .find(|v| tombstone_of(line, aside, &v.entry_hash).is_some())
    {
        anyhow::bail!(
            "version {} was erased before. Nothing was changed",
            gone.seq
        );
    }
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
    pending.files = copies(
        agent,
        line,
        aside,
        &hashes,
        &looked,
        &pending.accepted_files,
    )
    .await?;
    hand.say(&statement(agent, &pending, reason, &looked));
    typed(hand, &pending.versions)?;
    let deed = Deed::Erase { versions: hashes };
    let act = operator.sign(id, deed, reason).await?;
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
    pending.save(&agent.seal)?;
    crate::sealed::crash::point("erase:pending")?;
    let site = site_or_none(env.api.passkey_site());
    let prepared = {
        let lock = agent.seal.lock().await?;
        let what = Erase::By(&act);
        agent
            .seal
            .prepare_erase(&lock, &agent.keys, &ready, &pending.accepted, what, &site)
            .await
    };
    if let Err(e) = prepared {
        settle(&agent.dir, &agent.seal, &agent.keys, &agent.trusted).await?;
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
    Ok(pending)
}

/// The tombstone that stands for `version`: on the main line where that has
/// it, else on any other.
fn tombstone_of(
    line: &[SignedStateEntry],
    aside: &SetAside,
    version: &Sha256Hex,
) -> Option<SignedStateEntry> {
    let on = |line: &[SignedStateEntry]| {
        line.iter()
            .find(|e| e.entry.kind == StateEntryKind::Deleted && e.entry.target == Some(*version))
            .cloned()
    };
    if line.iter().any(|e| e.entry_hash() == *version) {
        return on(line);
    }
    aside.lines().iter().find_map(|l| on(l))
}

/// What came of the versions of a [`Pending`].
struct Settled {
    pending: Pending,
    erased: Vec<HeadRef>,
}

/// After agentkit's part, or a cut before it: do with the plain copies as
/// became of their versions, tell the agent, and forget [`Pending`]. `None`
/// if there is none. Each step can be done again.
async fn settle(
    agent_dir: &Path,
    seal: &AgentSeal,
    keys: &SealKeys,
    trusted: &TrustedKeys,
) -> anyhow::Result<Option<Settled>> {
    let Some(pending) = Pending::load(seal)? else {
        return Ok(None);
    };
    let _lock = seal.lock().await?;
    let head = seal
        .head()
        .await?
        .context("sealed/head.json is missing")?
        .head;
    // What is recorded here is enough: a tombstone is, on whatever line
    let entries = crate::sealed::check::local_entries(seal)
        .await
        .map_err(anyhow::Error::msg)?;
    let line = crate::sealed::check::main_line(&entries, &head.entry_hash)
        .unwrap_or_else(|| entries.clone());
    let aside = seal.set_aside(&line, trusted).await?;
    let tombstones: Vec<(HeadRef, SignedStateEntry)> = pending
        .versions
        .iter()
        .filter_map(|v| Some((*v, tombstone_of(&line, &aside, &v.entry_hash)?)))
        .collect();
    let erased: Vec<HeadRef> = tombstones.iter().map(|(v, _)| *v).collect();
    let is_erased = |v: &Sha256Hex| erased.iter().any(|e| e.entry_hash == *v);
    let mut files = 0;
    for f in &pending.files {
        let goes = match &f.of {
            Some(of) => is_erased(of),
            None => erased.len() == pending.versions.len(),
        };
        files += usize::from(goes);
        let (moved, was) = (f.moved(seal), agent_dir.join(&f.was));
        if goes {
            // Still in its place where it was cut before the move
            for path in [moved, was] {
                match std::fs::read(&path) {
                    Ok(bytes) if sha256(&bytes) == f.sha256 => std::fs::remove_file(&path)
                        .context("deleting a plain copy of what was erased")?,
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e).context("reading a plain copy of what was erased"),
                }
            }
        } else if std::fs::exists(&moved)? {
            anyhow::ensure!(
                !std::fs::exists(&was)?,
                "{} can't be put back: another file is there. It is in {}",
                was.display(),
                moved.display()
            );
            std::fs::rename(&moved, &was)
                .with_context(|| format!("putting {} back", was.display()))?;
        }
    }
    sync(&[&dir(seal), agent_dir])?;
    crate::sealed::crash::point("erase:files-settled")?;
    if let Some((_, tombstone)) = tombstones.first() {
        crate::sealed::history_index::remove(agent_dir)?;
        let act = seal.open_tombstone(keys, &tombstone.entry).await?;
        super::told::add(
            agent_dir,
            Told {
                at: pending.at,
                reason: act.reason().clone(),
                what: What::Erased {
                    act: act.act().reason_sha256,
                    versions: erased.clone(),
                    files,
                },
            },
        )?;
    }
    crate::sealed::crash::point("erase:told")?;
    std::fs::remove_file(dir(seal).join(PENDING))?;
    sync(&[&dir(seal)])?;
    Ok(Some(Settled { pending, erased }))
}

/// What a start does about an agent's erase, before its session.
#[derive(Debug)]
pub enum AtStart {
    /// Nothing was to do.
    Nothing,
    /// Something was: what is known of the agent's history is out of date.
    Settled,
    /// The removal of erased content stops at these records, which don't
    /// verify; the operator has to be told of each once
    /// ([`records_not_told`]). `changed`: as for [`Self::Settled`].
    Blocked {
        records: Vec<HeadRef>,
        changed: bool,
    },
    /// What was begun met an error that doesn't end by itself, and is given
    /// up: what it was, and why. Said once, for it is no longer begun.
    Dropped(String),
    /// Agora has an erase that this agent's operator didn't order, as far as
    /// can be told here: why. Nothing of it was taken over.
    NotOrdered(String),
    /// It isn't finished, and can't be now. **Its session must not run**:
    /// nothing it saved would be sealed.
    Unfinished(String),
}

/// `AgentSeal::finish_erase` without going on: what Agora took of a cut erase
/// or restore stands, the rest is dropped, and what only Agora has is taken over. With
/// `evidence` false only an erase that was begun here is looked for, which
/// asks nobody: the caller sets it where the start check found Agora ahead, or
/// content that should be gone.
pub async fn at_start(
    state_dir: &Path,
    keys: &KeyStore,
    api: &dyn SealedApi,
    id: AgentId,
    evidence: bool,
) -> AtStart {
    let agent_dir = state_dir.join(id.to_string());
    let seal = AgentSeal::new(&agent_dir, id);
    // Unreadable counts as there
    let begun = seal.is_erasing().await.unwrap_or(true);
    let pending =
        is_pending(&seal).unwrap_or(true) || super::bring_back::is_pending(&seal).unwrap_or(true);
    if !begun && !pending && !evidence {
        return AtStart::Nothing;
    }
    let what = begun_here(&seal);
    let work = async || -> anyhow::Result<(bool, Vec<HeadRef>)> {
        let _session = crate::sealed::session::agent_lock(state_dir, id)?;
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
        let before = seal.head().await?.map(|h| h.head);
        // A save that was cut comes first. The state may be another than the
        // last sealed one, which an unfinished restore is about to write
        let mut local = FsStorage::new(state_dir);
        let state = local.load_raw(id).await.ok();
        let state = state.map(|s| plaintext_hash(&s.value));
        seal.recover(state.as_ref()).await?;
        let site = site_or_none(api.passkey_site());
        let operator = signed_by_anyone(&site);
        let done = seal
            .finish_erase(&k, agora, &trusted, operator, &mut local, false)
            .await;
        let mut records = Vec::new();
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
                records = heads;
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
            Err(e) => return Err(e.into()),
        };
        let head = seal.head().await?.map(|h| h.head);
        if let Some(head) = head.filter(|_| head != before) {
            crate::sealed::roster::replace_for(state_dir, id, Some(head)).await?;
        }
        let settled = settle(&agent_dir, &seal, &k, &trusted).await?;
        let back = super::bring_back::settle(state_dir, &seal, &k).await?;
        if !done.removed.not_ordered.is_empty() {
            tracing::error!(
                event_type = "operator_memory_erase_not_ordered",
                agent_id = %id,
                versions = done.removed.not_ordered.len(),
                "erases on Agora's line with no act of the operator's that opens here: what is \
                 here of those versions stays"
            );
        }
        let changed = begun
            || head != before
            || done.removed.blobs > 0
            || done.fetched > 0
            || settled.is_some()
            || back.is_some();
        if changed {
            tracing::warn!(
                event_type = "operator_memory_erase_settled",
                agent_id = %id,
                erased = settled.as_ref().map_or(0, |s| s.erased.len()),
                not_erased = done.not_erased.len(),
                taken_over = done.taken_over,
                blobs = done.removed.blobs,
                brought_back = back.map(|b| b.from.seq),
                "an erase or a restore that was cut short was settled at the start: what Agora \
                 took stands"
            );
        }
        Ok((changed, records))
    };
    match work().await {
        Ok((changed, records)) if !records.is_empty() => AtStart::Blocked { records, changed },
        Ok((true, _)) => AtStart::Settled,
        Ok((false, _)) => AtStart::Nothing,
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
            AtStart::Nothing
        }
    }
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
         (until then, plain copies that go with an erase wait in sealed/erase/, where the agent's \
         tools don't look). Once Agora answers this agent again, look with `memory-find`, and give \
         the command again if it is still needed"
    )
}

const RECORDS_TOLD: &str = "records_told.json";

/// Of `records`, those the operator wasn't told of yet. One that can't be told
/// apart counts as not told.
pub fn records_not_told(agent_dir: &Path, records: &[HeadRef]) -> Vec<HeadRef> {
    let told = records_told(agent_dir);
    let new = records.iter().filter(|r| !told.contains(&r.entry_hash));
    new.copied().collect()
}

fn records_told_path(agent_dir: &Path) -> PathBuf {
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    sealed.join(DIR).join(RECORDS_TOLD)
}

fn records_told(agent_dir: &Path) -> Vec<Sha256Hex> {
    // Unreadable: told once more, which is the harmless side
    std::fs::read(records_told_path(agent_dir))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// The operator was told of `records`.
pub fn mark_records_told(agent_dir: &Path, records: &[HeadRef]) -> anyhow::Result<()> {
    let mut told = records_told(agent_dir);
    told.extend(records.iter().map(|r| r.entry_hash));
    crate::sealed::write_private(
        &records_told_path(agent_dir),
        &serde_json::to_vec_pretty(&told)?,
    )
    .context("writing down which records the operator was told of")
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
    let site = site_or_none(env.api.passkey_site());
    let check = agent
        .seal
        .check_erase(
            &agent.keys,
            &line,
            &agent.trusted,
            signed_by_anyone(&site),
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
    // The words themselves, in everything that opens
    let aside = agent.seal.set_aside(&line, &agent.trusted).await?;
    let looked = everywhere(env, agent, &line, &aside, words).await?;
    let still: Vec<String> = looked
        .found
        .iter()
        .map(|f| format!("the words are still in {}", f.place))
        .collect();
    for (what, why) in &looked.unread {
        report
            .besides
            .push(format!("not looked into: {what}: {why}"));
    }
    report.closed = closed;
    report.done = closed && still.is_empty();
    report.left.extend(still);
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

/// The plain files that hold a version to be erased, or the words: they go
/// too. Found while the versions still open.
async fn copies(
    agent: &Agent,
    line: &[SignedStateEntry],
    aside: &SetAside,
    versions: &[Sha256Hex],
    looked: &Looked,
    accepted: &[String],
) -> anyhow::Result<Vec<Plain>> {
    let mut paths: Vec<(PathBuf, Option<Sha256Hex>)> = Vec::new();
    let mut unread: Vec<(PathBuf, String)> = Vec::new();
    for v in versions {
        // One that doesn't open can't be compared; the words still find it
        let Ok(opened) = agent.seal.open_anywhere(&agent.keys, line, aside, v).await else {
            continue;
        };
        let (dir, state) = (agent.dir.clone(), opened.state);
        let found = tokio::task::spawn_blocking(move || crate::sealed::copies::of(&dir, &state))
            .await
            .context("looking for copies failed")??;
        paths.extend(found.holding.into_iter().map(|p| (p, Some(*v))));
        unread.extend(found.unread.into_iter().map(|u| (u.path, u.error)));
    }
    paths.extend(looked.found.iter().filter_map(|f| match &f.place {
        Place::File(path, Kind::Copy | Kind::OldNotice) => Some((agent.dir.join(path), None)),
        _ => None,
    }));
    // By its state where it has one of those: that says more than the words
    let mut seen = std::collections::HashSet::new();
    paths.retain(|(p, _)| seen.insert(p.clone()));
    paths.sort_by(|a, b| a.0.cmp(&b.0));
    unread.sort();
    unread.dedup();
    let name = |p: &Path| {
        p.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    unread.retain(|(p, _)| !seen.contains(p) && !accepted.contains(&name(p)));
    if let Some((path, error)) = unread.first() {
        anyhow::bail!(
            "{} copy(ies) of a state beside agent {}'s history can't be read, so whether one holds \
             what is to go isn't known, the first {} ({error}). Look at it yourself, and then \
             remove it or name it with `--go-on-without {}`. Nothing was changed",
            unread.len(),
            agent.id,
            path.display(),
            name(path)
        );
    }
    let mut out = Vec::new();
    for (path, of) in paths {
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        out.push(Plain {
            was: path.strip_prefix(&agent.dir).unwrap_or(&path).to_path_buf(),
            sha256: sha256(&bytes),
            of,
        });
    }
    Ok(out)
}

fn sha256(bytes: &[u8]) -> Sha256Hex {
    let hash: [u8; 32] = sha2::Sha256::digest(bytes).into();
    Sha256Hex::from(hash)
}

/// What will go and what will stay, before anybody signs.
fn statement(agent: &Agent, pending: &Pending, reason: &ActReason, looked: &Looked) -> String {
    let n = pending.versions.len();
    let mut out = format!(
        "This erases {n} version(s) of agent {}'s saved history, for good:\n",
        agent.id
    );
    let with = looked.heads();
    for v in &pending.versions {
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
    out.push_str(
        "In each one's place its history will say that you erased it, when, and why. The rest of \
         its history stays, and says what it said.\n",
    );
    if !pending.files.is_empty() {
        out.push_str("Deleted with them, because they hold the same text:\n");
        for f in &pending.files {
            out.push_str(&format!("  {}\n", f.was.display()));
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
        for l in &self.left {
            out.push_str(&format!("  LEFT: {l}\n"));
        }
        for b in &self.besides {
            out.push_str(&format!("  BESIDES: {b}\n"));
        }
        out.push_str(STAYS);
        if !settled.erased.is_empty() {
            out.push_str("The agent is told at its next session.");
        }
        out
    }
}
