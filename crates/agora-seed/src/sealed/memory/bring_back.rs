//! `agora-seed memory-restore`: make an earlier version of an agent's state
//! its newest again, as a new version with the operator's reason in it.
//! Nothing is removed: the versions since stay, and open.
//!
//! The same order as an erase ([`super::erase`]): [`Pending`] is written, then
//! `AgentSeal::prepare_brought_back` seals the new version into
//! `sealed/erasing.json`, and `AgentSeal::finish_erase` has Agora take it,
//! records it here, and writes the agent's state. **Cut short,** this command
//! goes on with the same act; the runner's start only finishes what Agora
//! took, and drops the rest ([`super::erase::at_start`]). Either way the agent
//! is told ([`settle`]).

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::{FsStorage, Storage as _};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActReason, Deed};
use agora_agentkit::state::storage::{
    AgentSeal, EraseApi, EraseError, Said, SealKeys, plaintext_hash,
};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::told::{Told, What};
use super::{Agent, Env, Hand, Operator, VersionName, listed};
use crate::sealed::acts::no_words;
use crate::sealed::text::DATE;
use crate::sealed::version::Reach;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restored {
    /// The new version.
    pub head: HeadRef,
    pub from: HeadRef,
}

const PENDING: &str = "bring-back.json";

/// `sealed/erase/bring-back.json`: which version, so that whoever finishes it
/// can tell the agent. No reason: that is in the sealed act.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pending {
    at: DateTime<Utc>,
    from: HeadRef,
    /// The last entry before it.
    after: HeadRef,
}

fn path(seal: &AgentSeal) -> std::path::PathBuf {
    super::erase::dir(seal).join(PENDING)
}

/// Which version is being brought back.
pub(super) fn begun(seal: &AgentSeal) -> Option<String> {
    let pending = Pending::load(seal).ok().flatten()?;
    Some(listed(&[pending.from]))
}

/// Whether a restore the operator began waits to be finished or settled.
pub fn is_pending(seal: &AgentSeal) -> std::io::Result<bool> {
    std::fs::exists(path(seal))
}

impl Pending {
    fn load(seal: &AgentSeal) -> anyhow::Result<Option<Self>> {
        let path = path(seal);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                anyhow::anyhow!(
                    "{} doesn't parse ({:?}). It says which version of the agent's was being \
                     brought back: put it back from a backup",
                    path.display(),
                    e.classify()
                )
            })?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    fn forget(seal: &AgentSeal) -> anyhow::Result<()> {
        std::fs::remove_file(path(seal))?;
        super::erase::sync(&[&super::erase::dir(seal)])
    }
}

/// After agentkit's part, or a cut before it: tell the agent if the version is
/// back, and forget [`Pending`]. `None` if it isn't, or there was none. Each
/// step can be done again.
pub(super) async fn settle(
    state_dir: &std::path::Path,
    seal: &AgentSeal,
    keys: &SealKeys,
) -> anyhow::Result<Option<Restored>> {
    let Some(pending) = Pending::load(seal)? else {
        return Ok(None);
    };
    let (id, agent_dir) = (seal.agent_id(), state_dir.join(seal.agent_id().to_string()));
    let head = seal.head().await?.context("sealed/head.json is missing")?;
    let entries = crate::sealed::check::local_entries(seal)
        .await
        .map_err(anyhow::Error::msg)?;
    let line = crate::sealed::check::main_line(&entries, &head.head.entry_hash)
        .unwrap_or_else(|| entries.clone());
    let back = line.iter().find(|e| {
        e.entry.kind == StateEntryKind::Snapshot
            && e.entry.target == Some(pending.from.entry_hash)
            && e.entry.prev_hash == Some(pending.after.entry_hash)
    });
    let Some(back) = back else {
        Pending::forget(seal)?;
        return Ok(None);
    };
    let state = FsStorage::new(state_dir)
        .load_raw(id)
        .await
        .context("the agent's state won't load")?
        .value;
    if head.plaintext_sha256 != Some(plaintext_hash(&state)) {
        // Told once it is that version's: a start says what is wrong
        anyhow::bail!(
            "version {} is in the history again, and the agent's state isn't that one's: another \
             was written meanwhile. `sealed-restore` makes it the last sealed version's",
            pending.from.seq
        );
    }
    let opened = seal
        .open_version(keys, &line, &back.entry_hash())
        .await
        .context("opening the version brought back")?;
    let act = opened
        .brought_back
        .and_then(Result::ok)
        .context("the version brought back holds no act of its operator's")?;
    let restored = Restored {
        head: HeadRef {
            entry_hash: back.entry_hash(),
            seq: back.entry.seq,
        },
        from: pending.from,
    };
    crate::sealed::enroll::record_sizes(&agent_dir, restored.head, pending.at, &opened.state);
    super::told::add(
        &agent_dir,
        Told {
            at: DateTime::from_timestamp_micros(back.entry.created_at).unwrap_or(pending.at),
            reason: act.reason().clone(),
            what: What::BroughtBack {
                act: act.act().reason_sha256,
                version: pending.from,
                saved: saved(&line, &pending.from),
                until: back.entry.seq - 1,
            },
        },
    )?;
    crate::sealed::crash::point("bring-back:told")?;
    Pending::forget(seal)?;
    Ok(Some(restored))
}

pub(super) fn phrase(version: &HeadRef) -> String {
    format!("restore {}", version.seq)
}

pub async fn run(
    env: &Env<'_>,
    id: AgentId,
    version: &VersionName,
    reason: &ActReason,
    operator: &Operator<'_>,
    hand: &dyn Hand,
) -> anyhow::Result<Restored> {
    let agent = Agent::take(env, id).await?;
    anyhow::ensure!(
        agent.reach != Reach::Stopped,
        "agent {id}'s uploads are stopped, and Agora still holds part of its history. What such a \
         restore does once uploads are on again isn't decided yet. Nothing was changed"
    );
    let erases = agent.erases(env)?;
    let agora = erases.as_ref().map(|a| &**a as &dyn EraseApi);
    if let Some(command) = super::under_way(&agent.seal).await? {
        anyhow::ensure!(
            command == super::RESTORE,
            "agent {id} has something else of its operator's that isn't finished: finish it \
             (`{command}`) first. Nothing was changed"
        );
        let pending = Pending::load(&agent.seal)?.context("what was begun isn't written down")?;
        version.among(&[pending.from]).map_err(|_| {
            anyhow::anyhow!(
                "version {} is being brought back, and that isn't finished. Finish it first: run \
                 this with that version",
                pending.from.seq
            )
        })?;
        hand.say(&format!(
            "Going on with bringing back version {}, begun on {}, with the reason it was signed \
             for.",
            pending.from.seq,
            pending.at.format("%Y-%m-%d %H:%M UTC")
        ));
        agent.recovered(env).await?;
    } else {
        // Cut before it was sealed, or after it was finished
        agent.agora_says(env, agora).await?;
        let before = settle(env.state_dir, &agent.seal, &agent.keys).await?;
        if let Some(done) = before.filter(|b| version.among(&[b.from]).is_ok()) {
            agent.rostered(env).await?;
            return Ok(done);
        }
        if let Some(done) = begin(env, &agent, agora, version, reason, operator, hand).await? {
            return Ok(done);
        }
    }
    let site = crate::sealed::acts::site_or_none(env.api.passkey_site());
    let done = agent
        .seal
        .finish_erase(
            &agent.keys,
            agora,
            &agent.trusted,
            crate::sealed::acts::signed_by_anyone(&site),
            &mut FsStorage::new(env.state_dir),
            true,
        )
        .await
        .map_err(|e| super::unfinished(e, super::RESTORE))?;
    crate::sealed::crash::point("bring-back:finished")?;
    // The line says it, whichever run finished
    let settled = settle(env.state_dir, &agent.seal, &agent.keys).await?;
    let Some(restored) = settled else {
        match done.said {
            Some(Said::No(why)) => anyhow::bail!(
                "Agora wouldn't take it: {}. Nothing was changed",
                no_words(why)
            ),
            _ => anyhow::bail!(
                "the version wasn't brought back: the agent's history on Agora went on \
                 meanwhile. Nothing was changed"
            ),
        }
    };
    agent.rostered(env).await?;
    crate::sealed::crash::point("bring-back:rostered")?;
    tracing::warn!(
        event_type = "operator_memory_restore",
        agent_id = %id,
        from = restored.from.seq,
        seq = restored.head.seq,
        "an operator brought back an earlier version of an agent's state"
    );
    Ok(restored)
}

/// Everything up to the first change: send, look, say, have it typed and
/// signed; then seal it. `Some`: it is the newest already, and nothing was
/// done.
async fn begin(
    env: &Env<'_>,
    agent: &Agent,
    agora: Option<&dyn EraseApi>,
    version: &VersionName,
    reason: &ActReason,
    operator: &Operator<'_>,
    hand: &dyn Hand,
) -> anyhow::Result<Option<Restored>> {
    let id = agent.id;
    agent.settled(env).await?;
    if agora.is_some() {
        let takes = env.api.takes_acts(id, &agent.signing).await.map_err(|e| {
            anyhow::anyhow!(
                "Agora couldn't be asked whether it takes versions brought back, so nothing was \
                 changed: {e}"
            )
        })?;
        anyhow::ensure!(
            takes,
            "Agora doesn't take versions brought back yet (its operator has \
             `AGORA_STATE_ERASURES` off), so nothing was written here either. Try again once it \
             does"
        );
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
    let versions = Versions::of(line);
    let all: Vec<HeadRef> = versions
        .iter()
        .filter(|v| v.kind == StateEntryKind::Snapshot)
        .map(|v| v.head)
        .collect();
    let from = version
        .among(&all)
        .context("only a version of the main line can be brought back")?;
    let newest = versions
        .newest()
        .context("the history holds no version")?
        .head;
    let last = line.last().context("the history is empty")?;
    if last.entry.kind == StateEntryKind::Snapshot && last.entry.target == Some(from.entry_hash) {
        hand.say(&format!(
            "Version {} is the newest already, brought back as version {}.",
            from.seq, newest.seq
        ));
        return Ok(Some(Restored { head: newest, from }));
    }
    anyhow::ensure!(
        from != newest,
        "version {} is the state the agent has now. Nothing was changed",
        from.seq
    );
    anyhow::ensure!(
        !versions.is_erased(&from.entry_hash),
        "version {} was erased: there is nothing to go back to. Nothing was changed",
        from.seq
    );
    if agora.is_some() {
        let lock = agent.seal.lock().await?;
        crate::sealed::acts::bring_here(
            &agent.seal,
            &lock,
            &agent.keys,
            env.api,
            line,
            &ready.aside,
        )
        .await?;
    }
    hand.say(&statement(id, line, &from, &newest, reason));
    let phrase = phrase(&from);
    hand.say(&format!("Type `{phrase}` to go on, anything else to stop:"));
    anyhow::ensure!(hand.types(&phrase)?, "not confirmed. Nothing was changed");
    let after = HeadRef {
        entry_hash: last.entry_hash(),
        seq: last.entry.seq,
    };
    let deed = Deed::BringBack {
        version: from.entry_hash,
        after: after.entry_hash,
    };
    let act = operator.sign(id, deed, reason).await?;
    let pending = Pending {
        at: Utc::now(),
        from,
        after,
    };
    crate::sealed::write_private(&path(&agent.seal), &serde_json::to_vec_pretty(&pending)?)
        .context("writing down the restore before it is begun")?;
    crate::sealed::crash::point("bring-back:pending")?;
    let site = crate::sealed::acts::site_or_none(env.api.passkey_site());
    let prepared = {
        let lock = agent.seal.lock().await?;
        agent
            .seal
            .prepare_brought_back(
                &lock,
                &agent.keys,
                &ready,
                &act,
                &site,
                &FsStorage::new(env.state_dir),
            )
            .await
    };
    if let Err(e) = prepared {
        Pending::forget(&agent.seal)?;
        let what = match &e {
            EraseError::NotSaved => super::NOT_SAVED,
            _ => "opening the earlier version: nothing was changed",
        };
        return Err(anyhow::Error::new(e).context(what));
    }
    crate::sealed::crash::point("bring-back:prepared")?;
    Ok(None)
}

fn saved(line: &[SignedStateEntry], version: &HeadRef) -> Option<DateTime<Utc>> {
    let entry = line.iter().find(|e| e.entry_hash() == version.entry_hash)?;
    DateTime::from_timestamp_micros(entry.entry.state_at)
}

fn statement(
    id: AgentId,
    line: &[SignedStateEntry],
    from: &HeadRef,
    newest: &HeadRef,
    reason: &ActReason,
) -> String {
    format!(
        "This makes agent {id}'s state what it was in version {}{}, all of it: its memory, its \
         soul and what else a version holds. It is saved as a new version after {}, with your \
         reason in it.\nNothing is removed. The versions since stay in its history, and the agent \
         can read them.\nThe agent reads this reason, with the day, at its next session:\n  {}",
        listed(std::slice::from_ref(from)),
        saved(line, from)
            .map(|d| format!(", saved {}", d.format(DATE)))
            .unwrap_or_default(),
        newest.seq,
        super::for_terminal(&reason.shown().replace('\n', " "))
    )
}
