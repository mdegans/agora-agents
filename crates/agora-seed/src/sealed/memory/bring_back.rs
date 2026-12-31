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
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::{FsStorage, Storage as _};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActReason, Deed, SealedStateAct};
use agora_agentkit::state::storage::{
    AgentSeal, EraseApi, EraseError, OpenError, Said, plaintext_hash,
};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::told::{Told, What};
use super::{Agent, Env, Hand, Here, Note, Operator, VersionName, listed};
use crate::sealed::acts::{By, KEY_NOT_LISTED, KEYS_NEEDED, Signers, no_words};
use crate::sealed::text::DATE;
use crate::sealed::version::Reach;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restored {
    /// The new version.
    pub head: HeadRef,
    pub from: HeadRef,
    /// The agent runs on another state, saved since: that one was kept.
    pub another: bool,
}

impl Restored {
    /// For the operator, where no command of theirs brought it back.
    pub fn said(&self) -> String {
        format!(
            "Bringing back version {}, which was cut short, is finished: it is version {} now.{}",
            listed(&[self.from]),
            self.head.seq,
            match self.another {
                false => "",
                true => {
                    " But the agent runs on another state, saved since, and that one was kept: to \
                     have it run on that version, run `memory-restore` again"
                }
            }
        )
    }
}

const PENDING: &str = "bring-back.json";

/// `sealed/erase/bring-back.json`: which version, so that whoever finishes it
/// can tell the agent. No reason: that is in the sealed act.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pending {
    at: DateTime<Utc>,
    from: HeadRef,
    /// The last entry before it.
    after: Sha256Hex,
}

fn path(seal: &AgentSeal) -> std::path::PathBuf {
    super::erase::dir(seal).join(PENDING)
}

/// Whether a restore the operator began waits to be finished or settled.
pub fn is_pending(seal: &AgentSeal) -> std::io::Result<bool> {
    std::fs::exists(path(seal))
}

/// Which version is being brought back.
pub(super) fn begun(seal: &AgentSeal) -> Option<String> {
    let pending = Pending::load(seal).ok().flatten()?;
    Some(listed(&[pending.from]))
}

impl Pending {
    fn load(seal: &AgentSeal) -> anyhow::Result<Option<Self>> {
        let path = path(seal);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                anyhow::anyhow!("{} doesn't parse ({:?})", path.display(), e.classify())
            })?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    fn save(&self, seal: &AgentSeal) -> anyhow::Result<()> {
        crate::sealed::write_private(&path(seal), &serde_json::to_vec_pretty(self)?)
            .context("writing down the restore before it is begun")
    }

    fn forget(seal: &AgentSeal) -> anyhow::Result<()> {
        std::fs::remove_file(path(seal))?;
        super::erase::sync(&[&super::erase::dir(seal)])
    }
}

/// A damaged [`Pending`] is set aside and written again from the entry it was
/// about: prepared still, or the newest of the history whose act the agent
/// wasn't told. What the operator is to know.
pub(super) async fn mend(
    h: &Here<'_>,
    prepared: &[SignedStateEntry],
) -> anyhow::Result<Option<String>> {
    if !is_pending(h.seal)? || Pending::load(h.seal).is_ok() {
        return Ok(None);
    }
    let line = h.line().await?;
    let told = super::told::acts(h.agent_dir)?;
    let is_back = |e: &&SignedStateEntry| {
        e.entry.kind == StateEntryKind::Snapshot && e.entry.target.is_some()
    };
    let mut entry = prepared.iter().find(is_back);
    if entry.is_none()
        && let Some(back) = line.iter().rfind(is_back)
        && let Ok(act) = act_of(h, &line, back).await
        && !told.contains(&act.act().reason_sha256)
    {
        entry = Some(back);
    }
    let from = entry.and_then(|e| {
        let of = line
            .iter()
            .find(|v| Some(v.entry_hash()) == e.entry.target)?;
        Some((e, head_of(of)))
    });
    let name = super::set_aside(&path(h.seal))?;
    if let Some((e, from)) = from
        && let Some(after) = e.entry.prev_hash
    {
        let at = DateTime::from_timestamp_micros(e.entry.created_at).unwrap_or_else(Utc::now);
        Pending { at, from, after }.save(h.seal)?;
    }
    Ok(Some(format!(
        "What was written down of a restore of agent {} couldn't be read. It is kept as {} in \
         sealed/erase/, and the history says what became of it.",
        h.id, name
    )))
}

fn head_of(e: &SignedStateEntry) -> HeadRef {
    HeadRef {
        entry_hash: e.entry_hash(),
        seq: e.entry.seq,
    }
}

/// The operator's act in `back`, its content fetched from Agora where it isn't
/// here any more. `Err`: why it can't be had.
async fn act_of(
    h: &Here<'_>,
    line: &[SignedStateEntry],
    back: &SignedStateEntry,
) -> Result<SealedStateAct, String> {
    // Its own content, and what that is a difference against
    for _ in 0..3 {
        let opened = h.seal.open_version(h.k, line, &back.entry_hash()).await;
        let missing = match opened {
            Ok(opened) => {
                return match opened.brought_back {
                    Some(Ok(act)) => Ok(act),
                    Some(Err(e)) => Err(e.to_string()),
                    None => Err("it holds no act".into()),
                };
            }
            Err(OpenError::NotHere(missing)) => missing,
            Err(OpenError::Json(e)) => {
                return Err(format!("it doesn't parse ({:?})", e.classify()));
            }
            Err(e) => return Err(e.to_string()),
        };
        let blob = line
            .iter()
            .find(|e| e.entry_hash() == missing.entry_hash)
            .and_then(|e| e.entry.blob.as_ref())
            .ok_or("it has no content")?;
        let bytes = h
            .api
            .blob(h.id, &h.k.signing, &blob.sha256)
            .await
            .map_err(|e| format!("its content isn't here, and Agora didn't give it: {e}"))?;
        let lock = h.seal.lock().await.map_err(|e| e.to_string())?;
        h.seal
            .put_back_blob(&lock, line, &bytes)
            .await
            .map_err(|e| e.to_string())?;
    }
    Err("its content isn't here".into())
}

/// After agentkit's part, or a cut before it: tell the agent if the version is
/// in its history again, and forget [`Pending`]. `None` if it isn't, or there
/// was none. Each step can be done again. **It never stands in the way for
/// good**: where the operator's act can't be had, the operator is told, once,
/// and [`Pending`] is kept under another name.
pub(super) async fn settle(
    h: &Here<'_>,
    notes: &mut Vec<Note>,
) -> anyhow::Result<Option<Restored>> {
    let Some(pending) = Pending::load(h.seal)? else {
        return Ok(None);
    };
    let head = h
        .seal
        .head()
        .await?
        .context("sealed/head.json is missing")?;
    let line = h.line().await?;
    let back = line.iter().find(|e| {
        e.entry.kind == StateEntryKind::Snapshot
            && e.entry.target == Some(pending.from.entry_hash)
            && e.entry.prev_hash == Some(pending.after)
    });
    let Some(back) = back else {
        Pending::forget(h.seal)?;
        return Ok(None);
    };
    let state = FsStorage::new(h.state_dir)
        .load_raw(h.id)
        .await
        .context("the agent's state won't load")?
        .value;
    // The version its state is of is this one, and nothing was saved since
    let newest = Versions::of(&line).newest().map(|v| v.head.entry_hash);
    let another =
        newest != Some(back.entry_hash()) || head.plaintext_sha256 != Some(plaintext_hash(&state));
    let restored = Restored {
        head: head_of(back),
        from: pending.from,
        another,
    };
    if !another {
        crate::sealed::enroll::record_sizes(h.agent_dir, restored.head, pending.at, &state);
    }
    let act = match act_of(h, &line, back).await {
        Ok(act) => act,
        Err(why) => {
            let name = super::set_aside(&path(h.seal))?;
            notes.push(
                format!(
                    "Version {} was brought back as version {}, and the agent can't be told why: \
                     {why}. The `memory` tool shows it that it was. Tell it yourself \
                     (`memory-ask`, or a message). What was written down of it is kept as \
                     sealed/erase/{name}",
                    listed(&[restored.from]),
                    restored.head.seq
                )
                .into(),
            );
            return Ok(Some(restored));
        }
    };
    // Its state is that version's whoever signed, so it is told in any case
    let by = Signers::of(h.api)
        .accept(act.signed())
        .unwrap_or_else(|_| By::Unchecked {
            why: KEY_NOT_LISTED.into(),
        });
    super::told::add(
        h.agent_dir,
        Told {
            at: DateTime::from_timestamp_micros(back.entry.created_at).unwrap_or(pending.at),
            reason: act.reason().clone(),
            by,
            what: What::BroughtBack {
                act: act.act().reason_sha256,
                version: pending.from,
                saved: saved(&line, &pending.from),
                now: back.entry.seq,
                another,
            },
        },
    )?;
    crate::sealed::crash::point("bring-back:told")?;
    Pending::forget(h.seal)?;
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
    let signers = Signers::of(env.api);
    if !signers.are_known() {
        hand.say(crate::sealed::acts::KEYS_NOT_LISTED);
    }
    agent.mended(env, hand).await?;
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
        let mut notes = Vec::new();
        if let Some(erased) = super::erase::settle_before(&agent.here(env)).await? {
            notes.extend(erased);
        }
        let before = settle(&agent.here(env), &mut notes).await?;
        agent.tell(&notes, hand)?;
        if let Some(done) = before.filter(|b| version.among(&[b.from]).is_ok()) {
            agent.rostered(env).await?;
            return Ok(done);
        }
        if let Some(done) = begin(
            env, &agent, agora, version, reason, operator, &signers, hand,
        )
        .await?
        {
            return Ok(done);
        }
    }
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
        .await
        .map_err(|e| super::unfinished(e, super::RESTORE))?;
    crate::sealed::crash::point("bring-back:finished")?;
    // The line says it, whichever run finished
    let mut notes = Vec::new();
    let settled = settle(&agent.here(env), &mut notes).await?;
    agent.tell(&notes, hand)?;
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
#[allow(clippy::too_many_arguments)]
async fn begin(
    env: &Env<'_>,
    agent: &Agent,
    agora: Option<&dyn EraseApi>,
    version: &VersionName,
    reason: &ActReason,
    operator: &Operator<'_>,
    signers: &Signers,
    hand: &dyn Hand,
) -> anyhow::Result<Option<Restored>> {
    let id = agent.id;
    anyhow::ensure!(agora.is_some() || signers.are_known(), KEYS_NEEDED);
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
        return Ok(Some(Restored {
            head: newest,
            from,
            another: false,
        }));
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
    let act = operator.sign(id, deed, reason, signers).await?;
    let pending = Pending {
        at: Utc::now(),
        from,
        after: after.entry_hash,
    };
    pending.save(&agent.seal)?;
    crate::sealed::crash::point("bring-back:pending")?;
    let prepared = {
        let lock = agent.seal.lock().await?;
        agent
            .seal
            .prepare_brought_back(
                &lock,
                &agent.keys,
                &ready,
                &act,
                signers.site(),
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
