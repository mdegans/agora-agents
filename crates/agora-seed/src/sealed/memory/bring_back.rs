//! `agora-seed memory-restore`: make an earlier version of an agent's state
//! its newest again, as a new version with the operator's reason in it.
//! Nothing is removed: the versions since stay, and open.
//!
//! No intent file: the signed act is in the save that was prepared, and a run
//! cut after the state was written is finished as a save cut short is
//! (`AgentSeal::recover_locked`), by this command or by the runner's start.

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::FsStorage;
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActReason, Deed};
use agora_agentkit::state::outbox::Drained;
use agora_agentkit::state::storage::Said;
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;
use chrono::{DateTime, Utc};

use super::told::{Told, What};
use super::{Agent, Env, Hand, Operator, VersionName, listed};
use crate::sealed::text::DATE;
use crate::sealed::version::Reach;

pub struct Restored {
    /// The new version.
    pub head: HeadRef,
    pub from: HeadRef,
    /// It still waits to be sent, and why.
    pub waits: Option<String>,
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
    agent.settled(env).await?;
    let lock = agent.seal.lock().await?;
    agent.saved(env, &lock).await?;
    let mut line = agent.line(env).await?;
    let versions = Versions::of(&line);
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
    } else {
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
        if agent.reach == Reach::Uploads {
            let takes = env.api.takes_acts(id, &agent.signing).await.map_err(|e| {
                anyhow::anyhow!(
                    "Agora couldn't be asked whether it takes versions brought back, so nothing \
                     was changed: {e}"
                )
            })?;
            anyhow::ensure!(
                takes,
                "Agora doesn't take versions brought back yet (its operator has \
                 `AGORA_STATE_ERASURES` off), and everything the agent saves after one would \
                 wait. Nothing was written"
            );
        }
        hand.say(&statement(id, &line, &from, &newest, reason));
        let phrase = phrase(&from);
        hand.say(&format!("Type `{phrase}` to go on, anything else to stop:"));
        anyhow::ensure!(hand.types(&phrase)?, "not confirmed. Nothing was changed");
        let deed = Deed::BringBack {
            version: from.entry_hash,
            after: last.entry_hash(),
        };
        let act = operator.sign(id, deed, reason).await?;
        if agent.reach == Reach::Uploads {
            let agora = env
                .api
                .erases(id, &agent.signing)
                .map_err(anyhow::Error::msg)?;
            // An Agora that can't be asked about a restore beforehand says no
            // when it is sent, if it does: the version then waits, and what
            // follows it
            if let Ok(Said::No(why)) = agora.ask(act.signed()).await {
                anyhow::bail!(
                    "Agora wouldn't take it: {}. Nothing was changed",
                    crate::sealed::acts::no_words(why)
                );
            }
        }
        let site = crate::sealed::acts::site_or_none(env.api.passkey_site());
        let (prepared, state) = agent
            .seal
            .prepare_brought_back(&lock, &agent.keys, &line, &act, &site)
            .await
            .context("opening the earlier version: nothing was changed")?;
        crate::sealed::crash::point("bring-back:prepared")?;
        // Archives the state here first
        FsStorage::new(env.state_dir)
            .save_sealed_raw(id, state.clone())
            .await
            .context("writing the earlier state")?;
        crate::sealed::crash::point("bring-back:state")?;
        let head = agent.seal.commit(&lock, &prepared).await?;
        line.push(prepared.item.entry.clone());
        crate::sealed::enroll::record_sizes(&agent.dir, head, Utc::now(), &state);
        crate::sealed::crash::point("bring-back:committed")?;
    }
    // What stands on the line now, by this run or one cut before it said so
    let done = line.last().context("the history is empty")?;
    let act = agent
        .seal
        .open_version(&agent.keys, &line, &done.entry_hash())
        .await?
        .brought_back
        .and_then(Result::ok)
        .context("the version brought back holds no act of its operator's")?;
    super::told::add(
        &agent.dir,
        Told {
            at: DateTime::from_timestamp_micros(done.entry.created_at).unwrap_or_else(Utc::now),
            reason: act.reason().clone(),
            what: What::BroughtBack {
                act: act.act().reason_sha256,
                version: from,
                saved: saved(&line, &from),
                until: done.entry.seq - 1,
            },
        },
    )?;
    crate::sealed::crash::point("bring-back:told")?;
    agent.rostered(env).await?;
    let head = HeadRef {
        entry_hash: done.entry_hash(),
        seq: done.entry.seq,
    };
    drop(lock);
    crate::sealed::crash::point("bring-back:rostered")?;
    let waits = match agent.reach {
        Reach::Uploads => match agent.send(env).await {
            Ok(Drained::Ran(r)) if r.waiting == 0 => None,
            Ok(Drained::Ran(r)) if let Some((_, why)) = r.waits => {
                Some(crate::sealed::acts::no_words(why))
            }
            Ok(other) => Some(format!("{other:?}")),
            Err(e) => Some(e),
        },
        _ => None,
    };
    tracing::warn!(
        event_type = "operator_memory_restore",
        agent_id = %id,
        from = from.seq,
        seq = head.seq,
        sent = waits.is_none(),
        "an operator brought back an earlier version of an agent's state"
    );
    Ok(Restored { head, from, waits })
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
