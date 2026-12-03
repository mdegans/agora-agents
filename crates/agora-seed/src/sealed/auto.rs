//! The runner acts on an agent's yes on its own (Steward, 2026-11-15,
//! confirmed 2026-12-03; agora `memory/project_local_chain_for_all.md`,
//! "Consent changes go through the operator, both ways"): the operator's
//! consent to uploading is the offer itself (the `[sealed_state]` config for
//! a first answer, the re-opened question for a later one), so at the end
//! of a session the runner starts the agent's uploads with the same
//! [`Enroller::opt_in`] the operator's `sealed-enroll --opt-in` runs, and
//! the next drain uploads.
//!
//! **When.** At the end of every session that completed and saved
//! (agentkit's `on_saved`, after the session's own notices are set aside),
//! the agent is offered to this process's [`OptInQueue`] if
//! [`awaits_opt_in`] says its uploads may start: a yes in force, no
//! re-offer waiting, not uploading, not stopped. So the session that
//! recorded a yes starts it, and an agent whose yes is in force but not
//! acted on (an opt-in that failed, a crash between the answer and the
//! opt-in, a session that ended failed) is picked up at the end of its next
//! session: no manual run, and at most one attempt a session.
//!
//! **Who.** The drainer, which serializes it with the drains
//! (`sealed::drain`): it takes the queue at its next pass, and opts in only
//! an agent whose session lock this process holds (the one whose session
//! just ended), through [`Enroller::opt_in_holding`] with that lock: the
//! same steps and refusals as the operator's command, under the upload
//! guard's hold, with no runner stop. Another runner can't act on the agent
//! meanwhile (it can't take the lock), and `sealed-enroll` can't run beside
//! a runner at all. Then it drains the agent at once.
//!
//! **On anything else** (a refusal, a skip, an error) the agent is left as
//! it is, the session's outcome and its saved state are what they were, and
//! the operator is alerted ([`AlertKind::SealedStateAutoOptInFailed`],
//! batched and rate-limited per agent like every alert), with the
//! fallback: `sealed-enroll --opt-in --agent <id> --yes`, with the runner
//! stopped. The runner tries again at the end of the agent's next session,
//! never more often: sessions are hours to days apart, and every failure
//! is told.
//!
//! **What it never does**: start an upload on anything but a yes in force
//! (no answer, a `decline`, an answer given with no question open, a yes
//! with a re-offer waiting, a stopped agent: [`awaits_opt_in`], checked
//! again by `opt_in` under its locks), chain an agent (`sealed-enroll`'s,
//! with the runner stopped), or act on a `decline` from an agent already
//! uploading: that stays the operator's (`sealed-stop --note`), who is
//! alerted when the agent answers (`consent::agent::answers`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use agora_agentkit::ids::AgentId;

use super::KeyStore;
use super::api::{SealedApi, UploadGate, UploadGuard};
use super::enroll::{Enroller, OptedIn, Skip, awaits_opt_in};
use super::notice::OptInBy;
use super::session::SessionLock;
use crate::alerts::{Alert, AlertKind, Alerter};

/// The agents whose sessions ended in this process with their uploads
/// waiting to start ([`awaits_opt_in`]): filled at each session's end,
/// taken by the drainer.
#[derive(Debug, Default)]
pub struct OptInQueue {
    pending: Mutex<BTreeSet<AgentId>>,
    wake: tokio::sync::Notify,
}

impl OptInQueue {
    /// At the end of `id`'s session (its state saved): queued if its
    /// uploads may start now ([`awaits_opt_in`]), and the drainer woken.
    /// `true` if queued.
    pub fn offer(&self, state_dir: &Path, keys: &KeyStore, id: AgentId) -> bool {
        if !awaits_opt_in(state_dir, keys, id) {
            return false;
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id);
        tracing::info!(
            event_type = "sealed_auto_opt_in_queued",
            agent_id = %id,
            "the agent's yes is in force and its uploads haven't started: the runner starts them now"
        );
        self.wake.notify_one();
        true
    }

    /// Everything queued, emptied.
    pub fn take(&self) -> BTreeSet<AgentId> {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Something was queued since the last wake.
    pub async fn notified(&self) {
        self.wake.notified().await
    }
}

/// The opt-in, as the runner makes it: [`Enroller::opt_in_holding`] behind
/// the process's one guarded client. A trait so the drainer needn't name
/// the client's type (tests use the fake).
// async-trait marks its generated methods `#[must_use]`; clippy
// (`double_must_use`) objects when the method's return is already must_use.
#[allow(clippy::double_must_use)]
#[async_trait::async_trait]
pub trait OptInStep: Send + Sync {
    async fn opt_in(&self, id: AgentId, session: &SessionLock) -> Result<OptedIn, Skip>;
}

/// [`OptInStep`] over an [`Enroller`] and the run's guarded client.
pub struct Step<A, E> {
    pub enroller: Enroller,
    pub guard: Arc<UploadGuard<A, E>>,
}

#[async_trait::async_trait]
impl<A, E> OptInStep for Step<A, E>
where
    A: SealedApi,
    E: UploadGate,
{
    async fn opt_in(&self, id: AgentId, session: &SessionLock) -> Result<OptedIn, Skip> {
        self.enroller
            .opt_in_holding(&self.guard, id, session, OptInBy::Runner)
            .await
    }
}

/// What the drainer needs to act on the queue.
pub struct AutoOptIn {
    pub step: Arc<dyn OptInStep>,
    pub queue: Arc<OptInQueue>,
    pub state_dir: PathBuf,
    pub keys: KeyStore,
}

/// What one attempt came to.
#[derive(Debug)]
pub enum Attempt {
    /// Its uploads may not start now ([`awaits_opt_in`], read again):
    /// nothing done, nothing alerted (a `decline`, no answer, a re-offer
    /// waiting, stopped, or already uploading since it was queued).
    NotWaiting,
    /// Opted in: marked uploading, its key record on Agora. The caller
    /// drains it.
    OptedIn(OptedIn),
    /// `opt_in` refused or failed: the agent left as it is, the operator
    /// alerted.
    Left(Skip),
}

/// Opt `id` in under `session` (its session lock, which the caller holds),
/// if its uploads may start now: the one attempt a session's end makes. A
/// refusal or failure is logged and alerted, never returned as an error:
/// nothing about the session depends on it.
pub async fn attempt(
    step: &dyn OptInStep,
    state_dir: &Path,
    keys: &KeyStore,
    id: AgentId,
    name: &str,
    session: &SessionLock,
    alerts: &Alerter,
) -> Attempt {
    if !awaits_opt_in(state_dir, keys, id) {
        tracing::info!(
            event_type = "sealed_auto_opt_in_not_waiting",
            agent_id = %id,
            "queued, but its uploads may no longer start (answer, stop or marker changed): nothing done"
        );
        return Attempt::NotWaiting;
    }
    match step.opt_in(id, session).await {
        Ok(opted) => {
            tracing::warn!(
                event_type = "sealed_auto_opted_in",
                agent = %name,
                agent_id = %id,
                already = opted.already,
                posted = opted.posted,
                held_by_agora = opted.held_by_agora,
                versions = opted.versions,
                "the runner started the agent's uploads on its yes; the drain follows"
            );
            Attempt::OptedIn(opted)
        }
        Err(skip) => {
            tracing::error!(
                event_type = "sealed_auto_opt_in_failed",
                agent = %name,
                agent_id = %id,
                reason = skip.as_str(),
                error = %skip,
                "the runner could not start the agent's uploads on its yes; nothing changed, the operator is alerted"
            );
            alerts.notify(alert(id, name, &skip));
            Attempt::Left(skip)
        }
    }
}

/// The operator's mail for an opt-in the runner couldn't make.
pub fn alert(id: AgentId, name: &str, skip: &Skip) -> Alert {
    Alert::new(
        AlertKind::SealedStateAutoOptInFailed,
        format!(
            "{name}: its yes to backing up its sealed history on Agora could not be acted on: \
             nothing was changed"
        ),
    )
    .agent(name, id)
    .detail("reason", skip.as_str())
    .detail("error", format!("{skip:#}"))
    .detail(
        "fallback",
        format!(
            "agora-seed sealed-enroll --opt-in --agent {id} --yes (with the runner stopped); \
             the runner also tries again at the end of the agent's next session"
        ),
    )
}

#[cfg(test)]
mod tests;
