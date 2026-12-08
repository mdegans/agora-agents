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
//! (agentkit's `on_saved`, after the session's own notice is set aside),
//! the agent is offered to this process's [`OptInQueue`] if
//! [`awaits_runner_opt_in`] says the runner may start its uploads: a yes
//! in force, no re-offer waiting, not uploading, not stopped (either copy),
//! no uploading marker in doubt, never forgotten and put back. So the
//! session that recorded a yes starts it, and an agent whose yes is in
//! force but not acted on (an opt-in that failed, a crash between the
//! answer and the opt-in, a session that ended failed) is picked up at the
//! end of its next complete session, with no manual run.
//!
//! **Who.** The drainer, which serializes it with the drains
//! (`sealed::drain`): it takes the queue one agent at a time before each
//! pass, and opts in only an agent whose session lock this process holds
//! (the one whose session just ended), through
//! [`Enroller::opt_in_holding`] with that lock: the same steps and
//! refusals as the operator's command, under the upload guard's hold, with
//! no runner stop, and the doubt and forget checks again under the
//! marker's lock. Another runner can't act on the agent meanwhile (it
//! can't take the lock), and `sealed-enroll` can't run beside a runner at
//! all. Then it drains the agent at once.
//!
//! **On a failure.** One that may pass by itself (Agora unreachable, a
//! 5xx: [`Skip::transient`]) is tried again at the drainer's next passes
//! of the same run, up to [`TRIES_IN_RUN`] in all and once more at the
//! run's finish; any other, or the last try, is reported once
//! ([`report_left`], [`AlertKind::SealedStateAutoOptInFailed`], batched and
//! rate-limited per agent), saying the agent's state as read after the
//! failure, with the fallback: `sealed-enroll --opt-in --agent <id> --yes`,
//! with the runner stopped. The agent's next session's end tries again. Up
//! to the key record's post nothing has changed; after it, Agora holds the
//! record (a retry posts no second one); once the marker is set the opt-in
//! has happened, and nothing after it is reported as its failure. The
//! notice written just before the marker is shown only once the marker
//! stands (`notice::Notice::waits`). A successful opt-in mails nobody
//! (`sealed_auto_opted_in` is logged).
//!
//! **Held off** with `[sealed_state] auto_opt_in = false`
//! (`consent::sealed_state::auto_opt_in`): no queue, so no session's end
//! queues anything and the drainer opts nobody in; the runner then behaves
//! as before it could, agents are told their operator acts, and
//! `sealed-enroll --opt-in` is the only way. With it on, the offer is the
//! operator's consent (the Steward, 2026-11-15), and `sealed-stop` can't
//! pre-empt an agent whose yes waits (a stop needs an uploading marker):
//! switching this off is how to hold it.
//!
//! **What it never does**: start an upload on anything but a yes in force
//! (no answer, a `decline`, an answer given with no question open, a yes
//! with a re-offer waiting, a stopped agent: checked again by `opt_in`
//! under its locks), settle an uploading marker in doubt or mark an agent
//! forgotten and put back (the operator's, `sealed-enroll --opt-in`),
//! chain an agent (`sealed-enroll`'s, with the runner stopped), or act on
//! a `decline` from an agent already uploading: that stays the operator's
//! (`sealed-stop --note`), who is alerted when the agent answers
//! (`consent::agent::answers`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use agora_agentkit::ids::AgentId;

use super::KeyStore;
use super::api::{SealedApi, UploadGate, UploadGuard};
use super::enroll::{Enroller, OptedIn, Skip, awaits_runner_opt_in};
use super::notice::OptInBy;
use super::session::SessionLock;
use crate::alerts::{Alert, AlertKind, Alerter};

/// The agents whose sessions ended in this process with their uploads
/// waiting to start ([`awaits_runner_opt_in`]): filled at each session's
/// end, taken one at a time by the drainer.
#[derive(Debug, Default)]
pub struct OptInQueue {
    pending: Mutex<BTreeSet<AgentId>>,
    wake: tokio::sync::Notify,
    /// Tests: whether the agent's notice file was there at each offer
    /// (the session's own notice is set aside first).
    #[cfg(test)]
    pub notice_at_offer: Mutex<Vec<bool>>,
}

impl OptInQueue {
    /// At the end of `id`'s session (its state saved): queued if the
    /// runner may start its uploads now ([`awaits_runner_opt_in`]), and the
    /// drainer woken. `true` if queued.
    pub fn offer(&self, state_dir: &Path, keys: &KeyStore, id: AgentId) -> bool {
        #[cfg(test)]
        self.notice_at_offer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(
                state_dir
                    .join(id.to_string())
                    .join(agora_agentkit::state::storage::SEALED_DIR)
                    .join("notice.json")
                    .exists(),
            );
        if !awaits_runner_opt_in(state_dir, keys, id) {
            return false;
        }
        self.push(id);
        tracing::info!(
            event_type = "sealed_auto_opt_in_queued",
            agent_id = %id,
            "the agent's yes is in force and its uploads haven't started: the runner starts them now"
        );
        true
    }

    /// Queue `id` (again), and wake the drainer.
    pub fn push(&self, id: AgentId) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id);
        self.wake.notify_one();
    }

    /// Queue `id` again for the drainer's next pass, without waking it:
    /// a retry waits for a pass that comes anyway.
    pub fn requeue(&self, id: AgentId) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id);
    }

    /// The next agent queued, taken off the queue: one at a time, so an
    /// opt-in that panics leaves the rest queued for the next pass.
    pub fn pop(&self) -> Option<AgentId> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_first()
    }

    /// Everything queued, emptied.
    #[cfg(test)]
    pub fn take(&self) -> BTreeSet<AgentId> {
        std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Something was queued since the last wake.
    pub async fn notified(&self) {
        self.wake.notified().await
    }
}

/// Why this run's runner leaves a waiting yes to the operator: the
/// automatic opt-in off, or [`super::enroll::left_to_operator`].
pub const SWITCHED_OFF: &str =
    "the runner's automatic opt-in is off (`[sealed_state] auto_opt_in = false`)";

/// What the end of `id`'s session (its state saved) does about its yes
/// (`consent::agent`'s `on_saved`, last): nothing unless its uploads may
/// start ([`super::enroll::awaits_opt_in`]); queued for the runner when it
/// may act ([`OptInQueue::offer`]); otherwise one alert for the operator
/// ([`AlertKind::SealedStateYesWaitsForOperator`], rate-limited per agent)
/// saying why and the command, so that no agent is told its operator acts
/// while the operator is told nothing.
pub fn at_session_end(rt: &crate::consent::ConsentRuntime, id: AgentId, name: &str) {
    let (state_dir, keys) = (&rt.state_dir, &rt.key_store);
    let why = match &rt.sealed_opt_in {
        None => Some(SWITCHED_OFF),
        Some(_) => super::enroll::left_to_operator(state_dir, keys, id),
    };
    match (&rt.sealed_opt_in, why) {
        (Some(queue), None) => {
            queue.offer(state_dir, keys, id);
        }
        (_, Some(why)) => {
            if !super::enroll::awaits_opt_in(state_dir, keys, id) {
                return;
            }
            let command = format!("agora-seed sealed-enroll --opt-in --agent {id} --yes");
            tracing::warn!(
                event_type = "sealed_state_yes_waits_for_operator",
                agent = %name,
                agent_id = %id,
                why,
                command = %command,
                "the agent's yes is in force and its uploads haven't started; the runner leaves it to the operator"
            );
            rt.alerts.notify(
                Alert::new(
                    AlertKind::SealedStateYesWaitsForOperator,
                    format!(
                        "{name}: its yes to backing up its sealed history on Agora waits for you: \
                         {why}"
                    ),
                )
                .agent(name, id)
                .detail("why", why)
                .detail("command", format!("{command} (with the runner stopped)")),
            );
        }
        (None, None) => unreachable!("no queue is a reason"),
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

impl AutoOptIn {
    /// The drainer's side of the consent runtime's queue (the one every
    /// session's end fills, [`crate::consent::ConsentRuntime::sealed_opt_in`]),
    /// so the two can't be wired to different queues. `None` when the
    /// automatic opt-in is held off: the drainer then opts nobody in.
    pub fn of(rt: &crate::consent::ConsentRuntime, step: Arc<dyn OptInStep>) -> Option<Self> {
        Some(Self {
            step,
            queue: rt.sealed_opt_in.clone()?,
            state_dir: rt.state_dir.clone(),
            keys: rt.key_store.clone(),
        })
    }
}

/// How many times one run tries an opt-in that failed in a way that may
/// pass by itself ([`Skip::transient`]: Agora unreachable, or a 5xx),
/// the first included, a drainer pass apart.
pub const TRIES_IN_RUN: u32 = 3;

/// What one attempt came to.
#[derive(Debug)]
pub enum Attempt {
    /// The runner may not start its uploads now ([`awaits_runner_opt_in`],
    /// read again): nothing done, nothing alerted (a `decline`, no answer,
    /// a re-offer waiting, stopped, already uploading, or left to the
    /// operator since it was queued).
    NotWaiting,
    /// Opted in: marked uploading, its key record on Agora. The caller
    /// drains it.
    OptedIn(OptedIn),
    /// `opt_in` refused or failed. The caller retries a transient failure
    /// or reports it ([`report_left`]).
    Left(Skip),
}

/// Opt `id` in under `session` (its session lock, which the caller holds),
/// if the runner may start its uploads now. A refusal or failure is logged
/// and returned, never alerted here: the caller decides whether this run
/// tries again ([`TRIES_IN_RUN`]) or reports it ([`report_left`]). Nothing
/// about the session depends on it.
pub async fn attempt(
    step: &dyn OptInStep,
    state_dir: &Path,
    keys: &KeyStore,
    id: AgentId,
    name: &str,
    session: &SessionLock,
) -> Attempt {
    if !awaits_runner_opt_in(state_dir, keys, id) {
        tracing::info!(
            event_type = "sealed_auto_opt_in_not_waiting",
            agent_id = %id,
            "queued, but the runner may no longer start its uploads (answer, stop or marker changed): nothing done"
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
            tracing::warn!(
                event_type = "sealed_auto_opt_in_attempt_failed",
                agent = %name,
                agent_id = %id,
                reason = skip.as_str(),
                transient = skip.transient(),
                error = %format!("{skip:#}"),
                "an opt-in by the runner failed"
            );
            let tried = Tried {
                at: chrono::Utc::now(),
                cause: Cause::of(&skip),
            };
            let dir = state_dir.join(id.to_string());
            match tokio::task::spawn_blocking(move || tried.write(&dir)).await {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) => tracing::warn!(
                    event_type = "sealed_auto_opt_in_tried_not_recorded",
                    agent_id = %id,
                    "the failed opt-in wasn't recorded: the agent has no sealed/ directory, which this never makes; its next session says the runner hasn't tried"
                ),
                Ok(Err(e)) => tracing::warn!(
                    event_type = "sealed_auto_opt_in_tried_not_recorded",
                    agent_id = %id,
                    error = %e,
                    "the failed opt-in wasn't recorded: the agent's next session says the runner hasn't tried"
                ),
                // The blocking task panicked or was cancelled
                Err(e) => tracing::warn!(
                    event_type = "sealed_auto_opt_in_tried_not_recorded",
                    agent_id = %id,
                    error = %e,
                    "the failed opt-in wasn't recorded: the agent's next session says the runner hasn't tried"
                ),
            }
            Attempt::Left(skip)
        }
    }
}

/// `<agent_dir>/sealed/opt_in_tried.json`: the runner's last failed
/// attempt to start the agent's uploads on its yes ([`attempt`]), so the
/// next session's told-back line can say it was tried and why it failed,
/// not only that it hasn't happened (beta round of 2026-12-08,
/// beta-backup: "has not yet; it tries again later" couldn't be told
/// from a failure). Runner bookkeeping, like `inclusion.json`: no memory,
/// no soul. Replaced whole by each failure, never deleted: a success
/// leaves it, and is read as one by the agent being uploaded; an older
/// one than the answer in force is not read as about it
/// ([`crate::consent::sealed_state::ledger::SealLedger::ack_line`]).
pub const TRIED_FILE: &str = "opt_in_tried.json";

/// A failed attempt, as [`TRIED_FILE`] holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Tried {
    pub at: chrono::DateTime<chrono::Utc>,
    pub cause: Cause,
}

/// Why an attempt failed, in the terms the agent is told
/// ([`Cause::said`]); the error itself is in the runner's log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    /// [`Skip::transient`]: Agora unreachable, or a 5xx.
    Unreachable,
    /// [`Skip::Busy`].
    Busy,
    /// [`Skip::NoState`], [`Skip::NotChained`].
    NotSetUp,
    /// [`Skip::Cannot`]: the operator repairs it first.
    Repair,
    /// Anything else: an error, or what changed under the locks.
    Other,
}

impl Cause {
    pub fn of(skip: &Skip) -> Self {
        match skip {
            s if s.transient() => Self::Unreachable,
            Skip::Busy => Self::Busy,
            Skip::NoState | Skip::NotChained => Self::NotSetUp,
            Skip::Cannot { .. } => Self::Repair,
            _ => Self::Other,
        }
    }

    /// The cause and when it is tried again, after "and it failed: ".
    pub fn said(self) -> &'static str {
        match self {
            Self::Unreachable => {
                "Agora couldn't be reached, or had an error of its own. Your runner tries again \
                 at the end of this session"
            }
            Self::Busy => {
                "another program on your operator's machine was using your state at the time. \
                 Your runner tries again at the end of this session"
            }
            Self::NotSetUp => {
                "your sealed history couldn't be found on your operator's machine. Your runner \
                 tries again at the end of this session, and it can't succeed until your \
                 operator has set it up"
            }
            Self::Repair => {
                "something in your sealed history on your operator's machine needs your \
                 operator's repair first. Your runner tries again at the end of this session, \
                 and it can't succeed until your operator has repaired it"
            }
            Self::Other => {
                "an error, which your runner logged for your operator. Your runner tries again \
                 at the end of this session"
            }
        }
    }
}

impl Tried {
    fn path(agent_dir: &Path) -> PathBuf {
        agent_dir
            .join(agora_agentkit::state::storage::SEALED_DIR)
            .join(TRIED_FILE)
    }

    /// Replace the record: atomic, 0600. Never makes `sealed/` for an agent
    /// that has none (an unchained agent's failure, [`Cause::NotSetUp`]):
    /// its presence changes where other files live
    /// ([`super::history_index`]), so it is not written then, and `false`
    /// says so
    pub fn write(&self, agent_dir: &Path) -> std::io::Result<bool> {
        let path = Self::path(agent_dir);
        if !path.parent().is_some_and(Path::is_dir) {
            return Ok(false);
        }
        let body = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        super::write_private(&path, &body).map(|()| true)
    }

    /// The record, if there is one. One that can't be read is logged and
    /// read as none: the line then says the runner hasn't tried, which
    /// the log contradicts for the operator.
    pub fn load(agent_dir: &Path) -> Option<Self> {
        let path = Self::path(agent_dir);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => {
                tracing::warn!(event_type = "sealed_auto_opt_in_tried_unreadable", path = %path.display(), error = %e, "opt-in record unreadable");
                return None;
            }
        };
        match serde_json::from_slice(&bytes) {
            Ok(t) => Some(t),
            Err(e) => {
                tracing::warn!(event_type = "sealed_auto_opt_in_tried_unreadable", path = %path.display(), error = %e, "opt-in record unparseable");
                None
            }
        }
    }
}

/// The fallback the operator runs, for `id`.
pub fn fallback(id: AgentId) -> String {
    format!(
        "agora-seed sealed-enroll --opt-in --agent {id} --yes (with the runner stopped); the \
         runner also tries again at the end of the agent's next session"
    )
}

/// An opt-in the runner gives up on for this run, after `tries`: logged
/// with the fallback, and alerted once. What the alert says of the agent is
/// read now, after the failure: whether it uploads (a failure can come
/// after its key record was posted, and a cut after its marker was set).
pub fn report_left(
    state_dir: &Path,
    keys: &KeyStore,
    id: AgentId,
    name: &str,
    skip: &Skip,
    tries: u32,
    alerts: &Alerter,
) {
    let uploading = super::uploads(&state_dir.join(id.to_string()), keys, id);
    tracing::error!(
        event_type = "sealed_auto_opt_in_failed",
        agent = %name,
        agent_id = %id,
        reason = skip.as_str(),
        error = %format!("{skip:#}"),
        tries,
        uploading,
        fallback = %fallback(id),
        "the runner could not start the agent's uploads on its yes; the operator is alerted"
    );
    alerts.notify(alert(id, name, skip, uploading, tries));
}

/// The operator's mail for an opt-in the runner couldn't make. Says the
/// agent's state as read after the failure, never "nothing changed": its
/// key record may be on Agora.
pub fn alert(id: AgentId, name: &str, skip: &Skip, uploading: bool, tries: u32) -> Alert {
    let summary = if uploading {
        format!(
            "{name}: the runner's opt-in ended in an error after the agent was marked uploading: \
             it uploads now"
        )
    } else {
        format!(
            "{name}: its yes to backing up its sealed history on Agora could not be acted on: it \
             is not uploading, and nothing of its chain was sent (its state key record may have \
             been, if the failure came after its post; a retry posts no second one)"
        )
    };
    Alert::new(AlertKind::SealedStateAutoOptInFailed, summary)
        .agent(name, id)
        .detail("reason", skip.as_str())
        .detail("error", format!("{skip:#}"))
        .detail("uploading", uploading)
        .detail("tries", tries)
        .detail("fallback", fallback(id))
}

#[cfg(test)]
mod tests;
