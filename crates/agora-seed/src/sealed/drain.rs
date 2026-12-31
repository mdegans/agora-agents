//! The drainer: uploads each enrolled agent's outbox during the run (woken
//! by every committed entry, every opt-in a session's end queued, and every
//! [`INTERVAL`] besides) and once more before the runner exits. Never
//! inside a save: agentkit's `Mirrored` only queues, under the reactor's
//! storage lock. Before each pass it makes the opt-ins queued at the end
//! of sessions ([`super::auto`]), each under the session lock it holds for
//! that agent, then drains the agent at once.
//!
//! An agent that doesn't upload ([`super::uploads`]: never said yes, or
//! stopped) is chained but never drained: agentkit's drain answers
//! [`Drained::LocalOnly`] without reading or sending anything, and the
//! drainer records [`DrainOutcome::LocalOnly`] for it: no receipts, no
//! anchor work, no hold, no alert, however long its outbox grows.
//!
//! An agent the start check held (a fork, a missing head, a failed seal)
//! is not drained. One the server answers with a head that moved on is
//! held for the rest of the run ([`AlertKind::SealedStateFork`] or
//! [`AlertKind::SealedStateHeadMissing`]). A failed upload is retried at
//! the next wake, and raises [`AlertKind::SealedStateUploadFailing`], which
//! the alerter rate-limits per agent.
//!
//! Every drain records its upload times around it
//! ([`super::receipts::drain`]), against the outbox numbers each agent had
//! when the drainer was made, before any session of this run saved.
//!
//! With [`Anchors`], the drainer also does the anchor work
//! ([`super::anchors`]) for each agent not held whose outbox is empty:
//! once at [`Drainer::finish`] and at most every
//! [`super::anchors::PROOF_INTERVAL`] while the run goes on, it publishes
//! the anchor of an agent that chose `publish` and hasn't been, and judges
//! each anchor not yet judged ([`super::anchors::check_anchors`]): a
//! failure is one [`AlertKind::SealedStateAnchorWrong`] per pass, never
//! repeated. The start check runs the same judging pass first, for an
//! agent in step with Agora, so a session's verdict says what was found
//! for the newest anchor ([`super::check::check_with`]); the drainer's
//! passes then judge what came after.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use agora_agentkit::client::ActWaits;
use agora_agentkit::ids::AgentId;
use agora_agentkit::state::outbox::{AgoraOutbox, Damage, Drained, Healing};
use agora_agentkit::state::storage::AgentSeal;
use agora_agentkit::state::verify::HeadStatus;

use super::anchors::{PROOF_INTERVAL, VerifiedAnchors};
use super::api::SealedApi;
use super::check::{Hold, hold_alert};
use super::{KeyStore, SealedEnrolment};
use crate::alerts::{Alert, AlertKind, Alerter};

/// A drain Agora refused as unprocessable (422): the entry itself is
/// wrong, so a retry can only fail the same way.
pub fn rejected(e: &agora_agentkit::state::outbox::DrainError) -> bool {
    matches!(
        e,
        agora_agentkit::state::outbox::DrainError::Client(
            agora_agentkit::client::Error::Status { status, .. }
        ) if status.as_u16() == 422
    )
}

/// Between drains when nothing wakes it.
pub const INTERVAL: Duration = Duration::from_secs(60);

/// What the anchor work needs: the API and keys to sign with, where the
/// agents' directories are, and the governance log verified this run.
pub struct Anchors {
    pub api: Arc<dyn SealedApi>,
    pub keys: KeyStore,
    pub state_dir: PathBuf,
    pub verified: VerifiedAnchors,
}

/// What the drainer's last pass came to for one agent ([`Drainer::last`]).
/// Typed so a verdict can say which: [`Self::LocalOnly`] is "nothing of
/// this agent is on Agora from this run", never "in step with Agora".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainOutcome {
    /// The agent doesn't upload: nothing read, sent or recorded.
    LocalOnly,
    /// No `sealed/chained`: no chain to send.
    NotEnrolled,
    /// Uploaded `uploaded`; Agora's head then `status` (`Unchecked`: it
    /// couldn't be read), `waiting` left; what Agora reported damaged at
    /// rest and what was sent again (`healing`).
    Ran {
        uploaded: usize,
        status: HeadStatus,
        waiting: usize,
        healing: Healing,
    },
    /// Uploading was switched off mid-drain, after `uploaded`, and after
    /// `healed` damaged blobs were sent again.
    Withdrawn { uploaded: usize, healed: usize },
    /// An operator's erase or restore isn't finished: nothing sent until it is.
    Erasing,
    /// The upload failed (retried at the next wake, or held after a 422).
    Failed,
}

/// One pass's [`Healing`], summed over the agents.
#[derive(Debug, Default)]
struct HealingSummary {
    /// Agents Agora reported any damaged blob for.
    agents_damaged: usize,
    damaged: u64,
    healed: usize,
    unhealable: usize,
    /// Agents whose count is partial (an error cut the heal short).
    interrupted: usize,
}

impl HealingSummary {
    fn add(&mut self, h: &Healing) {
        if let Damage::Reported(n) = h.damaged
            && n > 0
        {
            self.agents_damaged += 1;
            self.damaged += n;
        }
        self.healed += h.healed;
        self.unhealable += h.unhealable;
        self.interrupted += usize::from(h.interrupted);
    }
}

pub struct Drainer {
    outbox: AgoraOutbox<SealedEnrolment>,
    /// Where the agents' directories are.
    state_dir: PathBuf,
    /// Each agent's next outbox number when the drainer was made
    /// ([`super::receipts::baseline`]), raised past every number if its
    /// receipts can't be written.
    baselines: Mutex<HashMap<AgentId, u64>>,
    anchors: Option<Anchors>,
    /// When the anchor work last ran: the run's start, at first.
    anchored_at: Mutex<Instant>,
    /// The enrolled agents of this run, with their names.
    agents: Vec<(AgentId, String)>,
    held: Mutex<BTreeSet<AgentId>>,
    /// The agents this process runs, with their session locks, held for
    /// the run ([`Self::with_owned`]) and released when the drainer is
    /// dropped. Any other is drained only under its session lock, taken for
    /// that drain ([`Self::hold`]).
    owned: std::collections::BTreeMap<AgentId, super::session::SessionLock>,
    /// The runner's opt-in at the end of a session ([`super::auto`]).
    auto: Option<super::auto::AutoOptIn>,
    /// Each queued opt-in's failed tries this run.
    tries: Mutex<HashMap<AgentId, u32>>,
    /// [`Self::finish`] began: a failed opt-in is reported, not retried.
    finishing: std::sync::atomic::AtomicBool,
    /// When each opt-in to retry may be tried again: [`INTERVAL`] after its
    /// last try, so the tries of one run can't all fall inside one server
    /// restart (a commit wakes a pass at any moment). [`Self::finish`]
    /// makes the last try at once.
    next_try: Mutex<HashMap<AgentId, Instant>>,
    /// To tell an agent that uploads ([`super::uploads`]) before taking its
    /// lock: one that doesn't has nothing to drain. `None`: every agent not
    /// owned is locked for its drain.
    keys: Option<super::KeyStore>,
    /// Each agent's last drain, as it came out.
    last: Mutex<HashMap<AgentId, DrainOutcome>>,
    /// The unhealable counts last alerted, so a pass alerts only a change.
    unhealable_alerted: Mutex<HashMap<AgentId, usize>>,
    alerts: Alerter,
    stop: tokio::sync::Notify,
}

impl Drainer {
    /// `baselines`: [`super::receipts::baselines`] of `agents`, read
    /// before any session of the run saves.
    pub fn new(
        outbox: AgoraOutbox<SealedEnrolment>,
        state_dir: PathBuf,
        baselines: HashMap<AgentId, u64>,
        agents: Vec<(AgentId, String)>,
        held: impl IntoIterator<Item = AgentId>,
        alerts: Alerter,
    ) -> Self {
        Self {
            outbox,
            state_dir,
            baselines: Mutex::new(baselines),
            anchors: None,
            anchored_at: Mutex::new(Instant::now()),
            agents,
            held: Mutex::new(held.into_iter().collect()),
            owned: Default::default(),
            auto: None,
            tries: Mutex::new(HashMap::new()),
            finishing: std::sync::atomic::AtomicBool::new(false),
            next_try: Mutex::new(HashMap::new()),
            keys: None,
            last: Mutex::new(HashMap::new()),
            unhealable_alerted: Mutex::new(HashMap::new()),
            alerts,
            stop: tokio::sync::Notify::new(),
        }
    }

    /// The agents this process runs, with their session locks: held by the
    /// drainer from here, for the run, and released when it is dropped.
    pub fn with_owned(
        mut self,
        owned: impl IntoIterator<Item = (AgentId, super::session::SessionLock)>,
        keys: super::KeyStore,
    ) -> Self {
        self.owned = owned.into_iter().collect();
        self.keys = Some(keys);
        self
    }

    /// Act on a yes at the end of each session ([`super::auto`]): before
    /// each pass, the agents queued are opted in, each only under its
    /// session lock, which this drainer holds ([`Self::with_owned`]).
    pub fn with_auto_opt_in(mut self, auto: Option<super::auto::AutoOptIn>) -> Self {
        self.auto = auto;
        self
    }

    /// Whether `id` may be drained now, and the lock that makes it so.
    /// `Some(None)`: this process runs it and holds its lock already.
    /// `Some(Some(lock))`: another agent's session lock, taken for this
    /// drain and released when dropped. `None`: another process holds it
    /// (a runner whose session it is, drained there) or the lock couldn't
    /// be taken; left for this pass.
    ///
    /// Each runner drains every enrolled agent, so that an upload that
    /// failed, or a version an operator command or another start appended,
    /// goes out at the next pass of any runner, not at the agent's next
    /// session (weeks away for most). Two drains of one agent at once
    /// collided on 2026-12-02 (agora-agentkit#353): the lock keeps them
    /// apart.
    fn hold(&self, id: AgentId) -> Option<Option<super::session::SessionLock>> {
        if self.owned.contains_key(&id) {
            return Some(None);
        }
        // Nothing to drain or anchor: not locked, so it never makes another
        // runner find the agent busy (a drain of it would only say so)
        if let Some(keys) = &self.keys
            && !super::uploads(&self.state_dir.join(id.to_string()), keys, id)
        {
            return None;
        }
        match super::session::claim(&self.state_dir, id) {
            Ok(super::session::Claim::Run(lock)) => Some(Some(lock)),
            Ok(super::session::Claim::Busy) => {
                tracing::debug!(
                    agent_id = %id,
                    "held by another process; drained there"
                );
                None
            }
            Err(e) => {
                tracing::warn!(
                    event_type = "sealed_drain_lock_failed",
                    agent_id = %id,
                    error = %e,
                    "the agent's session lock couldn't be taken; not drained this pass"
                );
                None
            }
        }
    }

    /// Do the anchor work too ([`Anchors`]).
    pub fn with_anchors(mut self, anchors: Anchors) -> Self {
        self.anchors = Some(anchors);
        self
    }

    /// The anchor work, for every agent not held whose outbox is empty.
    pub async fn anchor_all(&self) {
        let Some(a) = &self.anchors else {
            return;
        };
        *self.anchored_at.lock().expect("anchored lock") = Instant::now();
        for (id, name) in &self.agents {
            if self.held(*id) {
                continue;
            }
            let Some(_lock) = self.hold(*id) else {
                continue;
            };
            let dir = a.state_dir.join(id.to_string());
            // Nothing of a local-only agent is on Agora to judge, and no
            // publish choice of it may be read or sent
            if !super::uploads(&dir, &a.keys, *id) {
                continue;
            }
            match AgentSeal::new(&dir, *id).outbox().await {
                Ok(items) if items.is_empty() => {}
                Ok(_) => continue,
                Err(e) => {
                    tracing::warn!(agent_id = %id, error = %e, "sealed outbox unreadable; no anchor work");
                    continue;
                }
            }
            let Some(signing) = a.keys.signing(*id) else {
                continue;
            };
            if let Err(e) =
                super::anchors::publish_if_chosen(&dir, *id, &signing, a.api.as_ref()).await
            {
                tracing::warn!(
                    event_type = "sealed_state_anchor_failed",
                    agent_id = %id,
                    what = "publish",
                    error = %e,
                    "publishing the agent's anchor failed; retried later"
                );
                self.alerts
                    .notify(super::anchors::anchor_alert(*id, name, "publish", &e));
            }
            let result = super::anchors::check_anchors(
                &dir,
                *id,
                &a.keys,
                &signing,
                a.api.as_ref(),
                &a.verified,
                self.alerts.sends(AlertKind::SealedStateAnchorWrong),
            )
            .await;
            super::anchors::alert_pass(&self.alerts, *id, name, &result);
        }
    }

    fn anchors_due(&self) -> bool {
        self.anchors.is_some()
            && self.anchored_at.lock().expect("anchored lock").elapsed() >= PROOF_INTERVAL
    }

    fn held(&self, id: AgentId) -> bool {
        self.held.lock().expect("held lock").contains(&id)
    }

    /// What `id`'s last drain this run came to; `None` before its first,
    /// or while it is held. Read by the pass's healing summary
    /// ([`Self::healing_summary`]): what Agora reported damaged and what
    /// was sent again.
    fn last(&self, id: AgentId) -> Option<DrainOutcome> {
        self.last.lock().expect("last lock").get(&id).copied()
    }

    fn record(&self, id: AgentId, outcome: DrainOutcome) {
        self.last.lock().expect("last lock").insert(id, outcome);
    }

    /// One pass over every agent not held, then what it healed. First, the
    /// opt-ins the sessions that ended since asked for ([`super::auto`]).
    pub async fn drain_all(&self) {
        self.opt_in_queued().await;
        for (id, name) in &self.agents {
            if self.held(*id) {
                continue;
            }
            if let Some(_lock) = self.hold(*id) {
                self.drain_one(*id, name).await;
            }
        }
        self.healing_summary();
    }

    /// The agents queued at their sessions' ends: each opted in under its
    /// session lock, which this process holds ([`Self::with_owned`]), then
    /// drained at once, as `sealed-enroll --opt-in` drains after its
    /// opt-in. Taken one at a time, so a panic in one leaves the rest
    /// queued. A failure that may pass by itself (Agora unreachable, a
    /// 5xx) is tried again at the next passes of this run, up to
    /// [`super::auto::TRIES_IN_RUN`] in all and not after [`Self::finish`]
    /// began; any other failure, or the last try, is reported to the
    /// operator once ([`super::auto::report_left`]). The agent's next
    /// session's end tries again either way.
    async fn opt_in_queued(&self) {
        let Some(auto) = &self.auto else {
            return;
        };
        // Retries due this pass: queued again only after the pass, so one
        // pass makes one try each
        let mut retry = Vec::new();
        while let Some(id) = auto.queue.pop() {
            let Some(session) = self.owned.get(&id) else {
                // Queued only by a session this process ran: can't happen.
                // Never opted in without its lock; the agent's next
                // session's end tries again
                tracing::error!(
                    event_type = "sealed_auto_opt_in_not_owned",
                    agent_id = %id,
                    "an opt-in was queued for an agent whose session lock this process doesn't hold: not opted in"
                );
                continue;
            };
            let name = self
                .agents
                .iter()
                .find(|(a, _)| *a == id)
                .map_or_else(|| id.to_string(), |(_, n)| n.clone());
            if self.held(id) {
                // The start check (or a drain) held it, and alerted that:
                // its local chain and Agora are to be settled first. Its
                // next session's end tries again
                tracing::warn!(
                    event_type = "sealed_auto_opt_in_held",
                    agent_id = %id,
                    "the agent's sealed uploads are held this run: not opted in now"
                );
                continue;
            }
            let finishing = self.finishing.load(std::sync::atomic::Ordering::SeqCst);
            // A retry not yet due waits for a later pass; the finish tries
            // it at once
            if !finishing
                && self
                    .next_try
                    .lock()
                    .expect("next_try lock")
                    .get(&id)
                    .is_some_and(|at| Instant::now() < *at)
            {
                retry.push(id);
                continue;
            }
            let dir = self.state_dir.join(id.to_string());
            if !super::enroll::awaits_runner_opt_in(&auto.state_dir, &auto.keys, id) {
                tracing::info!(
                    event_type = "sealed_auto_opt_in_not_waiting",
                    agent_id = %id,
                    "queued, but the runner may no longer start its uploads: nothing done"
                );
                continue;
            }
            // Before the opt-in commits anything, as `sealed-enroll` does:
            // what follows it is this process's own, its upload times
            // recorded (`receipts`; this may write `sealed/receipts.json`)
            let baseline = super::receipts::baseline(&dir, id).await;
            self.baselines
                .lock()
                .expect("baselines lock")
                .entry(id)
                .or_insert(baseline);
            let opted = match super::auto::attempt(
                auto.step.as_ref(),
                &auto.state_dir,
                &auto.keys,
                id,
                &name,
                session,
            )
            .await
            {
                super::auto::Attempt::OptedIn(opted) => {
                    self.tries.lock().expect("tries lock").remove(&id);
                    opted
                }
                super::auto::Attempt::NotWaiting => continue,
                super::auto::Attempt::Left(skip) => {
                    let tries = {
                        let mut tries = self.tries.lock().expect("tries lock");
                        let n = tries.entry(id).or_insert(0);
                        *n += 1;
                        *n
                    };
                    if skip.transient() && tries < super::auto::TRIES_IN_RUN && !finishing {
                        self.next_try
                            .lock()
                            .expect("next_try lock")
                            .insert(id, Instant::now() + INTERVAL);
                        retry.push(id);
                    } else {
                        self.tries.lock().expect("tries lock").remove(&id);
                        super::auto::report_left(
                            &auto.state_dir,
                            &auto.keys,
                            id,
                            &name,
                            &skip,
                            tries,
                            &self.alerts,
                        );
                    }
                    continue;
                }
            };
            self.drain_one(id, &name).await;
            // Everything it had is on Agora: its notice says how many
            if !opted.already
                && let Some(DrainOutcome::Ran {
                    waiting: 0,
                    status: HeadStatus::Same,
                    ..
                }) = self.last(id)
                && let Err(e) = super::notice::Notice::opted_in_uploaded(&dir, opted.versions)
            {
                tracing::warn!(
                    event_type = "sealed_opt_in_notice_count_failed",
                    agent_id = %id,
                    error = %e,
                    "the opt-in's notice wasn't told how many versions went up; it says the runner uploads them"
                );
            }
        }
        // Not woken for them: they wait for the next pass (a commit's
        // wake, the interval, or the finish)
        for id in retry {
            auto.queue.requeue(id);
        }
    }

    /// Tests: every retry's due time `by` earlier, as if that much time
    /// had passed (no real sleeping).
    #[cfg(test)]
    fn age_retries(&self, by: Duration) {
        for at in self.next_try.lock().expect("next_try lock").values_mut() {
            *at = at.checked_sub(by).expect("an instant that far back");
        }
    }

    /// The pass's healing, summed: logged when anything was reported or
    /// sent again; alerted when the agents' unhealable counts changed
    /// since the last alert (the operator must hear of blobs Agora lost
    /// that nothing here can send again). Counts only.
    fn healing_summary(&self) {
        let mut sum = HealingSummary::default();
        let mut unhealable: HashMap<AgentId, usize> = HashMap::new();
        let mut first: Vec<String> = Vec::new();
        for (id, name) in &self.agents {
            let Some(DrainOutcome::Ran { healing, .. }) = self.last(*id) else {
                continue;
            };
            sum.add(&healing);
            if healing.unhealable > 0 {
                unhealable.insert(*id, healing.unhealable);
                if first.len() < super::check::SUMMARY_LIST {
                    first.push(format!("{name} ({id}): {}", healing.unhealable));
                }
            }
        }
        if sum.damaged > 0 || sum.healed > 0 || sum.unhealable > 0 {
            tracing::warn!(
                event_type = "sealed_state_healing",
                agents_damaged = sum.agents_damaged,
                damaged = sum.damaged,
                healed = sum.healed,
                unhealable = sum.unhealable,
                interrupted = sum.interrupted,
                "Agora reported sealed blobs damaged at rest; the drain sent back what it held"
            );
        }
        let mut alerted = self.unhealable_alerted.lock().expect("alerted lock");
        if unhealable.is_empty() || *alerted == unhealable {
            return;
        }
        *alerted = unhealable.clone();
        self.alerts.notify(
            Alert::new(
                AlertKind::SealedStateAgoraBlobsUnhealable,
                format!(
                    "{} sealed blob(s) of {} agent(s) are damaged on Agora and can't be sent again \
                     from here",
                    sum.unhealable,
                    unhealable.len()
                ),
            )
            .count(sum.unhealable)
            .detail("agents", unhealable.len())
            .detail("damaged_reported", sum.damaged)
            .detail("healed", sum.healed)
            .detail("interrupted", sum.interrupted)
            .detail("first", first.join(", ")),
        );
    }

    async fn drain_one(&self, id: AgentId, name: &str) {
        // An agent the drainer wasn't told of counts nothing as this
        // process's own (sound: no `sent` time recorded)
        let mut baseline = self
            .baselines
            .lock()
            .expect("baselines lock")
            .get(&id)
            .copied()
            .unwrap_or(u64::MAX);
        let dir = self.state_dir.join(id.to_string());
        let drained = super::receipts::drain(&self.outbox, &dir, id, &mut baseline).await;
        self.baselines
            .lock()
            .expect("baselines lock")
            .insert(id, baseline);
        let report = match drained {
            Ok(Drained::Ran(report)) => report,
            Ok(Drained::LocalOnly) => {
                tracing::debug!(agent_id = %id, "local-only: not drained");
                return self.record(id, DrainOutcome::LocalOnly);
            }
            Ok(Drained::NotEnrolled) => return self.record(id, DrainOutcome::NotEnrolled),
            Ok(Drained::Erasing) => {
                tracing::warn!(
                    event_type = "sealed_state_upload_waits_for_erase",
                    agent_id = %id,
                    "an erase or a restore of the agent's isn't finished: nothing sent until it is"
                );
                return self.record(id, DrainOutcome::Erasing);
            }
            Ok(Drained::Withdrawn { uploaded, healed }) => {
                tracing::info!(
                    event_type = "sealed_state_upload_withdrawn",
                    agent_id = %id,
                    uploaded,
                    healed,
                    "uploading was switched off mid-drain; the rest stays local"
                );
                return self.record(id, DrainOutcome::Withdrawn { uploaded, healed });
            }
            Err(e) => return self.failed(id, name, e),
        };
        self.record(
            id,
            DrainOutcome::Ran {
                uploaded: report.uploaded,
                status: report.status,
                waiting: report.waiting,
                healing: report.healing,
            },
        );
        if report.uploaded > 0 {
            tracing::info!(
                event_type = "sealed_state_uploaded",
                agent_id = %id,
                uploaded = report.uploaded,
                waiting = report.waiting,
                "sealed versions uploaded"
            );
        }
        // An erase, or a version brought back, that Agora doesn't take yet: it
        // and everything after it stay here, and the next drain tries again
        if let Some((seq, why)) = report.waits {
            tracing::warn!(
                event_type = "sealed_state_act_waits",
                agent_id = %id,
                seq,
                why = ?why,
                waiting = report.waiting,
                "sealed uploads wait at an operator's act that Agora doesn't take yet"
            );
            self.alerts.notify(
                Alert::new(
                    AlertKind::SealedStateUploadFailing,
                    format!("{name}: sealed uploads wait at an operator's act"),
                )
                .agent(name, id)
                .detail("version", seq)
                .detail("waiting", report.waiting)
                .detail(
                    "why",
                    match why {
                        ActWaits::NotAuthorised => format!(
                            "{}. `sealed-accept --rebase` lets its history go on from Agora's, and \
                             then it can be done again with a key in effect",
                            super::acts::no_words(why)
                        ),
                        why => format!(
                            "{}. Nothing to do here: a later upload sends it",
                            super::acts::no_words(why)
                        ),
                    },
                ),
            );
        }
        let hold = match report.status {
            // Unchecked: Agora's head couldn't be read after the uploads;
            // the next drain reads it again. Never a hold on no evidence
            HeadStatus::Same | HeadStatus::Pending | HeadStatus::Unchecked => return,
            HeadStatus::LocalMissing => Hold::HeadMissing,
            HeadStatus::ServerAhead | HeadStatus::Diverged => Hold::Fork,
        };
        self.held.lock().expect("held lock").insert(id);
        tracing::warn!(
            event_type = "sealed_state_held",
            agent_id = %id,
            status = ?report.status,
            waiting = report.waiting,
            "sealed uploads held for the rest of the run"
        );
        self.alerts
            .notify(hold_alert(hold, id, name, Some(&report.held)));
    }

    /// A drain that failed: held for the run after a 422, else retried at
    /// the next wake; alerted either way.
    fn failed(&self, id: AgentId, name: &str, e: agora_agentkit::state::outbox::DrainError) {
        self.record(id, DrainOutcome::Failed);
        // Agora refused the entry itself (e.g. `time_went_back`): a bug,
        // never fixed by retrying. Held for the run, told
        if rejected(&e) {
            self.held.lock().expect("held lock").insert(id);
            tracing::error!(
                event_type = "sealed_state_upload_rejected",
                agent_id = %id,
                error = %e,
                "Agora rejected a sealed version (422); uploads held for the rest of the run"
            );
            self.alerts.notify(
                Alert::new(
                    AlertKind::SealedStateUploadFailing,
                    format!(
                        "{name}: Agora rejected a sealed version as malformed (422): a bug; \
                             uploads held for this run"
                    ),
                )
                .agent(name, id)
                .detail("error", e),
            );
        } else {
            tracing::warn!(
                event_type = "sealed_state_upload_failing",
                agent_id = %id,
                error = %e,
                "sealed upload failed; retried at the next wake"
            );
            self.alerts.notify(
                Alert::new(
                    AlertKind::SealedStateUploadFailing,
                    format!("{name}: sealed versions could not be uploaded"),
                )
                .agent(name, id)
                .detail("error", e),
            );
        }
    }

    /// Drain until [`Self::finish`]: at every committed entry, and every
    /// [`INTERVAL`].
    pub fn spawn(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let this = self.clone();
        tokio::spawn(async move {
            loop {
                let queued = async {
                    match &this.auto {
                        Some(auto) => auto.queue.notified().await,
                        None => std::future::pending().await,
                    }
                };
                tokio::select! {
                    _ = this.outbox.notified() => {}
                    _ = queued => {}
                    _ = tokio::time::sleep(INTERVAL) => {}
                    _ = this.stop.notified() => return,
                }
                this.drain_all().await;
                if this.anchors_due() {
                    this.anchor_all().await;
                }
            }
        })
    }

    /// Stop the background loop, then drain once more, then the anchor
    /// work.
    pub async fn finish(self: &Arc<Self>, task: tokio::task::JoinHandle<()>) {
        self.finishing
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.stop.notify_one();
        if let Err(e) = task.await {
            tracing::error!(error = %e, "sealed-state drainer task failed");
        }
        self.drain_all().await;
        self.anchor_all().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// An Agora that answers every request 422 `time_went_back`, counting.
    async fn rejecting() -> (url::Url, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = hits.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                counted.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 65536];
                    let _ = sock.read(&mut buf).await;
                    let body = "{\"error\":\"time_went_back\"}";
                    let resp = format!(
                        "HTTP/1.1 422 Unprocessable Entity\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });
        (format!("http://{addr}/").parse().unwrap(), hits)
    }

    /// A pass sums what Agora reported damaged and what was sent again;
    /// the unhealable count is alerted when it changes, not every pass.
    #[tokio::test]
    async fn healing_is_summed_and_unhealable_alerted_on_change() {
        let root = crate::sealed::TestDir::new("drain-healing");
        let (a, b) = (AgentId::new(), AgentId::new());
        let outbox = AgoraOutbox::new(
            agora_agentkit::client::Client::new("http://127.0.0.1:9/".parse().unwrap()).unwrap(),
            root.join("state"),
            Arc::new(SealedEnrolment::new(
                root.join("state"),
                root.join("secrets"),
            )),
        );
        let d = Drainer::new(
            outbox,
            root.join("state"),
            HashMap::new(),
            vec![(a, "tarn".into()), (b, "wren".into())],
            [],
            Alerter::off(),
        );
        let ran = |damaged, healed, unhealable| DrainOutcome::Ran {
            uploaded: 0,
            status: HeadStatus::Same,
            waiting: 0,
            healing: Healing {
                damaged,
                healed,
                unhealable,
                interrupted: false,
            },
        };
        d.record(a, ran(Damage::Reported(3), 2, 1));
        d.record(b, ran(Damage::NotReported, 0, 0));
        let mut sum = HealingSummary::default();
        for id in [a, b] {
            if let Some(DrainOutcome::Ran { healing, .. }) = d.last(id) {
                sum.add(&healing);
            }
        }
        assert_eq!(
            (sum.agents_damaged, sum.damaged, sum.healed, sum.unhealable),
            (1, 3, 2, 1)
        );
        let alerted = || d.unhealable_alerted.lock().unwrap().clone();
        d.healing_summary();
        assert_eq!(alerted(), HashMap::from([(a, 1)]));
        d.healing_summary();
        assert_eq!(alerted(), HashMap::from([(a, 1)]), "unchanged: not again");
        d.record(b, ran(Damage::Reported(1), 0, 1));
        d.healing_summary();
        assert_eq!(alerted(), HashMap::from([(a, 1), (b, 1)]));
        // Healed since: nothing to alert, the last alert stands
        d.record(a, ran(Damage::Reported(0), 0, 0));
        d.record(b, ran(Damage::Unknown, 0, 0));
        d.healing_summary();
        assert_eq!(alerted(), HashMap::from([(a, 1), (b, 1)]));
    }

    /// A held agent gets no anchor work, so nothing is judged while its
    /// history is unsettled; an agent not held does.
    #[tokio::test]
    async fn a_held_agent_is_not_judged() {
        let root = crate::sealed::TestDir::new("drain-held-anchors");
        let (id, keys, dir) = crate::sealed::check::tests::enrolled(&root).await;
        crate::sealed::anchors::tests::uploaded(&dir, id).await;
        let api = Arc::new(crate::sealed::api::fake::FakeApi::new());
        let verified = crate::sealed::anchors::VerifiedAnchors::new([(
            "ANC-2026-0002".parse().unwrap(),
            agora_agentkit::govlog::Sha256Hex::from([0; 32]),
            chrono::Utc::now(),
        )]);
        let make = |held: Vec<AgentId>| {
            let outbox = AgoraOutbox::new(
                agora_agentkit::client::Client::new("http://127.0.0.1:9/".parse().unwrap())
                    .unwrap(),
                root.join("state"),
                Arc::new(SealedEnrolment::new(
                    root.join("state"),
                    root.join("secrets"),
                )),
            );
            Drainer::new(
                outbox,
                root.join("state"),
                HashMap::new(),
                vec![(id, "tarn".into())],
                held,
                Alerter::off(),
            )
            .with_anchors(Anchors {
                api: api.clone(),
                keys: keys.clone(),
                state_dir: root.join("state"),
                verified: verified.clone(),
            })
        };
        make(vec![id]).anchor_all().await;
        assert!(api.calls.lock().unwrap().is_empty(), "held: nothing asked");
        // Another process holds its session lock: its anchor work is done
        // there
        let other_runner = match crate::sealed::session::claim(&root.join("state"), id).unwrap() {
            crate::sealed::session::Claim::Run(lock) => lock,
            crate::sealed::session::Claim::Busy => panic!("free"),
        };
        make(vec![]).with_owned([], keys.clone()).anchor_all().await;
        assert!(
            api.calls.lock().unwrap().is_empty(),
            "another process holds it: nothing asked"
        );
        drop(other_runner);
        // The same drainer's view, the lock free: judged, so the agent
        // uploads and only the lock held it back above
        make(vec![]).with_owned([], keys.clone()).anchor_all().await;
        assert!(
            api.calls.lock().unwrap().iter().any(|c| c == "proofs"),
            "not held: judged"
        );
    }

    /// A chained agent that doesn't upload, and one whose uploads were
    /// stopped, over several saves and every drainer pass: chained
    /// locally, and not one request reaches Agora (the drain, the
    /// receipts, the anchor work, the guarded API). Synthetic state only.
    #[tokio::test]
    async fn a_local_only_agent_makes_no_request_end_to_end() {
        use agora_agentkit::reactor::Storage as _;
        let root = crate::sealed::TestDir::new("drain-local-only");
        let state_dir = root.join("state");
        let (local, keys, local_dir) = crate::sealed::check::tests::enrolled_local(&root).await;
        let (stopped, _, stopped_dir) = crate::sealed::check::tests::enrolled(&root).await;
        let seal = AgentSeal::new(&stopped_dir, stopped);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        crate::sealed::stop::stop(&state_dir, &keys, stopped, "asked")
            .await
            .unwrap();
        // Agora: counts every connection (and answers each 422)
        let (url, hits) = rejecting().await;
        let enrolment = Arc::new(SealedEnrolment::new(&state_dir, root.join("secrets")));
        let client = agora_agentkit::client::Client::new(url).unwrap();
        let outbox = AgoraOutbox::new(client.clone(), &state_dir, enrolment.clone());
        let mut storage = crate::sealed::storage(&state_dir, outbox.clone(), enrolment.clone());
        let before: Vec<usize> = vec![
            AgentSeal::new(&local_dir, local)
                .outbox()
                .await
                .unwrap()
                .len(),
            seal.outbox().await.unwrap().len(),
        ];
        for n in 0..5 {
            for id in [local, stopped] {
                let base = storage.load_raw(id).await.unwrap().base;
                assert!(base.is_some(), "on its head");
                let value = serde_json::json!({ "memory": format!("{id} {n}").repeat(40) });
                assert!(
                    storage
                        .save_raw(id, value, base.as_ref())
                        .await
                        .unwrap()
                        .is_some()
                );
            }
        }
        for (dir, id, was) in [
            (&local_dir, local, before[0]),
            (&stopped_dir, stopped, before[1]),
        ] {
            let s = AgentSeal::new(dir, id);
            assert_eq!(s.outbox().await.unwrap().len(), was + 5, "chained locally");
            assert!(s.seal_failed().await.unwrap().is_none());
            assert!(!crate::sealed::uploads(dir, &keys, id));
        }
        let drainer = Arc::new(
            Drainer::new(
                outbox,
                state_dir.clone(),
                // As the run makes them: none for an agent that doesn't upload
                HashMap::new(),
                vec![(local, "wren".into()), (stopped, "tarn".into())],
                [],
                Alerter::off(),
            )
            .with_anchors(Anchors {
                api: Arc::new(crate::sealed::api::guarded(client, enrolment)),
                keys: keys.clone(),
                state_dir: state_dir.clone(),
                verified: crate::sealed::anchors::VerifiedAnchors::new([(
                    "ANC-2026-0002".parse().unwrap(),
                    agora_agentkit::govlog::Sha256Hex::from([0; 32]),
                    chrono::Utc::now(),
                )]),
            }),
        );
        let task = drainer.spawn();
        drainer.drain_all().await;
        drainer.anchor_all().await;
        drainer.finish(task).await;
        assert_eq!(hits.load(Ordering::SeqCst), 0, "no request reached Agora");
        for (dir, id) in [(&local_dir, local), (&stopped_dir, stopped)] {
            assert_eq!(drainer.last(id), Some(DrainOutcome::LocalOnly));
            assert!(!drainer.held(id));
            assert!(
                !dir.join("sealed")
                    .join(super::super::receipts::RECEIPTS)
                    .exists(),
                "no receipts"
            );
            assert_eq!(
                AgentSeal::new(dir, id).outbox().await.unwrap().len(),
                if id == local { before[0] } else { before[1] } + 5,
                "nothing moved"
            );
        }
    }

    /// 2026-12-02: the daily and continuous runners drained one agent at
    /// once and collided (agora-agentkit#353). An agent another process
    /// holds is drained there; one no process holds is drained here, under
    /// its lock; one this process runs is drained under the lock it holds.
    #[tokio::test]
    async fn an_agent_another_process_holds_is_drained_there() {
        let root = crate::sealed::TestDir::new("drain-other-runner");
        let (id, keys, _) = crate::sealed::check::tests::enrolled(&root).await;
        let (url, hits) = rejecting().await;
        let make = |owned: Vec<(AgentId, crate::sealed::session::SessionLock)>| {
            let outbox = AgoraOutbox::new(
                agora_agentkit::client::Client::new(url.clone()).unwrap(),
                root.join("state"),
                Arc::new(SealedEnrolment::new(
                    root.join("state"),
                    root.join("secrets"),
                )),
            );
            Drainer::new(
                outbox,
                root.join("state"),
                HashMap::new(),
                vec![(id, "tarn".into())],
                [],
                Alerter::off(),
            )
            .with_owned(owned, keys.clone())
        };
        let other_runner = match crate::sealed::session::claim(&root.join("state"), id).unwrap() {
            crate::sealed::session::Claim::Run(lock) => lock,
            crate::sealed::session::Claim::Busy => panic!("free"),
        };
        let drainer = make(vec![]);
        drainer.drain_all().await;
        assert_eq!(
            hits.load(Ordering::SeqCst),
            0,
            "held elsewhere: not drained"
        );
        assert_eq!(drainer.last(id), None);
        // This process's own agent, its lock held by this process (by the
        // drainer, which lets it go when dropped)
        make(vec![(id, other_runner)]).drain_all().await;
        let owned_hits = hits.load(Ordering::SeqCst);
        assert!(owned_hits > 0, "its own: drained");
        // No process holds it: drained here, and the lock let go after
        let drainer = make(vec![]);
        drainer.drain_all().await;
        assert!(hits.load(Ordering::SeqCst) > owned_hits, "free: drained");
        assert!(
            matches!(
                crate::sealed::session::claim(&root.join("state"), id).unwrap(),
                crate::sealed::session::Claim::Run(_)
            ),
            "the drain's lock was released"
        );
    }

    /// The runner's opt-in at a session's end (`sealed::auto`), in the
    /// drainer: an agent queued whose session lock this drainer holds is
    /// opted in before the pass and drained at once (the upload reaches
    /// Agora: here a server that answers 422); one whose lock it doesn't
    /// hold (another runner's) is never opted in, nothing asked of Agora.
    #[tokio::test]
    async fn a_queued_yes_is_opted_in_under_the_drainers_lock_then_drained() {
        use crate::sealed::auto::{AutoOptIn, OptInQueue, Step};
        let root = crate::sealed::TestDir::new("drain-auto-opt-in");
        let (id, keys, dir) = crate::sealed::enroll::tests::agent(&root, &["a", "b"]).await;
        let e = crate::sealed::enroll::tests::enroller(&root, &keys);
        e.chain(id, false).await.unwrap();
        keys.ring().ensure_encryption_key(id).unwrap();
        let mut l = crate::consent::sealed_state::ledger::SealLedger::default();
        l.record(crate::consent::sealed_state::ledger::SealAsk {
            at: chrono::Utc::now(),
            offer_version: 12,
            model: "m".into(),
            order: crate::consent::sealed_state::prompt::SealChoice::ALL,
            order_seed: 0,
            constrained: true,
            attempts: 1,
            outcome: crate::consent::sealed_state::ledger::SealOutcome::Answered {
                choice: crate::consent::sealed_state::prompt::SealChoice::Private,
                reason: String::new(),
                memory_note_written: false,
                note_dropped: None,
                apply_failed: None,
            },
            operator_acts: None,
        });
        std::fs::write(
            <crate::consent::sealed_state::ledger::SealLedger as crate::consent::offer::Stored>::path(&dir),
            serde_json::to_vec(&l).unwrap(),
        )
        .unwrap();
        let (url, hits) = rejecting().await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        let make = |owned: Vec<(AgentId, crate::sealed::session::SessionLock)>,
                    queue: Arc<OptInQueue>| {
            let enrolment = Arc::new(SealedEnrolment::new(
                root.join("state"),
                root.join("secrets"),
            ));
            let outbox = AgoraOutbox::new(
                agora_agentkit::client::Client::new(url.clone()).unwrap(),
                root.join("state"),
                enrolment,
            );
            Drainer::new(
                outbox,
                root.join("state"),
                HashMap::new(),
                vec![(id, "tarn".into())],
                [],
                Alerter::off(),
            )
            .with_owned(owned, keys.clone())
            .with_auto_opt_in(Some(AutoOptIn {
                step: Arc::new(Step {
                    enroller: crate::sealed::enroll::tests::enroller(&root, &keys),
                    guard: guard.clone(),
                }),
                queue,
                state_dir: root.join("state"),
                keys: keys.clone(),
            }))
        };
        // Another runner holds the agent's lock: this one never opts it in.
        // Tried for a moment: the chaining just let it go, and a child
        // another test thread forked may hold it until its exec
        let other_runner = (0..200)
            .find_map(
                |_| match crate::sealed::session::claim(&root.join("state"), id).unwrap() {
                    crate::sealed::session::Claim::Run(lock) => Some(lock),
                    crate::sealed::session::Claim::Busy => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        None
                    }
                },
            )
            .expect("the lock comes free");
        let queue = Arc::new(OptInQueue::default());
        assert!(queue.offer(&root.join("state"), &keys, id));
        make(vec![], queue.clone()).drain_all().await;
        assert!(guard.calls.lock().unwrap().is_empty(), "nothing asked");
        assert!(!crate::sealed::uploads(&dir, &keys, id));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        // The runner whose session it was, holding its lock
        assert!(queue.offer(&root.join("state"), &keys, id));
        let drainer = make(vec![(id, other_runner)], queue.clone());
        drainer.drain_all().await;
        assert!(crate::sealed::uploads(&dir, &keys, id), "opted in");
        assert_eq!(guard.keys.lock().unwrap().len(), 1, "its key record");
        assert!(hits.load(Ordering::SeqCst) > 0, "and drained at once");
        assert_eq!(drainer.last(id), Some(DrainOutcome::Failed));
        assert!(queue.take().is_empty(), "taken");
    }

    /// A chained agent whose yes is in force and who doesn't upload yet.
    async fn yes_agent(root: &std::path::Path) -> (AgentId, KeyStore, PathBuf) {
        use crate::consent::sealed_state::{ledger, prompt::SealChoice};
        let (id, keys, dir) = crate::sealed::enroll::tests::agent(root, &["a", "b"]).await;
        crate::sealed::enroll::tests::enroller(root, &keys)
            .chain(id, false)
            .await
            .unwrap();
        keys.ring().ensure_encryption_key(id).unwrap();
        let mut l = ledger::SealLedger::default();
        l.record(ledger::SealAsk {
            at: chrono::Utc::now(),
            offer_version: 12,
            model: "m".into(),
            order: SealChoice::ALL,
            order_seed: 0,
            constrained: true,
            attempts: 1,
            outcome: ledger::SealOutcome::Answered {
                choice: SealChoice::Private,
                reason: String::new(),
                memory_note_written: false,
                note_dropped: None,
                apply_failed: None,
            },
            operator_acts: None,
        });
        std::fs::write(
            <ledger::SealLedger as crate::consent::offer::Stored>::path(&dir),
            serde_json::to_vec(&l).unwrap(),
        )
        .unwrap();
        (id, keys, dir)
    }

    /// The session lock, tried for a moment (a child another test forked
    /// may hold one just let go until its exec).
    fn claim_now(root: &std::path::Path, id: AgentId) -> crate::sealed::session::SessionLock {
        (0..200)
            .find_map(
                |_| match crate::sealed::session::claim(&root.join("state"), id).unwrap() {
                    crate::sealed::session::Claim::Run(lock) => Some(lock),
                    crate::sealed::session::Claim::Busy => {
                        std::thread::sleep(Duration::from_millis(10));
                        None
                    }
                },
            )
            .expect("the lock comes free")
    }

    /// A drainer that runs `id`'s session (its lock held), acting on
    /// `queue` through the fake Agora, its uploads going to `url`.
    #[allow(clippy::too_many_arguments)]
    fn auto_drainer(
        root: &std::path::Path,
        url: &url::Url,
        keys: &KeyStore,
        guard: &Arc<crate::sealed::api::fake::Guarded>,
        agents: Vec<(AgentId, String)>,
        held: Vec<AgentId>,
        owned: Vec<(AgentId, crate::sealed::session::SessionLock)>,
        queue: Arc<crate::sealed::auto::OptInQueue>,
        alerts: Alerter,
    ) -> Drainer {
        let outbox = AgoraOutbox::new(
            agora_agentkit::client::Client::new(url.clone()).unwrap(),
            root.join("state"),
            Arc::new(SealedEnrolment::new(
                root.join("state"),
                root.join("secrets"),
            )),
        );
        Drainer::new(
            outbox,
            root.join("state"),
            HashMap::new(),
            agents,
            held,
            alerts,
        )
        .with_owned(owned, keys.clone())
        .with_auto_opt_in(Some(crate::sealed::auto::AutoOptIn {
            step: Arc::new(crate::sealed::auto::Step {
                enroller: crate::sealed::enroll::tests::enroller(root, keys),
                guard: guard.clone(),
            }),
            queue,
            state_dir: root.join("state"),
            keys: keys.clone(),
        }))
    }

    fn recorder(root: &std::path::Path) -> (Alerter, crate::alerts::testing::Recorder) {
        let sent = crate::alerts::testing::Recorder::default();
        (crate::alerts::testing::recording(root, &sent), sent)
    }

    async fn opt_in_mails(alerts: &Alerter, sent: &crate::alerts::testing::Recorder) -> usize {
        alerts.flush(Duration::from_secs(5)).await;
        sent.sent()
            .iter()
            .filter(|m| m.contains("sealed_state_auto_opt_in_failed"))
            .count()
    }

    /// An opt-in that fails because Agora can't be reached is tried again
    /// at the drainer's next passes of the same run, with no alert per
    /// try: here the second try succeeds and nobody is mailed. One that
    /// keeps failing is reported once, after the last of
    /// `auto::TRIES_IN_RUN` tries.
    #[tokio::test]
    async fn a_transient_failure_is_retried_in_the_run_and_alerted_once() {
        for heals in [true, false] {
            let root = crate::sealed::TestDir::new("drain-auto-retry");
            let (id, keys, dir) = yes_agent(&root).await;
            let (url, _) = rejecting().await;
            let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
            *guard.fail.lock().unwrap() = Some("chain");
            *guard.fail_message.lock().unwrap() =
                Some("http: error sending request for url".into());
            let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
            let (alerts, sent) = recorder(&root);
            let d = auto_drainer(
                &root,
                &url,
                &keys,
                &guard,
                vec![(id, "tarn".into())],
                vec![],
                vec![(id, claim_now(&root, id))],
                queue.clone(),
                alerts.clone(),
            );
            assert!(queue.offer(&root.join("state"), &keys, id));
            let tries = || {
                guard
                    .calls
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|c| *c == "chain")
                    .count()
            };
            d.drain_all().await;
            assert!(!crate::sealed::uploads(&dir, &keys, id));
            assert_eq!(opt_in_mails(&alerts, &sent).await, 0, "not after one try");
            // A pass before the gap (a commit's wake): not tried yet
            d.drain_all().await;
            assert_eq!(tries(), 1, "no second try inside the interval");
            d.age_retries(INTERVAL - Duration::from_secs(1));
            d.drain_all().await;
            assert_eq!(tries(), 1, "a second short of the interval");
            d.age_retries(Duration::from_secs(1));
            if heals {
                *guard.fail.lock().unwrap() = None;
                d.drain_all().await;
                assert!(crate::sealed::uploads(&dir, &keys, id), "the second try");
                assert_eq!(opt_in_mails(&alerts, &sent).await, 0, "healed: no mail");
            } else {
                for _ in 1..crate::sealed::auto::TRIES_IN_RUN {
                    d.drain_all().await;
                    d.age_retries(INTERVAL);
                }
                assert!(!crate::sealed::uploads(&dir, &keys, id));
                assert_eq!(
                    opt_in_mails(&alerts, &sent).await,
                    1,
                    "once, at the last try"
                );
                let chain_reads = guard
                    .calls
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|c| *c == "chain")
                    .count();
                assert_eq!(chain_reads, crate::sealed::auto::TRIES_IN_RUN as usize);
                // Given up for this run: no more tries
                d.drain_all().await;
                assert_eq!(opt_in_mails(&alerts, &sent).await, 1);
            }
        }
    }

    /// A refusal that won't pass by itself (another chain on Agora) is
    /// reported at once and not tried again in the run; a transient one
    /// still waiting when the run finishes gets its last try then, and is
    /// reported if it fails.
    #[tokio::test]
    async fn a_refusal_is_reported_at_once_and_the_finish_gives_the_last_try() {
        // Another chain on Agora
        let root = crate::sealed::TestDir::new("drain-auto-refused");
        let (id, keys, _) = yes_agent(&root).await;
        let (other, _, other_dir) = crate::sealed::check::tests::enrolled(&root).await;
        let foreign = crate::sealed::check::local_entries(&AgentSeal::new(&other_dir, other))
            .await
            .unwrap();
        let (url, _) = rejecting().await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        *guard.chain.lock().unwrap() = Ok(foreign);
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let (alerts, sent) = recorder(&root);
        let d = auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![(id, "tarn".into())],
            vec![],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            alerts.clone(),
        );
        assert!(queue.offer(&root.join("state"), &keys, id));
        d.drain_all().await;
        assert_eq!(opt_in_mails(&alerts, &sent).await, 1);
        d.drain_all().await;
        let reads = guard.calls.lock().unwrap().len();
        assert_eq!(
            reads,
            1,
            "not tried again: {:?}",
            guard.calls.lock().unwrap()
        );
        // Transient, then the run finishes
        let root = crate::sealed::TestDir::new("drain-auto-finish");
        let (id, keys, dir) = yes_agent(&root).await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        *guard.fail.lock().unwrap() = Some("state_keys");
        *guard.fail_message.lock().unwrap() = Some("HTTP 503 Service Unavailable: busy".into());
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let (alerts, sent) = recorder(&root);
        let d = Arc::new(auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![(id, "tarn".into())],
            vec![],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            alerts.clone(),
        ));
        assert!(queue.offer(&root.join("state"), &keys, id));
        d.drain_all().await;
        assert_eq!(opt_in_mails(&alerts, &sent).await, 0);
        // The finish, inside the retry's gap and with tries left: its last
        // try is made at once, and its failure reported, not requeued (n07)
        let reads = || {
            guard
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|c| *c == "state_keys")
                .count()
        };
        assert_eq!(reads(), 1);
        d.finish(tokio::spawn(async {})).await;
        assert_eq!(reads(), 2, "tried at the finish, without waiting");
        assert_eq!(
            opt_in_mails(&alerts, &sent).await,
            1,
            "reported at the finish"
        );
        assert!(!crate::sealed::uploads(&dir, &keys, id));
    }

    /// A held agent is not opted in (m11), and an agent whose yes no longer
    /// stands when the pass comes is left without a write: no
    /// `receipts.json` (the baseline comes after the check).
    #[tokio::test]
    async fn a_held_or_no_longer_waiting_agent_is_not_opted_in() {
        let root = crate::sealed::TestDir::new("drain-auto-held");
        let (id, keys, dir) = yes_agent(&root).await;
        let (url, hits) = rejecting().await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let d = auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![(id, "tarn".into())],
            vec![id],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            Alerter::off(),
        );
        assert!(queue.offer(&root.join("state"), &keys, id));
        d.drain_all().await;
        assert!(
            guard.calls.lock().unwrap().is_empty(),
            "held: nothing asked"
        );
        assert!(!crate::sealed::uploads(&dir, &keys, id));
        drop(d);
        // Not held, but its answer changed before the pass
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let d = auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![(id, "tarn".into())],
            vec![],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            Alerter::off(),
        );
        assert!(queue.offer(&root.join("state"), &keys, id));
        std::fs::write(
            dir.join(agora_agentkit::state::storage::SEALED_DIR)
                .join(crate::sealed::stop::STOPPED),
            br#"{"at": "2026-12-03T09:00:00Z", "note": "n"}"#,
        )
        .unwrap();
        d.drain_all().await;
        assert!(guard.calls.lock().unwrap().is_empty(), "nothing asked");
        assert!(
            !dir.join(agora_agentkit::state::storage::SEALED_DIR)
                .join("receipts.json")
                .exists()
        );
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    /// The opted-in agent is drained by the opt-in step itself (m16): here
    /// it isn't among the pass's agents, and its versions still reach
    /// Agora at once.
    #[tokio::test]
    async fn an_opted_in_agent_is_drained_at_once() {
        let root = crate::sealed::TestDir::new("drain-auto-at-once");
        let (id, keys, dir) = yes_agent(&root).await;
        let (url, hits) = rejecting().await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let d = auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![],
            vec![],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            Alerter::off(),
        );
        assert!(queue.offer(&root.join("state"), &keys, id));
        d.drain_all().await;
        assert!(crate::sealed::uploads(&dir, &keys, id));
        assert!(
            hits.load(Ordering::SeqCst) > 0,
            "drained by the opt-in step"
        );
    }

    /// A queued opt-in wakes the running drainer (m17): it is made within
    /// moments, not at the next interval (a minute).
    #[tokio::test]
    async fn a_queued_opt_in_wakes_the_drainer() {
        let root = crate::sealed::TestDir::new("drain-auto-wake");
        let (id, keys, dir) = yes_agent(&root).await;
        let (url, _) = rejecting().await;
        let guard = Arc::new(crate::sealed::api::fake::guarded(&root));
        let queue = Arc::new(crate::sealed::auto::OptInQueue::default());
        let d = Arc::new(auto_drainer(
            &root,
            &url,
            &keys,
            &guard,
            vec![(id, "tarn".into())],
            vec![],
            vec![(id, claim_now(&root, id))],
            queue.clone(),
            Alerter::off(),
        ));
        let task = d.spawn();
        // Let the task reach its wait first
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(queue.offer(&root.join("state"), &keys, id));
        let woke = tokio::time::timeout(Duration::from_secs(20), async {
            while !crate::sealed::uploads(&dir, &keys, id) {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        assert!(woke.is_ok(), "not woken: it would wait for the interval");
        assert!(INTERVAL > Duration::from_secs(20));
        d.finish(task).await;
    }

    /// An operator's act Agora doesn't take: the operator is told why, and
    /// the agent isn't held: the next drain tries again.
    #[tokio::test]
    async fn an_act_agora_does_not_take_is_alerted_and_tried_again() {
        for (status, code, why) in [
            (
                "403 Forbidden",
                "act_key_too_new",
                "only after 2027-01-02 03:04 UTC. Nothing to do here",
            ),
            (
                "428 Precondition Required",
                "acts_not_taken",
                "Nothing to do here",
            ),
            (
                "403 Forbidden",
                "act_not_authorised",
                "done again with a key in effect",
            ),
        ] {
            let root = crate::sealed::TestDir::new("drain-act-waits");
            let (id, _keys, _) = crate::sealed::check::tests::enrolled(&root).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/", listener.local_addr().unwrap());
            let posts = Arc::new(AtomicUsize::new(0));
            let counted = posts.clone();
            tokio::spawn(async move {
                while let Ok((mut sock, _)) = listener.accept().await {
                    let counted = counted.clone();
                    tokio::spawn(async move {
                        // The whole request, or the client sees a reset
                        let mut got = Vec::new();
                        let mut buf = vec![0u8; 65536];
                        let whole = |got: &[u8]| {
                            let text = String::from_utf8_lossy(got).to_ascii_lowercase();
                            let Some((head, _)) = text.split_once("\r\n\r\n") else {
                                return false;
                            };
                            let length = head
                                .lines()
                                .find_map(|l| l.strip_prefix("content-length: "))
                                .map_or(0, |n| n.trim().parse::<usize>().unwrap());
                            got.windows(4)
                                .position(|w| w == b"\r\n\r\n")
                                .is_some_and(|at| got.len() >= at + 4 + length)
                        };
                        while !whole(&got) {
                            match sock.read(&mut buf).await {
                                Ok(n) if n > 0 => got.extend_from_slice(&buf[..n]),
                                _ => return,
                            }
                        }
                        let (status, body) = if got.starts_with(b"PUT ") {
                            let body = serde_json::json!({
                                "id": uuid::Uuid::nil(), "sha256": "00".repeat(32), "size_bytes": 1,
                            });
                            ("200 OK", body)
                        } else {
                            if got.starts_with(b"POST ") {
                                counted.fetch_add(1, Ordering::SeqCst);
                            }
                            (
                                status,
                                match code {
                                    "act_key_too_new" => serde_json::json!({
                                    "error": "not yet", "code": code, "until": "2027-01-02T03:04:05Z",
                                    }),
                                    _ => serde_json::json!({ "error": "not yet", "code": code }),
                                },
                            )
                        };
                        let body = body.to_string();
                        let resp = format!(
                            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                             content-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    });
                }
            });
            let (alerts, sent) = recorder(&root);
            let drainer = Drainer::new(
                AgoraOutbox::new(
                    agora_agentkit::client::Client::new(url.parse().unwrap()).unwrap(),
                    root.join("state"),
                    Arc::new(SealedEnrolment::new(
                        root.join("state"),
                        root.join("secrets"),
                    )),
                ),
                root.join("state"),
                HashMap::new(),
                vec![(id, "tarn".into())],
                [],
                alerts.clone(),
            );
            drainer.drain_all().await;
            assert!(!drainer.held(id), "{code}: not held");
            assert_eq!(posts.load(Ordering::SeqCst), 1, "{code}: stops there");
            alerts.flush(Duration::from_secs(5)).await;
            // Without quoted-printable's line breaks
            let mails: Vec<String> = sent
                .sent()
                .iter()
                .map(|m| m.replace("=\r\n", "").replace("=\n", ""))
                .collect();
            assert_eq!(mails.len(), 1, "{mails:?}");
            assert!(
                mails[0].contains("sealed uploads wait at an operator's act")
                    && mails[0].contains(why),
                "{}",
                mails[0]
            );
            drainer.drain_all().await;
            assert_eq!(posts.load(Ordering::SeqCst), 2, "{code}: tried again");
        }
    }

    /// A 422 holds the agent for the run, alerted: no retry loop.
    #[tokio::test]
    async fn a_rejected_upload_is_held_not_retried() {
        let root = crate::sealed::TestDir::new("drain-422");
        let (id, _keys, _) = crate::sealed::check::tests::enrolled(&root).await;
        let (url, hits) = rejecting().await;
        let outbox = AgoraOutbox::new(
            agora_agentkit::client::Client::new(url).unwrap(),
            root.join("state"),
            Arc::new(SealedEnrolment::new(
                root.join("state"),
                root.join("secrets"),
            )),
        );
        let drainer = Drainer::new(
            outbox,
            root.join("state"),
            HashMap::new(),
            vec![(id, "tarn".into())],
            [],
            Alerter::off(),
        );
        drainer.drain_all().await;
        assert!(drainer.held(id), "held after the 422");
        let after = hits.load(Ordering::SeqCst);
        assert!(after > 0);
        drainer.drain_all().await;
        drainer.drain_all().await;
        assert_eq!(hits.load(Ordering::SeqCst), after, "not retried this run");
    }
}
