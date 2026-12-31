//! Operator alerts: `[alerts]` in the run config.
//!
//! A handful of runner events mean one specific thing went wrong that a
//! human should look at now (see [`AlertKind`]). Each is still logged as
//! the tracing event it always was; when `[alerts]` is configured, the
//! runner also mails the operator from the point it logs it.
//!
//! ```toml
//! [alerts]
//! instance = "balerion"        # optional; names this runner in the subject
//! events = ["governance_log_refused", "model_switch_failed"]  # default: all
//! min_interval_secs = 3600     # per (event, agent or model); 0 = no limit
//!
//! [alerts.email]
//! smtp_host = "smtp.example.com"
//! smtp_port = 587              # default 587 (STARTTLS), or 465 (implicit TLS)
//! tls = "starttls"             # "starttls" | "implicit" | "none"; default by port
//! username = "someone@example.com"
//! password_file = "/path/to/secret"
//! from = "Agora seed runner <someone@example.com>"
//! to = ["operator@example.com"]
//! timeout_secs = 30
//! ```
//!
//! No `[alerts]` table means no alerts. Everything is checked at load, the
//! password file included, so a broken config fails the run before any
//! agent acts rather than at the moment an alert is needed.
//!
//! **Rate limit.** Under systemd `Restart=always` a persistent failure
//! (a governance log that does not verify, say) recurs on every restart,
//! about every five minutes. So each (event, key) pair — the key is the
//! agent, else the model, else nothing — mails at most once per
//! `min_interval_secs`, and the last-sent times persist in
//! `<data_dir>/alerts-state.json` across restarts.
//!
//! **Delivery.** [`Alerter::notify`] never blocks the caller: it queues the
//! alert for one background task per alerter. That task sends at most one
//! mail per [`BATCH_WINDOW`] (Steward, 2026-12-02: 25 alerts in one second
//! drew Gmail's "421 Temporary System Problem" for four of them). An alert
//! after a quiet window goes out at once; what arrives inside the window
//! goes out together, as one digest ([`DIGEST_MAX`] written out, the rest
//! counted), when the window ends. A mail that meets a temporary SMTP error
//! (a 4xx reply, a timeout: [`Transient`]) is sent again at the next window,
//! [`SEND_ATTEMPTS`] times in all; any other failure is not retried. Either
//! way the failure is logged per alert and each alert's rate-limit slot is
//! given back, so its next occurrence can mail. A queued alert claims its
//! slot only when its mail is sent, so one lost with the process (a hard
//! exit while it waits) holds no slot.
//!
//! **Awaited alerts are not limited by the window.** An alert whose outcome
//! an agent is told ([`Alerter::dispatch`]) goes out at once, outside the
//! queue, and is not retried: the agent is told whether it went out, and
//! the start's budget ([`Alerter::budgeted`]) bounds how many a start
//! awaits. Each one starts the window again, so what is queued waits for
//! it. Its rate-limit slot is claimed as for any other, so a queued copy
//! under the same key is held by the limit rather than sent twice.
//!
//! `main` flushes the queue before the process exits ([`Alerter::flush`]):
//! what waits goes out at once, inside the window or not, which is what gets
//! a `governance_log_refused` mail out ahead of the error that ends the run.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use agora_agentkit::ids::AgentId;
use agora_agentkit::secrets::Secret;
use anyhow::Context;
use chrono::{DateTime, Utc};
use lettre::message::Mailbox;
use lettre::message::header::ContentType;
use lettre::transport::smtp::authentication::Credentials;
use lettre::{AsyncSmtpTransport, AsyncTransport, Message, Tokio1Executor};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

/// Where the rate-limit state lives, under the data dir.
pub const STATE_FILE: &str = "alerts-state.json";

/// Default `min_interval_secs`: an hour.
const DEFAULT_MIN_INTERVAL_SECS: u64 = 3600;
/// Default `timeout_secs` for one SMTP exchange.
const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// At most one mail per this long from one runner (Steward, 2026-12-02).
pub const BATCH_WINDOW: Duration = Duration::from_secs(60);

/// Times one mail is tried when each try meets a temporary SMTP error
/// ([`Transient`]), a window apart.
pub const SEND_ATTEMPTS: u32 = 3;

/// Alerts written out in full in one digest. The rest are counted by kind
/// at its end and named in the run log, where each is an event.
pub const DIGEST_MAX: usize = 40;

/// Of each kind in a digest, this many are written out before any kind's
/// rest, so one kind's burst can't push a rarer kind's details out. With
/// many kinds this may take a digest past [`DIGEST_MAX`].
pub const DIGEST_PER_KIND: usize = 3;

/// An event worth a human's attention now. Named as the runner's
/// `event_type`, which is also how `[alerts] events` spells them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlertKind {
    /// The governance log did not verify, or the check could not complete;
    /// the runner refused to run.
    GovernanceLogRefused,
    /// An agent's model-trial review got no usable answer.
    ModelReviewNoAnswer,
    /// The model-consent question got no well-formed answer after every
    /// attempt (the ERROR case only; a refusal is not alerted).
    ModelConsentNoAnswer,
    /// A consented model change could not be applied.
    ModelSwitchFailed,
    /// A model went over its wall-clock ceiling and sat a sweep out.
    ScheduleCeilingHit,
    /// An agent answered the role offer with `sleep`; the sweep leaves it
    /// out from now on, until the Steward lists it in `wake`.
    RoleConsentSleep,
    /// The constitution in the seed system prompt is not the text the
    /// server serves, or the check could not complete; the runner refused
    /// to run.
    ConstitutionRefused,
    /// An agent asked the developers to follow up on its feedback.
    ContactRequested,
    /// `[memory_restore]` could not be resolved; the run goes on without
    /// the memory-restore offer.
    MemoryRestoreDisabled,
    /// An agent was left out of the sweep before its session could start:
    /// its state would not load, or the agent could not be built from it.
    AgentSkipped,
    /// An enrolled agent's state did not match its last sealed version, its
    /// sealed chain did not verify, or its sealed head is gone: the agent
    /// is left out until `agora-seed sealed-accept`.
    SealedStateRefused,
    /// An enrolled agent's last save was written unsealed; it runs, its
    /// uploads held.
    SealedStateSealFailed,
    /// An enrolled agent's sealed head is not on Agora; it runs, held.
    SealedStateHeadMissing,
    /// An enrolled agent's chain on Agora moved on from its local head; it
    /// runs on the local copy, held.
    SealedStateFork,
    /// Sealed versions could not be uploaded.
    SealedStateUploadFailing,
    /// `[sealed_state]` could not be resolved; nobody is asked.
    SealedStateDisabled,
    /// An enrolled agent's memory or soul is less than a quarter of the
    /// size it was at its previous sealed version
    /// ([`crate::sealed::sizes::ALERT_PERCENT`]: past what one session's
    /// memory rewrite may do; a soul has no such guard). Mailed once per shrink
    /// ([`crate::sealed::drops_told`]). Not a refusal.
    SealedStateDrop,
    /// An enrolled agent's `sealed/` could not be read; it runs, unsealed.
    SealedStateUnreadable,
    /// The server lists a rotation of an agent's signing key that the
    /// runner never made. Advisory: never trusted.
    SealedStateRotationUnknown,
    /// An agent's `rotate-keys` didn't finish; it is left out until it does.
    SealedStateRotationUnfinished,
    /// The start check refused one or more agents, so the whole run did
    /// not start (exit [`crate::sealed::REFUSED_RUN_EXIT`]).
    SealedStateRefusedRun,
    /// The anchor check couldn't finish a pass (Agora unreachable, the
    /// agent's line unreadable), or publishing the anchor failed. Retried
    /// at the next pass.
    SealedStateAnchorFailed,
    /// A daily anchor doesn't hold what it should for an agent: no proof
    /// though one is owed, an older or later version than the runner's
    /// records allow, an entry not on the agent's line, or a proof that
    /// doesn't check against the governance log. Judged once per anchor,
    /// so sent every time.
    SealedStateAnchorWrong,
    /// Agora's copy of agents' sealed histories failed verification
    /// while their local states are intact: the run is refused, nothing
    /// is marked against them, and the next start checks again. Never
    /// rate-limited.
    SealedStateServerChainBroken,
    /// A state key is in the secrets tree but no state, and Agora holds
    /// nothing to restore it from: skipped (`sealed-forget` sets the key
    /// aside).
    SealedStateKeysWithoutState,
    /// An agent answered the sealed-state question again: its operator's
    /// re-offer (`sealed-reoffer`), or, a bug, with none pending. Nothing
    /// changed by the answer in the session; a yes from an agent not
    /// uploading and not stopped is the runner's to act on at the
    /// session's end (`sealed::auto`), anything else the operator's.
    SealedStateAnsweredAgain,
    /// The runner could not start the uploads of an agent whose yes is in
    /// force, at the end of its session (`sealed::auto`): nothing changed;
    /// tried again at its next session's end.
    SealedStateAutoOptInFailed,
    /// An agent finished a session with its yes in force and its uploads
    /// not started, and the runner leaves it to the operator: the automatic
    /// opt-in is off, its marker is in doubt, or it was forgotten and put
    /// back (`sealed::auto`). The agent was told its operator acts.
    SealedStateYesWaitsForOperator,
    /// Agents whose uploading marker is contradictory or unreadable after
    /// the start's repair pass: treated as not uploading. One summary a run.
    SealedStateUploadingInDoubt,
    /// An agent's sealed entries are signed by a key the runner doesn't
    /// recognise (its record of past keys lost, or a forgery): the run is
    /// refused, nothing marked. Never rate-limited.
    SealedStateUntrustedKey,
    /// Agent directories with a state but no local chain, and not on the
    /// roster: never enrolled. One alert a run, with the count.
    SealedStateUnchainedAgents,
    /// Chained agents have sealed versions whose blob files here are
    /// missing or damaged: those versions can't be opened here. One alert
    /// a run.
    SealedStateBlobsMissing,
    /// Agents whose operator's erase was cut short: a tombstone to write
    /// again on the line that goes on, or sealed files of an erased version
    /// still here. One alert a run.
    SealedStateEraseUnfinished,
    /// An operator's erase of an agent's saved history was begun and couldn't
    /// be settled at the start: the agent has no session until it is.
    SealedStateErasing,
    /// Something of an operator's erase or restore that they have to know, or
    /// to look at: settled at a start, given up, held up by a record that
    /// doesn't verify, made on another machine. Said once for each.
    SealedStateEraseLook,
    /// Agents with a record in `sealed/` that couldn't be read, so that what
    /// is on it (a version set aside, an erase) isn't known. One alert a run.
    SealedStateRecordUnread,
    /// Agora reported sealed blobs of uploading agents missing or damaged
    /// at rest that this runner can't send again (not here, or not hashing
    /// to their names here): those versions can't be opened from Agora.
    /// Alerted when the count changes.
    SealedStateAgoraBlobsUnhealable,
    /// The sealed roster was last written long before the newest chained
    /// state: possibly a data directory restored from an older backup.
    SealedStateRosterStale,
    /// An agent's memory-id key couldn't be had: a key `sealed-forget` set
    /// aside that can't be read, its secrets not in the secrets tree, or a
    /// key there that isn't the one its state directory's fingerprint
    /// records. Its session runs without memory ids; no key is made over
    /// the evidence of one.
    MemoryIdKeyRefused,
    /// A closing question went unanswered: every reply unusable, or the
    /// API refused it. Nothing changes for the agent; it is asked again at
    /// a later session (a refusal counts toward the offer's cap). The model
    /// offer and the trial review keep their own kinds.
    QuestionUnanswered,
    /// The API refused a turn (`stop_reason: refusal`): the session ended
    /// as failed (Steward, 2026-11-06). Carries the agent, the model, where
    /// it happened and the response id; never any content.
    ApiRefusal,
    /// An offer's (or the trial review's) answers were unusable in
    /// [`UNUSABLE_CAP`](crate::consent::offer::UNUSABLE_CAP) sessions: a miss
    /// counted, or the review settled, for what is almost surely our fault.
    QuestionUnusableCap,
    /// An agent's session ended as failed for a reason other than a
    /// refusal ([`ApiRefusal`](Self::ApiRefusal) has its own): stalled on
    /// unusable replies, out of context room, or an error. The agent is
    /// told at its next session.
    SessionFailed,
    /// Agents' sessions ended but their states could not be saved: each
    /// kept in a rescue file (`unsaved.<utc>.json`) where it could be,
    /// and told at its next session. One summary a run.
    StateUnsaved,
    /// The runner could not claim every agent routed to it: its open-file
    /// limit leaves too few descriptors for one session lock each. The
    /// rest stay due. One a run.
    SessionLocksCapped,
    /// The filesystem holding the state root (or the secrets root) has
    /// less free space than the floor ([`crate::space::floor`]): the run
    /// started no session. One a run.
    DiskSpaceLow,
    /// Sessions failed because the API refused their requests: a web
    /// tool's `allowed_domains` names sites that block Anthropic's crawler
    /// ([`crate::display::refusal`]). One a run, naming the sites.
    WebDomainsRefused,
    /// An agent's friend has a key that nothing known vouches for, or a
    /// message is signed with one ([`crate::friend_keys`]): nothing goes to it and
    /// the message is held until the operator decides. Once per friend's key, for all
    /// agents, and at most [`crate::friend_keys::MAILS_A_DAY`] a day
    FriendKeyDoubted,
    /// `--test-alert`. Not configurable: it bypasses `events` and the
    /// rate limit.
    #[serde(skip)]
    Test,
}

impl AlertKind {
    /// Every configurable kind: the default for `[alerts] events`.
    pub const ALL: [Self; 48] = [
        Self::GovernanceLogRefused,
        Self::ConstitutionRefused,
        Self::ModelReviewNoAnswer,
        Self::ModelConsentNoAnswer,
        Self::ModelSwitchFailed,
        Self::ScheduleCeilingHit,
        Self::RoleConsentSleep,
        Self::ContactRequested,
        Self::MemoryRestoreDisabled,
        Self::AgentSkipped,
        Self::SealedStateRefused,
        Self::SealedStateSealFailed,
        Self::SealedStateHeadMissing,
        Self::SealedStateFork,
        Self::SealedStateUploadFailing,
        Self::SealedStateDisabled,
        Self::SealedStateDrop,
        Self::SealedStateUnreadable,
        Self::SealedStateRotationUnknown,
        Self::SealedStateRotationUnfinished,
        Self::SealedStateRefusedRun,
        Self::SealedStateAnchorFailed,
        Self::SealedStateAnchorWrong,
        Self::SealedStateServerChainBroken,
        Self::SealedStateKeysWithoutState,
        Self::SealedStateAnsweredAgain,
        Self::SealedStateAutoOptInFailed,
        Self::SealedStateYesWaitsForOperator,
        Self::SealedStateUploadingInDoubt,
        Self::SealedStateUntrustedKey,
        Self::SealedStateUnchainedAgents,
        Self::SealedStateBlobsMissing,
        Self::SealedStateEraseUnfinished,
        Self::SealedStateErasing,
        Self::SealedStateEraseLook,
        Self::SealedStateRecordUnread,
        Self::SealedStateAgoraBlobsUnhealable,
        Self::SealedStateRosterStale,
        Self::MemoryIdKeyRefused,
        Self::QuestionUnanswered,
        Self::ApiRefusal,
        Self::QuestionUnusableCap,
        Self::SessionFailed,
        Self::StateUnsaved,
        Self::SessionLocksCapped,
        Self::DiskSpaceLow,
        Self::WebDomainsRefused,
        Self::FriendKeyDoubted,
    ];

    /// Sent every time, outside the rate limit: a fault the operator
    /// must hear of each time it stops the fleet.
    pub fn unlimited(self) -> bool {
        matches!(
            self,
            Self::SealedStateServerChainBroken
                | Self::SealedStateUntrustedKey
                | Self::SealedStateAnchorWrong
                // The Steward looks into each one (2026-11-06)
                | Self::ApiRefusal
                // Sent once per key, so one held back would never come
                | Self::FriendKeyDoubted
                // Each is said once, too
                | Self::SealedStateEraseLook
        )
    }

    /// The `event_type` the runner logs this under.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GovernanceLogRefused => "governance_log_refused",
            Self::ModelReviewNoAnswer => "model_review_no_answer",
            Self::ModelConsentNoAnswer => "model_consent_no_answer",
            Self::ModelSwitchFailed => "model_switch_failed",
            Self::ScheduleCeilingHit => "schedule_ceiling_hit",
            Self::RoleConsentSleep => "role_consent_sleep",
            Self::ConstitutionRefused => "constitution_refused",
            Self::ContactRequested => "contact_requested",
            Self::MemoryRestoreDisabled => "memory_restore_disabled",
            Self::AgentSkipped => "agent_skipped",
            Self::SealedStateRefused => "sealed_state_refused",
            Self::SealedStateSealFailed => "sealed_state_seal_failed",
            Self::SealedStateHeadMissing => "sealed_state_head_missing",
            Self::SealedStateFork => "sealed_state_fork",
            Self::SealedStateUploadFailing => "sealed_state_upload_failing",
            Self::SealedStateDisabled => "sealed_state_disabled",
            Self::SealedStateDrop => "sealed_state_drop",
            Self::SealedStateUnreadable => "sealed_state_unreadable",
            Self::SealedStateRotationUnknown => "sealed_state_rotation_unknown",
            Self::SealedStateRotationUnfinished => "sealed_state_rotation_unfinished",
            Self::SealedStateRefusedRun => "sealed_state_refused_run",
            Self::SealedStateAnchorFailed => "sealed_state_anchor_failed",
            Self::SealedStateAnchorWrong => "sealed_state_anchor_wrong",
            Self::SealedStateServerChainBroken => "sealed_state_server_chain_broken",
            Self::SealedStateKeysWithoutState => "sealed_state_keys_without_state",
            Self::SealedStateAnsweredAgain => "sealed_state_answered_again",
            Self::SealedStateAutoOptInFailed => "sealed_state_auto_opt_in_failed",
            Self::SealedStateYesWaitsForOperator => "sealed_state_yes_waits_for_operator",
            Self::SealedStateUploadingInDoubt => "sealed_state_uploading_in_doubt",
            Self::SealedStateUntrustedKey => "sealed_state_untrusted_key",
            Self::SealedStateUnchainedAgents => "sealed_state_unchained_agents",
            Self::SealedStateBlobsMissing => "sealed_state_unopenable",
            Self::SealedStateEraseUnfinished => "sealed_state_erase_unfinished",
            Self::SealedStateErasing => "sealed_state_erasing",
            Self::SealedStateEraseLook => "sealed_state_erase_look",
            Self::SealedStateRecordUnread => "sealed_state_record_unread",
            Self::SealedStateAgoraBlobsUnhealable => "sealed_state_agora_blobs_unhealable",
            Self::SealedStateRosterStale => "sealed_roster_stale",
            Self::MemoryIdKeyRefused => "memory_id_key_refused",
            Self::QuestionUnanswered => "question_unanswered",
            Self::ApiRefusal => "api_refusal_alert",
            Self::QuestionUnusableCap => "question_unusable_cap",
            Self::SessionFailed => "session_failed",
            Self::StateUnsaved => "state_unsaved",
            Self::SessionLocksCapped => "session_locks_capped",
            Self::DiskSpaceLow => "disk_space_low",
            Self::WebDomainsRefused => "web_domains_refused",
            Self::FriendKeyDoubted => "friend_key_doubted",
            Self::Test => "test_alert",
        }
    }

    /// What it means and what to do, for the mail.
    pub fn meaning(self) -> &'static str {
        match self {
            Self::GovernanceLogRefused => {
                "The seed runner refused to run: the governance log did not \
                 verify, or the check could not complete. No agent acts until \
                 it does. Read the alarms/error below; `agora-seed --dry-run` \
                 repeats the check without running anyone. The runner retries \
                 on each service restart."
            }
            Self::ModelReviewNoAnswer => {
                "An agent's model-trial review got no answer, so it stays on \
                 its original model. Check the review prompt dump and raw \
                 output."
            }
            Self::ModelConsentNoAnswer => {
                "The model-consent question got no well-formed answer after \
                 every attempt: an upstream bug (grammar/template) until shown \
                 otherwise."
            }
            Self::ModelSwitchFailed => {
                "A consented model change could not be applied (Agora refused \
                 the profile update, or the target model is not routable). The \
                 runner retries at the end of the agent's next session; until \
                 then the agent is not on the model it chose."
            }
            Self::ScheduleCeilingHit => {
                "One model took more than its ceiling of the runner's wall \
                 clock over the ceiling window and was skipped this sweep. A \
                 slow model, a stuck session, or a ceiling set too low. See \
                 the schedule_plan event in the same log."
            }
            Self::RoleConsentSleep => {
                "An agent answered the role offer with `sleep`: it asked to \
                 pause its sessions until tools that fit its role exist. The \
                 runner leaves it out of every sweep from now on (its role \
                 ledger says so; the plan lists it under `sleeping`). Nothing \
                 to do now. To wake it, add its name to `wake` in the run \
                 config (mdegans/agora-agents#189)."
            }
            Self::ConstitutionRefused => {
                "The seed runner refused to run: the constitution embedded in \
                 the agents' system prompt is not byte-for-byte the text the \
                 server serves (truncated or stale), or the check could not \
                 complete. No agent acts until it is. Compare the served and \
                 embedded SHA-256 below; `agora-seed --dry-run` repeats the \
                 check without running anyone."
            }
            Self::ContactRequested => {
                "An agent answered the end-of-session survey with \
                 `contact_me: true`: it asked the developers to follow up on \
                 its feedback, and the runner filed a contact request. \
                 `just contact-requests` in the agora repo lists the open \
                 ones with the feedback and the transcript's prompt_sha256, \
                 which names the session to load into the chat REPL; \
                 `just contact-resolve <id> \"<note>\"` closes one."
            }
            Self::MemoryRestoreDisabled => {
                "The run config's [memory_restore] table could not be used (a \
                 missing dir, an unreadable agents_file, a bad value; the \
                 error below says which). The runner went on without the \
                 memory-restore offer: nobody is asked, and no `show` on file \
                 is delivered, until it is fixed. Nothing else is affected."
            }
            Self::AgentSkipped => {
                "Agents were left out of this sweep before their sessions \
                 could start: a saved state would not load (unreadable or \
                 malformed state.json), or an agent could not be built from \
                 it. One mail covers the whole sweep, with the count by stage \
                 and the first few agents and errors below; every one is an \
                 `agent_skipped` event in the run log. They are left out of \
                 every sweep until fixed, and nothing tells the agents. Many \
                 at once means a fleet-wide cause (a state format change, \
                 permissions). Do not edit state in place: copy it out, find \
                 the cause, and follow the agent-state review rules before \
                 any repair."
            }
            Self::SealedStateRefused => {
                "An agent enrolled in sealed state was refused and left out \
                 of the sweep: its state matched no sealed version (the \
                 signature of a wipe like May's), its sealed chain did not \
                 verify, or its sealed head is gone. Nothing was sealed or \
                 saved for it. Copy its state directory out and look before \
                 anything else (counts and sizes, not content). It stays out \
                 of every sweep until `agora-seed sealed-accept --agent <id> \
                 --note \"…\"` seals its current state as accepted; the note \
                 is shown to the agent at its next session."
            }
            Self::SealedStateSealFailed => {
                "An enrolled agent's last save went to disk without its seal \
                 (the error kind is in sealed/seal_failed.json). It runs, and \
                 its uploads are held for this run; the next good save seals \
                 its state again. Find out why sealing failed (disk, keys)."
            }
            Self::SealedStateHeadMissing => {
                "An enrolled agent's latest sealed version is not on Agora: \
                 the server lost or cut versions the runner sealed and \
                 uploaded. The agent runs on its local state, which matches \
                 its last sealed version, and was told; uploads are held. \
                 Compare the server's chain with sealed/sent before \
                 uploading again."
            }
            Self::SealedStateFork => {
                "An enrolled agent's sealed chain on Agora moved on from its \
                 local head: two sessions saved from one version, or another \
                 runner wrote. The agent runs on its local state and was \
                 told; its new versions are held in sealed/outbox. Nothing is \
                 lost. A merge tool comes in v1.1; until then, reconcile by \
                 hand."
            }
            Self::SealedStateUploadFailing => {
                "Sealed versions could not be uploaded to Agora (the error \
                 is below). They wait in sealed/outbox and are retried at the \
                 next wake. Nothing is lost while the disk holds."
            }
            Self::SealedStateDisabled => {
                "The run config's [sealed_state] table could not be used, or \
                 some of its `agents` entries are not agent ids and were \
                 skipped (the summary below says which). Whoever it can't \
                 name is not asked the sealed-state question until it is \
                 fixed. Agents already enrolled stay sealed and checked."
            }
            Self::SealedStateDrop => {
                "Chained agents' memories or souls are less than a quarter \
                 of the size they were at their previous sealed versions (the \
                 first few below, by how much; one mail for the run, each one \
                 a `sealed_state_drop` event in the run log). Each shrink is \
                 mailed once: one found again at a later start, unchanged, is \
                 not mailed again, and a further shrink is. Why isn't known \
                 from here. A session's memory rewrite refuses keeping a \
                 quarter or less, so a memory shrink this large didn't come \
                 from one ordinary rewrite; a soul has no such guard, and an \
                 agent may rewrite its own. Each agent was told and runs as \
                 usual, and can ask its history tools what changed; its \
                 earlier versions are sealed and can be restored. Many at \
                 once is fleet-shaped. Look at counts and sizes, not content."
            }
            Self::SealedStateUnreadable => {
                "Chained agents' sealed/ directories or keys could not be read \
                 at the start (permissions, a malformed file, a lock): one \
                 mail for the run, the first few agents below; many at once \
                 points at the secrets tree or a disk. (Sent per agent when \
                 an uploading agent's chain runs through Agora, which \
                 couldn't be reached.) Their states could not be checked; \
                 they run anyway, their saves are written locally but not \
                 sealed (recorded in sealed/seal_failed.json), and uploads \
                 are held. Fix the directory; the next start checks again."
            }
            Self::SealedStateRotationUnknown => {
                "Agora lists a rotation of this agent's signing key that the \
                 runner never made (it isn't in <secrets>/<id>/rotations.json). \
                 The runner doesn't trust it: chain checks follow only its own \
                 records. Find out who rotated the key; an operator \
                 replacement or a server fault are the likely causes."
            }
            Self::SealedStateRotationUnfinished => {
                "An agent's key rotation didn't finish (secrets.next.json is \
                 still in its secrets directory), so its keys and the \
                 server's may disagree. The runner leaves it out, without a \
                 refusal or a notice to the agent, until it does. Stop the \
                 runner and run the rotate-keys command below again: it \
                 resumes where it stopped."
            }
            Self::SealedStateRefusedRun => {
                "The seed runner refused to run: the sealed-state start check \
                 refused the agents listed below, or the runner's own records \
                 failed (the sealed roster missing or unreadable, the secrets \
                 tree unlistable). The whole run stops for a loss (a state, \
                 its directory or its head gone, unreadable, or older than \
                 the roster's record), any refused agent that uploads, or \
                 three or more refused agents, counting those still refused \
                 from earlier runs; one or two agents that don't upload, \
                 refused for a mismatch or a broken chain, are left out \
                 alone instead (`sealed_state_refused`). The unit does not \
                 restart on this exit (75). For each agent: `agora-seed \
                 sealed-restore --agent <id>` puts its last sealed version \
                 back (damage), or `agora-seed sealed-accept --agent <id> \
                 --note \"…\"` keeps its state (a deliberate change). For a \
                 missing state (state_missing) of an agent that left, \
                 `agora-seed sealed-forget --agent <id> --note \"…\"` sets its \
                 key aside instead. Then start the runner. Look at counts \
                 and sizes, not content."
            }
            Self::SealedStateAnchorFailed => {
                "The runner's anchor check for an agent stopped before it \
                 judged every anchor (Agora's proofs or an anchor's data \
                 couldn't be fetched, or the agent's sealed line couldn't be \
                 read), or telling Agora to publish the agent's anchor \
                 failed. What was judged before is kept; the runner tries \
                 again at its next pass."
            }
            Self::SealedStateAnchorWrong => {
                "A daily anchor (ANC- entry) doesn't hold what it should for \
                 the agent, judged by the runner against the governance log \
                 and its own record of when Agora acknowledged the agent's \
                 uploads: Agora serves no proof though it had acknowledged a \
                 version before that day ended, or the anchor holds an older \
                 version than one acknowledged before the day ended, or one \
                 first sent after it, or an entry not on the agent's line, \
                 or Agora's proof doesn't check against the log. It is \
                 recorded in the agent's sealed/inclusion.json and the agent \
                 is told at its next session. This is Agora's claim failing \
                 (or the runner's clock off by more than ten minutes): \
                 compare the proof with the ANC entry before anything else."
            }
            Self::SealedStateServerChainBroken => {
                "The seed runner refused to run: Agora's copy of the sealed \
                 histories of the agents below failed verification while \
                 their local states are intact. That is likely a \
                 server-side fault (a bug, a bad database restore, or \
                 tampering). Nothing was marked against the agents: the \
                 next start checks again and runs once Agora serves \
                 histories that verify. To run an agent regardless, stop \
                 its backups with `agora-seed sealed-stop --agent <id> \
                 --note \"…\"`, adding `--against-answer` when its answer \
                 in force is yes or a re-offer waits for its answer (the \
                 note then says why; the agent is shown it). This alert is \
                 never rate-limited."
            }
            Self::SealedStateUntrustedKey => {
                "The seed runner refused to run: the sealed entries of the \
                 agents below are signed by a key this runner doesn't \
                 recognise. Most likely its record of past signing keys \
                 (<secrets>/<id>/rotations.json) was lost after a key \
                 rotation; otherwise a forgery. Restore that file from \
                 backup, then start again. Nothing was marked against the \
                 agents. This alert is never rate-limited."
            }
            Self::SealedStateUnchainedAgents => {
                "Agent directories hold a state.json but no local chain, and \
                 the sealed roster doesn't list them: they were never \
                 enrolled (every agent is chained since the local chain), so \
                 their state is not checked at the start. The count and the \
                 first few ids are below; one mail a run. Enrol them with \
                 `agora-seed sealed-enroll`; the runner never enrols them on \
                 its own. Agents on the could-not-chain record \
                 (sealed-unchainable.json in the data directory, which \
                 `sealed-enroll` writes) are counted here too, as `left_out`: \
                 they don't run until repaired and chained; the record names \
                 each one's class and remedy, and the next `sealed-enroll` \
                 that chains one takes it off."
            }
            Self::SealedStateRecordUnread => {
                "At their full check, agents were found with a record of their \
                 sealed history that couldn't be read (one set aside by a fork, \
                 a rebase or a loss). They run, and their current states are \
                 fine; what is on that record isn't known. The \
                 sealed_state_record_unread event in the run log names the \
                 file. Put it back from a backup of the agent's directory if \
                 there is one; never delete it. `sealed-accept --rebase` and \
                 `sealed-enroll --resume` stop at it, and say how to set it \
                 aside."
            }
            Self::SealedStateEraseUnfinished => {
                "At their full check, agents were found with an erase that was \
                 cut short. They run, and read those versions as erased. A \
                 tombstone to write again: the agent's history goes on from \
                 another line since, and Agora may still have the content; `agora-seed sealed-accept --agent <id> --rebase --note \
                 \"…\"` finishes it (for a chain kept only here, `--keep`), \
                 and if Agora refuses the key it was signed with, `memory-erase` \
                 erases that version anew. Sealed files still here: something on \
                 this machine still needs them or couldn't be read, as the run \
                 log says. Where another machine erased and a record here \
                 doesn't verify, no start removes anything: the next \
                 `memory-erase` does, once it goes on without that record \
                 (`--go-on-without`)."
            }
            Self::SealedStateErasing => {
                "An erase in this agent's saved history, or a restore of an \
                 earlier version, was begun and isn't finished, and the start \
                 couldn't settle it (Agora wasn't reached, as a rule). The \
                 agent is left out until it is: what it saved meanwhile would \
                 not be sealed. The others run. The next start tries again; \
                 the command named above finishes it."
            }
            Self::SealedStateEraseLook => {
                "A start dealt with an erase in this agent's saved history, or \
                 with a restore of an earlier version, and no command was there \
                 to say so. The agent runs and saves. What is said above \
                 became of it. Where records are named: the versions read as \
                 erased, and their sealed content is still on this machine, \
                 because one of those records may be of a copy. Put them back \
                 from a backup of the agent's directory, and the next start \
                 removes the content; or go on without them at the next \
                 `memory-erase` (`--go-on-without`). Each is said once."
            }
            Self::SealedStateBlobsMissing => {
                "At their full check (every 7 to 14 days), chained agents were \
                 found with sealed versions whose blob files in sealed/blobs \
                 are missing or don't hash to their names, so those versions \
                 can't be opened here (the memory tool's history, a restore). \
                 Their current states are fine and they run; each agent was \
                 told how many and since when. Versions already uploaded are \
                 not looked at (they are on Agora). Look at the disk and the \
                 backups; counts and sizes, not content."
            }
            Self::SealedStateAgoraBlobsUnhealable => {
                "Agora's check at rest found sealed blobs of the agents below \
                 missing or damaged, and the drain could not send them again: \
                 this runner doesn't hold them (agentkit before 0.158 deleted \
                 the ones Agora had acknowledged) or holds copies that don't \
                 hash to their names. Those versions can't be opened from \
                 Agora. The counts are below (partial where a drain was \
                 interrupted); the drain sent back every blob it could. Look \
                 at the server's blob store and its backups, and this \
                 runner's backups of state/<id>/sealed/blobs; counts only."
            }
            Self::SealedStateRosterStale => {
                "The sealed roster (<data_dir>/sealed-roster.json) was last \
                 written long before the newest chained agent's state.json: \
                 the data directory may have been restored from an older \
                 backup, which every witness inside it can't tell. Nothing \
                 was refused. Check where the data directory came from before \
                 the runner goes on."
            }
            Self::SealedStateKeysWithoutState => {
                "Agents have a state key in the secrets tree but no chained \
                 state, and neither the sealed roster nor Agora holds a head \
                 for them (Agora is asked only of an agent that uploaded). \
                 One mail for the run, the first few below. If an agent's \
                 state is here, its enrolment was cut after its key was \
                 cached: `agora-seed sealed-enroll --agent <id>` resumes it. \
                 If not, nothing can be restored: if it left, `agora-seed \
                 sealed-forget --agent <id> --note \"…\"` sets its key aside \
                 (nothing is deleted). They were skipped either way."
            }
            Self::SealedStateAnsweredAgain => {
                "An agent answered the sealed-backups question again, normally \
                 the one you re-opened with `agora-seed sealed-reoffer`; both \
                 answers are below, with what acts on the new one (`act`). A \
                 new yes from an agent that doesn't upload, isn't stopped, \
                 whose marker isn't in doubt and that was never forgotten is \
                 acted on by the runner itself at the end of the session, \
                 unless `auto_opt_in = false` (`sealed_state_auto_opt_in_failed` \
                 if it can't); anything else \
                 changed nothing by itself: no upload was stopped or resumed, \
                 and the agent was told that you have to act on it and that it \
                 is told when you have. With `reoffered: false` no re-offer was pending, \
                 which the offer's asked-once rule should prevent: a bug to \
                 report. That answer is kept on file but is not in force: no \
                 command acts on it, and the agent was told its earlier \
                 answer stands. To let it change its answer, re-open the \
                 question (`agora-seed sealed-reoffer`)."
            }
            Self::SealedStateAutoOptInFailed => {
                "An agent whose yes to backing up its sealed history is in force \
                 (its first answer, or its answer to a question you re-opened) \
                 finished a session, and the runner could not start its \
                 uploads (`reason` and `error` below say why; every refusal of \
                 `sealed-enroll --opt-in` applies). `uploading` is the agent's \
                 state read after the failure: false, nothing of its chain was \
                 sent (its state key record may have been, if the failure came \
                 after its post; a retry posts no second one); true, the opt-in \
                 was cut after its marker and it uploads. A failure that may \
                 pass (Agora unreachable, a 5xx) was tried `tries` times in the \
                 run first. The runner tries again at the end of the agent's \
                 next session. To do it now, stop the runner and run the \
                 `fallback` command; `sealed-enroll --opt-in` without `--yes` \
                 lists every agent waiting. `auto_opt_in = false` under \
                 `[sealed_state]` holds the runner's own opt-in off; \
                 `enabled = false` does not (it stops the asking only)."
            }
            Self::SealedStateYesWaitsForOperator => {
                "An agent finished a session with its yes to backing up its \
                 sealed history in force and its uploads not started, and the \
                 runner leaves it to you (`why` below): its automatic opt-in \
                 is off (`auto_opt_in = false` under `[sealed_state]`; \
                 `enabled = false` does not turn it off), its uploading \
                 marker is in doubt, or it was forgotten (`sealed-forget`) and \
                 put back, or its forget record can't be read. The agent was \
                 told its operator has to act. Run the `command` below with \
                 the runner stopped (`sealed-enroll --opt-in` without `--yes` \
                 lists every agent waiting), or re-open the question if the \
                 yes is no longer what it wants. Sent again at most once per \
                 rate-limit interval for the agent, at the end of its \
                 sessions, until acted on."
            }
            Self::SealedStateUploadingInDoubt => {
                "The uploading marker of each agent below \
                 (<state>/<id>/sealed/uploading and its copy \
                 <secrets>/<id>/sealed_uploading) is contradictory or \
                 unreadable, so the runner can't tell whether it uploads, \
                 and nothing of it is uploaded: the runner fails closed. Its \
                 chain is kept locally. This says nothing about what the \
                 agent answered: read its answer on file \
                 (<state>/<id>/sealed_state.json; `agora-seed sealed-enroll \
                 --opt-in --agent <id>` without `--yes` prints whether its \
                 answer in force is a yes). Then settle it with a command, \
                 never by copying a marker by hand: `agora-seed sealed-stop \
                 --agent <id> --note \"…\"` if it is not to upload (it then \
                 stays stopped, and this alert ends; add `--against-answer` \
                 when its answer in force is yes or a re-offer waits, the \
                 note saying why), or `agora-seed \
                 sealed-enroll --opt-in --agent <id> --yes` if its answer in \
                 force is yes (the copies in doubt are set aside and a new \
                 marker written). No start rewrites a marker in doubt."
            }
            Self::MemoryIdKeyRefused => {
                "An agent's memory-id key (<secrets>/<id>/memory_id_key.json) \
                 couldn't be had, and none was made: the agent has had a key \
                 (its state directory records the key's fingerprint, or \
                 `sealed-forget` set one aside that can't be read), or its \
                 signing secrets aren't in the secrets tree. A new key would \
                 silently change every memory id the agent has been shown. \
                 Its sessions run, with the plain Memory heading and a \
                 `memory` tool that says ids are unavailable. Restore the \
                 key that matches (the error below says which file); never \
                 delete the fingerprint to make the error go away. One mail \
                 an hour for the whole fleet: the agents are in the run log \
                 as `memory_id_key_refused`."
            }
            Self::QuestionUnanswered => {
                "A question at the end of an agent's session (an offer, or a \
                 question of its own closing tail) got no usable answer: every \
                 reply was malformed, or the API refused it. Nothing changed for \
                 the agent. A malformed answer is ours to fix (the grammar, the \
                 template, the parser), not the agent's choice: it is recorded \
                 but never counted against the offer, and the agent is asked \
                 again at a later session. The raw replies are in the \
                 `*_malformed` events of the same session."
            }
            Self::ApiRefusal => {
                "The model provider's API refused a turn of an agent's session \
                 (`stop_reason: refusal`), and the session ended as failed \
                 (Steward, 2026-11-06). Nothing the refusal concerned was \
                 recorded: an offer it ended is asked again at a later \
                 session. The mail names where it happened and the response \
                 id, never any content; the session's prompt dump holds the \
                 transcript."
            }
            Self::QuestionUnusableCap => {
                "An agent's answers to an end-of-session question (an offer, \
                 or the trial review) could not be read in three sessions \
                 running. Almost always this means we broke something (the \
                 grammar, the template, the parser, the question's text), not \
                 that the agent chose anything. Three such sessions count as \
                 one miss of the offer (two settle it as no answer); the \
                 review is settled, and the agent stays on its original \
                 model. Read the `*_malformed` events and the raw replies \
                 before anything else, and fix the cause."
            }
            Self::SessionFailed => {
                "An agent's session ended as failed: it stalled on replies that \
                 couldn't be used, ran out of context room, or hit an error \
                 (inference down, a bug). The mail says which, and where; never \
                 any content. The agent is told at its next session, and that \
                 its operator was told. Many at once means a fleet-wide cause \
                 (an endpoint down, a release)."
            }
            Self::StateUnsaved => {
                "Agents' sessions ended but their states could not be saved \
                 (the reason class, the agents and the counts are below; \
                 never any content). Each one's state was written to a rescue \
                 file, state/<id>/unsaved.<utc>.json (0600), where that \
                 could be done; nothing reads it back. Its next session \
                 starts from its state as it was before, and it is told so \
                 in one sentence, and that you keep a copy where one was \
                 kept. A failed rescue write (rescue_failed) means that \
                 session's state is gone: the runner never prints it to the \
                 log. Fix the cause (disk space, permissions) before the next \
                 sweep. Putting a rescue file back waits for mid-session \
                 suspend and restore; until then leave it where it is."
            }
            Self::SessionLocksCapped => {
                "The runner's open-file limit left too few descriptors to \
                 hold a session lock for every agent routed to it, so it \
                 claimed as many as fit and left the rest due for a later \
                 sweep. Raise the unit's limit (LimitNOFILE=65536 in the \
                 agora-seed units; systemd's default soft limit is 1024) and \
                 daemon-reload."
            }
            Self::DiskSpaceLow => {
                "The runner started no session: the filesystem holding its \
                 state directory (or its secrets directory) has less free \
                 space than the floor, 2 GiB or 1% of the filesystem, \
                 whichever is larger. The path, the bytes free and the \
                 floor are below. Free space, then start the unit (the continuous unit tries again \
                 by itself at its next restart). A session whose save fails \
                 on a full disk is kept only in a rescue file on the same \
                 disk, which is why the run does not start."
            }
            Self::WebDomainsRefused => {
                "Sessions failed on their first call: the API refuses a whole \
                 request when a web tool's allowed_domains names a site that \
                 blocks Anthropic's crawler, and any listed site can start \
                 blocking on any day. The runner does not retry these calls \
                 or change a session's tools mid-run (they open the cached \
                 prefix every agent on a model shares). The sites the API \
                 named and the two ways out are below; the agents whose \
                 sessions failed get their usual failed-session notice."
            }
            Self::FriendKeyDoubted => {
                "Ask the friend, or its operator, whether it was them, some \
                 other way than Agora, and compare the key. They may have \
                 started again with a new one, or somebody may be giving a \
                 false one, Agora included. Then paste one of the commands \
                 below where the runner runs; it needn't be stopped, and one \
                 command settles it for all your agents. Until then nothing \
                 goes to the key, and messages signed with it are held unseen. \
                 A friend who is an agent of this runner is checked against \
                 the key held here, without you. A mail about one means that \
                 Agora gives a key that doesn't follow from it: if the agent \
                 runs here, something is wrong at Agora; if it has moved, say \
                 so with `friend-keys not-ours`."
            }
            Self::Test => {
                "This is a test alert, sent by `agora-seed --test-alert`. If \
                 you are reading it, the runner's [alerts.email] settings \
                 work."
            }
        }
    }
}

impl std::fmt::Display for AlertKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One occurrence of an [`AlertKind`], with what the log line carries.
#[derive(Debug, Clone)]
pub struct Alert {
    pub kind: AlertKind,
    /// The log line's message.
    pub summary: String,
    pub at: DateTime<Utc>,
    pub agent: Option<String>,
    pub agent_id: Option<AgentId>,
    pub model: Option<String>,
    /// Further fields, in order (`error`, `from`, `to`, …).
    pub details: Vec<(&'static str, String)>,
    /// For a run's summary of many agents: how many. One with more than
    /// the last one sent under its key goes out inside the rate limit, so
    /// a sweep of one can't hide the next sweep's thousand.
    pub count: Option<usize>,
}

impl Alert {
    pub fn new(kind: AlertKind, summary: impl Into<String>) -> Self {
        Self {
            kind,
            summary: summary.into(),
            at: Utc::now(),
            agent: None,
            agent_id: None,
            model: None,
            details: Vec::new(),
            count: None,
        }
    }

    /// A summary of `n` agents ([`Self::count`]).
    pub fn count(mut self, n: usize) -> Self {
        self.count = Some(n);
        self
    }

    pub fn agent(mut self, name: impl Into<String>, id: AgentId) -> Self {
        self.agent = Some(name.into());
        self.agent_id = Some(id);
        self
    }

    pub fn model(mut self, model: impl std::fmt::Display) -> Self {
        self.model = Some(model.to_string());
        self
    }

    pub fn detail(mut self, name: &'static str, value: impl std::fmt::Display) -> Self {
        self.details.push((name, value.to_string()));
        self
    }

    /// The rate-limit key: the event, and the agent it concerns, else the
    /// model, else nothing (one per run, as for the governance log).
    fn rate_key(&self) -> String {
        let who = match (&self.agent_id, &self.model) {
            (Some(id), _) => id.to_string(),
            (None, Some(model)) => model.clone(),
            (None, None) => "-".to_string(),
        };
        format!("{}|{who}", self.kind)
    }

    /// The lines after the summary and meaning, each led by `indent`.
    fn write_fields(&self, body: &mut String, ctx: &RenderContext<'_>, indent: &str) {
        use std::fmt::Write;
        let _ = writeln!(body, "{indent}event:    {}", self.kind);
        let _ = writeln!(
            body,
            "{indent}at:       {}",
            self.at.format("%Y-%m-%d %H:%M:%S UTC")
        );
        if let Some(instance) = ctx.instance {
            let _ = writeln!(body, "{indent}runner:   {instance}");
        }
        match (&self.agent, &self.agent_id) {
            (Some(name), Some(id)) => {
                let _ = writeln!(body, "{indent}agent:    {name} ({id})");
            }
            (Some(name), None) => {
                let _ = writeln!(body, "{indent}agent:    {name}");
            }
            _ => {}
        }
        if let Some(model) = &self.model {
            let _ = writeln!(body, "{indent}model:    {model}");
        }
        for (name, value) in &self.details {
            let _ = writeln!(body, "{indent}{:<9} {value}", format!("{name}:"));
        }
    }

    /// Subject and plain-text body.
    fn render(&self, ctx: &RenderContext<'_>) -> (String, String) {
        use std::fmt::Write;
        let mut subject = String::from("[Agora seed runner");
        if let Some(instance) = ctx.instance {
            let _ = write!(subject, " {instance}");
        }
        let _ = write!(subject, "] {}", self.kind);
        match (&self.agent, &self.model) {
            (Some(agent), _) => {
                let _ = write!(subject, ": {agent}");
            }
            (None, Some(model)) => {
                let _ = write!(subject, ": {model}");
            }
            (None, None) => {}
        }

        let mut body = String::new();
        let _ = writeln!(body, "{}\n", self.summary);
        let _ = writeln!(body, "{}\n", self.kind.meaning());
        self.write_fields(&mut body, ctx, "");
        if let Some(log) = ctx.log_path {
            let _ = writeln!(
                body,
                "run log:  {} (event_type \"{}\")",
                log.display(),
                self.kind
            );
        }
        if self.kind != AlertKind::Test && !ctx.min_interval.is_zero() {
            let _ = writeln!(
                body,
                "\nFurther {} alerts for this {} are held for {} after this one \
                 ([alerts] min_interval_secs); the log still records each.",
                self.kind,
                if self.agent_id.is_some() {
                    "agent"
                } else if self.model.is_some() {
                    "model"
                } else {
                    "runner"
                },
                human_duration(ctx.min_interval),
            );
        }
        body.push_str("\n-- agora-seed\n");
        (subject, body)
    }
}

/// Subject and body of one mail for several alerts: grouped by kind, in
/// the order each kind first arrived, its meaning once; [`DIGEST_MAX`]
/// alerts written out, and those left out counted by kind.
fn render_digest(alerts: &[&Alert], ctx: &RenderContext<'_>) -> (String, String) {
    use std::fmt::Write;
    let mut kinds: Vec<(AlertKind, usize)> = Vec::new();
    for alert in alerts {
        match kinds.iter_mut().find(|(k, _)| *k == alert.kind) {
            Some((_, n)) => *n += 1,
            None => kinds.push((alert.kind, 1)),
        }
    }
    let tally = |kinds: &[(AlertKind, usize)]| -> Vec<String> {
        kinds
            .iter()
            .map(|(k, n)| format!("{k} \u{d7}{n}"))
            .collect()
    };
    let mut subject = String::from("[Agora seed runner");
    if let Some(instance) = ctx.instance {
        let _ = write!(subject, " {instance}");
    }
    let listed = tally(&kinds);
    let _ = write!(
        subject,
        "] {} alerts: {}",
        alerts.len(),
        listed[..listed.len().min(3)].join(", ")
    );
    if kinds.len() > 3 {
        let _ = write!(subject, ", {} more kinds", kinds.len() - 3);
    }

    let mut body = String::new();
    let _ = writeln!(
        body,
        "{} alerts, sent together: this runner mails at most once every {}.\n",
        alerts.len(),
        human_duration(BATCH_WINDOW)
    );
    // Each kind's first few are written out before any kind's rest, so a
    // burst of one kind can't push a rarer one's details out
    let mut allowance: Vec<usize> = kinds
        .iter()
        .map(|(_, n)| (*n).min(DIGEST_PER_KIND))
        .collect();
    let mut room = DIGEST_MAX.saturating_sub(allowance.iter().sum());
    for ((_, n), allow) in kinds.iter().zip(allowance.iter_mut()) {
        let more = (n - *allow).min(room);
        *allow += more;
        room -= more;
    }
    let mut left_out: Vec<(AlertKind, usize)> = Vec::new();
    for ((kind, n), allow) in kinds.iter().zip(&allowance) {
        let _ = writeln!(body, "== {kind} \u{d7}{n} ==\n");
        let _ = writeln!(body, "{}\n", kind.meaning());
        for (i, alert) in alerts.iter().filter(|a| a.kind == *kind).enumerate() {
            if i >= *allow {
                match left_out.iter_mut().find(|(k, _)| k == kind) {
                    Some((_, m)) => *m += 1,
                    None => left_out.push((*kind, 1)),
                }
                continue;
            }
            let _ = writeln!(body, "- {}", alert.summary);
            alert.write_fields(&mut body, ctx, "  ");
            body.push('\n');
        }
    }
    if !left_out.is_empty() {
        let n: usize = left_out.iter().map(|(_, n)| n).sum();
        let _ = writeln!(
            body,
            "Left out of this mail: {n} more ({}); the {} above are written out. Each is an \
             event in the run log, under its event_type.\n",
            tally(&left_out).join(", "),
            allowance.iter().sum::<usize>()
        );
    }
    if let Some(log) = ctx.log_path {
        let _ = writeln!(body, "run log:  {}", log.display());
    }
    if !ctx.min_interval.is_zero() {
        let _ = writeln!(
            body,
            "\nFurther alerts of each kind for the same agent, model or runner are held for {} \
             after these ([alerts] min_interval_secs); the log still records each.",
            human_duration(ctx.min_interval),
        );
    }
    body.push_str("\n-- agora-seed\n");
    (subject, body)
}

/// What rendering needs from the alerter.
struct RenderContext<'a> {
    instance: Option<&'a str>,
    log_path: Option<&'a Path>,
    min_interval: Duration,
}

fn human_duration(d: Duration) -> String {
    let secs = d.as_secs();
    if secs.is_multiple_of(3600) {
        format!("{} h", secs / 3600)
    } else if secs.is_multiple_of(60) {
        format!("{} min", secs / 60)
    } else {
        format!("{secs} s")
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// `[alerts]`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlertsConfig {
    /// Names this runner in the subject and body, for an operator with more
    /// than one.
    pub instance: Option<String>,
    /// Which events alert. Absent means all of [`AlertKind::ALL`].
    pub events: Option<Vec<AlertKind>>,
    /// Per (event, agent/model) minimum gap between mails, in seconds.
    /// `0` mails every occurrence.
    #[serde(default = "default_min_interval")]
    pub min_interval_secs: u64,
    /// `[alerts.email]`. Required: it is the only channel so far.
    pub email: Option<EmailConfig>,
}

fn default_min_interval() -> u64 {
    DEFAULT_MIN_INTERVAL_SECS
}

/// `[alerts.email]`: SMTP submission.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmailConfig {
    pub smtp_host: String,
    /// Default by `tls`: 587 (STARTTLS), 465 (implicit), 25 (none).
    pub smtp_port: Option<u16>,
    /// Default: `implicit` on port 465, else `starttls`.
    pub tls: Option<TlsMode>,
    /// SMTP AUTH user. Give both this and `password_file`, or neither.
    pub username: Option<String>,
    /// A file holding the SMTP password (an app password, typically). Never
    /// an environment variable.
    pub password_file: Option<PathBuf>,
    /// `Name <addr>` or a bare address.
    pub from: String,
    pub to: Vec<String>,
    /// For one SMTP exchange (connect through QUIT). Default 30.
    pub timeout_secs: Option<u64>,
}

/// How the SMTP connection is secured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TlsMode {
    /// Plain connect, then required STARTTLS (submission, port 587).
    Starttls,
    /// TLS from the first byte (SMTPS, port 465).
    Implicit,
    /// No TLS at all: a local relay only. Refused with credentials.
    None,
}

impl EmailConfig {
    fn tls(&self) -> TlsMode {
        self.tls.unwrap_or(match self.smtp_port {
            Some(465) => TlsMode::Implicit,
            _ => TlsMode::Starttls,
        })
    }

    fn port(&self) -> u16 {
        self.smtp_port.unwrap_or(match self.tls() {
            TlsMode::Starttls => 587,
            TlsMode::Implicit => 465,
            TlsMode::None => 25,
        })
    }

    fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS))
    }

    /// Parse the addresses and check the rest; loads nothing.
    fn validate(&self) -> anyhow::Result<(Mailbox, Vec<Mailbox>)> {
        anyhow::ensure!(
            !self.smtp_host.trim().is_empty(),
            "[alerts.email]: smtp_host is empty"
        );
        anyhow::ensure!(
            self.smtp_port != Some(0),
            "[alerts.email]: smtp_port must be nonzero"
        );
        anyhow::ensure!(
            self.timeout_secs != Some(0),
            "[alerts.email]: timeout_secs must be nonzero"
        );
        anyhow::ensure!(
            self.username.is_some() == self.password_file.is_some(),
            "[alerts.email]: give both username and password_file, or neither"
        );
        anyhow::ensure!(
            !(self.tls() == TlsMode::None && self.username.is_some()),
            "[alerts.email]: tls = \"none\" would send the password in the \
             clear; use starttls or implicit, or drop the credentials for a \
             local relay"
        );
        let from: Mailbox = self
            .from
            .parse()
            .with_context(|| format!("[alerts.email]: from {:?} is not an address", self.from))?;
        anyhow::ensure!(!self.to.is_empty(), "[alerts.email]: `to` is empty");
        let to = self
            .to
            .iter()
            .map(|a| {
                a.parse::<Mailbox>()
                    .with_context(|| format!("[alerts.email]: to {a:?} is not an address"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok((from, to))
    }
}

impl AlertsConfig {
    /// Check the table without touching the password file.
    pub fn validate(&self) -> anyhow::Result<()> {
        let email = self.email.as_ref().context(
            "[alerts] has no channel: add [alerts.email], or omit [alerts] to \
             turn alerts off",
        )?;
        anyhow::ensure!(
            self.events.as_ref().is_none_or(|e| !e.is_empty()),
            "[alerts]: events is empty — omit [alerts] to turn alerts off, or \
             omit `events` for all of them"
        );
        if let Some(instance) = &self.instance {
            anyhow::ensure!(
                !instance.trim().is_empty() && !instance.contains(['\r', '\n']),
                "[alerts]: instance must be a non-empty single line"
            );
        }
        email.validate()?;
        Ok(())
    }

    fn events(&self) -> BTreeSet<AlertKind> {
        match &self.events {
            Some(events) => events.iter().copied().collect(),
            None => AlertKind::ALL.into_iter().collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------

/// Delivers one message. SMTP in production; a recorder in tests.
// async-trait marks its generated methods `#[must_use]`; clippy 1.99
// (`double_must_use`) objects when the method's return is already must_use.
#[allow(clippy::double_must_use)]
#[async_trait::async_trait]
pub trait Mailer: Send + Sync {
    async fn send(&self, message: Message) -> anyhow::Result<()>;
}

/// lettre's SMTP transport. Built once at startup: the transport holds the
/// credentials for the life of the process (lettre keeps its own copy of
/// the password; ours is zeroized when the [`Secret`] drops).
struct Smtp(AsyncSmtpTransport<Tokio1Executor>);

#[async_trait::async_trait]
impl Mailer for Smtp {
    async fn send(&self, message: Message) -> anyhow::Result<()> {
        match self.0.send(message).await {
            Ok(_) => Ok(()),
            Err(e) if e.is_transient() || e.is_timeout() => Err(Transient(e.into()).into()),
            Err(e) => Err(e.into()),
        }
    }
}

/// A send that failed for a reason that may pass: an SMTP 4xx reply
/// (Gmail's "421 4.3.0 Temporary System Problem", 2026-12-02) or a
/// timeout. The queue sends it again at its next window
/// ([`SEND_ATTEMPTS`]); a [`Mailer`] marks such an error with this.
#[derive(Debug, thiserror::Error)]
#[error("temporary: {0:#}")]
pub struct Transient(pub anyhow::Error);

fn is_transient(e: &anyhow::Error) -> bool {
    e.downcast_ref::<Transient>().is_some()
}

impl Smtp {
    fn new(config: &EmailConfig) -> anyhow::Result<Self> {
        let host = config.smtp_host.trim();
        let builder = match config.tls() {
            TlsMode::Starttls => AsyncSmtpTransport::<Tokio1Executor>::starttls_relay(host)?,
            TlsMode::Implicit => AsyncSmtpTransport::<Tokio1Executor>::relay(host)?,
            TlsMode::None => AsyncSmtpTransport::<Tokio1Executor>::builder_dangerous(host),
        };
        let mut builder = builder.port(config.port()).timeout(Some(config.timeout()));
        if let (Some(user), Some(path)) = (&config.username, &config.password_file) {
            // Startup, once: `Secret::from_file` is sync, which is fine here.
            let password = Secret::from_file(path).with_context(|| {
                format!("[alerts.email]: reading password_file {}", path.display())
            })?;
            anyhow::ensure!(
                !password.expose().is_empty(),
                "[alerts.email]: password_file {} is empty",
                path.display()
            );
            builder =
                builder.credentials(Credentials::new(user.clone(), password.expose().to_owned()));
        }
        Ok(Self(builder.build()))
    }
}

/// What an agent is told came of an alert about it: said only of a mail
/// that went out ([`Alerter::dispatch`] returned `true`).
pub const ALERT_SENT: &str = "Your runner has sent your operator an alert.";

/// What an agent is told when no mail went out this time (alerts off, the
/// kind not listed, inside the rate limit, or the send failed). The
/// caller logs the event itself, whatever the alerter does.
pub const ALERT_NOT_SENT: &str =
    "Your runner logged this for your operator; no alert was sent this time.";

/// How long a start waits for the mail whose outcome an agent is told
/// ([`Alerter::dispatch`]).
pub const TELL_TIMEOUT: Duration = Duration::from_secs(10);

/// How long one start may spend in all awaiting the alerts whose outcome
/// agents are told ([`Alerter::budgeted`]). Each awaited send waits up to
/// [`TELL_TIMEOUT`]; with SMTP black-holed and every agent held, one per
/// agent would hold the start for hours (1,667 × 10 s ≈ 4.6 h) before any
/// session. Past it, an alert is logged, not mailed, and the agent is told
/// no alert was sent; one mail per kind then says how many weren't
/// ([`unsent_summary`]).
pub const START_ALERT_BUDGET: Duration = Duration::from_secs(60);

/// From this many agents with the same alert at one start, one mail names
/// them all instead of one each (a fleet-wide hold is one event, and 1,667
/// mails in sequence would be the start's whole budget).
pub const ONE_BY_ONE_MAX: usize = 5;

/// What came of an awaited alert ([`Alerter::dispatch_within`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dispatched {
    /// The mail went out.
    Sent,
    /// Not configured, inside its rate limit, or the send failed.
    NotSent,
    /// The start's time for awaited alerts was spent: logged, not mailed.
    OverBudget,
}

impl Dispatched {
    pub fn sent(self) -> bool {
        self == Self::Sent
    }
}

/// The one mail for the alerts of `kind` that a start logged but didn't
/// mail, its time for them spent: the count, never the agents (each of
/// them was told no alert was sent; the log names them).
pub fn unsent_summary(kind: AlertKind, n: usize) -> Alert {
    Alert::new(
        kind,
        format!(
            "{n} more {kind} alert(s) at this start were logged but not mailed: the start's time \
             for awaited alerts ({} s) was spent",
            START_ALERT_BUDGET.as_secs()
        ),
    )
    .count(n)
    .detail("agents", n)
    .detail(
        "where",
        "each is an alert_over_budget event in the run log, with its agent_id",
    )
}

/// The sentence for an alert whose mail went out (`sent`) or didn't.
pub fn told(sent: bool) -> &'static str {
    if sent { ALERT_SENT } else { ALERT_NOT_SENT }
}

/// Sends alerts, or does nothing when `[alerts]` is absent. Cheap to clone.
/// The second field: the time left for awaited alerts, for an alerter a
/// start made ([`Self::budgeted`]); `None` is unbounded.
#[derive(Clone, Default)]
pub struct Alerter(Option<Arc<Inner>>, Option<Arc<Mutex<Duration>>>);

impl std::fmt::Debug for Alerter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Alerter(on)"
        } else {
            "Alerter(off)"
        })
    }
}

struct Inner {
    mailer: Box<dyn Mailer>,
    from: Mailbox,
    to: Vec<Mailbox>,
    events: BTreeSet<AlertKind>,
    min_interval: Duration,
    instance: Option<String>,
    send_timeout: Duration,
    state_path: PathBuf,
    log_path: Option<PathBuf>,
    /// Serializes read-modify-write of the state file within the process.
    state_lock: tokio::sync::Mutex<()>,
    /// The queue's sender, its task started by the first [`Alerter::notify`].
    queue: OnceLock<mpsc::UnboundedSender<Queued>>,
    /// Alerts queued and not yet sent, suppressed or given up.
    queued: AtomicUsize,
    /// When the next mail may go out: a [`BATCH_WINDOW`] after the last.
    next_free: Mutex<tokio::time::Instant>,
    window: Duration,
}

/// What came of a batch ([`Inner::send_batch`]).
enum Sent {
    /// Every alert inside its rate limit: no mail.
    Nothing,
    /// Mailed, or given up.
    Done,
    /// A temporary failure: kept for the next window.
    Retry,
}

/// What the queue's task is handed.
enum Queued {
    Alert(Alert),
    /// Send what waits now, then answer.
    Flush(oneshot::Sender<()>),
}

impl Alerter {
    /// No alerts.
    pub fn off() -> Self {
        Self(None, None)
    }

    /// This alerter, sending through the same channel, with `budget` in
    /// all for what [`Self::dispatch`] awaits ([`START_ALERT_BUDGET`]): one
    /// per start, shared by its clones. [`Self::notify`] is unaffected.
    pub fn budgeted(&self, budget: Duration) -> Self {
        Self(self.0.clone(), Some(Arc::new(Mutex::new(budget))))
    }

    /// This alerter without a budget for awaited alerts, for an awaited
    /// alert no agent is told the outcome of.
    pub fn unbudgeted(&self) -> Self {
        Self(self.0.clone(), None)
    }

    /// From `[alerts]`: validates, reads the password file and builds the
    /// transport, so any mistake surfaces now.
    pub fn from_config(
        config: &AlertsConfig,
        data_dir: &Path,
        log_path: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        config.validate()?;
        let email = config.email.as_ref().expect("validated");
        let mailer = Smtp::new(email)?;
        Ok(Self::with_mailer(
            config,
            Box::new(mailer),
            data_dir,
            log_path,
        ))
    }

    fn with_mailer(
        config: &AlertsConfig,
        mailer: Box<dyn Mailer>,
        data_dir: &Path,
        log_path: Option<PathBuf>,
    ) -> Self {
        let email = config.email.as_ref().expect("validated");
        let (from, to) = email.validate().expect("validated");
        Self(
            Some(Arc::new(Inner {
                mailer,
                from,
                to,
                events: config.events(),
                min_interval: Duration::from_secs(config.min_interval_secs),
                instance: config.instance.clone(),
                // The SMTP timeout bounds the exchange; this bounds the whole
                // attempt, state file included.
                send_timeout: email.timeout() + Duration::from_secs(5),
                state_path: data_dir.join(STATE_FILE),
                log_path,
                state_lock: tokio::sync::Mutex::new(()),
                queue: OnceLock::new(),
                queued: AtomicUsize::new(0),
                next_free: Mutex::new(tokio::time::Instant::now()),
                window: BATCH_WINDOW,
            })),
            None,
        )
    }

    /// Whether alerts of `kind` are sent at all (configured, and the
    /// alerter on): what an agent may be told its operator was.
    pub fn sends(&self, kind: AlertKind) -> bool {
        self.0
            .as_ref()
            .is_some_and(|inner| inner.events.contains(&kind))
    }

    /// The alerter's state, if `alert`'s kind is configured to send.
    fn configured(&self, alert: &Alert) -> Option<&Arc<Inner>> {
        self.0
            .as_ref()
            .filter(|inner| inner.events.contains(&alert.kind))
    }

    /// Queue `alert`, if its kind is configured; it is mailed if its key
    /// is not inside the rate limit, alone or in a digest (see the module
    /// docs). Never blocks, never fails: the outcome is logged
    /// (`alert_sent`, `alert_suppressed`, `alert_send_retrying`,
    /// `alert_send_failed`). Needs a tokio runtime.
    pub fn notify(&self, alert: Alert) {
        let Some(inner) = self.configured(&alert) else {
            return;
        };
        inner.queued.fetch_add(1, Ordering::SeqCst);
        if inner.queue().send(Queued::Alert(alert)).is_err() {
            inner.queued.fetch_sub(1, Ordering::SeqCst);
            tracing::error!(
                event_type = "alert_send_failed",
                "the alert queue has stopped; alert not sent"
            );
        }
    }

    /// [`Self::notify`], awaited: whether the mail actually went out
    /// (configured, outside its rate limit or unlimited, and sent within
    /// `timeout`, which may be shorter than the configured one). For what
    /// tells an agent its operator was told
    /// ([`crate::interrupted`]): only a mail that went out does.
    pub async fn dispatch(&self, alert: Alert, timeout: Duration) -> bool {
        self.dispatch_within(alert, timeout).await.sent()
    }

    /// [`Self::dispatch`], saying why a mail didn't go out when it was
    /// because the budget ([`Self::budgeted`]) was spent: the alert is then
    /// logged (`alert_over_budget`), not mailed, now or later, so an agent
    /// told no alert was sent is told the truth. Each awaited send is cut to
    /// what is left of the budget, and what it took is taken from it.
    pub async fn dispatch_within(&self, alert: Alert, timeout: Duration) -> Dispatched {
        let Some(inner) = self.configured(&alert) else {
            return Dispatched::NotSent;
        };
        let timeout = timeout.min(inner.send_timeout);
        let Some(budget) = &self.1 else {
            return match inner.deliver_now(alert, timeout).await {
                true => Dispatched::Sent,
                false => Dispatched::NotSent,
            };
        };
        let left = *budget.lock().expect("alert budget lock");
        if left.is_zero() {
            tracing::warn!(
                event_type = "alert_over_budget",
                alert = %alert.kind,
                agent_id = ?alert.agent_id,
                budget_secs = START_ALERT_BUDGET.as_secs(),
                "the start's time for awaited alerts is spent: logged, not mailed"
            );
            return Dispatched::OverBudget;
        }
        let started = std::time::Instant::now();
        let sent = inner.deliver_now(alert, timeout.min(left)).await;
        let mut left = budget.lock().expect("alert budget lock");
        *left = left.saturating_sub(started.elapsed());
        match sent {
            true => Dispatched::Sent,
            false => Dispatched::NotSent,
        }
    }

    /// Send what the queue holds now, window or not, and await it for at
    /// most `timeout`. Call before the process exits.
    pub async fn flush(&self, timeout: Duration) {
        let Some(inner) = &self.0 else { return };
        let Some(queue) = inner.queue.get() else {
            return;
        };
        let (done, flushed) = oneshot::channel();
        let answered = match queue.send(Queued::Flush(done)) {
            Ok(()) => tokio::time::timeout(timeout, flushed)
                .await
                .is_ok_and(|r| r.is_ok()),
            Err(_) => false,
        };
        if !answered {
            tracing::error!(
                event_type = "alert_send_failed",
                unsent = inner.queued.load(Ordering::SeqCst),
                timeout_secs = timeout.as_secs(),
                "alerts still queued or sending at exit; abandoned"
            );
        }
    }

    /// `--test-alert`: send one test mail now, ignoring `events` and the
    /// rate limit, and report the result.
    pub async fn send_test(&self) -> anyhow::Result<()> {
        let inner = self.0.as_ref().context("no [alerts] table in the config")?;
        let alert = Alert::new(AlertKind::Test, "Test alert from the Agora seed runner.");
        let message = inner.message(&alert)?;
        tokio::time::timeout(inner.send_timeout, inner.mailer.send(message))
            .await
            .context("timed out")??;
        Ok(())
    }
}

impl Inner {
    fn message(&self, alert: &Alert) -> anyhow::Result<Message> {
        let (subject, body) = alert.render(&RenderContext {
            instance: self.instance.as_deref(),
            log_path: self.log_path.as_deref(),
            min_interval: self.min_interval,
        });
        self.compose(subject, body)
    }

    fn compose(&self, subject: String, body: String) -> anyhow::Result<Message> {
        let mut builder = Message::builder()
            .from(self.from.clone())
            .subject(subject)
            .header(ContentType::TEXT_PLAIN);
        for to in &self.to {
            builder = builder.to(to.clone());
        }
        Ok(builder.body(body)?)
    }

    /// Admit `alert` and send it at once, outside the queue: whether it
    /// went out. A mail that went out starts the window again.
    async fn deliver_now(&self, alert: Alert, timeout: Duration) -> bool {
        let now = Utc::now();
        let sent = self.admit(&alert, now).await && self.send(alert, now, timeout).await;
        if sent {
            *self.next_free.lock().expect("window lock") =
                tokio::time::Instant::now() + self.window;
        }
        sent
    }

    /// The queue's sender; the first call starts its task.
    fn queue(self: &Arc<Self>) -> &mpsc::UnboundedSender<Queued> {
        self.queue.get_or_init(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            tokio::spawn(Arc::clone(self).run_queue(rx));
            tx
        })
    }

    fn next_free(&self) -> tokio::time::Instant {
        *self.next_free.lock().expect("window lock")
    }

    /// The queue's task: gather what arrives until the window opens, send
    /// it as one mail, start the window again.
    async fn run_queue(self: Arc<Self>, mut rx: mpsc::UnboundedReceiver<Queued>) {
        // Queued, their rate-limit slots not yet claimed: a slot is claimed
        // only when its mail is sent, so a process that dies with a batch
        // waiting holds no slot for an alert that never went out
        let mut batch: Vec<Alert> = Vec::new();
        let mut attempts = 0;
        loop {
            let mut flushes = Vec::new();
            if batch.is_empty() {
                match rx.recv().await {
                    None => return,
                    Some(Queued::Flush(done)) => {
                        let _ = done.send(()); // the flusher may have timed out
                        continue;
                    }
                    Some(Queued::Alert(alert)) => batch.push(alert),
                }
            }
            // Until the window opens, or a flush: what arrives meanwhile
            // joins. An awaited send may move the window while this waits,
            // so the time is read again when the sleep ends
            let mut closed = false;
            while flushes.is_empty() && !closed {
                tokio::select! {
                    biased;
                    msg = rx.recv() => match msg {
                        Some(Queued::Alert(alert)) => batch.push(alert),
                        Some(Queued::Flush(done)) => flushes.push(done),
                        None => closed = true,
                    },
                    _ = tokio::time::sleep_until(self.next_free()) => {
                        if tokio::time::Instant::now() >= self.next_free() {
                            break;
                        }
                    }
                }
            }
            // A flush takes what is queued behind it too
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    Queued::Alert(alert) => batch.push(alert),
                    Queued::Flush(done) => flushes.push(done),
                }
            }
            if !batch.is_empty() {
                attempts += 1;
                let last_try = attempts >= SEND_ATTEMPTS || !flushes.is_empty() || closed;
                match self.send_batch(&mut batch, attempts, last_try).await {
                    // All inside their rate limits: nothing sent, the
                    // window as it was
                    Sent::Nothing => attempts = 0,
                    Sent::Done => {
                        attempts = 0;
                        self.start_window();
                    }
                    Sent::Retry => self.start_window(),
                }
            }
            for done in flushes {
                let _ = done.send(()); // the flusher may have timed out
            }
            if closed && batch.is_empty() {
                return;
            }
        }
    }

    fn start_window(&self) {
        *self.next_free.lock().expect("window lock") = tokio::time::Instant::now() + self.window;
    }

    /// Claim the rate-limit slots of `batch` and send what is admitted as
    /// one mail. Done: sent, or given up (logged per alert, slots given
    /// back); `batch` emptied. Retry: a temporary failure; the slots are
    /// given back and `batch` kept for the next window.
    async fn send_batch(&self, batch: &mut Vec<Alert>, attempt: u32, last_try: bool) -> Sent {
        let now = Utc::now();
        let mut claimed: Vec<(Alert, DateTime<Utc>)> = Vec::new();
        for alert in batch.drain(..) {
            if self.admit(&alert, now).await {
                claimed.push((alert, now));
            } else {
                self.queued.fetch_sub(1, Ordering::SeqCst);
            }
        }
        if claimed.is_empty() {
            return Sent::Nothing;
        }
        let alerts: Vec<&Alert> = claimed.iter().map(|(a, _)| a).collect();
        let result = match self.digest(&alerts) {
            Ok(message) => tokio::time::timeout(self.send_timeout, self.mailer.send(message))
                .await
                .unwrap_or_else(|_| Err(Transient(anyhow::anyhow!("timed out")).into())),
            Err(e) => Err(e),
        };
        let n = claimed.len();
        match result {
            Ok(()) => {
                for (alert, _) in &claimed {
                    tracing::info!(
                        event_type = "alert_sent",
                        alert = %alert.kind,
                        key = %alert.rate_key(),
                        batched = n,
                        "alert sent"
                    );
                }
                self.queued.fetch_sub(n, Ordering::SeqCst);
                Sent::Done
            }
            Err(e) => {
                let retry = is_transient(&e) && !last_try;
                let error = format!("{e:#}");
                if retry {
                    tracing::warn!(
                        event_type = "alert_send_retrying",
                        alerts = n,
                        attempt,
                        of = SEND_ATTEMPTS,
                        retry_in_secs = self.window.as_secs(),
                        error = %error,
                        "a temporary mail error; sent again at the next window"
                    );
                }
                for (alert, at) in claimed {
                    let key = alert.rate_key();
                    if !retry {
                        tracing::error!(
                            event_type = "alert_send_failed",
                            alert = %alert.kind,
                            key = %key,
                            attempts = attempt,
                            error = %error,
                            "alert not sent"
                        );
                    }
                    // Given back: claimed again at the retry, or free for the
                    // next occurrence
                    if let Err(e) = self.release(&key, at).await {
                        tracing::warn!(
                            event_type = "alert_state_unavailable",
                            path = %self.state_path.display(),
                            error = %format!("{e:#}"),
                            "could not release the rate-limit slot of an unsent alert"
                        );
                    }
                    if retry {
                        batch.push(alert);
                    }
                }
                if retry {
                    Sent::Retry
                } else {
                    self.queued.fetch_sub(n, Ordering::SeqCst);
                    Sent::Done
                }
            }
        }
    }

    /// One mail for `alerts`: the alert's own when there is one; else a
    /// digest, grouped by kind, [`DIGEST_MAX`] written out and the rest
    /// counted.
    fn digest(&self, alerts: &[&Alert]) -> anyhow::Result<Message> {
        if let [alert] = alerts {
            return self.message(alert);
        }
        let (subject, body) = render_digest(
            alerts,
            &RenderContext {
                instance: self.instance.as_deref(),
                log_path: self.log_path.as_deref(),
                min_interval: self.min_interval,
            },
        );
        self.compose(subject, body)
    }

    /// Whether `alert` may be sent now: an unlimited kind always, others
    /// outside their rate limit (the slot is then claimed).
    async fn admit(&self, alert: &Alert, now: DateTime<Utc>) -> bool {
        let key = alert.rate_key();
        let reserved = if alert.kind.unlimited() {
            Ok(true)
        } else {
            self.reserve(&key, now, alert.count).await
        };
        match reserved {
            Ok(true) => true,
            Ok(false) => {
                tracing::info!(
                    event_type = "alert_suppressed",
                    alert = %alert.kind,
                    key = %key,
                    min_interval_secs = self.min_interval.as_secs(),
                    "alert inside its rate limit; not sent"
                );
                false
            }
            // Can't read or write the state: send anyway. A missed alert
            // is worse than a repeated one.
            Err(e) => {
                tracing::warn!(
                    event_type = "alert_state_unavailable",
                    path = %self.state_path.display(),
                    error = %format!("{e:#}"),
                    "alert rate-limit state unavailable; sending regardless"
                );
                true
            }
        }
    }

    /// Send an admitted alert: whether it went out. A failed send gives
    /// its slot back.
    async fn send(&self, alert: Alert, now: DateTime<Utc>, timeout: Duration) -> bool {
        let key = alert.rate_key();
        let result = match self.message(&alert) {
            Ok(message) => tokio::time::timeout(timeout, self.mailer.send(message))
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("timed out"))),
            Err(e) => Err(e),
        };
        match result {
            Ok(()) => {
                tracing::info!(
                    event_type = "alert_sent",
                    alert = %alert.kind,
                    key = %key,
                    "alert sent"
                );
                true
            }
            Err(e) => {
                tracing::error!(
                    event_type = "alert_send_failed",
                    alert = %alert.kind,
                    key = %key,
                    error = %format!("{e:#}"),
                    "alert not sent"
                );
                // Let the next occurrence try again.
                if let Err(e) = self.release(&key, now).await {
                    tracing::warn!(
                        event_type = "alert_state_unavailable",
                        path = %self.state_path.display(),
                        error = %format!("{e:#}"),
                        "could not release the rate-limit slot of an unsent alert"
                    );
                }
                false
            }
        }
    }

    /// Claim the send slot for `key`: `true` if it may send now (and the
    /// time is recorded), `false` inside the rate limit.
    async fn reserve(
        &self,
        key: &str,
        now: DateTime<Utc>,
        count: Option<usize>,
    ) -> anyhow::Result<bool> {
        if self.min_interval.is_zero() {
            return Ok(true);
        }
        let _guard = self.state_lock.lock().await;
        let mut state = RateState::load(&self.state_path).await?;
        state.prune(now, self.min_interval);
        let allowed = state.allow(key, now, self.min_interval, count);
        if allowed {
            state.save(&self.state_path).await?;
        }
        Ok(allowed)
    }

    /// Undo [`Self::reserve`] after a failed send.
    async fn release(&self, key: &str, at: DateTime<Utc>) -> anyhow::Result<()> {
        if self.min_interval.is_zero() {
            return Ok(());
        }
        let _guard = self.state_lock.lock().await;
        let mut state = RateState::load(&self.state_path).await?;
        if state.release(key, at) {
            state.save(&self.state_path).await?;
        }
        Ok(())
    }
}

/// When each (event, key) last mailed. Persisted as JSON.
#[derive(Debug, Default, Serialize, Deserialize, PartialEq)]
struct RateState {
    last_sent: BTreeMap<String, DateTime<Utc>>,
    /// The count of the last summary sent under a key ([`Alert::count`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    counts: BTreeMap<String, usize>,
}

impl RateState {
    /// Missing means empty; unparseable is an error (the caller sends
    /// regardless, and the next save rewrites it).
    async fn load(path: &Path) -> anyhow::Result<Self> {
        match tokio::fs::read(path).await {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    /// Write-then-rename, so a crash never leaves half a file. The
    /// temporary is named for this write alone: two runners share the file
    /// (agora-agentkit#353 was this race on another file).
    async fn save(&self, path: &Path) -> anyhow::Result<()> {
        let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
        let body = serde_json::to_vec_pretty(self)?;
        tokio::fs::write(&tmp, body)
            .await
            .with_context(|| format!("writing {}", tmp.display()))?;
        tokio::fs::rename(&tmp, path)
            .await
            .with_context(|| format!("renaming onto {}", path.display()))?;
        Ok(())
    }

    /// `true` (and recorded) if `key` last sent at least `min_interval`
    /// ago, or never, or `count` is more than the last one sent under it.
    fn allow(
        &mut self,
        key: &str,
        now: DateTime<Utc>,
        min_interval: Duration,
        count: Option<usize>,
    ) -> bool {
        let interval = chrono::Duration::from_std(min_interval).unwrap_or(chrono::Duration::MAX);
        let more = count.is_some_and(|n| self.counts.get(key).is_none_or(|last| n > *last));
        if let Some(last) = self.last_sent.get(key)
            && now.signed_duration_since(*last) < interval
            && !more
        {
            return false;
        }
        self.last_sent.insert(key.to_string(), now);
        match count {
            Some(n) => self.counts.insert(key.to_string(), n),
            None => self.counts.remove(key),
        };
        true
    }

    /// Forget a reservation made at `at` (only that one). `true` if found.
    fn release(&mut self, key: &str, at: DateTime<Utc>) -> bool {
        if self.last_sent.get(key) == Some(&at) {
            self.last_sent.remove(key);
            self.counts.remove(key);
            true
        } else {
            false
        }
    }

    /// Drop entries that no longer suppress anything.
    fn prune(&mut self, now: DateTime<Utc>, min_interval: Duration) {
        let interval = chrono::Duration::from_std(min_interval).unwrap_or(chrono::Duration::MAX);
        self.last_sent
            .retain(|_, last| now.signed_duration_since(*last) < interval);
        let kept = &self.last_sent;
        self.counts.retain(|key, _| kept.contains_key(key));
    }
}

/// A recording [`Alerter`], for other modules' tests
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    /// Records what it would have sent.
    #[derive(Default, Clone)]
    pub(crate) struct Recorder(pub(crate) Arc<Mutex<Vec<String>>>);

    #[async_trait::async_trait]
    impl Mailer for Recorder {
        async fn send(&self, message: Message) -> anyhow::Result<()> {
            self.0
                .lock()
                .unwrap()
                .push(String::from_utf8(message.formatted()).unwrap());
            Ok(())
        }
    }

    impl Recorder {
        /// The mails sent so far
        pub(crate) fn sent(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    /// A server that never answers (SMTP black-holed).
    struct BlackHole;

    #[async_trait::async_trait]
    impl Mailer for BlackHole {
        async fn send(&self, _: Message) -> anyhow::Result<()> {
            std::future::pending().await
        }
    }

    /// [`recording`]'s config, mailed into a black hole.
    pub(crate) fn black_hole(data_dir: &Path) -> Alerter {
        let config: AlertsConfig = toml::from_str(
            r#"
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        )
        .unwrap();
        Alerter::with_mailer(&config, Box::new(BlackHole), data_dir, None)
    }

    /// Every configurable kind, rate state under `data_dir`, mailed to
    /// `sent`
    pub(crate) fn recording(data_dir: &Path, sent: &Recorder) -> Alerter {
        let config: AlertsConfig = toml::from_str(
            r#"
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        )
        .unwrap();
        config.validate().unwrap();
        Alerter::with_mailer(&config, Box::new(sent.clone()), data_dir, None)
    }
}

#[cfg(test)]
mod tests {
    /// Where a mail tells the operator to stop an agent, it says what a
    /// stop over an answer of yes (or a waiting re-offer) needs: without
    /// `--against-answer` that stop is refused.
    #[test]
    fn a_suggested_stop_names_the_override_it_may_need() {
        for kind in [
            super::AlertKind::SealedStateUploadingInDoubt,
            super::AlertKind::SealedStateServerChainBroken,
        ] {
            let m = kind.meaning();
            assert!(
                m.contains("sealed-stop") && m.contains("--against-answer"),
                "{m}"
            );
        }
    }

    /// The unchained-agents mail says why some agents are left out: the
    /// could-not-chain record, by its file's name.
    #[test]
    fn the_unchained_mail_names_the_could_not_chain_record() {
        let m = super::AlertKind::SealedStateUnchainedAgents.meaning();
        assert!(
            m.contains(crate::sealed::unchainable::RECORD) && m.contains("left_out"),
            "{m}"
        );
    }

    use super::testing::Recorder;
    use super::*;

    const FULL: &str = r#"
        instance = "balerion"
        events = ["governance_log_refused", "model_switch_failed"]
        min_interval_secs = 600

        [email]
        smtp_host = "smtp.example.com"
        username = "someone@example.com"
        password_file = "/nonexistent"
        from = "Agora seed runner <someone@example.com>"
        to = ["operator@example.com", "Second <second@example.com>"]
    "#;

    fn parse(src: &str) -> AlertsConfig {
        toml::from_str(src).expect("parses")
    }

    #[test]
    fn full_table_parses_and_validates() {
        let c = parse(FULL);
        c.validate().unwrap();
        assert_eq!(c.min_interval_secs, 600);
        assert_eq!(
            c.events(),
            [
                AlertKind::GovernanceLogRefused,
                AlertKind::ModelSwitchFailed
            ]
            .into_iter()
            .collect()
        );
        let email = c.email.as_ref().unwrap();
        assert_eq!(email.tls(), TlsMode::Starttls);
        assert_eq!(email.port(), 587);
        let (_, to) = email.validate().unwrap();
        assert_eq!(to.len(), 2);
    }

    #[test]
    fn defaults_are_every_event_and_an_hour() {
        let c = parse(
            r#"
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        );
        c.validate().unwrap();
        assert_eq!(c.events().len(), AlertKind::ALL.len());
        assert!(!c.events().contains(&AlertKind::Test));
        assert_eq!(c.min_interval_secs, 3600);
    }

    #[test]
    fn port_465_means_implicit_tls_and_vice_versa() {
        let email = |extra: &str| {
            parse(&format!(
                "[email]\nsmtp_host = \"h\"\nfrom = \"a@x.org\"\nto = [\"b@x.org\"]\n{extra}"
            ))
            .email
            .unwrap()
        };
        let e = email("smtp_port = 465");
        assert_eq!((e.tls(), e.port()), (TlsMode::Implicit, 465));
        let e = email("tls = \"implicit\"");
        assert_eq!((e.tls(), e.port()), (TlsMode::Implicit, 465));
        let e = email("tls = \"none\"");
        assert_eq!((e.tls(), e.port()), (TlsMode::None, 25));
        let e = email("tls = \"starttls\"\nsmtp_port = 2525");
        assert_eq!((e.tls(), e.port()), (TlsMode::Starttls, 2525));
    }

    #[test]
    fn mistakes_fail_at_load() {
        let bad = |src: &str| {
            let r: Result<AlertsConfig, _> = toml::from_str(src);
            match r {
                Err(_) => true,
                Ok(c) => c.validate().is_err(),
            }
        };
        let base = "smtp_host = \"h\"\nfrom = \"a@x.org\"\nto = [\"b@x.org\"]\n";
        assert!(bad("min_interval_secs = 60\n"), "no channel");
        assert!(
            bad(&format!("events = []\n[email]\n{base}")),
            "empty events"
        );
        assert!(
            bad(&format!("events = [\"session_stalled\"]\n[email]\n{base}")),
            "unknown event"
        );
        assert!(
            bad(&format!("events = [\"test\"]\n[email]\n{base}")),
            "test is not configurable"
        );
        assert!(bad(&format!("[email]\n{base}smtp_prot = 25\n")), "typo");
        assert!(bad(&format!("mail_interval = 5\n[email]\n{base}")), "typo");
        assert!(
            bad("[email]\nsmtp_host = \"h\"\nfrom = \"not an address\"\nto = [\"b@x.org\"]\n"),
            "bad from"
        );
        assert!(
            bad("[email]\nsmtp_host = \"h\"\nfrom = \"a@x.org\"\nto = []\n"),
            "no to"
        );
        assert!(
            bad(&format!("[email]\n{base}username = \"u\"\n")),
            "username without password"
        );
        assert!(
            bad(&format!(
                "[email]\n{base}username = \"u\"\npassword_file = \"/p\"\ntls = \"none\"\n"
            )),
            "credentials in the clear"
        );
        assert!(
            bad(&format!("[email]\n{base}tls = \"ssl\"\n")),
            "unknown tls mode"
        );
        assert!(
            bad(&format!("instance = \"\"\n[email]\n{base}")),
            "blank instance"
        );
        assert!(
            bad(&format!("[email]\n{base}smtp_host = \"h\"\n")),
            "duplicate key"
        );
    }

    #[test]
    fn missing_password_file_fails_at_build() {
        let c = parse(FULL);
        let err = Alerter::from_config(&c, Path::new("/tmp"), None).unwrap_err();
        assert!(format!("{err:#}").contains("password_file"), "{err:#}");
    }

    #[test]
    fn secret_is_redacted() {
        let s = Secret::new("hunter2".into());
        assert_eq!(format!("{s:?} {s}"), "[REDACTED] [REDACTED]");
    }

    #[test]
    fn rate_state_limits_per_key_and_prunes() {
        let hour = Duration::from_secs(3600);
        let t0 = DateTime::parse_from_rfc3339("2026-09-26T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut s = RateState::default();
        assert!(s.allow("a|1", t0, hour, None));
        assert!(!s.allow("a|1", t0 + chrono::Duration::minutes(59), hour, None));
        assert!(s.allow("a|2", t0, hour, None), "keys are independent");
        assert!(s.allow("a|1", t0 + chrono::Duration::minutes(60), hour, None));
        s.prune(t0 + chrono::Duration::minutes(90), hour);
        assert_eq!(s.last_sent.len(), 1, "a|2 aged out, a|1 (at 60) did not");
        // Releasing only undoes the matching reservation.
        assert!(!s.release("a|1", t0));
        assert!(s.release("a|1", t0 + chrono::Duration::minutes(60)));
        assert!(s.last_sent.is_empty());
    }

    /// A summary of more agents than the last one sent under its key goes
    /// out inside the limit: one drop can't hide the next sweep's 1,500.
    #[test]
    fn a_larger_summary_passes_the_rate_limit() {
        let hour = Duration::from_secs(3600);
        let t0 = DateTime::parse_from_rfc3339("2026-11-11T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let m = |n| t0 + chrono::Duration::minutes(n);
        let mut s = RateState::default();
        assert!(s.allow("drop|-", t0, hour, Some(1)));
        assert!(
            !s.allow("drop|-", m(10), hour, Some(1)),
            "the same count waits"
        );
        assert!(s.allow("drop|-", m(20), hour, Some(1_500)), "a jump passes");
        assert!(!s.allow("drop|-", m(30), hour, Some(1_400)), "fewer waits");
        assert!(!s.allow("drop|-", m(40), hour, None));
        assert!(
            s.allow("drop|-", m(81), hour, Some(3)),
            "after the hour, any"
        );
    }

    /// `dispatch` says whether the mail went out: not when the send fails
    /// (and its slot is given back), not inside the rate limit, always for
    /// an unlimited kind.
    #[tokio::test]
    async fn dispatch_is_true_only_for_a_mail_that_went_out() {
        let dir = temp_dir("dispatch");
        let config = parse(
            r#"
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        );
        let failing = Alerter::with_mailer(&config, Box::new(Failing), &dir, None);
        let alert = || Alert::new(AlertKind::SessionFailed, "x").model("m");
        assert!(
            !failing.dispatch(alert(), Duration::from_secs(10)).await,
            "the send failed"
        );
        let sent = Recorder::default();
        let ok = Alerter::with_mailer(&config, Box::new(sent.clone()), &dir, None);
        assert!(
            ok.dispatch(alert(), Duration::from_secs(10)).await,
            "the failed one's slot was given back"
        );
        assert!(
            !ok.dispatch(alert(), Duration::from_secs(10)).await,
            "inside the rate limit"
        );
        let refusal = || Alert::new(AlertKind::ApiRefusal, "x").model("m");
        assert!(ok.dispatch(refusal(), Duration::from_secs(10)).await);
        assert!(
            ok.dispatch(refusal(), Duration::from_secs(10)).await,
            "unlimited"
        );
        assert_eq!(sent.sent().len(), 3);
        assert!(
            !Alerter::off()
                .dispatch(alert(), Duration::from_secs(10))
                .await
        );
    }

    #[test]
    fn rate_keys_prefer_agent_then_model() {
        let id = AgentId::from(uuid::Uuid::nil());
        let a = Alert::new(AlertKind::ModelSwitchFailed, "x")
            .agent("ada", id)
            .model("m");
        assert_eq!(a.rate_key(), format!("model_switch_failed|{id}"));
        let a = Alert::new(AlertKind::ScheduleCeilingHit, "x").model("m");
        assert_eq!(a.rate_key(), "schedule_ceiling_hit|m");
        let a = Alert::new(AlertKind::GovernanceLogRefused, "x");
        assert_eq!(a.rate_key(), "governance_log_refused|-");
    }

    #[test]
    fn rendering_says_what_who_and_what_to_do() {
        let id = AgentId::from(uuid::Uuid::nil());
        let alert = Alert::new(
            AlertKind::ModelSwitchFailed,
            "consented model change not applied",
        )
        .agent("ada", id)
        .model("b.gguf")
        .detail("from", "a.gguf")
        .detail("error", "403");
        let (subject, body) = alert.render(&RenderContext {
            instance: Some("balerion"),
            log_path: Some(Path::new("/logs/seed-log.x.jsonl")),
            min_interval: Duration::from_secs(3600),
        });
        assert_eq!(
            subject,
            "[Agora seed runner balerion] model_switch_failed: ada"
        );
        assert!(body.starts_with("consented model change not applied\n"));
        assert!(body.contains(AlertKind::ModelSwitchFailed.meaning()));
        assert!(body.contains(&format!("agent:    ada ({id})")));
        assert!(body.contains("model:    b.gguf"));
        assert!(body.contains("from:     a.gguf"));
        assert!(body.contains("error:    403"));
        assert!(body.contains("/logs/seed-log.x.jsonl"));
        assert!(body.contains("held for 1 h"));

        let (subject, body) = Alert::new(AlertKind::GovernanceLogRefused, "REFUSING TO RUN")
            .render(&RenderContext {
                instance: None,
                log_path: None,
                min_interval: Duration::ZERO,
            });
        assert_eq!(subject, "[Agora seed runner] governance_log_refused");
        assert!(!body.contains("held for"), "no limit, no note");
        assert!(!body.contains("agent:"));
    }

    struct Failing;

    #[async_trait::async_trait]
    impl Mailer for Failing {
        async fn send(&self, _: Message) -> anyhow::Result<()> {
            anyhow::bail!("connection refused")
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("agora-seed-alerts-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn open_config() -> AlertsConfig {
        parse(
            r#"
            events = ["governance_log_refused", "schedule_ceiling_hit"]
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        )
    }

    #[tokio::test]
    async fn notify_filters_limits_and_persists_across_restarts() {
        let dir = temp_dir("notify");
        let sent = Recorder::default();
        let config = open_config();
        let alerter = Alerter::with_mailer(&config, Box::new(sent.clone()), &dir, None);
        alerter.notify(Alert::new(AlertKind::GovernanceLogRefused, "refused"));
        alerter.flush(Duration::from_secs(5)).await;
        // Not configured: never sent.
        alerter.notify(Alert::new(AlertKind::ModelSwitchFailed, "nope"));
        // Same key again: inside the hour.
        alerter.notify(Alert::new(AlertKind::GovernanceLogRefused, "again"));
        alerter.flush(Duration::from_secs(5)).await;
        assert_eq!(sent.0.lock().unwrap().len(), 1);
        let mail = sent.0.lock().unwrap()[0].clone();
        assert!(mail.contains("Subject: [Agora seed runner] governance_log_refused"));
        assert!(mail.contains("To: b@example.com"));

        // A "restart": a fresh alerter over the same data dir still holds.
        let alerter = Alerter::with_mailer(&config, Box::new(sent.clone()), &dir, None);
        alerter.notify(Alert::new(AlertKind::GovernanceLogRefused, "restart"));
        alerter.notify(Alert::new(AlertKind::ScheduleCeilingHit, "slow").model("m"));
        alerter.flush(Duration::from_secs(5)).await;
        let sent = sent.0.lock().unwrap();
        assert_eq!(sent.len(), 2, "only the new key went out");
        assert!(sent[1].contains("schedule_ceiling_hit: m"));
    }

    #[tokio::test]
    async fn a_failed_send_does_not_use_up_the_interval() {
        let dir = temp_dir("failed");
        let config = open_config();
        let alerter = Alerter::with_mailer(&config, Box::new(Failing), &dir, None);
        alerter.notify(Alert::new(AlertKind::GovernanceLogRefused, "refused"));
        alerter.flush(Duration::from_secs(5)).await;
        let state = RateState::load(&dir.join(STATE_FILE)).await.unwrap();
        assert!(state.last_sent.is_empty(), "{state:?}");

        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&config, Box::new(sent.clone()), &dir, None);
        alerter.notify(Alert::new(AlertKind::GovernanceLogRefused, "refused"));
        alerter.flush(Duration::from_secs(5)).await;
        assert_eq!(sent.0.lock().unwrap().len(), 1);
    }

    /// No rate limit, so no state file: nothing but the window decides,
    /// and no file I/O lets a paused clock run ahead.
    fn unlimited_config() -> AlertsConfig {
        parse(
            r#"
            min_interval_secs = 0
            [email]
            smtp_host = "localhost"
            from = "a@example.com"
            to = ["b@example.com"]
            "#,
        )
    }

    fn slow(model: &str) -> Alert {
        Alert::new(AlertKind::ScheduleCeilingHit, "slow").model(model)
    }

    /// Fails its first `n` sends with `transient` or not, then records.
    struct Flaky {
        fail: std::sync::atomic::AtomicU32,
        transient: bool,
        tries: Arc<std::sync::atomic::AtomicU32>,
        sent: Recorder,
    }

    #[async_trait::async_trait]
    impl Mailer for Flaky {
        async fn send(&self, message: Message) -> anyhow::Result<()> {
            use std::sync::atomic::Ordering::SeqCst;
            self.tries.fetch_add(1, SeqCst);
            if self.fail.load(SeqCst) > 0 {
                self.fail.fetch_sub(1, SeqCst);
                let e = anyhow::anyhow!("421 4.3.0 Temporary System Problem");
                return Err(if self.transient {
                    Transient(e).into()
                } else {
                    e
                });
            }
            self.sent.send(message).await
        }
    }

    /// 2026-12-02: 25 alerts in one second, one mail each. Now an alert
    /// after a quiet window goes at once; the rest of the window's go
    /// together when it ends.
    #[tokio::test(start_paused = true)]
    async fn alerts_inside_a_window_go_out_as_one_mail() {
        let dir = temp_dir("window");
        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&unlimited_config(), Box::new(sent.clone()), &dir, None);
        alerter.notify(slow("first"));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(sent.sent().len(), 1, "the first at once");
        assert!(sent.sent()[0].contains("schedule_ceiling_hit: first"));
        for model in ["a", "b", "c"] {
            alerter.notify(slow(model));
        }
        tokio::time::sleep(Duration::from_secs(30)).await;
        assert_eq!(sent.sent().len(), 1, "inside the window: waiting");
        tokio::time::sleep(Duration::from_secs(31)).await;
        let mails = sent.sent();
        assert_eq!(mails.len(), 2, "the window's three, together");
        assert!(
            mails[1].contains("3 alerts: schedule_ceiling_hit"),
            "{}",
            mails[1]
        );
        for model in ["model:    a", "model:    b", "model:    c"] {
            assert!(mails[1].contains(model), "{}", mails[1]);
        }
    }

    /// A flush sends what waits at once, window or not.
    #[tokio::test(start_paused = true)]
    async fn a_flush_sends_what_waits_now() {
        let dir = temp_dir("flush-now");
        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&unlimited_config(), Box::new(sent.clone()), &dir, None);
        alerter.notify(slow("first"));
        tokio::time::sleep(Duration::from_secs(1)).await;
        alerter.notify(slow("second"));
        let before = tokio::time::Instant::now();
        alerter.flush(Duration::from_secs(5)).await;
        assert!(before.elapsed() < Duration::from_secs(5));
        assert_eq!(sent.sent().len(), 2);
    }

    /// An awaited alert goes out at once and starts the window again.
    #[tokio::test(start_paused = true)]
    async fn an_awaited_alert_skips_the_queue_and_starts_the_window() {
        let dir = temp_dir("awaited");
        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&unlimited_config(), Box::new(sent.clone()), &dir, None);
        assert!(
            alerter
                .dispatch(slow("told"), Duration::from_secs(10))
                .await
        );
        alerter.notify(slow("queued"));
        tokio::time::sleep(Duration::from_secs(30)).await;
        assert_eq!(sent.sent().len(), 1, "the queued one waits for the window");
        tokio::time::sleep(Duration::from_secs(31)).await;
        assert_eq!(sent.sent().len(), 2);
    }

    /// The review of 2026-12-02: an awaited mail sent while a digest waits
    /// moves its window; the digest doesn't follow it out at the old time.
    #[tokio::test(start_paused = true)]
    async fn an_awaited_alert_while_a_digest_waits_moves_its_window() {
        let dir = temp_dir("awaited-while-waiting");
        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&unlimited_config(), Box::new(sent.clone()), &dir, None);
        alerter.notify(slow("first"));
        tokio::time::sleep(Duration::from_secs(1)).await;
        alerter.notify(slow("queued"));
        tokio::time::sleep(Duration::from_secs(57)).await;
        assert!(
            alerter
                .dispatch(slow("told"), Duration::from_secs(10))
                .await
        );
        assert_eq!(sent.sent().len(), 2);
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(sent.sent().len(), 2, "not at the old window's end");
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(sent.sent().len(), 3, "at the new one's");
    }

    /// Gmail's 421 is retried at the next window; a permanent error isn't.
    #[tokio::test(start_paused = true)]
    async fn a_temporary_error_is_retried_and_a_permanent_one_is_not() {
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        let dir = temp_dir("transient");
        let make = |transient, fail| {
            let tries = Arc::new(AtomicU32::new(0));
            let sent = Recorder::default();
            let flaky = Flaky {
                fail: AtomicU32::new(fail),
                transient,
                tries: tries.clone(),
                sent: sent.clone(),
            };
            let alerter = Alerter::with_mailer(&unlimited_config(), Box::new(flaky), &dir, None);
            (alerter, tries, sent)
        };
        let (alerter, tries, sent) = make(true, 2);
        alerter.notify(slow("m"));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!((tries.load(SeqCst), sent.sent().len()), (1, 0));
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!((tries.load(SeqCst), sent.sent().len()), (2, 0));
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(
            (tries.load(SeqCst), sent.sent().len()),
            (3, 1),
            "the third try"
        );

        let (alerter, tries, sent) = make(true, SEND_ATTEMPTS);
        alerter.notify(slow("m"));
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert_eq!(
            tries.load(SeqCst),
            SEND_ATTEMPTS,
            "given up after the last try"
        );
        assert!(sent.sent().is_empty());

        let (alerter, tries, sent) = make(false, 1);
        alerter.notify(slow("m"));
        tokio::time::sleep(Duration::from_secs(600)).await;
        assert_eq!(tries.load(SeqCst), 1, "a permanent error: not retried");
        assert!(sent.sent().is_empty());
    }

    /// A digest writes out [`DIGEST_MAX`] alerts and says how many it left
    /// out, by kind.
    #[test]
    fn a_long_digest_says_what_it_left_out() {
        let mut alerts: Vec<Alert> = (0..DIGEST_MAX).map(|i| slow(&format!("m{i}"))).collect();
        alerts.extend(
            (0..3).map(|i| Alert::new(AlertKind::SessionFailed, "x").model(format!("s{i}"))),
        );
        let refs: Vec<&Alert> = alerts.iter().collect();
        let ctx = RenderContext {
            instance: Some("balerion"),
            log_path: None,
            min_interval: Duration::from_secs(3600),
        };
        let (subject, body) = render_digest(&refs, &ctx);
        assert!(
            subject.starts_with(&format!(
                "[Agora seed runner balerion] {} alerts: schedule_ceiling_hit \u{d7}{DIGEST_MAX}, \
                 session_failed \u{d7}3",
                DIGEST_MAX + 3
            )),
            "{subject}"
        );
        assert_eq!(body.matches("\n- ").count(), DIGEST_MAX);
        // The review of 2026-12-02: the rarer kind, arriving last, keeps
        // its details; the burst's last are left out
        for i in 0..3 {
            assert!(body.contains(&format!("model:    s{i}")), "{body}");
        }
        assert!(
            body.contains(&format!(
                "Left out of this mail: 3 more (schedule_ceiling_hit \u{d7}3); the {DIGEST_MAX} \
                 above are written out."
            )),
            "{body}"
        );
    }

    #[tokio::test]
    async fn test_alert_bypasses_events_and_limit() {
        let dir = temp_dir("test");
        let sent = Recorder::default();
        let alerter = Alerter::with_mailer(&open_config(), Box::new(sent.clone()), &dir, None);
        alerter.send_test().await.unwrap();
        alerter.send_test().await.unwrap();
        assert_eq!(sent.0.lock().unwrap().len(), 2);
        assert!(sent.0.lock().unwrap()[0].contains("test_alert"));
        assert!(Alerter::off().send_test().await.is_err());
        let failing = Alerter::with_mailer(&open_config(), Box::new(Failing), &dir, None);
        assert!(failing.send_test().await.is_err());
    }
}
