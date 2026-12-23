//! Graceful stop by signal (agora-agents#293; Steward, 2026-10-26 and
//! 2026-10-27: "SIGINT exits after the current session, SIGTERM after the
//! current turn, and a second signal exits at once").
//!
//! | Signal | Effect |
//! |---|---|
//! | `SIGINT` | Drain: no new session starts; each session in flight runs to its end (teardown, saves, ledgers), then the runner exits [`STOPPED_EXIT`]. No deadline. |
//! | `SIGTERM` | End the turn: each session in flight finishes the turn in flight (its model call returns, its tool results are seated), then closes the way a spent round budget closes it (the agent is told why, and its memory turn follows; nothing optional after it) and is saved, complete. A session that hadn't had its first turn has it first. No new session starts. Exits [`STOPPED_EXIT`], within the deadline (`--stop-deadline-secs`, [`DEFAULT_DEADLINE`]), which waits for a closing memory rewrite within its bound (`--stop-closing-secs`, [`DEFAULT_CLOSING`]); past that, at once with [`DEADLINE_EXIT`]. |
//! | `SIGTERM` while draining | The drain becomes an end-turn, with its deadline. |
//! | `SIGINT` while draining, or either after `SIGTERM` | Exit at once, `128 + signal`: today's kill, which [`crate::interrupted`] recovers from. |
//!
//! `SIGTERM` after `SIGINT` raises the stop rather than cutting it, so a
//! shutdown or `systemctl stop` arriving during a drain still lets the turns
//! finish. A repeat of the same signal, or anything after `SIGTERM`, is
//! someone meaning "now".
//!
//! The reactor reads the level at session and turn boundaries
//! ([`agora_agentkit::reactor::Stop`]); this module only raises it and keeps
//! the deadline. A session cut by the immediate exit has no teardown and no
//! save, as before: its journal becomes the interrupted-session notice next
//! session.
//!
//! The handlers are installed just before the run starts. Before then the
//! default disposition stands (an immediate kill), and no session is open.
//!
//! **A closing session is not cut by the deadline** (0.193.1). Once a stop
//! ends turns, nothing optional is asked after a session's closing memory
//! rewrite (agentkit's soul mutation, evolution entry and survey, and the
//! runner's offers), so its save follows at once. A session counts as
//! closing ([`InFlight`]) from the start of that rewrite until it is saved.
//! At the deadline, while any session in flight is closing, the deadline
//! moves to the latest closing session's start plus the closing bound
//! (`--stop-closing-secs`, [`DEFAULT_CLOSING`]), and the move is logged
//! (`stop_deadline_extended`). Past that bound, or with no session
//! closing, the cut is as before, and it is logged with who was cut in
//! which part (`stop_deadline_passed`); each session cut gets a `cut` line
//! in its journal, so its next session's opening says it was cut short,
//! and whether its memory was updated ([`crate::interrupted`]).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::journal::{JournalLine, SessionEnded, SessionJournal};
use agora_agentkit::reactor::{SessionFailure, Stop, StopLevel};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::oneshot;
use tokio::time::Instant;

/// How long a closing memory rewrite may run, from its start, before a
/// stop whose deadline has passed cuts it: the slowest closing rewrite on
/// the local models took 23 minutes (2026-12-23), and a save needs
/// seconds. The runner has no response timeout of its own to take it
/// from (a local model's request has none), so it is set here and by
/// `--stop-closing-secs`. The units' `TimeoutStopSec` sits above the
/// deadline plus this
pub const DEFAULT_CLOSING: Duration = Duration::from_secs(30 * 60);

/// The sessions in flight, shared by the run's sessions and the signal
/// task: whether each is closing, and where its journal is, so a cut can
/// say what it cut
#[derive(Debug, Clone, Default)]
pub struct InFlight(Arc<Mutex<BTreeMap<AgentId, InFlightSession>>>);

#[derive(Debug, Clone)]
struct InFlightSession {
    name: String,
    journal: Option<PathBuf>,
    /// When its closing memory rewrite began, if it has
    closing_since: Option<Instant>,
}

impl InFlight {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<AgentId, InFlightSession>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A session began
    pub fn begin(&self, id: AgentId, name: &str, journal: Option<PathBuf>) {
        self.lock().insert(
            id,
            InFlightSession {
                name: name.to_owned(),
                journal,
                closing_since: None,
            },
        );
    }

    /// Its closing memory rewrite began (the first call counts)
    pub fn closing(&self, id: AgentId) {
        if let Some(s) = self.lock().get_mut(&id)
            && s.closing_since.is_none()
        {
            s.closing_since = Some(Instant::now());
        }
    }

    /// It is saved (or ended without a save to wait for)
    pub fn end(&self, id: AgentId) {
        self.lock().remove(&id);
    }

    /// Each session in flight, and whether it is closing (for tests)
    #[cfg(test)]
    pub fn states(&self) -> Vec<(AgentId, bool)> {
        self.lock()
            .iter()
            .map(|(id, s)| (*id, s.closing_since.is_some()))
            .collect()
    }

    /// What to do at `now`, the deadline (or its extension) having passed
    fn at_deadline(&self, now: Instant, closing_bound: Duration) -> AtDeadline {
        let sessions = self.lock();
        let until = sessions
            .values()
            .filter_map(|s| s.closing_since)
            .map(|since| since + closing_bound)
            .max();
        match until {
            Some(until) if until > now => AtDeadline::Extend {
                until,
                closing: sessions
                    .values()
                    .filter(|s| s.closing_since.is_some_and(|c| c + closing_bound > now))
                    .map(|s| s.name.clone())
                    .collect(),
            },
            _ => AtDeadline::Cut(
                sessions
                    .iter()
                    .map(|(id, s)| Cut {
                        id: *id,
                        name: s.name.clone(),
                        journal: s.journal.clone(),
                        during: if s.closing_since.is_some() {
                            "memory"
                        } else {
                            "acting"
                        },
                    })
                    .collect(),
            ),
        }
    }
}

/// What the deadline comes to
#[derive(Debug, PartialEq)]
enum AtDeadline {
    /// A closing session is within its bound: wait for it, to `until`
    Extend {
        until: Instant,
        closing: Vec<String>,
    },
    /// Cut these, as they are
    Cut(Vec<Cut>),
}

/// A session a deadline cut
#[derive(Debug, Clone, PartialEq)]
struct Cut {
    id: AgentId,
    name: String,
    journal: Option<PathBuf>,
    /// `"acting"`, or `"memory"` for one in its closing rewrite
    during: &'static str,
}

/// Log the cut, and give each session cut its journal's `cut` line, so its
/// next session says it was cut short and whether its memory was updated.
/// A line that can't be written is logged; the exit goes on
async fn record_cut(cut: &[Cut], deadline: Duration) {
    let names = |during: &str| -> Vec<&str> {
        cut.iter()
            .filter(|c| c.during == during)
            .map(|c| c.name.as_str())
            .collect()
    };
    tracing::error!(
        event_type = "stop_deadline_passed",
        deadline_secs = deadline.as_secs(),
        exit_code = DEADLINE_EXIT,
        cut_closing = ?names("memory"),
        cut_acting = ?names("acting"),
        "the stop took too long; exiting now, cutting the sessions in flight          (those closing lose their memory rewrite)"
    );
    for c in cut {
        let Some(path) = &c.journal else {
            continue;
        };
        let line = JournalLine::Ended(SessionEnded {
            at: chrono::Utc::now(),
            failure: SessionFailure::Cut {
                during: c.during.to_owned(),
            },
            told: false,
        });
        if let Err(e) = SessionJournal::new(path).append(&line).await {
            tracing::error!(
                event_type = "stop_cut_not_journaled",
                agent_id = %c.id,
                path = %path.display(),
                error = %e,
                "the cut couldn't be written to the session's journal; its next \
                 session says it was interrupted only if it wrote something"
            );
        }
    }
}

/// How long a `SIGTERM` stop may take before the runner exits at once. A
/// turn on the local models takes 19 s at the median and 3 min at p90, the
/// tail after a stop one more (the memory rewrite: nothing optional follows
/// it once a stop ends turns, 0.193.1), and the slowest turns of October
/// 2026 took 20 to 50 min. Half
/// an hour lets nearly every stop finish and bounds one stuck on a backend
/// (blallama "Session is busy" for an hour, 2026-10-25). The units'
/// `TimeoutStopSec` sits above it.
pub const DEFAULT_DEADLINE: Duration = Duration::from_secs(30 * 60);

/// The exit status of a run a signal stopped gracefully, either way. Not 0:
/// under `Restart=always` a 0 restarts the unit after its cooldown, so a
/// drain sent with `systemctl kill` would quietly become a restart. The
/// units list it in `RestartPreventExitStatus=` and `SuccessExitStatus=`
/// (review of agora-agents#293).
pub const STOPPED_EXIT: i32 = 3;

/// The exit status when the deadline passes, cutting the sessions in
/// flight. Not a success to systemd, so the failure mail says so.
pub const DEADLINE_EXIT: i32 = 124;

/// How long [`Exit`]'s receiver gets to exit (flushing the log) before the
/// signal task exits the process itself
const EXIT_GRACE: Duration = Duration::from_secs(10);

/// A signal the runner answers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    Int,
    Term,
}

impl Signal {
    fn name(self) -> &'static str {
        match self {
            Signal::Int => "SIGINT",
            Signal::Term => "SIGTERM",
        }
    }

    /// The shell's status for a process this signal killed
    fn exit_code(self) -> i32 {
        128 + match self {
            Signal::Int => 2,
            Signal::Term => 15,
        }
    }
}

/// What a signal does, given how far the stop has gone
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Raise(StopLevel),
    Exit(i32),
}

fn on_signal(level: StopLevel, signal: Signal) -> Action {
    match (level, signal) {
        (StopLevel::Run, Signal::Int) => Action::Raise(StopLevel::Drain),
        (StopLevel::Run | StopLevel::Drain, Signal::Term) => Action::Raise(StopLevel::EndTurn),
        (StopLevel::Drain | StopLevel::EndTurn, _) => Action::Exit(signal.exit_code()),
    }
}

/// Resolves with the status to exit with at once: a second signal, or the
/// deadline. Never resolves for a stop that finishes in time.
pub struct Exit(oneshot::Receiver<i32>);

impl Exit {
    pub async fn wait(self) -> i32 {
        match self.0.await {
            Ok(code) => code,
            // The signal task is gone (it never is, but then nothing will
            // ever ask for an exit).
            Err(_) => std::future::pending().await,
        }
    }
}

/// Answer `SIGINT` and `SIGTERM` from now on by raising `stop` (see the
/// [module docs](self)), with `deadline` for a `SIGTERM` stop, moved for
/// the sessions `in_flight` that are closing, by up to `closing_bound`
/// from each one's start.
pub fn install(
    stop: Stop,
    deadline: Duration,
    in_flight: InFlight,
    closing_bound: Duration,
) -> std::io::Result<Exit> {
    let mut int = signal(SignalKind::interrupt())?;
    let mut term = signal(SignalKind::terminate())?;
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let mut cutoff: Option<tokio::time::Instant> = None;
        let code = loop {
            let received = tokio::select! {
                _ = int.recv() => Signal::Int,
                _ = term.recv() => Signal::Term,
                () = async { tokio::time::sleep_until(cutoff.expect("guarded")).await },
                    if cutoff.is_some() =>
                {
                    match in_flight.at_deadline(Instant::now(), closing_bound) {
                        AtDeadline::Extend { until, closing } => {
                            tracing::warn!(
                                event_type = "stop_deadline_extended",
                                deadline_secs = deadline.as_secs(),
                                closing_bound_secs = closing_bound.as_secs(),
                                waits_secs = until.saturating_duration_since(Instant::now()).as_secs(),
                                closing = ?closing,
                                "the stop's deadline passed with sessions in their closing memory \
                                 rewrite: waiting for them, within their bound"
                            );
                            cutoff = Some(until);
                            continue;
                        }
                        AtDeadline::Cut(cut) => {
                            record_cut(&cut, deadline).await;
                            break DEADLINE_EXIT;
                        }
                    }
                }
            };
            match on_signal(stop.level(), received) {
                Action::Raise(level) => {
                    stop.request(level);
                    if level == StopLevel::EndTurn && cutoff.is_none() {
                        cutoff = Some(tokio::time::Instant::now() + deadline);
                    }
                    tracing::warn!(
                        event_type = "stop_requested",
                        signal = received.name(),
                        level = %level,
                        deadline_secs = cutoff.map(|_| deadline.as_secs()),
                        "stopping: {}",
                        match level {
                            StopLevel::Drain => "no new session starts; those in flight finish",
                            _ => "no new session starts; those in flight close after this turn",
                        }
                    );
                }
                Action::Exit(code) => {
                    tracing::warn!(
                        event_type = "stop_immediate",
                        signal = received.name(),
                        exit_code = code,
                        "a second signal: exiting now, cutting the sessions in flight"
                    );
                    break code;
                }
            }
        };
        let _ = tx.send(code);
        // Whoever holds `Exit` exits; should it not get to run, this does.
        tokio::time::sleep(EXIT_GRACE).await;
        std::process::exit(code);
    });
    Ok(Exit(rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The deadline passing while a session is in its closing rewrite
    /// doesn't cut it: it waits to the rewrite's start plus the closing
    /// bound. Past that, or with no session closing, it cuts, naming who
    /// was cut in which part
    #[test]
    fn the_deadline_waits_for_a_closing_rewrite_within_its_bound() {
        let bound = Duration::from_secs(600);
        let in_flight = InFlight::default();
        let (acting, closing) = (AgentId::new(), AgentId::new());
        in_flight.begin(acting, "ada", None);
        in_flight.begin(closing, "bea", None);
        let now = Instant::now();
        // No session closing: cut at once
        match in_flight.at_deadline(now, bound) {
            AtDeadline::Cut(cut) => assert_eq!(cut.len(), 2),
            other => panic!("{other:?}"),
        }
        in_flight.closing(closing);
        let since = Instant::now();
        // Within the closing session's bound: wait for it
        match in_flight.at_deadline(since + Duration::from_secs(60), bound) {
            AtDeadline::Extend { until, closing } => {
                // The rewrite's start (just before `since`) plus the bound
                assert!(until <= since + bound && until + Duration::from_secs(1) > since + bound);
                assert_eq!(closing, ["bea"]);
            }
            other => panic!("{other:?}"),
        }
        // Past it: cut, each in its part
        match in_flight.at_deadline(since + bound + Duration::from_secs(1), bound) {
            AtDeadline::Cut(cut) => {
                let parts: Vec<_> = cut.iter().map(|c| (c.name.as_str(), c.during)).collect();
                assert!(parts.contains(&("ada", "acting")), "{parts:?}");
                assert!(parts.contains(&("bea", "memory")), "{parts:?}");
            }
            other => panic!("{other:?}"),
        }
        // Saved: out of flight, nothing to wait for
        in_flight.end(closing);
        assert!(matches!(
            in_flight.at_deadline(since + Duration::from_secs(60), bound),
            AtDeadline::Cut(_)
        ));
    }

    /// A cut session's journal gets its `cut` line, and its next session
    /// says it was cut short and whether its memory was updated
    #[tokio::test]
    async fn a_cut_is_journaled_and_told_next_session() {
        let dir = crate::sealed::TestDir::new("signals-cut");
        let journal = SessionJournal::in_dir(dir.join("agent"));
        std::fs::create_dir_all(dir.join("agent")).unwrap();
        journal
            .begin(
                agora_agentkit::reactor::journal::SessionHeader {
                    started_at: chrono::Utc::now(),
                    model: misanthropic::model::Model::from("m".to_string()),
                },
                &Default::default(),
            )
            .await
            .unwrap();
        record_cut(
            &[Cut {
                id: AgentId::new(),
                name: "bea".into(),
                journal: Some(journal.path().to_path_buf()),
                during: "memory",
            }],
            DEFAULT_DEADLINE,
        )
        .await;
        let read = journal.read().await.unwrap();
        let notice = crate::interrupted::notice(&read).unwrap();
        assert!(
            notice.contains(
                "ended early: its runner was stopping, and cut it short during your memory \
                 update when the stop's time ran out. Your memory wasn't updated from that \
                 session."
            ),
            "{notice}"
        );
    }

    #[test]
    fn signals_escalate_and_a_second_exits() {
        use Action::*;
        use StopLevel::*;
        assert_eq!(on_signal(Run, Signal::Int), Raise(Drain));
        assert_eq!(on_signal(Run, Signal::Term), Raise(EndTurn));
        // A shutdown during a drain lets the turns finish
        assert_eq!(on_signal(Drain, Signal::Term), Raise(EndTurn));
        assert_eq!(on_signal(Drain, Signal::Int), Exit(130));
        assert_eq!(on_signal(EndTurn, Signal::Int), Exit(130));
        assert_eq!(on_signal(EndTurn, Signal::Term), Exit(143));
        assert_ne!(DEADLINE_EXIT, Signal::Term.exit_code(), "a cut is mailed");
    }
}
