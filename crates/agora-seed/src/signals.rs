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
//! runner's offers): one not yet asked is skipped, and one seated is
//! abandoned, its request not waited for (agentkit's
//! `abandonable_on_stop`), recording nothing, so it is due again next
//! session. So a session's save follows its rewrite at once. A session
//! counts as closing ([`InFlight`]) from the start of that rewrite until it
//! is settled, saved or not.
//!
//! At the deadline, the sessions closing then are waited for, each up to
//! its rewrite's start plus the closing bound (`--stop-closing-secs`,
//! [`DEFAULT_CLOSING`]), and never past the deadline plus that bound
//! (`stop_deadline_extended`). A session still acting is not waited for,
//! and one that begins closing during the wait doesn't move it: the cut
//! comes when those waited for are settled, or at the wait's end. A cut is
//! logged with who was cut in which part (`stop_deadline_passed`: acting,
//! a trial review, the rewrite, the save), and each session cut gets a
//! `cut` line in its journal (unless its journal already says how it
//! ended, or is gone because its save committed), so its next session's
//! opening says it was cut short and what that means for its memory
//! ([`crate::interrupted`]). When everything waited for settled with
//! nothing to cut, the run's own end gets [`END_OF_RUN`] more, then the
//! runner exits all the same (`stop_end_of_run_overran`). The units'
//! `TimeoutStopSec` sits above the deadline, the bound and that
//! (`stop_bounds`, logged at start).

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
/// task: how far each is in its close, and where its journal is, so a cut
/// can say what it cut. A session leaves it when it is settled, saved or
/// not (agentkit's `on_settled`), whatever ended it
#[derive(Debug, Clone, Default)]
pub struct InFlight(Arc<Mutex<BTreeMap<AgentId, InFlightSession>>>);

#[derive(Debug, Clone)]
struct InFlightSession {
    name: String,
    journal: Option<PathBuf>,
    /// When its closing memory rewrite began, if it has
    closing_since: Option<Instant>,
    /// Its rewrite was taken: what remains is the save
    saving: bool,
    /// A trial review session: its review's answer is recorded only at
    /// teardown, so a cut before the save loses it with the memory update
    review: bool,
}

impl InFlightSession {
    /// What a cut would cut: acting, the trial review (its rewrite
    /// included), the rewrite, or the save after it
    fn part(&self) -> &'static str {
        match (self.closing_since, self.saving, self.review) {
            (_, true, _) => "saving",
            (_, false, true) => "review",
            (Some(_), false, false) => "memory",
            (None, false, false) => "acting",
        }
    }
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
                saving: false,
                review: false,
            },
        );
    }

    /// It is a trial review session
    pub fn reviewing(&self, id: AgentId) {
        if let Some(s) = self.lock().get_mut(&id) {
            s.review = true;
        }
    }

    /// Its closing memory rewrite began (the first call counts)
    pub fn closing(&self, id: AgentId) {
        if let Some(s) = self.lock().get_mut(&id)
            && s.closing_since.is_none()
        {
            s.closing_since = Some(Instant::now());
        }
    }

    /// Its rewrite was taken: what remains is the save
    pub fn saving(&self, id: AgentId) {
        if let Some(s) = self.lock().get_mut(&id) {
            s.closing_since.get_or_insert_with(Instant::now);
            s.saving = true;
        }
    }

    /// It is settled, saved or not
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

    /// At the deadline, `now`: the sessions closing then (in their rewrite,
    /// or saving after it), and how long to wait for them, at most to each
    /// one's rewrite start plus `closing_bound`, and never past `now` plus
    /// it. Only those count: a session still acting is not waited for, and
    /// one that begins closing later doesn't move the wait (review of
    /// 0.193.1: waits chained past the unit's `TimeoutStopSec`)
    fn wait_at_deadline(&self, now: Instant, closing_bound: Duration) -> Option<Wait> {
        let sessions = self.lock();
        let closing: Vec<(AgentId, String, Instant)> = sessions
            .iter()
            .filter_map(|(id, s)| {
                let until = s.closing_since? + closing_bound;
                (until > now).then(|| (*id, s.name.clone(), until))
            })
            .collect();
        let latest = closing.iter().map(|(_, _, until)| *until).max()?;
        Some(Wait {
            until: latest.min(now + closing_bound),
            ids: closing.iter().map(|(id, _, _)| *id).collect(),
            names: closing.into_iter().map(|(_, name, _)| name).collect(),
        })
    }

    /// Whether any of `ids` is still in flight
    fn any_of(&self, ids: &[AgentId]) -> bool {
        let sessions = self.lock();
        ids.iter().any(|id| sessions.contains_key(id))
    }

    /// Every session in flight, as a cut cuts it
    fn cut(&self) -> Vec<Cut> {
        self.lock()
            .iter()
            .map(|(id, s)| Cut {
                id: *id,
                name: s.name.clone(),
                journal: s.journal.clone(),
                during: s.part(),
            })
            .collect()
    }
}

/// What the deadline waits for
#[derive(Debug, PartialEq)]
struct Wait {
    until: Instant,
    ids: Vec<AgentId>,
    names: Vec<String>,
}

/// A session a deadline cut
#[derive(Debug, Clone, PartialEq)]
struct Cut {
    id: AgentId,
    name: String,
    journal: Option<PathBuf>,
    /// `"acting"`, `"memory"` for one in its closing rewrite, or
    /// `"saving"` for one whose rewrite was taken and not yet saved
    during: &'static str,
}

/// Log the cut, and give each session cut its journal's `cut` line, so its
/// next session says it was cut short and what that means for its memory.
/// A session whose journal already ends its part with an `ended` line
/// (its own failure, written at its teardown) keeps that line: a cut never
/// stands in for what is known. A line that can't be written is logged;
/// the exit goes on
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
        cut_acting = ?names("acting"),
        cut_closing = ?names("memory"),
        cut_review = ?names("review"),
        cut_saving = ?names("saving"),
        "the stop took too long; exiting now, cutting the sessions in flight"
    );
    for c in cut {
        let Some(path) = &c.journal else {
            continue;
        };
        if let Err(e) = append_cut(path, c.during).await {
            tracing::error!(
                event_type = "stop_cut_not_journaled",
                agent_id = %c.id,
                path = %path.display(),
                error = %e,
                "the cut couldn't be written to the session's journal; its next session is told \
                 only that it ended without a record of how (or, if it wrote something, that it \
                 was interrupted)"
            );
        }
    }
}

/// Append the `cut` line to the journal at `path`, unless the session's
/// part already has an `ended` line, or the journal has no session open
/// (none begun, or cleared by a save that committed: never created here,
/// so a session that saved is never told it may not have). One `write` of
/// the whole line, a
/// newline before it: the session may be appending at the same moment, and
/// this can't glue onto its line, nor be split (an append-mode write of a
/// few hundred bytes is one write). Blank lines are skipped when read
async fn append_cut(path: &std::path::Path, during: &str) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;
    let journal = SessionJournal::new(path).read().await?;
    if journal.sessions.last().is_none_or(|s| s.ended.is_some()) {
        return Ok(());
    }
    let line = JournalLine::Ended(SessionEnded {
        at: chrono::Utc::now(),
        failure: SessionFailure::Cut {
            during: during.to_owned(),
        },
        told: false,
    });
    let mut bytes = vec![b'\n'];
    bytes.extend(serde_json::to_vec(&line)?);
    bytes.push(b'\n');
    // Not created: cleared between the read and here, the session saved
    let mut file = match tokio::fs::OpenOptions::new().append(true).open(path).await {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    file.write_all(&bytes).await?;
    file.sync_data().await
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

/// An end-turn stop's deadline, from its start: past `deadline`, wait for
/// the sessions closing then (within `closing_bound` of each rewrite's
/// start, and no later), or cut at once if none is; while waiting, cut as
/// soon as those waited for are settled, so a session still acting gets no
/// more time than before. `Some(DEADLINE_EXIT)` once it has cut (logged,
/// and journaled); `None` if every session settled first, the run ending
/// by itself
async fn after_deadline(in_flight: InFlight, deadline: Duration, closing_bound: Duration) -> i32 {
    tokio::time::sleep(deadline).await;
    if let Some(wait) = in_flight.wait_at_deadline(Instant::now(), closing_bound) {
        tracing::warn!(
            event_type = "stop_deadline_extended",
            deadline_secs = deadline.as_secs(),
            closing_bound_secs = closing_bound.as_secs(),
            waits_secs = wait.until.saturating_duration_since(Instant::now()).as_secs(),
            closing = ?wait.names,
            "the stop's deadline passed with sessions closing: waiting for them, within their \
             bound; any still acting are cut with them"
        );
        tokio::select! {
            () = tokio::time::sleep_until(wait.until) => {}
            () = async {
                while in_flight.any_of(&wait.ids) {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            } => {}
        }
        if in_flight.cut().is_empty() {
            // Every session settled: what's left is the run's own end
            // (the end-of-run save retries, the log), given a short bound
            // of its own and no more, as the deadline was before
            tokio::time::sleep(END_OF_RUN).await;
            tracing::error!(
                event_type = "stop_end_of_run_overran",
                end_of_run_secs = END_OF_RUN.as_secs(),
                exit_code = DEADLINE_EXIT,
                "every session settled, but the run's end took longer than its bound; \
                 exiting now"
            );
            return DEADLINE_EXIT;
        }
    }
    record_cut(&in_flight.cut(), deadline).await;
    DEADLINE_EXIT
}

/// How long the run's own end (after every session settled) may take once
/// a stop's deadline was extended for a closing session. The units'
/// `TimeoutStopSec` sits above the deadline, the closing bound and this
pub const END_OF_RUN: Duration = Duration::from_secs(2 * 60);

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
        // The end-turn stop's deadline, running once one is asked for: the
        // code to exit with when it passes
        let mut deadline_run: Option<
            std::pin::Pin<Box<dyn std::future::Future<Output = i32> + Send>>,
        > = None;
        let mut deadline_asked = false;
        let code = loop {
            let received = tokio::select! {
                _ = int.recv() => Signal::Int,
                _ = term.recv() => Signal::Term,
                code = async { deadline_run.as_mut().expect("guarded").await },
                    if deadline_run.is_some() =>
                {
                    break code;
                }
            };
            match on_signal(stop.level(), received) {
                Action::Raise(level) => {
                    stop.request(level);
                    if level == StopLevel::EndTurn && !deadline_asked {
                        deadline_asked = true;
                        deadline_run = Some(Box::pin(after_deadline(
                            in_flight.clone(),
                            deadline,
                            closing_bound,
                        )));
                    }
                    tracing::warn!(
                        event_type = "stop_requested",
                        signal = received.name(),
                        level = %level,
                        deadline_secs = deadline_asked.then_some(deadline.as_secs()),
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

    /// The deadline passing while a session is in its closing rewrite (or
    /// saving after it) waits for it, within its bound from its rewrite's
    /// start; none closing, it cuts at once, each session in its part
    #[test]
    fn the_deadline_waits_only_for_sessions_closing_then() {
        let bound = Duration::from_secs(600);
        let in_flight = InFlight::default();
        let (acting, closing, saving) = (AgentId::new(), AgentId::new(), AgentId::new());
        in_flight.begin(acting, "ada", None);
        in_flight.begin(closing, "bea", None);
        in_flight.begin(saving, "cyd", None);
        let now = Instant::now();
        assert_eq!(in_flight.wait_at_deadline(now, bound), None, "none closing");
        in_flight.closing(closing);
        in_flight.saving(saving);
        let since = Instant::now();
        let wait = in_flight
            .wait_at_deadline(since + Duration::from_secs(60), bound)
            .unwrap();
        assert!(wait.until <= since + bound && wait.until + Duration::from_secs(1) > since + bound);
        let mut names = wait.names.clone();
        names.sort();
        assert_eq!(names, ["bea", "cyd"]);
        assert!(!wait.ids.contains(&acting), "acting is not waited for");
        let parts: Vec<_> = in_flight
            .cut()
            .iter()
            .map(|c| (c.name.clone(), c.during))
            .collect();
        assert_eq!(parts.iter().find(|(n, _)| n == "ada").unwrap().1, "acting");
        assert_eq!(parts.iter().find(|(n, _)| n == "bea").unwrap().1, "memory");
        assert_eq!(parts.iter().find(|(n, _)| n == "cyd").unwrap().1, "saving");
        // A trial review session is cut in its review, its rewrite
        // included, until the rewrite is taken (0.193.1, review)
        let review = AgentId::new();
        in_flight.begin(review, "dee", None);
        in_flight.reviewing(review);
        let part = |in_flight: &InFlight| {
            in_flight
                .cut()
                .into_iter()
                .find(|c| c.id == review)
                .unwrap()
                .during
        };
        assert_eq!(part(&in_flight), "review");
        in_flight.closing(review);
        assert_eq!(part(&in_flight), "review");
        in_flight.saving(review);
        assert_eq!(part(&in_flight), "saving");
        in_flight.end(review);
        // Past every bound: nothing to wait for
        assert_eq!(
            in_flight.wait_at_deadline(since + bound + Duration::from_secs(1), bound),
            None
        );
        in_flight.end(closing);
        in_flight.end(saving);
        assert!(!in_flight.any_of(&wait.ids));
    }

    /// The deadline task end to end, on a paused clock: past the deadline
    /// it waits for the session closing then; a session that begins
    /// closing during the wait doesn't move it (no chain past the unit's
    /// `TimeoutStopSec`); at the wait's end it cuts, journaling each
    #[tokio::test(start_paused = true)]
    async fn the_deadline_extends_once_then_cuts() {
        let dir = crate::sealed::TestDir::new("signals-chain");
        let journal = |name: &str| {
            let d = dir.join(name);
            std::fs::create_dir_all(&d).unwrap();
            SessionJournal::in_dir(d)
        };
        let (ja, jb) = (journal("ada"), journal("bea"));
        for j in [&ja, &jb] {
            j.begin(
                agora_agentkit::reactor::journal::SessionHeader {
                    started_at: chrono::Utc::now(),
                    model: misanthropic::model::Model::from("m".to_string()),
                },
                &Default::default(),
            )
            .await
            .unwrap();
        }
        let (deadline, bound) = (Duration::from_secs(1800), Duration::from_secs(1800));
        let in_flight = InFlight::default();
        let (ada, bea) = (AgentId::new(), AgentId::new());
        in_flight.begin(ada, "ada", Some(ja.path().to_path_buf()));
        in_flight.begin(bea, "bea", Some(jb.path().to_path_buf()));
        let start = Instant::now();
        let task = tokio::spawn(after_deadline(in_flight.clone(), deadline, bound));
        // Bea's rewrite begins at +20 min
        tokio::time::sleep(Duration::from_secs(1200)).await;
        in_flight.closing(bea);
        // Ada's begins at +40 min, after the deadline: it moves nothing
        tokio::time::sleep(Duration::from_secs(1200)).await;
        in_flight.closing(ada);
        let code = task.await.unwrap();
        assert_eq!(code, DEADLINE_EXIT);
        let took = start.elapsed();
        assert!(
            took >= Duration::from_secs(1200 + 1800) && took < Duration::from_secs(1200 + 1800 + 5),
            "the wait ends at bea's start plus the bound, {took:?}"
        );
        for (j, part) in [(&ja, "memory"), (&jb, "memory")] {
            let read = j.read().await.unwrap();
            assert_eq!(
                read.sessions
                    .last()
                    .unwrap()
                    .ended
                    .as_ref()
                    .unwrap()
                    .failure,
                SessionFailure::Cut {
                    during: part.into()
                }
            );
        }
        // Waited for, and settled first: the wait ends early, and with no
        // session left nothing is cut; the run's end then has
        // `END_OF_RUN`, no more
        let in_flight = InFlight::default();
        in_flight.begin(bea, "bea", None);
        let start = Instant::now();
        let task = tokio::spawn(after_deadline(in_flight.clone(), deadline, bound));
        tokio::time::sleep(Duration::from_secs(100)).await;
        in_flight.closing(bea);
        tokio::time::sleep(Duration::from_secs(1800)).await;
        in_flight.end(bea);
        let settled = start.elapsed();
        assert_eq!(task.await.unwrap(), DEADLINE_EXIT);
        let took = start.elapsed() - settled;
        assert!(
            took >= END_OF_RUN && took < END_OF_RUN + Duration::from_secs(5),
            "{took:?}"
        );
    }

    /// A session whose save committed has its journal cleared: a cut
    /// written then (the stop's deadline passing between the save and the
    /// session leaving the registry, review of 0.193.1) writes nothing and
    /// creates no journal, nor does one for a journal never begun, so no
    /// session that saved is told it may not have
    #[tokio::test]
    async fn a_cut_after_the_save_writes_nothing() {
        let dir = crate::sealed::TestDir::new("signals-saved");
        std::fs::create_dir_all(dir.join("agent")).unwrap();
        let journal = SessionJournal::in_dir(dir.join("agent"));
        // Never begun: no file
        append_cut(journal.path(), "saving").await.unwrap();
        assert!(!journal.path().exists(), "never created");
        // Begun, then cleared by the save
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
        journal.clear().await.unwrap();
        append_cut(journal.path(), "saving").await.unwrap();
        assert!(!journal.path().exists(), "not re-created");
        // A file with no session in it: nothing to cut
        std::fs::write(journal.path(), "\n").unwrap();
        append_cut(journal.path(), "memory").await.unwrap();
        assert_eq!(std::fs::read_to_string(journal.path()).unwrap(), "\n");
    }

    /// A session that ended with its own failure line keeps it: a cut
    /// never stands in for what is known (review of 0.193.1: a stale entry
    /// told an agent its memory wasn't updated when it was)
    #[tokio::test]
    async fn a_cut_never_overwrites_a_known_ending() {
        let dir = crate::sealed::TestDir::new("signals-known");
        std::fs::create_dir_all(dir.join("agent")).unwrap();
        let journal = SessionJournal::in_dir(dir.join("agent"));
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
        let own = SessionEnded {
            at: chrono::Utc::now(),
            failure: SessionFailure::Error,
            told: true,
        };
        journal
            .append(&JournalLine::Ended(own.clone()))
            .await
            .unwrap();
        append_cut(journal.path(), "memory").await.unwrap();
        let read = journal.read().await.unwrap();
        assert_eq!(read.sessions.last().unwrap().ended.as_ref(), Some(&own));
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
        // Written while the session appends its own lines: every line
        // whole, none glued to another
        let writes: Vec<_> = (0..20)
            .map(|_| {
                let journal = journal.clone();
                tokio::spawn(async move {
                    journal
                        .append(&JournalLine::Post(
                            agora_agentkit::reactor::journal::PostWrite {
                                at: chrono::Utc::now(),
                                id: agora_agentkit::ids::PostId::new(),
                            },
                        ))
                        .await
                        .unwrap();
                })
            })
            .collect();
        append_cut(journal.path(), "memory").await.unwrap();
        for w in writes {
            w.await.unwrap();
        }
        let read = journal.read().await.unwrap();
        assert!(
            read.skipped.is_empty(),
            "no line torn or glued: {:?}",
            read.skipped
        );
        assert_eq!(
            read.sessions
                .last()
                .unwrap()
                .ended
                .as_ref()
                .unwrap()
                .failure,
            SessionFailure::Cut {
                during: "memory".into()
            },
            "one cut, not two"
        );
        let notice = crate::interrupted::notice(&read, None).unwrap();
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
