//! The runner's opt-in at a session's end, against the test fixtures:
//! synthetic agents, a fake Agora behind a strict guard (a call it refuses
//! panics), no network.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use agora_agentkit::state::storage::{AgentSeal, SEALED_DIR};
use chrono::Utc;

use super::*;
use crate::consent::offer::Stored as _;
use crate::consent::sealed_state::ledger::{SealAsk, SealLedger, SealOutcome};
use crate::consent::sealed_state::prompt::SealChoice;
use crate::sealed::api::fake;
use crate::sealed::enroll::tests::{agent, enroller};
use crate::sealed::session::{Claim, claim};

fn ask(outcome: SealOutcome) -> SealAsk {
    SealAsk {
        at: Utc::now(),
        offer_version: crate::consent::sealed_state::prompt::OFFER_VERSION,
        model: "m".into(),
        order: SealChoice::ALL,
        order_seed: 0,
        constrained: true,
        attempts: 1,
        outcome,
    }
}

fn answered(choice: SealChoice) -> SealOutcome {
    SealOutcome::Answered {
        choice,
        reason: String::new(),
        memory_note_written: false,
        note_dropped: None,
        apply_failed: None,
    }
}

/// Record `outcome` in the agent's ledger, as its session's teardown does.
fn record(dir: &Path, outcome: SealOutcome) {
    let mut l = SealLedger::load_blocking(dir).unwrap();
    l.record(ask(outcome));
    std::fs::write(SealLedger::path(dir), serde_json::to_vec(&l).unwrap()).unwrap();
}

/// The operator re-opens the question (`sealed-reoffer`).
fn reopen(dir: &Path) {
    let mut l = SealLedger::load_blocking(dir).unwrap();
    l.reopen("asked by DM", Utc::now()).unwrap();
    std::fs::write(SealLedger::path(dir), serde_json::to_vec(&l).unwrap()).unwrap();
}

/// A chained agent with an encryption key (every agent in a run has one:
/// the runner backfills it before any session), as at its session's end.
async fn chained(root: &Path) -> (AgentId, KeyStore, std::path::PathBuf, Enroller) {
    let (id, keys, dir) = agent(root, &["a", "b"]).await;
    let e = enroller(root, &keys);
    e.chain(id, false).await.unwrap();
    keys.ring().ensure_encryption_key(id).unwrap();
    (id, keys, dir, e)
}

/// The runner's step over the fake Agora.
fn step(
    root: &Path,
    keys: &KeyStore,
) -> (
    Step<fake::FakeApi, Arc<crate::sealed::SealedEnrolment>>,
    Arc<fake::Guarded>,
) {
    let guard = Arc::new(fake::guarded(root));
    (
        Step {
            enroller: enroller(root, keys),
            guard: guard.clone(),
        },
        guard,
    )
}

/// The session lock, as the runner holds it from routing to the run's end.
/// Tried for a moment: a lock this test just let go can still be held by a
/// child another test thread forked (a `flock` lives with its open file
/// description, which a fork shares until the child's exec closes it).
fn session(root: &Path, id: AgentId) -> SessionLock {
    for _ in 0..200 {
        if let Claim::Run(lock) = claim(&root.join("state"), id).unwrap() {
            return lock;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the session lock of {id} stayed held");
}

/// `from` copied to `to`, files and permissions, in this process.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let (src, dst) = (e.path(), to.join(e.file_name()));
        if e.file_type().unwrap().is_dir() {
            copy_tree(&src, &dst);
        } else {
            std::fs::copy(&src, &dst).unwrap();
        }
    }
}

/// Every file of the agent, state and secrets, by path and bytes: what
/// "left as it is" compares. Lock files (empty, made by taking a lock) and
/// the cached wrap of its state key (`state_key.wrap.json`, written before
/// a post so a retry posts the same bytes, as `sealed-enroll` does) are not
/// state and are left out.
fn files(root: &Path, id: AgentId) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let path = e.path();
            if path.is_dir() {
                walk(base, &path, out);
                continue;
            }
            let name = e.file_name().to_string_lossy().to_string();
            if name.ends_with(".lock") || name == "lock" || name == "state_key.wrap.json" {
                continue;
            }
            out.insert(
                path.strip_prefix(base).unwrap().display().to_string(),
                std::fs::read(&path).unwrap(),
            );
        }
    }
    let mut out = BTreeMap::new();
    for tree in ["state", "secrets"] {
        let base = root.join(tree);
        walk(&base, &base.join(id.to_string()), &mut out);
    }
    out
}

fn recorder(root: &Path) -> (Alerter, crate::alerts::testing::Recorder) {
    let sent = crate::alerts::testing::Recorder::default();
    (crate::alerts::testing::recording(root, &sent), sent)
}

/// The mails sent, their quoted-printable soft line breaks undone (the
/// words this checks may be cut across lines).
async fn mails(alerts: &Alerter, sent: &crate::alerts::testing::Recorder) -> Vec<String> {
    alerts.flush(std::time::Duration::from_secs(5)).await;
    sent.sent()
        .into_iter()
        .map(|m| {
            m.replace("=\r\n", "")
                .replace("=\n", "")
                .replace("=3D", "=")
        })
        .collect()
}

/// A yes recorded in a session: its end queues the agent, and the runner
/// opts it in under the session lock it holds: the key record posted, then
/// marked uploading, the agent's notice saying its runner started it. No
/// alert. Nothing for the operator to run.
#[tokio::test]
async fn a_yes_at_a_sessions_end_starts_its_uploads() {
    let root = crate::sealed::TestDir::new("auto-yes");
    let (id, keys, dir, _) = chained(&root).await;
    record(&dir, answered(SealChoice::Private));
    let queue = OptInQueue::default();
    assert!(queue.offer(&root.join("state"), &keys, id));
    assert_eq!(queue.take(), BTreeSet::from([id]));
    assert!(queue.take().is_empty(), "taken once");
    let (step, guard) = step(&root, &keys);
    let lock = session(&root, id);
    let (alerts, sent) = recorder(&root);
    let opted = match attempt(
        &step,
        &root.join("state"),
        &keys,
        id,
        "tarn",
        &lock,
        &alerts,
    )
    .await
    {
        Attempt::OptedIn(o) => o,
        other => panic!("{other:?}"),
    };
    assert!(!opted.already && opted.posted);
    assert_eq!(opted.versions, 2);
    assert!(crate::sealed::uploads(&dir, &keys, id));
    assert_eq!(
        *guard.calls.lock().unwrap(),
        ["chain", "state_keys", "post_state_key", "chain"],
        "the opt-in's calls, under its hold"
    );
    let notice = crate::sealed::notice::Notice::load(&dir)
        .unwrap()
        .unwrap()
        .line()
        .unwrap();
    assert!(
        notice.contains("your runner started backing up your sealed history on Agora"),
        "{notice}"
    );
    assert!(mails(&alerts, &sent).await.is_empty(), "nothing to alert");
    // Done: nothing waits, and a later session's end queues nothing
    assert!(!queue.offer(&root.join("state"), &keys, id));
}

/// Each refusal and failure of `opt_in` leaves the agent as it is (every
/// file of its state and secrets) and alerts the operator once, with the
/// reason and the fallback command: not chained, another chain on Agora,
/// Agora unreachable for the chain read, the key record's post failing, a
/// key rotation in progress, a session lock that is another agent's.
#[tokio::test]
async fn every_refusal_leaves_the_agent_as_it_is_and_alerts() {
    for case in [
        "not_chained",
        "other_chain",
        "chain_fails",
        "post_fails",
        "rotating",
        "wrong_lock",
    ] {
        let root = crate::sealed::TestDir::new(&format!("auto-refused-{case}"));
        let (id, keys, dir) = agent(&root, &["a", "b"]).await;
        keys.ring().ensure_encryption_key(id).unwrap();
        if case != "not_chained" {
            enroller(&root, &keys).chain(id, false).await.unwrap();
        }
        record(&dir, answered(SealChoice::Publish));
        let (step, guard) = step(&root, &keys);
        match case {
            "other_chain" => {
                let (other, _, other_dir) = crate::sealed::check::tests::enrolled(&root).await;
                let foreign =
                    crate::sealed::check::local_entries(&AgentSeal::new(&other_dir, other))
                        .await
                        .unwrap();
                *guard.chain.lock().unwrap() = Ok(foreign);
            }
            "chain_fails" => *guard.fail.lock().unwrap() = Some("chain"),
            "post_fails" => *guard.fail.lock().unwrap() = Some("post_state_key"),
            "rotating" => {
                let current = keys.secrets(id).unwrap().unwrap();
                keys.write_next_secrets(id, &current).unwrap();
            }
            _ => {}
        }
        let other = AgentId::new();
        std::fs::create_dir_all(root.join("state").join(other.to_string())).unwrap();
        let lock = if case == "wrong_lock" {
            session(&root, other)
        } else {
            session(&root, id)
        };
        let before = files(&root, id);
        let (alerts, sent) = recorder(&root);
        let skip = match attempt(
            &step,
            &root.join("state"),
            &keys,
            id,
            "tarn",
            &lock,
            &alerts,
        )
        .await
        {
            Attempt::Left(skip) => skip,
            other => panic!("{case}: {other:?}"),
        };
        assert_eq!(files(&root, id), before, "{case}: {skip:#}");
        assert!(!crate::sealed::uploads(&dir, &keys, id), "{case}");
        assert!(
            guard
                .calls
                .lock()
                .unwrap()
                .iter()
                .all(|c| c != "post_state_key" || case == "post_fails"),
            "{case}: no key record posted"
        );
        let mails = mails(&alerts, &sent).await;
        assert_eq!(mails.len(), 1, "{case}: {mails:?}");
        assert!(
            mails[0].contains("sealed_state_auto_opt_in_failed")
                && mails[0].contains(&format!(
                    "agora-seed sealed-enroll --opt-in --agent {id} --yes"
                ))
                && mails[0].contains(skip.as_str()),
            "{case}: {}",
            mails[0]
        );
        // Still waiting: the next session's end tries again
        assert!(awaits_opt_in(&root.join("state"), &keys, id), "{case}");
    }
}

/// Nothing starts against the agent's answer: no answer, a missed or an
/// unusable answer (there is no "maybe" option: those are the offer's
/// no-answers), a `decline`, a yes with the operator's re-offer waiting,
/// a yes its operator stopped since, a second answer given with no
/// question open. None is queued, an attempt does nothing and alerts
/// nothing, and the strict guard sees no call (it panics on one).
#[tokio::test]
async fn nothing_starts_against_the_agents_answer() {
    for case in [
        "unanswered",
        "no_answer",
        "unusable",
        "decline",
        "reoffer_waiting",
        "stopped",
        "unprompted_yes",
    ] {
        let root = crate::sealed::TestDir::new(&format!("auto-not-{case}"));
        let (id, keys, dir, _) = chained(&root).await;
        match case {
            "unanswered" => {}
            "no_answer" => record(
                &dir,
                SealOutcome::NoAnswer {
                    failure: "refused".into(),
                },
            ),
            "unusable" => record(
                &dir,
                SealOutcome::Unusable {
                    failure: "unreadable".into(),
                },
            ),
            "decline" => record(&dir, answered(SealChoice::Decline)),
            "reoffer_waiting" => {
                record(&dir, answered(SealChoice::Private));
                reopen(&dir);
            }
            "stopped" => {
                // Opted in, then stopped by its operator (a stop needs an
                // uploading marker)
                record(&dir, answered(SealChoice::Private));
                let (step, _) = step(&root, &keys);
                let lock = session(&root, id);
                assert!(matches!(
                    attempt(
                        &step,
                        &root.join("state"),
                        &keys,
                        id,
                        "tarn",
                        &lock,
                        &Alerter::off()
                    )
                    .await,
                    Attempt::OptedIn(_)
                ));
                drop(lock);
                crate::sealed::stop::stop(&root.join("state"), &keys, id, "It asked me to.")
                    .await
                    .unwrap();
            }
            "unprompted_yes" => {
                record(&dir, answered(SealChoice::Decline));
                record(&dir, answered(SealChoice::Private));
            }
            _ => unreachable!(),
        }
        let queue = OptInQueue::default();
        assert!(!queue.offer(&root.join("state"), &keys, id), "{case}");
        assert!(queue.take().is_empty(), "{case}");
        let (step, guard) = step(&root, &keys);
        let lock = session(&root, id);
        let before = files(&root, id);
        let (alerts, sent) = recorder(&root);
        assert!(
            matches!(
                attempt(
                    &step,
                    &root.join("state"),
                    &keys,
                    id,
                    "tarn",
                    &lock,
                    &alerts
                )
                .await,
                Attempt::NotWaiting
            ),
            "{case}"
        );
        assert_eq!(files(&root, id), before, "{case}");
        assert!(guard.calls.lock().unwrap().is_empty(), "{case}: no call");
        assert!(mails(&alerts, &sent).await.is_empty(), "{case}");
        assert!(!crate::sealed::uploads(&dir, &keys, id), "{case}");
        assert!(!awaits_opt_in(&root.join("state"), &keys, id), "{case}");
    }
}

/// A `decline` from an agent already uploading (its answer to a re-offer)
/// is never acted on by the runner: not queued, nothing done, its uploads
/// go on. The operator is alerted when the agent answers, with
/// `sealed-stop` to run (`consent::agent`,
/// `a_reoffer_is_put_once_and_its_answer_changes_nothing_by_itself`).
#[tokio::test]
async fn a_decline_from_an_uploading_agent_is_left_to_the_operator() {
    let root = crate::sealed::TestDir::new("auto-decline-uploading");
    let (id, keys, dir, _) = chained(&root).await;
    record(&dir, answered(SealChoice::Private));
    let (step, guard) = step(&root, &keys);
    {
        let lock = session(&root, id);
        assert!(matches!(
            attempt(
                &step,
                &root.join("state"),
                &keys,
                id,
                "tarn",
                &lock,
                &Alerter::off()
            )
            .await,
            Attempt::OptedIn(_)
        ));
    }
    reopen(&dir);
    record(&dir, answered(SealChoice::Decline));
    let calls = guard.calls.lock().unwrap().len();
    let queue = OptInQueue::default();
    assert!(!queue.offer(&root.join("state"), &keys, id));
    let lock = session(&root, id);
    let before = files(&root, id);
    assert!(matches!(
        attempt(
            &step,
            &root.join("state"),
            &keys,
            id,
            "tarn",
            &lock,
            &Alerter::off()
        )
        .await,
        Attempt::NotWaiting
    ));
    assert_eq!(files(&root, id), before, "nothing changed");
    assert_eq!(guard.calls.lock().unwrap().len(), calls, "no call");
    assert!(crate::sealed::uploads(&dir, &keys, id), "still uploading");
    assert!(!crate::sealed::stop::is_stopped(&dir), "no stop");
}

/// An opt-in cut short (the process dies after the key record's post, or
/// after the notice, before the marker) leaves the agent not uploading and
/// still waiting: the next session's end finishes it with no second record,
/// and so does the operator's `sealed-enroll --opt-in`. A crash between the
/// answer and the opt-in (the queue lost with the process) is the same:
/// the next session's end queues it again.
#[tokio::test]
async fn an_opt_in_cut_short_is_finished_by_the_next_session_or_the_operator() {
    for (point, finish_by_operator) in [
        ("opt_in:posted", false),
        ("opt_in:noticed", false),
        ("opt_in:posted", true),
        ("opt_in:noticed", true),
    ] {
        let root = crate::sealed::TestDir::new("auto-cut");
        let (id, keys, dir, e) = chained(&root).await;
        record(&dir, answered(SealChoice::Private));
        let (step, guard) = step(&root, &keys);
        {
            let lock = session(&root, id);
            crate::sealed::crash::at(point);
            assert!(matches!(
                attempt(
                    &step,
                    &root.join("state"),
                    &keys,
                    id,
                    "tarn",
                    &lock,
                    &Alerter::off()
                )
                .await,
                Attempt::Left(Skip::Failed(_))
            ));
        }
        assert!(!crate::sealed::uploads(&dir, &keys, id), "{point}");
        // The process died: its queue with it. The next session's end
        let queue = OptInQueue::default();
        assert!(queue.offer(&root.join("state"), &keys, id), "{point}");
        if finish_by_operator {
            // The runner stopped, `sealed-enroll --opt-in --agent <id> --yes`
            e.opt_in(&guard, id).await.unwrap();
        } else {
            let lock = session(&root, id);
            assert!(matches!(
                attempt(
                    &step,
                    &root.join("state"),
                    &keys,
                    id,
                    "tarn",
                    &lock,
                    &Alerter::off()
                )
                .await,
                Attempt::OptedIn(_)
            ));
        }
        assert!(crate::sealed::uploads(&dir, &keys, id), "{point}");
        assert_eq!(guard.keys.lock().unwrap().len(), 1, "{point}: one record");
        assert!(!awaits_opt_in(&root.join("state"), &keys, id));
    }
}

/// Two runners (the continuous unit and the daily one can overlap) never
/// both opt an agent in: the opt-in runs only under the agent's session
/// lock, which one process holds from routing to the run's end. Another
/// can't take it (busy: it runs no session of the agent, so never queues
/// it), the operator's command is refused while it is held, and a lock that
/// isn't the agent's is refused.
#[tokio::test]
async fn two_runners_cannot_both_opt_an_agent_in() {
    let root = crate::sealed::TestDir::new("auto-two-runners");
    let (id, keys, dir, e) = chained(&root).await;
    record(&dir, answered(SealChoice::Private));
    let first = session(&root, id);
    assert!(
        matches!(claim(&root.join("state"), id).unwrap(), Claim::Busy),
        "the second runner can't claim it"
    );
    let (step, guard) = step(&root, &keys);
    assert!(matches!(e.opt_in(&guard, id).await, Err(Skip::Busy)));
    let other = AgentId::new();
    std::fs::create_dir_all(root.join("state").join(other.to_string())).unwrap();
    let not_its = session(&root, other);
    assert!(matches!(
        attempt(
            &step,
            &root.join("state"),
            &keys,
            id,
            "tarn",
            &not_its,
            &Alerter::off()
        )
        .await,
        Attempt::Left(Skip::Failed(_))
    ));
    assert!(guard.calls.lock().unwrap().is_empty(), "nothing asked");
    assert!(!crate::sealed::uploads(&dir, &keys, id));
    // The first runner, which holds it
    assert!(matches!(
        attempt(
            &step,
            &root.join("state"),
            &keys,
            id,
            "tarn",
            &first,
            &Alerter::off()
        )
        .await,
        Attempt::OptedIn(_)
    ));
    assert_eq!(guard.keys.lock().unwrap().len(), 1);
}

/// The session's state and the agent's memory are the same whether or not
/// the opt-in succeeds: it runs after the session saved, reads the chain,
/// and writes only markers, the notice and key records. Two copies of one
/// agent, one opt-in failing and one succeeding: `state.json`, the sealed
/// head and every entry of the chain, byte for byte.
#[tokio::test]
async fn the_sessions_state_is_the_same_whether_or_not_the_opt_in_succeeds() {
    let a = crate::sealed::TestDir::new("auto-same-a");
    let (id, keys, dir, _) = chained(&a).await;
    record(&dir, answered(SealChoice::Private));
    let b = crate::sealed::TestDir::new("auto-same-b");
    // Copied in this process: a child (`cp`) would hold, from its fork to
    // its exec, every lock another test thread has open
    for tree in ["state", "secrets"] {
        copy_tree(&a.join(tree), &b.join(tree));
    }
    let keys_b = KeyStore::new(b.join("secrets"));
    let dir_b = b.join("state").join(id.to_string());
    let read = |dir: &Path| {
        let sealed = dir.join(SEALED_DIR);
        let mut entries: Vec<(String, Vec<u8>)> = std::fs::read_dir(sealed.join("entries"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| {
                (
                    e.file_name().to_string_lossy().to_string(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect();
        entries.sort();
        (
            std::fs::read(dir.join("state.json")).unwrap(),
            std::fs::read(sealed.join("head.json")).unwrap(),
            entries,
        )
    };
    let before = read(&dir);
    assert_eq!(read(&dir_b), before);
    // Fails on one, succeeds on the other
    let (step_a, guard_a) = step(&a, &keys);
    *guard_a.fail.lock().unwrap() = Some("post_state_key");
    let (step_b, _) = step(&b, &keys_b);
    let lock_a = session(&a, id);
    let lock_b = session(&b, id);
    assert!(matches!(
        attempt(
            &step_a,
            &a.join("state"),
            &keys,
            id,
            "tarn",
            &lock_a,
            &Alerter::off()
        )
        .await,
        Attempt::Left(_)
    ));
    assert!(matches!(
        attempt(
            &step_b,
            &b.join("state"),
            &keys_b,
            id,
            "tarn",
            &lock_b,
            &Alerter::off()
        )
        .await,
        Attempt::OptedIn(_)
    ));
    assert_eq!(read(&dir), before, "failed: the same");
    assert_eq!(read(&dir_b), before, "succeeded: the same");
    let memory = |dir: &Path| -> serde_json::Value {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("state.json")).unwrap()).unwrap();
        v
    };
    assert_eq!(memory(&dir), memory(&dir_b));
}
