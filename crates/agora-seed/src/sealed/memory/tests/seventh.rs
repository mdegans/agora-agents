//! What the seventh review found, each as it was found.

use super::*;
use crate::sealed::memory::erase::AtStart;

/// The files of the agent's that have the name, by their names.
pub(super) fn named(f: &Fleet) -> Vec<String> {
    f.files()
        .into_iter()
        .filter(|(_, b)| holds(b))
        .map(|(p, _)| p.strip_prefix(&f.dir).unwrap_or(&p).display().to_string())
        .collect()
}

pub(super) fn put_back(f: &Fleet, backup: &[(PathBuf, Vec<u8>)]) {
    for (p, _) in f.files() {
        std::fs::remove_file(p).unwrap();
    }
    for (p, b) in backup {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b).unwrap();
    }
}

pub(super) fn plain(f: &Fleet, name: &str, state: serde_json::Value) {
    let text = json!({ "format": 1, "state": state }).to_string();
    std::fs::write(f.dir.join(name), text).unwrap();
}

pub(super) fn told_line(f: &Fleet) -> String {
    told::line(&told::load(&f.dir).unwrap()).unwrap_or_default()
}

const ELSEWHERE: &str = "state.20260101T000000Z.json";

/// Version 7 was saved by another machine and has the name; this one was
/// rebased onto it, and has a plain copy of it. The start of 7's head.
pub(super) async fn rebased() -> (Fleet, String) {
    let f = Fleet::new(true).await;
    let backup = f.files();
    save(&f.root, f.id, state(7, true)).await;
    f.send().await;
    put_back(&f, &backup);
    save(&f.root, f.id, state(8, false)).await;
    plain(&f, ELSEWHERE, state(7, true));
    let _ = f.outbox.drain(f.id).await;
    crate::sealed::accept::rebase(&f.state_dir(), &f.keys, &f.api, f.id, "Another machine.")
        .await
        .unwrap();
    f.send().await;
    let line = f.line().await;
    let seven = line.iter().find(|e| e.entry.seq == 7).unwrap();
    let head = seven.entry_hash().to_hex()[..12].to_string();
    (f, head)
}

#[tokio::test]
async fn a_version_of_another_machine_is_erased_and_told() {
    for cut in [None, Some("erase:finished")] {
        let (f, seven) = rebased().await;
        if let Some(cut) = cut {
            crash::at(cut);
        }
        let done = f.erase(&["2", "3", &seven], KEY).await;
        match cut {
            None => {
                let report = done.unwrap();
                assert!(report.done, "{report:?}");
                let shown = f.hand.shown.lock().unwrap().clone();
                assert!(shown.contains("Done: erased 2 (head "), "{shown}");
                assert!(shown[shown.find("Done").unwrap()..].contains("7 (head "));
            }
            Some(_) => {
                done.unwrap_err();
                let settled = f.at_start().await;
                assert!(!matches!(settled, AtStart::Nothing), "{settled:?}");
            }
        }
        assert_eq!(named(&f), [""; 0], "{cut:?}");
        let told = told_line(&f);
        assert!(told.contains("7 (head "), "{cut:?}: {told}");
    }
}

#[tokio::test]
async fn a_version_of_another_machine_is_brought_back_and_told() {
    for cut in [None, Some("bring-back:finished")] {
        let (f, seven) = rebased().await;
        if let Some(cut) = cut {
            crash::at(cut);
            f.restore(&seven).await.err().unwrap();
            f.at_start().await;
        } else {
            f.restore(&seven).await.unwrap();
        }
        let told = told_line(&f);
        assert!(told.contains("brought back version 7"), "{cut:?}: {told}");
        assert!(
            told.contains("Your state is that version's again"),
            "{told}"
        );
    }
}

/// A state that was never saved stays, and is said to have the words; no text
/// calls it a copy.
#[tokio::test]
async fn a_state_in_no_version_stays() {
    let f = Fleet::new(true).await;
    let only = "unsaved.20260101T000000Z.json";
    plain(&f, only, state(40, true));
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.done && report.closed, "{report:?}");
    assert_eq!(named(&f), [only]);
    let left = report.left.join("\n");
    assert!(left.contains(only) && left.contains("no version"), "{left}");
    let told = told_line(&f);
    assert!(told.contains("2 copies"), "{told}");
    assert!(!told.contains("3 copies"), "{told}");
}

/// Erasing 3 leaves the archive of 2 alone, and says that 2 has the words.
#[tokio::test]
async fn the_archive_of_a_version_that_stays_is_left() {
    let f = Fleet::new(true).await;
    let before = named(&f);
    assert_eq!(before.len(), 2);
    let report = f.erase(&["3"], KEY).await.unwrap();
    let after = named(&f);
    assert_eq!(after.len(), 1, "{after:?}");
    let left = report.left.join("\n");
    assert!(
        left.contains("version 2 (head ") && left.contains(&after[0]),
        "{left}"
    );
    let told = told_line(&f);
    assert!(told.contains("1 copy"), "{told}");
}

/// Taken over from Agora, with nothing here that says it was begun: the plain
/// copies and the index go too, and the agent is told.
#[tokio::test]
async fn an_erase_taken_over_takes_the_plain_copies() {
    let f = Fleet::new(true).await;
    let index = f
        .dir
        .join("sealed")
        .join(crate::sealed::history_index::HISTORY_INDEX_FILE);
    std::fs::write(index, format!("\"{NAME}\"")).unwrap();
    let backup = f.files();
    f.erase(&["2", "3"], KEY).await.unwrap();
    put_back(&f, &backup);
    let settled = f.at_start_with(true).await;
    assert!(!matches!(settled, AtStart::Nothing), "{settled:?}");
    assert_eq!(named(&f), [""; 0]);
    let told = told_line(&f);
    assert!(told.contains("erased versions 2 (head "), "{told}");
    let again = f.at_start_with(true).await;
    assert!(matches!(again, AtStart::Nothing), "{again:?}");
}

/// Its list of files damaged after Agora took everything: set aside, the agent
/// told, and the next erase isn't stopped by it.
#[tokio::test]
async fn a_damaged_list_strands_nothing() {
    let f = Fleet::new(true).await;
    crash::at("erase:finished");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    std::fs::write(f.dir.join("sealed/erase/pending.json"), "{").unwrap();
    let settled = f.at_start().await;
    assert!(!matches!(settled, AtStart::Nothing), "{settled:?}");
    assert!(told_line(&f).contains("erased versions 2 (head "));
    assert_eq!(named(&f), [""; 0]);
    assert!(matches!(f.at_start().await, AtStart::Nothing));
    f.erase(&["4"], KEY).await.unwrap();
}

#[tokio::test]
async fn a_damaged_notice_strands_nothing() {
    let f = Fleet::new(true).await;
    f.erase(&["2"], KEY).await.unwrap();
    std::fs::write(f.dir.join("sealed/operator_told.json"), "{").unwrap();
    let settled = f.at_start().await;
    assert!(!matches!(settled, AtStart::Nothing), "{settled:?}");
    assert!(told_line(&f).contains("erased version 2 (head "));
    f.erase(&["3"], KEY).await.unwrap();
    assert!(told_line(&f).contains("erased version 3 (head "));
}

/// The version is back in the history, and the agent runs on another state:
/// it isn't told that it has that one.
#[tokio::test]
async fn a_state_it_does_not_have_is_not_claimed() {
    let taken = {
        let f = Fleet::new(true).await;
        f.restore("5").await.unwrap();
        let calls = f.agora.calls.lock().unwrap();
        calls.iter().rposition(|c| c.starts_with("POST ")).unwrap()
    };
    for uploads in [true, false] {
        let f = Fleet::new(uploads).await;
        match uploads {
            // Agora takes it, and the answer is lost
            true => *f.agora.lose.lock().unwrap() = Some((taken, true)),
            false => crash::at("bring-back:prepared"),
        }
        f.restore("5").await.err().unwrap();
        *f.agora.lose.lock().unwrap() = None;
        assert!(f.seal().is_erasing().await.unwrap());
        // An older runner's save, unsealed
        save(&f.root, f.id, state(7, false)).await;
        f.at_start().await;
        save(&f.root, f.id, state(8, false)).await;
        f.at_start().await;
        let (seat, _) = f.starts(8, false).await;
        let seat = seat.join("\n");
        assert!(
            !seat.contains("Your state is that version's again"),
            "{seat}"
        );
        assert!(seat.contains("brought back version 5"), "{seat}");
    }
}

/// Two files with the same bytes, put back as two.
#[tokio::test]
async fn equal_files_come_back_as_two() {
    let f = Fleet::new(true).await;
    // A second archive of version 3
    plain(&f, "unsaved.20260101T000000Z.json", state(3, true));
    plain(&f, "unsaved.20260102T000000Z.json", state(3, true));
    let before = named(&f);
    assert_eq!(before.len(), 4);
    crash::at("erase:files");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    f.at_start().await;
    assert_eq!(named(&f), before);
}

/// Shown as what it is, and its name typed: then it goes too, and the agent
/// reads that a state never saved was deleted, from when.
#[tokio::test]
async fn a_state_in_no_version_goes_only_by_its_name() {
    let mut f = Fleet::new(true).await;
    let only = "unsaved.20260101T000000Z.json";
    f.hand.deletes = vec![only];
    plain(&f, only, state(40, true));
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(named(&f), [""; 0]);
    let shown = f.hand.shown.lock().unwrap().clone();
    let at = shown
        .find("IN NO VERSION of its history.")
        .expect("said apart");
    let copies = shown.find("each is a copy of an erased version").unwrap();
    assert!(copies < at && shown[at..].contains(only), "{shown}");
    assert!(!shown[copies..at].contains(only), "{shown}");
    assert!(shown.find("Type `delete ").unwrap() < shown.find("Type `erase ").unwrap());
    let told = told_line(&f);
    for says in [
        "2 copies",
        "state of yours from 2026-01-01 that was never saved",
        WHY,
    ] {
        assert!(told.contains(says), "{says}: {told}");
    }
}

/// What was left beside versions erased before: nothing goes to Agora, and the
/// history isn't changed. Files in no version only by name.
#[tokio::test]
async fn what_is_left_of_an_erased_version_can_go_later() {
    let mut f = Fleet::new(true).await;
    f.erase(&["2", "3"], KEY).await.unwrap();
    let e = format!("{:#}", f.erase(&["2"], KEY).await.unwrap_err());
    assert!(
        e.contains("erased before") && e.contains("Nothing was changed"),
        "{e}"
    );
    let (copy, only) = (ELSEWHERE, "unsaved.20260101T000000Z.json");
    plain(&f, copy, state(3, true));
    plain(&f, only, state(40, true));
    let line = f.line().await;
    let e = format!("{:#}", f.erase(&["2", "4"], KEY).await.unwrap_err());
    assert!(e.contains("Nothing was changed"), "{e}");
    let report = f.erase(&["2"], KEY).await.unwrap();
    assert!(!report.done, "{report:?}");
    assert_eq!(named(&f), [only]);
    let e = format!("{:#}", f.erase(&["2"], KEY).await.unwrap_err());
    assert!(e.contains("nothing is to be deleted"), "{e}");
    f.hand.deletes = vec![only];
    assert!(f.erase(&["2"], KEY).await.unwrap().done);
    assert_eq!(named(&f), [""; 0]);
    assert_eq!(f.line().await, line);
    assert_eq!(*f.agora.chain.lock().unwrap(), line);
    let told = told_line(&f);
    assert!(told.contains("deleted what was left beside"), "{told}");
    assert!(told.contains("that was never saved"), "{told}");
}

/// However the line reads, a copy of a version that some record says was
/// erased isn't put back.
#[tokio::test]
async fn a_copy_of_what_a_record_calls_erased_is_never_put_back() {
    let f = Fleet::new(true).await;
    let line = f.line().await;
    crash::at("erase:files");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    // A tombstone of 3 that doesn't verify
    let sent = std::fs::read_dir(f.dir.join("sealed/sent")).unwrap();
    let last = sent.map(|f| f.unwrap().path()).max().unwrap();
    let mut item: serde_json::Value =
        serde_json::from_slice(&std::fs::read(last).unwrap()).unwrap();
    item["entry"]["entry"]["seq"] = json!(9);
    item["entry"]["entry"]["kind"] = json!("deleted");
    item["entry"]["entry"]["target"] = json!(line[3].entry_hash());
    std::fs::write(
        f.dir.join("sealed/outbox/00000000000000000099-x.displaced"),
        serde_json::to_vec(&item).unwrap(),
    )
    .unwrap();
    let AtStart::HeldUp { notes, .. } = f.at_start().await else {
        panic!("the record isn't said")
    };
    let notes = notes
        .iter()
        .map(|n| n.text.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        notes.contains("stays in ") && notes.contains("was erased"),
        "{notes}"
    );
    let left = named(&f);
    assert_eq!(left.len(), 2, "{left:?}");
    assert!(
        left.iter().any(|n| n.starts_with("sealed/erase/state.")),
        "{left:?}"
    );
    assert!(
        left.iter().any(|n| n.starts_with("state.")),
        "2's is back: {left:?}"
    );
}

/// The list damaged, and a file moved aside that is no copy of a version: the
/// operator is told its name once, and a later command deletes it by that.
#[tokio::test]
async fn a_file_left_aside_is_named_and_can_go() {
    let mut f = Fleet::new(true).await;
    let only = "unsaved.20260101T000000Z.json";
    f.hand.deletes = vec![only];
    plain(&f, only, state(40, true));
    crash::at("erase:finished");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    std::fs::write(f.dir.join("sealed/erase/pending.json"), "{").unwrap();
    let AtStart::Settled(notes) = f.at_start().await else {
        panic!("nothing said")
    };
    let notes = notes
        .iter()
        .map(|n| n.text.clone())
        .collect::<Vec<_>>()
        .join("\n");
    let aside = format!("sealed/erase/{only}.copy");
    assert!(
        notes.contains(&aside) && notes.contains("pending.damaged."),
        "{notes}"
    );
    assert_eq!(named(&f), [aside]);
    assert!(f.erase(&["2"], KEY).await.unwrap().done);
    assert_eq!(named(&f), [""; 0]);
}

/// With the operator's keys in the configuration, another key's signature is
/// refused here before Agora is asked, and the refusal says what to do.
#[tokio::test]
async fn a_key_that_is_not_listed_is_refused_here() {
    let f = Fleet::new(true).await;
    let shown = |f: &Fleet| {
        f.hand
            .shown
            .lock()
            .unwrap()
            .matches("No configuration here")
            .count()
    };
    f.agora.keys.lock().unwrap().push(public(OTHER_KEY));
    let f = f.knowing(&[OTHER_KEY]);
    let before = f.files();
    for e in [
        f.erase(&["2", "3"], KEY).await.unwrap_err(),
        f.restore("5").await.err().unwrap(),
    ] {
        let e = format!("{e:#}");
        for says in [
            public(KEY).to_hex().as_str(),
            "agora-operator public-keys",
            "Nothing was changed",
        ] {
            assert!(e.contains(says), "{says}: {e}");
        }
    }
    assert_eq!(f.files(), before);
    assert_eq!(shown(&f), 0);
    let calls = f.agora.calls.lock().unwrap().join("\n");
    assert!(!calls.contains("erase_check"), "{calls}");
    assert!(f.erase(&["2", "3"], OTHER_KEY).await.unwrap().done);
    let f = Fleet::unlisted(true).await;
    f.erase(&["2"], KEY).await.unwrap();
    assert_eq!(shown(&f), 1, "said once in a command");
}

/// An erase on Agora signed by a key that isn't listed: nothing here goes, the
/// agent runs, and the operator is told what to do. With the key listed, the
/// next start takes it over.
#[tokio::test]
async fn an_erase_the_operator_did_not_order_is_alerted() {
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2", "3"], KEY).await.unwrap();
    put_back(&f, &backup);
    let f = f.knowing(&[OTHER_KEY]);
    let sent = crate::alerts::testing::Recorder::default();
    let alerter = crate::alerts::testing::recording(&f.root, &sent);
    assert!(f.start_check(&alerter).await, "it runs");
    alerter.flush(std::time::Duration::from_secs(5)).await;
    let mails = sent
        .sent()
        .join("\n")
        .replace("=\r\n", "")
        .replace("=\n", "");
    for says in ["didn't order", "public_keys", "find out who made it first"] {
        assert!(mails.contains(says), "{says}: {mails}");
    }
    assert_eq!(named(&f).len(), 2, "nothing went");
    assert!(told::load(&f.dir).unwrap().is_empty());
    save(&f.root, f.id, state(7, false)).await;
    assert!(f.seal().seal_failed().await.unwrap().is_none());
    // Added to the configuration
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2", "3"], KEY).await.unwrap();
    put_back(&f, &backup);
    let f = f.knowing(&[OTHER_KEY, KEY]);
    let settled = f.at_start_with(true).await;
    assert!(matches!(settled, AtStart::Settled(_)), "{settled:?}");
    assert_eq!(named(&f), [""; 0]);
}

/// While a command is at work on the agent, a runner's start leaves it out and
/// marks nothing; an erase cut while a runner runs is settled before the
/// agent's session, under the lock that the runner has.
#[tokio::test]
async fn a_runner_beside_a_command() {
    let f = Fleet::new(true).await;
    crash::at("erase:prepared");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    let held = crate::sealed::session::agent_lock(&f.state_dir(), f.id).unwrap();
    let alerter = crate::alerts::Alerter::off();
    assert!(!f.start_check(&alerter).await, "left out");
    assert!(!f.seal().is_refused().await.unwrap());
    let settled = erase::at_start(
        &f.state_dir(),
        &f.keys,
        &f.api,
        f.id,
        false,
        true,
        &mut Vec::new(),
    )
    .await;
    assert!(matches!(settled, AtStart::Settled(_)), "{settled:?}");
    drop(held);
    assert!(f.start_check(&alerter).await);
}

/// A restore cut while a runner runs, which loaded the agent before it: the
/// claim finishes it under the runner's own lock, and the session starts from
/// the state that was brought back, not from the one loaded.
#[tokio::test]
async fn a_claim_finishes_a_cut_restore_and_reads_its_state() {
    let f = Fleet::new(false).await;
    let (_, tarn) = crate::agent_selection_tests::pooled("tarn");
    let earlier = serde_json::to_value(&tarn).unwrap();
    let mut later = earlier.clone();
    later["soul"]["identity"] = json!("Changed since.");
    save(&f.root, f.id, earlier.clone()).await;
    save(&f.root, f.id, later).await;
    let state_dir = f.state_dir();
    let enrolment = SealedEnrolment::new(state_dir.clone(), f.root.join("secrets"));
    let storage = agora_agentkit::state::storage::Mirrored::new(
        agora_agentkit::reactor::FsStorage::new(&state_dir),
        (),
        Arc::new(enrolment),
    );
    let loaded = crate::load_states(&storage, &state_dir).await.unwrap();
    let mut bases = loaded.bases.clone();
    crash::at("bring-back:prepared");
    f.restore("7").await.err().unwrap();
    let off = crate::alerts::Alerter::off();
    let chained = loaded.sealed.keys().copied().collect();
    let reload = crate::Reload {
        storage: &storage,
        check: crate::StartCheck {
            data_dir: f.root.path(),
            state_dir: &state_dir,
            keys: &f.keys,
            api: &f.api,
            alerts: &off,
            start: None,
        },
        chained: &chained,
        min_cycle: &|_, _, _| None,
    };
    let mut cohorts = vec![std::collections::BTreeMap::from([(
        "m".to_string(),
        loaded.states.into_iter().collect::<Vec<_>>(),
    )])];
    let mut run = crate::SealedRun::default();
    let claimed = crate::claim_sessions(
        &mut cohorts,
        &loaded.seen,
        None,
        &reload,
        &mut run,
        &mut bases,
        &mut Vec::new(),
        &off,
    )
    .await;
    assert_eq!((claimed.locks.len(), claimed.reloaded), (1, 1));
    assert!(!f.seal().is_erasing().await.unwrap());
    let state = &cohorts[0]["m"][0].1;
    assert_eq!(json!(state.soul)["identity"], earlier["soul"]["identity"]);
    let head = f.seal().head().await.unwrap().unwrap().head;
    assert_eq!(bases[&f.id], head, "it saves after the new version");
    let seat = run.seats[&f.id].lines.join("\n");
    assert!(seat.contains("brought back version 7"), "{seat}");
}
