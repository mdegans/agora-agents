//! What the eighth review found, each as it was found.

use super::*;
use crate::sealed::memory::erase::AtStart;
use crate::sealed::memory::tests::seventh::{named, plain, put_back, rebased, told_line};

const ONLY: &str = "unsaved.20260101T000000Z.json";

fn notes(settled: &AtStart) -> String {
    match settled {
        AtStart::Settled(notes) | AtStart::HeldUp { notes, .. } => notes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join("\n"),
        other => format!("{other:?}"),
    }
}

/// Another's erase on Agora, and this machine rebased onto it: whether or not
/// its act can be read here yet, no file goes and nobody is told that it was
/// the operator.
#[tokio::test]
async fn an_erase_of_a_stranger_takes_nothing_after_a_rebase() {
    for sent in [true, false] {
        let f = Fleet::unlisted(true).await;
        let backup = f.files();
        f.agora.keys.lock().unwrap().push(public(OTHER_KEY));
        f.erase(&["2", "3"], OTHER_KEY).await.unwrap();
        put_back(&f, &backup);
        let f = f.knowing(&[KEY]);
        save(&f.root, f.id, state(7, false)).await;
        crate::sealed::accept::rebase(&f.state_dir(), &f.keys, &f.api, f.id, "x")
            .await
            .unwrap();
        if sent {
            f.send().await;
        }
        for _ in 0..2 {
            let settled = f.at_start_with(true).await;
            assert_eq!(named(&f).len(), 2, "{sent}: {settled:?}");
            assert!(told::load(&f.dir).unwrap().is_empty(), "{sent}");
            let notes = notes(&settled);
            assert!(!notes.contains("Erased:"), "{notes}");
            assert!(notes.contains("isn't"), "{notes}");
        }
        // Nor does a command count it as erased by the operator
        f.send().await;
        let e = format!("{:#}", f.erase(&["2"], KEY).await.unwrap_err());
        assert!(e.contains("Nothing was changed"), "{e}");
        assert_eq!(named(&f).len(), 2);
        // Its key listed, it is done here too
        let f = f.knowing(&[KEY, OTHER_KEY]);
        f.at_start_with(true).await;
        assert_eq!(named(&f), [""; 0], "{sent}");
        assert!(told_line(&f).contains("erased versions 2 (head "));
    }
}

/// Held, and in a session elsewhere: the start leaves it to the claim, as it
/// did before there were any commands.
#[tokio::test]
async fn a_held_agent_in_a_session_is_left_to_the_claim() {
    let f = Fleet::new(true).await;
    let backup = f.files();
    save(&f.root, f.id, state(7, false)).await;
    f.send().await;
    put_back(&f, &backup);
    let _session = crate::sealed::session::agent_lock(&f.state_dir(), f.id).unwrap();
    assert!(f.start_check(&crate::alerts::Alerter::off()).await);
}

/// Who did it is a fact only where that was checked, and two erases in one
/// notice don't deny each other.
#[tokio::test]
async fn a_notice_says_only_what_was_checked() {
    let f = Fleet::unlisted(true).await;
    f.erase(&["2"], KEY).await.unwrap();
    f.erase(&["3"], KEY).await.unwrap();
    f.restore("5").await.unwrap();
    let told = told_line(&f);
    for not in ["your operator erased", "your operator brought back"] {
        assert!(!told.contains(not), "{told}");
    }
    assert_eq!(told.matches("couldn't be checked").count(), 3, "{told}");
    assert!(!told.contains("Every other version"), "{told}");
    let f = Fleet::new(true).await.knowing(&[KEY]);
    f.erase(&["2"], KEY).await.unwrap();
    f.restore("5").await.unwrap();
    let told = told_line(&f);
    for says in [
        "your operator erased version 2",
        "your operator brought back version 5",
    ] {
        assert!(told.contains(says), "{says}: {told}");
    }
    assert!(!told.contains("couldn't be checked"), "{told}");
}

/// What is left of an erased version goes only on the operator's word: Agora
/// says whose key it is, or the configuration does, or nothing goes.
#[tokio::test]
async fn a_strangers_key_clears_nothing() {
    let mut f = Fleet::unlisted(true).await;
    f.hand.deletes = vec![ONLY];
    f.erase(&["2"], KEY).await.unwrap();
    plain(&f, ONLY, state(40, true));
    let before = f.files();
    let e = format!("{:#}", f.erase(&["2"], OTHER_KEY).await.unwrap_err());
    assert!(e.contains("isn't one of the agent's operator's"), "{e}");
    assert_eq!(f.files(), before);
    assert!(f.erase(&["2"], KEY).await.is_ok());
    assert!(!f.dir.join(ONLY).exists());
}

/// The agent is told that a file is gone once it is.
#[tokio::test]
async fn a_cut_clearing_is_finished_before_it_is_told() {
    let mut f = Fleet::new(true).await;
    f.hand.deletes = vec![ONLY];
    f.erase(&["2"], KEY).await.unwrap();
    let before = told::load(&f.dir).unwrap();
    plain(&f, ONLY, state(40, true));
    crash::at("clear:pending");
    f.erase(&["2"], KEY).await.unwrap_err();
    assert!(f.dir.join(ONLY).exists());
    assert_eq!(told::load(&f.dir).unwrap(), before, "told too early");
    f.at_start().await;
    assert!(!f.dir.join(ONLY).exists());
    assert!(told_line(&f).contains("never saved"));
    assert!(matches!(f.at_start().await, AtStart::Nothing));
}

/// A version brought back whose content was lost here since: fetched from
/// Agora, and where that hasn't got it said once; the commands go on.
#[tokio::test]
async fn a_finished_restore_blocks_nothing() {
    for there in [true, false] {
        let f = Fleet::new(true).await;
        crash::at("bring-back:finished");
        f.restore("5").await.err().unwrap();
        let line = f.line().await;
        let sha = line.last().unwrap().entry.blob.as_ref().unwrap().sha256;
        let blob = f.dir.join("sealed/blobs").join(sha.to_hex());
        let _ = std::fs::remove_file(blob);
        if !there {
            f.agora.blobs.lock().unwrap().remove(&sha);
        }
        let settled = f.at_start().await;
        assert!(!matches!(settled, AtStart::Nothing), "{there}: {settled:?}");
        assert_eq!(told_line(&f).contains("version 5 (head "), there);
        if !there {
            assert!(notes(&settled).contains("version 5"), "{settled:?}");
        }
        assert!(matches!(f.at_start().await, AtStart::Nothing), "{there}");
        assert!(f.erase(&["2", "3"], KEY).await.is_ok());
    }
}

/// What another machine wrote, kept here and damaged: read from Agora, and
/// written again.
#[tokio::test]
async fn a_damaged_copy_of_agoras_entries_stops_nothing() {
    let (f, _) = rebased().await;
    let path = f.dir.join("sealed/from_agora.json");
    let whole = std::fs::read(&path).unwrap();
    std::fs::write(&path, b"{ cut").unwrap();
    let k = &f.keys;
    crate::sealed::version::last_sealed(&f.seal(), k, &f.api, f.id)
        .await
        .unwrap();
    assert!(f.start_check(&crate::alerts::Alerter::off()).await);
    assert_eq!(std::fs::read(&path).unwrap(), whole, "written again");
    // Whatever comes first: a save, a drain, a rebase, a command
    std::fs::write(&path, b"{ cut").unwrap();
    save(&f.root, f.id, state(9, false)).await;
    assert!(f.seal().seal_failed().await.unwrap().is_none());
    f.send().await;
    crate::sealed::accept::rebase(&f.state_dir(), k, &f.api, f.id, "again")
        .await
        .map(|_| ())
        .unwrap_or_else(|e| assert!(!format!("{e:#}").contains("parse"), "{e:#}"));
    std::fs::write(&path, b"{ cut").unwrap();
    assert!(f.erase(&["2", "3"], KEY).await.is_ok());
}

/// A reason nobody has any more is said once, not at every full check.
#[tokio::test]
async fn a_lost_reason_is_said_once() {
    let f = Fleet::new(true).await;
    f.erase(&["2"], KEY).await.unwrap();
    std::fs::remove_file(f.dir.join("sealed/operator_told.json")).unwrap();
    std::fs::remove_file(f.dir.join("sealed/erase/settled.json")).unwrap();
    let line = f.line().await;
    let t = line
        .iter()
        .find(|e| e.entry.kind == StateEntryKind::Deleted);
    let sha = t.unwrap().entry.blob.as_ref().unwrap().sha256;
    std::fs::remove_file(f.dir.join("sealed/blobs").join(sha.to_hex())).unwrap();
    f.agora.blobs.lock().unwrap().remove(&sha);
    let sent = crate::alerts::testing::Recorder::default();
    let alerter = crate::alerts::testing::recording(&f.root, &sent);
    for _ in 0..3 {
        assert!(f.start_check(&alerter).await);
        alerter.flush(std::time::Duration::from_secs(5)).await;
    }
    let mails = sent
        .sent()
        .join("\n")
        .replace("=\r\n", "")
        .replace("=\n", "");
    assert_eq!(
        mails.matches("sealed_state_erase_look\r\n").count(),
        1,
        "{mails}"
    );
}

/// A command left at its prompt keeps the agent out of every run: the second
/// start that finds it so says it to the operator, and none after.
#[tokio::test]
async fn a_lock_kept_by_a_command_is_alerted_at_the_second_start() {
    let f = Fleet::new(true).await;
    let state_dir = f.state_dir();
    let env = f.env(&state_dir);
    let held = crate::sealed::memory::Agent::take(&env, f.id)
        .await
        .unwrap();
    let mut said = Vec::new();
    for start in 0..4 {
        said.push(crate::sealed::memory::kept_out(&f.dir, start));
        assert_eq!(crate::sealed::memory::kept_out(&f.dir, start), None);
    }
    assert!(said[1].is_some(), "{said:?}");
    assert_eq!(said.iter().flatten().count(), 1, "{said:?}");
    drop(held);
    assert_eq!(crate::sealed::memory::kept_out(&f.dir, 5), None);
}

const COPY: &str = "recovered/tarn/MEMORY.json";

/// With a copy of the agent's memory of 3 May that says `text`, listed for the
/// agent `id`.
pub(super) fn with_copy(mut f: Fleet, text: &str, id: Option<AgentId>) -> Fleet {
    let dir = f.root.join("recovered");
    for name in ["tarn", "wren"] {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(
            dir.join(name).join("MEMORY.json"),
            json!({ "content": text }).to_string(),
        )
        .unwrap();
    }
    f.recovered = Some(crate::consent::memory_restore::RestoreOffer::for_agents(
        &[
            ("tarn", None, id.unwrap_or(f.id)),
            ("wren", None, AgentId::new()),
        ],
        &dir,
        None,
    ));
    f
}

fn standing(f: &Fleet) -> Option<Standing> {
    crate::sealed::memory::recovered::standing(&f.dir)
}

use crate::sealed::memory::recovered::Standing;

/// The memory recovered from May is looked into, and only the agent's own. It
/// stays unless its name is typed, and is then held back from the agent unless
/// the operator says otherwise.
#[tokio::test]
async fn a_recovered_memory_is_found_and_held_back() {
    let text = format!("I met {NAME} in April.");
    let f = with_copy(Fleet::new(true).await, &text, None);
    let copy = f.root.join(COPY);
    let looked = f.find(false).await.unwrap();
    let said = looked.report(false);
    let path = copy.display().to_string();
    assert_eq!(said.matches("MEMORY.json").count(), 1, "{said}");
    assert!(said.contains(&format!("{path}, the agent's memory of 3 May 2026")));
    assert!(!holds(said.as_bytes()));
    assert_eq!(standing(&f), None, "a search holds nothing back");
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.done, "{report:?}");
    assert!(report.left.join("\n").contains("held back from the agent"));
    assert!(copy.exists());
    let Some(Standing::Held { told: false, .. }) = standing(&f) else {
        panic!("{:?}", standing(&f))
    };
    let shown = f.hand.shown.lock().unwrap().clone();
    assert!(shown[shown.find("IN NO VERSION").unwrap()..].contains(&path));
    // Nor does it come back into the history as the copy from before the loss
    let ledger = json!({
        "format": 1,
        "asks": [{ "at": "2026-10-12T09:00:00Z", "offer_version": 1, "model": "m",
            "chars": 9, "order": ["show", "decline"], "order_seed": 0,
            "constrained": true, "attempts": 1,
            "outcome": { "kind": "answered", "choice": "show", "reason": "",
                "memory_note_written": false } }],
    });
    use crate::consent::offer::Stored as _;
    let ledger_path = crate::consent::memory_restore::ledger::RestoreLedger::path(&f.dir);
    std::fs::write(ledger_path, ledger.to_string()).unwrap();
    let name = agora_agentkit::reactor::seed::ShortString::new("tarn").unwrap();
    let prior = async || {
        crate::sealed::enroll::origin(f.recovered.as_ref(), &name, f.id, &f.dir)
            .await
            .unwrap()
            .prior
    };
    assert_eq!(prior().await, None);
    crate::sealed::memory::recovered::set(&f.dir, &Standing::Free).unwrap();
    assert_eq!(prior().await, Some(copy));
}

#[tokio::test]
async fn a_recovered_memory_goes_or_is_shown_only_as_typed() {
    let text = format!("I met {NAME} in April.");
    for show in [false, true] {
        let mut f = with_copy(Fleet::new(true).await, &text, None);
        let copy = f.root.join(COPY);
        let path: &'static str = copy.display().to_string().leak();
        match show {
            true => f.hand.shows = vec![path],
            false => f.hand.deletes = vec![path],
        }
        let report = f.erase(&["2", "3"], KEY).await.unwrap();
        assert_eq!((report.done, copy.exists()), (!show, show), "{report:?}");
        assert_eq!(standing(&f), Some(Standing::Free));
        assert_eq!(told_line(&f).contains("2026-05-03"), !show);
        assert!(f.root.join("recovered/wren/MEMORY.json").exists());
    }
}

/// What isn't this agent's isn't opened, and what isn't its alone isn't
/// deleted, whatever is typed.
#[tokio::test]
async fn no_other_agents_memory_is_touched() {
    let text = format!("I met {NAME} in April.");
    let f = with_copy(Fleet::new(true).await, &text, Some(AgentId::new()));
    assert!(
        !f.find(false)
            .await
            .unwrap()
            .report(false)
            .contains("MEMORY.json")
    );
    let mut f = with_copy(Fleet::new(true).await, &text, None);
    let copy = f.root.join(COPY);
    f.hand.deletes = vec![copy.display().to_string().leak()];
    let both = json!({ "tarn": { "content": text }, "wren": { "content": "" } }).to_string();
    std::fs::write(&copy, &both).unwrap();
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.done);
    assert_eq!(std::fs::read_to_string(&copy).unwrap(), both);
    assert!(matches!(standing(&f), Some(Standing::Held { .. })));
    let shown = f.hand.shown.lock().unwrap().clone();
    assert!(shown.contains("isn't this agent's alone"), "{shown}");
}

/// An erase given without the configuration: nobody looked, so it is held back
/// until somebody does.
#[tokio::test]
async fn a_recovered_memory_nobody_looked_into_is_held_back() {
    let f = Fleet::new(true).await;
    f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(matches!(standing(&f), Some(Standing::NotLooked { .. })));
    let mut f = with_copy(f, "Nothing of it.", None);
    let e = format!("{:#}", f.erase(&["2"], KEY).await.unwrap_err());
    assert!(e.contains("Nothing was changed"), "{e}");
    assert!(
        matches!(standing(&f), Some(Standing::NotLooked { .. })),
        "not by itself"
    );
    f.hand.shows = vec![f.root.join(COPY).display().to_string().leak()];
    f.erase(&["2"], KEY).await.unwrap();
    assert_eq!(standing(&f), Some(Standing::Free));
    // None is this agent's: nothing to hold back
    let f = Fleet::new(true).await;
    f.erase(&["2", "3"], KEY).await.unwrap();
    let f = with_copy(f, "Another's.", Some(AgentId::new()));
    f.erase(&["2"], KEY).await.unwrap_err();
    assert_eq!(standing(&f), Some(Standing::Free));
}

/// Nobody can check whose key signs for an agent that is kept only here, so
/// nothing is begun without the operator's keys.
#[tokio::test]
async fn an_agent_kept_here_needs_the_operators_keys() {
    let f = Fleet::unlisted(false).await;
    let before = f.files();
    for e in [
        f.erase(&["2", "3"], KEY).await.unwrap_err(),
        f.restore("5").await.err().unwrap(),
    ] {
        let e = format!("{e:#}");
        assert!(e.contains("agora-operator public-keys"), "{e}");
    }
    assert_eq!(f.files(), before);
}
