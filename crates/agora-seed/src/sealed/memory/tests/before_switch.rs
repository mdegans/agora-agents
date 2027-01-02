//! What had to be settled before erasing is switched on (2027-01-01).

use super::*;
use crate::sealed::memory::tests::eighth::with_copy;
use crate::sealed::memory::tests::seventh::{named, put_back};

/// Another machine of the operator's erased version 2, and this one was
/// rebased onto it. No start came in between: what Agora has of that erase
/// isn't here yet.
async fn rebased_onto_an_erase() -> Fleet {
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2"], KEY).await.unwrap();
    put_back(&f, &backup);
    save(&f.root, f.id, state(7, false)).await;
    crate::sealed::accept::rebase(&f.state_dir(), &f.keys, &f.api, f.id, "x")
        .await
        .unwrap();
    f.send().await;
    f
}

#[tokio::test]
async fn another_erase_right_after_a_rebase_onto_one() {
    let f = rebased_onto_an_erase().await;
    let report = f.erase(&["3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(named(&f), [""; 0]);
}

/// Its own machine's start would have fetched it; so does the command, and a
/// version is brought back over it too.
#[tokio::test]
async fn a_version_is_brought_back_right_after_such_a_rebase() {
    let f = rebased_onto_an_erase().await;
    f.restore("5").await.unwrap();
    assert!(!f.seal().is_erasing().await.unwrap());
    assert!(!f.dir.join("sealed/erase/at_work.json").exists());
}

/// Another machine's save, an erase among them, isn't known here before a
/// start has looked: nothing is sealed on the old head until then.
#[tokio::test]
async fn whether_agora_has_more_is_known() {
    let f = Fleet::new(true).await;
    let more = async || check::agora_has_more(&f.dir, f.id, &f.keys, &f.api).await;
    assert!(!more().await);
    let backup = f.files();
    f.erase(&["2"], KEY).await.unwrap();
    assert!(!more().await);
    put_back(&f, &backup);
    assert!(more().await);
    *f.agora.denies.lock().unwrap() = true;
    assert!(more().await, "in doubt");
    // Saved here and not sent yet: Agora's head is known
    let f = Fleet::new(true).await;
    save(&f.root, f.id, state(7, false)).await;
    assert!(!check::agora_has_more(&f.dir, f.id, &f.keys, &f.api).await);
    let local = Fleet::new(false).await;
    assert!(!check::agora_has_more(&local.dir, local.id, &local.keys, &local.api).await);
}

/// A damaged `state.json` doesn't end a search the agent is told of.
#[tokio::test]
async fn a_search_goes_on_past_a_damaged_state() {
    let f = Fleet::new(true).await;
    std::fs::write(f.dir.join("state.json"), b"{ cut").unwrap();
    let looked = f.find(false).await.unwrap();
    assert_eq!(looked.heads().len(), 2);
    assert!(looked.report(false).contains("NOT LOOKED INTO: state.json"));
    assert_eq!(looked.unread.len(), 1);
    // Nor is it known then whose a recovered copy is
    let mut f = f;
    f.recovered = Some(crate::consent::memory_restore::RestoreOffer::for_agents(
        &[("tarn", None, f.id)],
        &f.root,
        None,
    ));
    assert_eq!(f.find(false).await.unwrap().unread.len(), 2);
}

/// What came with the other erase can't be had: it stops before anybody
/// types or signs, and works once it can.
#[tokio::test]
async fn nothing_is_signed_while_that_erase_is_not_all_here() {
    let f = rebased_onto_an_erase().await;
    let blobs = std::mem::take(&mut *f.agora.blobs.lock().unwrap());
    f.hand.shown.lock().unwrap().clear();
    let e = format!("{:#}", f.erase(&["3"], KEY).await.unwrap_err());
    assert!(e.contains("try again later"), "{e}");
    assert!(e.contains("Nothing was begun"), "{e}");
    assert!(!f.hand.shown.lock().unwrap().contains("Type `"));
    *f.agora.blobs.lock().unwrap() = blobs;
    assert!(f.erase(&["3"], KEY).await.unwrap().done);
}

/// A start seals the copy recovered from May only on what Agora has, and asks
/// nobody once it is in the history.
#[tokio::test]
async fn a_recovered_copy_waits_for_what_agora_has() {
    let f = with_copy(Fleet::new(true).await, "I met somebody in April.", None);
    let ledger = json!({
        "format": 1,
        "asks": [{ "at": "2026-10-12T09:00:00Z", "offer_version": 1, "model": "m",
            "chars": 9, "order": ["show", "decline"], "order_seed": 0,
            "constrained": true, "attempts": 1,
            "outcome": { "kind": "answered", "choice": "show", "reason": "",
                "memory_note_written": false } }],
    });
    use crate::consent::offer::Stored as _;
    let path = crate::consent::memory_restore::ledger::RestoreLedger::path(&f.dir);
    std::fs::write(path, ledger.to_string()).unwrap();
    let enroller = crate::sealed::enroll::Enroller {
        state_dir: f.state_dir(),
        keys: KeyStore::new(f.root.join("secrets")),
        restore: f.recovered.clone(),
    };
    let name = agora_agentkit::reactor::seed::ShortString::new("tarn").unwrap();
    let hash = agora_agentkit::state::storage::plaintext_hash(&state(6, false));
    let step = async || {
        let asks = (&f.keys, &f.api as &dyn crate::sealed::api::SealedApi);
        crate::prior_step(&enroller, asks, f.id, &name, &hash).await
    };
    let has = async || crate::sealed::enroll::has_prior(&f.seal()).await.unwrap();
    let backup = f.files();
    f.erase(&["2"], KEY).await.unwrap();
    put_back(&f, &backup);
    assert!(step().await.is_none());
    assert!(!has().await, "Agora has an erase that isn't known here");
    f.at_start_with(true).await;
    // Seen to: held back until somebody looked, and then added
    assert!(step().await.is_none());
    use crate::sealed::memory::recovered::{Standing, set};
    set(&f.dir, &Standing::Free).unwrap();
    assert!(step().await.is_some());
    assert!(has().await);
    let asked = f.agora.calls.lock().unwrap().len();
    assert!(step().await.is_none());
    assert_eq!(
        f.agora.calls.lock().unwrap().len(),
        asked,
        "nobody is asked"
    );
}

/// What the other erase needs is lost at Agora: said as what it is, and with
/// the files put back from a backup it goes.
#[tokio::test]
async fn what_agora_lost_can_be_put_back() {
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2"], KEY).await.unwrap();
    let blobs = f.seal().dir().join("blobs");
    let of_that_machine: Vec<_> = f
        .files()
        .into_iter()
        .filter(|(p, _)| p.starts_with(&blobs))
        .collect();
    put_back(&f, &backup);
    save(&f.root, f.id, state(7, false)).await;
    crate::sealed::accept::rebase(&f.state_dir(), &f.keys, &f.api, f.id, "x")
        .await
        .unwrap();
    f.send().await;
    f.agora.blobs.lock().unwrap().clear();
    let e = format!("{:#}", f.erase(&["3"], KEY).await.unwrap_err());
    assert!(e.contains("the reason of an erase, entry "), "{e}");
    assert!(e.contains("a version stored again for an erase"), "{e}");
    assert!(
        e.contains("from a backup") && e.contains(&blobs.display().to_string()),
        "{e}"
    );
    let mut put = 0;
    for (path, bytes) in of_that_machine {
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        if e.contains(&name) {
            std::fs::write(&path, bytes).unwrap();
            put += 1;
        }
    }
    assert!(put > 1, "{e}");
    assert!(f.erase(&["3"], KEY).await.unwrap().done);
}

/// Another's erase is not "seen to" where it doesn't count as the operator's.
#[tokio::test]
async fn a_strangers_erase_is_not_said_to_be_seen_to() {
    const SEEN_TO: &str = "is seen to here now";
    let f = rebased_onto_an_erase().await;
    f.erase(&["3"], KEY).await.unwrap();
    assert!(f.hand.shown.lock().unwrap().contains(SEEN_TO));

    let f = Fleet::new(true).await.knowing(&[KEY, OTHER_KEY]);
    f.agora.keys.lock().unwrap().push(public(OTHER_KEY));
    let backup = f.files();
    f.erase(&["2"], OTHER_KEY).await.unwrap();
    put_back(&f, &backup);
    save(&f.root, f.id, state(7, false)).await;
    let f = f.knowing(&[KEY]);
    crate::sealed::accept::rebase(&f.state_dir(), &f.keys, &f.api, f.id, "x")
        .await
        .unwrap();
    f.send().await;
    f.hand.shown.lock().unwrap().clear();
    f.erase(&["3"], KEY).await.unwrap();
    let shown = f.hand.shown.lock().unwrap().clone();
    assert!(
        shown.contains("doesn't count here as an order of yours"),
        "{shown}"
    );
    assert!(!shown.contains(SEEN_TO), "{shown}");
}

/// One switch for every agent: also one whose saves stay here is erased only
/// while Agora says that erases are on.
#[tokio::test]
async fn an_agent_kept_here_waits_for_the_switch_too() {
    let f = Fleet::new(false).await;
    let before = f.files();
    for (off, denies, says) in [
        (true, false, "AGORA_STATE_ERASURES"),
        (false, true, "couldn't be asked"),
    ] {
        *f.agora.says_off.lock().unwrap() = off;
        *f.agora.denies.lock().unwrap() = denies;
        for e in [
            f.erase(&["2", "3"], KEY).await.unwrap_err(),
            f.restore("5").await.err().unwrap(),
        ] {
            let e = format!("{e:#}");
            assert!(e.contains(says), "{e}");
            assert_eq!(f.files(), before, "{says}");
        }
    }
    *f.agora.denies.lock().unwrap() = false;
    f.agora.calls.lock().unwrap().clear();
    assert!(f.erase(&["2", "3"], KEY).await.unwrap().done);
    let calls = f.agora.calls.lock().unwrap().clone();
    assert!(
        calls.iter().all(|c| c.ends_with("/api/state/head")),
        "{calls:?}"
    );
    assert_eq!(calls.len(), 1, "{calls:?}");
    f.restore("5").await.unwrap();
    assert_eq!(f.agora.calls.lock().unwrap().len(), 2);
}
