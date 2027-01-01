//! What had to be settled before erasing is switched on (2027-01-01).

use super::*;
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
}
