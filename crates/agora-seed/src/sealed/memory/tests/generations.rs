//! The commands on a history over two generations of the state key.

use super::*;
use crate::sealed::keys::HeldKey;
use agora_agentkit::state::crypto::StateKey;

/// A second state key, current from here on. This Agora has no key records.
fn new_generation(f: &Fleet) {
    let mut file = f.keys.state_key_file(f.id).unwrap().unwrap();
    file.insert(HeldKey::new(&StateKey::generate(), 1, 0))
        .unwrap();
    file.make_current(1).unwrap();
    f.keys.write_state_key(f.id, &file).unwrap();
}

async fn generations(f: &Fleet) -> Vec<u32> {
    f.line().await.iter().map(|e| e.entry.key_gen).collect()
}

/// Found, erased and told, whichever key it was sealed with; what is stored
/// again, and the tombstones, are under the new one.
#[tokio::test]
async fn what_an_older_key_sealed_is_found_and_erased() {
    for uploads in [true, false] {
        let f = Fleet::with(uploads, |n| n == 2 || n == 3).await;
        new_generation(&f);
        save(&f.root, f.id, state(7, true)).await;
        save(&f.root, f.id, state(8, false)).await;
        if uploads {
            f.send().await;
        }
        assert_eq!(generations(&f).await, [0, 0, 0, 0, 0, 0, 0, 1, 1]);
        assert_eq!(f.find(false).await.unwrap().heads().len(), 3);
        let report = f.erase(&["2", "3", "7"], KEY).await.unwrap();
        assert!(report.done, "{report:?}");
        assert!(generations(&f).await[9..].iter().all(|g| *g == 1));
        f.no_name();
        let line = f.line().await;
        let k = f.keys.seal_keys(f.id).unwrap();
        for n in [4, 5, 6, 8] {
            let hash = line[n].entry_hash();
            let v = f.seal().open_version(&k, &line, &hash).await;
            assert_eq!(v.unwrap().state, state(n, false), "{n}");
        }
        let (_, found) = f.starts(8, false).await;
        assert_eq!(found.unopenable, None);
    }
}

/// An erase cut anywhere, a new key, and then the command again or the next
/// start: everything is as it would have been.
#[tokio::test]
async fn an_erase_cut_before_a_new_generation_is_finished_after() {
    for uploads in [true, false] {
        for cut in super::erasing::CUTS {
            for start in [false, true] {
                let f = Fleet::new(uploads).await;
                crash::at(cut);
                let e = f.erase(&["2", "3"], KEY).await.unwrap_err();
                assert!(format!("{e:#}").contains(cut), "{cut}: {e:#}");
                new_generation(&f);
                if start {
                    f.at_start().await;
                } else {
                    let again: &[&str] = match *cut {
                        "erase:pending" => &["2", "3"],
                        _ => &[],
                    };
                    // Once it is settled nothing is under way any more
                    let done = f.erase(again, KEY).await;
                    assert_eq!(done.is_err(), *cut == "erase:settled", "{cut}");
                    f.erased().await;
                }
                assert!(!f.seal().is_erasing().await.unwrap(), "{cut}");
                let (_, found) = f.starts(6, false).await;
                assert_eq!(found.unopenable, None, "{cut}");
                let line = f.line().await;
                let versions = Versions::of(&line);
                let k = f.keys.seal_keys(f.id).unwrap();
                for (n, e) in line.iter().enumerate().take(7).skip(2) {
                    let hash = e.entry_hash();
                    if !versions.is_erased(&hash) {
                        let v = f.seal().open_version(&k, &line, &hash).await;
                        let name = n == 2 || n == 3;
                        assert_eq!(v.unwrap().state, state(n, name), "{cut}: {n}");
                    }
                }
            }
        }
    }
}

/// An old version comes back under the new key.
#[tokio::test]
async fn what_an_older_key_sealed_is_brought_back() {
    for uploads in [true, false] {
        let f = Fleet::new(uploads).await;
        new_generation(&f);
        let done = f.restore("5").await.unwrap();
        assert_eq!((done.head.seq, done.from.seq), (7, 5));
        assert_eq!(generations(&f).await.last(), Some(&1));
        let (seat, found) = f.starts(5, false).await;
        assert_eq!(found.unopenable, None);
        assert!(seat.join("\n").contains("brought back version 5"));
    }
}
