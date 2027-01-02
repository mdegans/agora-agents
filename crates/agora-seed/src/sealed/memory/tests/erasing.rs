//! `memory-erase` on [`super`]' made-up histories, against its Agora.

use super::*;
use crate::sealed::memory::erase::AtStart;

impl Fleet {
    pub(super) async fn erase(&self, versions: &[&str], key: u8) -> anyhow::Result<erase::Report> {
        self.erase_with(versions, key, &[]).await
    }

    pub(super) async fn erase_with(
        &self,
        versions: &[&str],
        key: u8,
        without: &[&str],
    ) -> anyhow::Result<erase::Report> {
        let state_dir = self.state_dir();
        let env = self.env(&state_dir);
        let why = why();
        erase::run(
            &env,
            erase::Request {
                agent: self.id,
                versions: versions.iter().map(|v| v.parse().unwrap()).collect(),
                without: without.iter().map(|w| w.to_string()).collect(),
            },
            &words(),
            (!versions.is_empty()).then_some(&why),
            &Operator {
                id: OperatorId::from(uuid::Uuid::from_u128(9)),
                signs: &Key(key),
            },
            &self.hand,
        )
        .await
    }

    /// Versions 2 and 3 erased by one act, each once, and everything else as
    /// it was; nothing plain is left anywhere, here or sent.
    pub(super) async fn erased(&self) {
        let line = self.line().await;
        let versions = Versions::of(&line);
        let k = self.keys.seal_keys(self.id).unwrap();
        let mut acts = Vec::new();
        for e in line
            .iter()
            .filter(|e| e.entry.kind == StateEntryKind::Deleted)
        {
            let act = self.seal().open_tombstone(&k, &e.entry).await.unwrap();
            assert_eq!(act.reason().as_str(), WHY);
            acts.push(act.signed().clone());
        }
        assert_eq!(acts.len(), 2);
        assert_eq!(acts[0], acts[1]);
        for (n, e) in line.iter().enumerate().take(7).skip(1) {
            let hash = e.entry_hash();
            assert_eq!(versions.is_erased(&hash), n == 2 || n == 3, "{n}");
            if n == 1 || versions.is_erased(&hash) {
                continue;
            }
            let opened = self.seal().open_version(&k, &line, &hash).await.unwrap();
            assert_eq!(opened.state, state(n, false), "{n}");
        }
        for sha in versions.erased_blobs() {
            assert!(!self.seal().dir().join("blobs").join(sha.to_hex()).exists());
            assert!(!self.agora.blobs.lock().unwrap().contains_key(&sha));
        }
        self.no_name();
        assert!(!self.dir.join("sealed/erase/pending.json").exists());
        assert!(!self.seal().is_erasing().await.unwrap());
    }

    /// The words are in what held them before, and nowhere an erase writes.
    fn no_words_written(&self, cut: &str) {
        for (path, bytes) in self.files() {
            let copy = path.extension().is_some_and(|x| x == "copy");
            if path.starts_with(self.dir.join("sealed")) && !copy {
                assert!(!holds(&bytes), "{cut}: {}", path.display());
                let text = String::from_utf8_lossy(&bytes);
                let told = path.ends_with("operator_told.json");
                assert!(told || !text.contains(WHY), "{cut}: {}", path.display());
            }
        }
    }

    pub(super) async fn at_start(&self) -> AtStart {
        self.at_start_with(false).await
    }

    pub(super) async fn at_start_with(&self, evidence: bool) -> AtStart {
        erase::at_start(
            &self.state_dir(),
            &self.keys,
            &self.api,
            self.id,
            evidence,
            false,
            &mut Vec::new(),
        )
        .await
    }

    /// The runner's own start check of it: whether it runs.
    pub(super) async fn start_check(&self, alerter: &crate::alerts::Alerter) -> bool {
        let state_dir = self.state_dir();
        let storage = agora_agentkit::reactor::FsStorage::new(&state_dir);
        let loaded = crate::load_states(&storage, &state_dir).await.unwrap();
        let mut pool = vec![(self.id, crate::agent_selection_tests::pooled("tarn").1)];
        crate::sealed_start_check(
            &mut pool,
            &loaded.sealed,
            &self.root,
            &state_dir,
            &self.keys,
            &self.api,
            alerter,
            false,
            &mut Vec::new(),
            None,
            None,
        )
        .await;
        !pool.is_empty()
    }

    /// With these keys in the runner's configuration.
    pub(super) fn knowing(self, keys: &[u8]) -> Self {
        let keys: Vec<_> = keys.iter().map(|k| public(*k)).collect();
        Self {
            api: self.api.knowing(Some(keys.into())),
            ..self
        }
    }

    pub(super) fn no_name(&self) {
        for (path, bytes) in self.files() {
            assert!(!holds(&bytes), "{}", path.display());
        }
        assert!(!holds(&self.agora.got.lock().unwrap()));
        assert!(!holds(self.hand.shown.lock().unwrap().as_bytes()));
    }
}

/// The steps of an erase, in order, with whether Agora can have taken
/// anything by then.
pub(super) const CUTS: &[&str] = &[
    "erase:pending",
    "erase:prepared",
    "erase:files",
    "erase:finished",
    "erase:files-settled",
    "erase:told",
    "erase:settled",
];

/// Until then nothing is erased.
const BEFORE: usize = 3;

#[tokio::test]
async fn an_erase_takes_every_copy_and_nothing_else() {
    for uploads in [true, false] {
        let f = Fleet::new(uploads).await;
        let before = f.files().iter().filter(|(_, b)| holds(b)).count();
        assert_eq!(before, 2, "the archives");
        let report = f.erase(&["2", "3"], KEY).await.unwrap();
        assert!(report.done, "{report:?}");
        assert_eq!((&report.left[..], &report.besides[..]), (&[][..], &[][..]));
        f.erased().await;
        let shown = f.hand.shown.lock().unwrap().clone();
        for says in [
            "This erases 2 version(s)",
            "Deleted with them",
            "It can't be undone",
            "Type `erase 2, 3`",
            "logs of prompts",
            "backups",
            "model's provider",
            "Done: erased 2",
        ] {
            assert!(shown.contains(says), "{says}: {shown}");
        }
        if !uploads {
            // Only whether erases are on at all
            let calls = f.agora.calls.lock().unwrap().clone();
            assert_eq!(calls.len(), 1, "{calls:?}");
            assert!(calls[0].ends_with("/api/state/head"), "{calls:?}");
        }
        // The agent's next start: intact, and told once
        let (seat, found) = f.starts(6, false).await;
        assert_eq!((found.unfinished, found.unopenable), (None, None));
        let told = seat.join("\n");
        for says in ["erased versions 2 (head ", WHY, "If you object", "2 copies"] {
            assert!(told.contains(says), "{says}: {told}");
        }
        told::shown(&f.dir, &told).unwrap();
        assert!(
            !f.starts(6, false)
                .await
                .0
                .join("\n")
                .contains("erased versions")
        );
        // And it saves again
        save(&f.root, f.id, state(7, false)).await;
        f.starts(7, false).await;
    }
}

/// Cut anywhere, the command goes on with the same act, asking for nothing but
/// the words.
#[tokio::test]
async fn an_erase_cut_anywhere_goes_on_with_the_same_act() {
    for uploads in [true, false] {
        for cut in CUTS {
            let f = Fleet::new(uploads).await;
            crash::at(cut);
            let e = f.erase(&["2", "3"], KEY).await.unwrap_err();
            assert!(format!("{e:#}").contains(cut), "{cut}: {e:#}");
            f.no_words_written(cut);
            let begun = f.seal().is_erasing().await.unwrap();
            assert_eq!(
                begun,
                ["erase:prepared", "erase:files"].contains(cut),
                "{cut}"
            );
            if begun {
                // Another erase, or going back, waits
                let e = format!("{:#}", f.erase(&["5"], KEY).await.unwrap_err());
                assert!(
                    e.contains("isn't among those of the erase under way"),
                    "{e}"
                );
                let e = f.restore("4").await.err().unwrap().to_string();
                assert!(e.contains("isn't finished"), "{e}");
            }
            let again: &[&str] = if *cut == "erase:pending" {
                &["2", "3"]
            } else {
                &[]
            };
            let report = match *cut {
                // Nothing is under way any more, but the words were not looked
                // for: a new command says so
                "erase:settled" => {
                    f.erase(&[], KEY).await.unwrap_err();
                    f.erased().await;
                    continue;
                }
                _ => f.erase(again, KEY).await.unwrap(),
            };
            assert!(report.done, "{cut}: {report:?}");
            f.erased().await;
            assert_eq!(told::load(&f.dir).unwrap().len(), 1, "{cut}: told once");
            f.starts(6, false).await;
        }
    }
}

/// The runner's next start instead: what Agora took stands, the rest is as it
/// was before, plain copies too, and the agent runs and saves.
#[tokio::test]
async fn a_start_settles_an_erase_cut_anywhere() {
    for uploads in [true, false] {
        for (n, cut) in CUTS.iter().enumerate() {
            let f = Fleet::new(uploads).await;
            let before = f.files();
            crash::at(cut);
            f.erase(&["2", "3"], KEY).await.unwrap_err();
            let settled = f.at_start().await;
            let done = n >= BEFORE || (!uploads && n > 0);
            let nothing = *cut == "erase:settled";
            assert!(
                matches!(settled, AtStart::Nothing) == nothing,
                "{cut}: {settled:?}"
            );
            match done {
                true => {
                    f.erased().await;
                    let (seat, found) = f.starts(6, false).await;
                    assert!(seat.join("\n").contains("erased versions 2"), "{cut}");
                    assert_eq!((found.unfinished, found.unopenable), (None, None));
                }
                false => {
                    let after: Vec<_> = f.files();
                    let paths = |files: &[(PathBuf, Vec<u8>)]| -> Vec<_> {
                        files.iter().map(|(p, _)| p.clone()).collect()
                    };
                    assert_eq!(paths(&after), paths(&before), "{cut}");
                    assert!(told::load(&f.dir).unwrap().is_empty());
                }
            }
            assert!(matches!(f.at_start().await, AtStart::Nothing), "{cut}");
            save(&f.root, f.id, state(7, false)).await;
            assert!(f.seal().seal_failed().await.unwrap().is_none(), "{cut}");
            f.starts(7, false).await;
        }
    }
}

/// Any one answer of Agora's lost, or none from then on: the command says so
/// and goes on when it is run again, or the start settles it. Until one of
/// them could, the agent has no session.
#[tokio::test]
async fn an_answer_lost_anywhere_is_made_up_for() {
    let calls = {
        let f = Fleet::new(true).await;
        let before = f.agora.calls.lock().unwrap().len();
        f.erase(&["2", "3"], KEY).await.unwrap();
        let after = f.agora.calls.lock().unwrap().len();
        before..after
    };
    assert!(calls.len() > 8, "{calls:?}");
    // The client waits between its tries, so all at once, each in a thread
    std::thread::scope(|threads| {
        for lost in calls {
            for (gone, start) in [(false, false), (true, false), (true, true)] {
                threads.spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(one_answer_lost(lost, gone, start))
                });
            }
        }
    });
}

/// `gone`: nothing is answered after it either. `start`: the runner's start
/// settles it, not the command.
async fn one_answer_lost(lost: usize, gone: bool, start: bool) {
    let f = Fleet::new(true).await;
    let before = f.files();
    *f.agora.lose.lock().unwrap() = Some((lost, gone));
    let done = f.erase(&["2", "3"], KEY).await;
    let erasing = f.seal().is_erasing().await.unwrap();
    if gone && erasing {
        let AtStart::Unfinished(why) = f.at_start().await else {
            panic!("{lost}: a session would lose what it saves")
        };
        assert!(!why.contains(WHY), "{why}");
    }
    *f.agora.lose.lock().unwrap() = None;
    match done {
        Ok(report) if report.done => {}
        // Only what is asked last was lost
        Ok(report) => assert!(!report.left.is_empty() && !erasing),
        Err(_) if !erasing => {
            assert_eq!(f.files(), before, "{lost}: nothing was begun");
            assert!(f.erase(&["2", "3"], KEY).await.unwrap().done);
        }
        Err(_) if start => {
            assert!(matches!(f.at_start().await, AtStart::Settled(_)), "{lost}");
            let line = f.line().await;
            assert_eq!(*f.agora.chain.lock().unwrap(), line, "{lost}");
            f.starts(6, false).await;
            // Whatever Agora took, the rest can go now
            let left: Vec<&str> = [("2", 2), ("3", 3)]
                .into_iter()
                .filter(|(_, n)| !Versions::of(&line).is_erased(&line[*n].entry_hash()))
                .map(|(v, _)| v)
                .collect();
            if !left.is_empty() {
                assert!(f.erase(&left, KEY).await.unwrap().done, "{lost}");
            }
            f.no_name();
            return;
        }
        Err(_) => assert!(f.erase(&[], KEY).await.unwrap().done, "{lost}"),
    }
    f.erased().await;
}

/// A machine put back from a backup of before the erase: the start takes over
/// what only Agora has, and the erased content goes here again.
#[tokio::test]
async fn a_start_takes_over_an_erase_only_agora_has() {
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2", "3"], KEY).await.unwrap();
    for (path, _) in f.files() {
        std::fs::remove_file(path).unwrap();
    }
    for (path, bytes) in &backup {
        std::fs::write(path, bytes).unwrap();
    }
    assert!(
        matches!(f.at_start().await, AtStart::Nothing),
        "nothing says so yet"
    );
    let settled = f.at_start_with(true).await;
    assert!(matches!(settled, AtStart::Settled(_)), "{settled:?}");
    let line = f.line().await;
    assert_eq!(*f.agora.chain.lock().unwrap(), line);
    for sha in Versions::of(&line).erased_blobs() {
        assert!(!f.seal().dir().join("blobs").join(sha.to_hex()).exists());
    }
    f.starts(6, false).await;
}

/// Whatever Agora says no to, or doesn't answer: nothing is written.
#[tokio::test]
async fn nothing_is_written_without_agoras_yes() {
    let f = Fleet::unlisted(true).await;
    let before = f.files();
    let refused = async |key: u8, says: &str| {
        let e = format!("{:#}", f.erase(&["2", "3"], key).await.unwrap_err());
        assert!(e.contains(says), "{e}");
        assert!(!holds(e.as_bytes()));
        assert_eq!(f.files(), before, "{says}");
    };
    *f.agora.says_off.lock().unwrap() = true;
    refused(KEY, "AGORA_STATE_ERASURES").await;
    let e = format!("{:#}", f.restore("4").await.err().unwrap());
    assert!(e.contains("AGORA_STATE_ERASURES"), "{e}");
    assert_eq!(f.files(), before);
    // Switched off in between
    *f.agora.says_off.lock().unwrap() = false;
    *f.agora.off.lock().unwrap() = true;
    refused(KEY, "AGORA_STATE_ERASURES").await;
    *f.agora.off.lock().unwrap() = false;
    refused(OTHER_KEY, "isn't one of the agent's operator's in effect").await;
    *f.agora.too_new.lock().unwrap() = true;
    refused(KEY, "only after 2027-01-04 05:06 UTC").await;
}

/// A key revoked after Agora's yes: Agora takes no more, what it didn't take
/// is as it was, and it can be erased again with another key.
#[tokio::test]
async fn an_erase_refused_after_all_leaves_no_trace_of_the_rest() {
    let f = Fleet::unlisted(true).await;
    let line = f.line().await;
    crash::at("erase:files");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    *f.agora.keys.lock().unwrap() = vec![public(OTHER_KEY)];
    let report = f.erase(&[], KEY).await.unwrap();
    assert!(!report.done && !report.closed);
    let left = report.left.join("\n");
    for says in [
        "not erased, and as it was",
        "isn't one of the agent's operator's",
    ] {
        assert!(left.contains(says), "{says}: {left}");
    }
    assert_eq!(f.line().await, line);
    assert!(told::load(&f.dir).unwrap().is_empty());
    assert_eq!(
        f.files().iter().filter(|(_, b)| holds(b)).count(),
        2,
        "both copies"
    );
    f.starts(6, false).await;
    assert!(f.erase(&["2", "3"], OTHER_KEY).await.unwrap().done);
    f.erased().await;
}

/// Agora takes one tombstone and not the next: the copies of the version that
/// went are gone, those of the other are back, and so is a file that has the
/// words and is of neither. The agent is told of the one.
#[tokio::test]
async fn an_erase_taken_in_part_is_said_as_that() {
    let f = Fleet::new(true).await;
    let notice = f.dir.join("sealed/notice.shown.20260101T000000Z.json");
    std::fs::write(&notice, format!("{{\"diff\": \"+ {NAME}\"}}")).unwrap();
    *f.agora.takes.lock().unwrap() = Some(1);
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.done && !report.closed);
    let line = f.line().await;
    let versions = Versions::of(&line);
    let gone = [2, 3].map(|n| versions.is_erased(&line[n].entry_hash()));
    assert_eq!(gone.iter().filter(|g| **g).count(), 1);
    let (erased, stays) = if gone[0] { (2, 3) } else { (3, 2) };
    let left = report.left.join("\n");
    assert!(
        left.contains(&format!(
            "not erased, and as it was, here and on Agora: {stays} ("
        )),
        "{left}"
    );
    assert_eq!(
        f.files().iter().filter(|(_, b)| holds(b)).count(),
        2,
        "one copy of the state, and the notice"
    );
    assert!(notice.exists());
    let (seat, _) = f.starts(6, false).await;
    let seat = seat.join("\n");
    assert!(
        seat.contains(&format!("erased version {erased} (head ")),
        "{seat}"
    );
    *f.agora.takes.lock().unwrap() = None;
    let rest = stays.to_string();
    assert!(f.erase(&[rest.as_str()], KEY).await.unwrap().done);
    f.no_name();
}

/// An Agora that answers, and only to refuse the agent: what was begun is given
/// up at the first start, said once, and the agent saves. What became of it is
/// known, and done here, once Agora answers again; until then no copy goes and
/// none is put back, and no other command begins.
#[tokio::test]
async fn an_agora_that_refuses_the_agent_locks_nobody_out() {
    for taken in [false, true] {
        let f = Fleet::new(true).await;
        if taken {
            // It has the whole erase, and its last answer didn't arrive
            let calls = {
                let f = Fleet::new(true).await;
                f.erase(&["2", "3"], KEY).await.unwrap();
                let calls = f.agora.calls.lock().unwrap();
                calls.iter().rposition(|c| c.starts_with("POST ")).unwrap()
            };
            *f.agora.lose.lock().unwrap() = Some((calls, true));
        } else {
            crash::at("erase:files");
        }
        f.erase(&["2", "3"], KEY).await.unwrap_err();
        *f.agora.lose.lock().unwrap() = None;
        *f.agora.denies.lock().unwrap() = true;
        assert!(f.seal().is_erasing().await.unwrap());
        let AtStart::Dropped(why) = f.at_start().await else {
            panic!("not given up")
        };
        for says in ["The erase of versions 2 (head ", "3 (head ", "isn't known"] {
            assert!(why.contains(says), "{says}: {why}");
        }
        assert!(!why.contains(WHY) && !holds(why.as_bytes()), "{why}");
        assert!(!f.seal().is_erasing().await.unwrap());
        let copies = || {
            let files = f.files();
            let copies = files
                .iter()
                .filter(|(p, _)| p.extension().is_some_and(|x| x == "copy"));
            copies.count()
        };
        assert_eq!(copies(), 2, "they wait");
        assert!(matches!(f.at_start().await, AtStart::Nothing), "said once");
        let e = format!("{:#}", f.erase(&["2", "3"], KEY).await.unwrap_err());
        assert!(e.contains("what became of it has to be known first"), "{e}");
        assert_eq!(copies(), 2);
        *f.agora.denies.lock().unwrap() = false;
        assert!(matches!(f.at_start().await, AtStart::Settled(_)));
        assert_eq!(copies(), 0);
        assert_eq!(told::load(&f.dir).unwrap().len(), usize::from(taken));
        if !taken {
            assert_eq!(f.files().iter().filter(|(_, b)| holds(b)).count(), 2);
            assert!(f.erase(&["2", "3"], KEY).await.unwrap().done);
        }
        f.erased().await;
        f.starts(6, false).await;
    }
}

/// Uploads stopped while an erase waits: the start asks Agora all the same,
/// sends nothing, and settles it by what Agora has.
#[tokio::test]
async fn an_erase_of_an_agent_stopped_since_is_settled() {
    let posts = {
        let f = Fleet::new(true).await;
        f.erase(&["2", "3"], KEY).await.unwrap();
        let calls = f.agora.calls.lock().unwrap();
        calls.iter().rposition(|c| c.starts_with("POST ")).unwrap()
    };
    for taken in [false, true] {
        let f = Fleet::new(true).await;
        match taken {
            true => *f.agora.lose.lock().unwrap() = Some((posts, true)),
            false => crash::at("erase:files"),
        }
        f.erase(&["2", "3"], KEY).await.unwrap_err();
        *f.agora.lose.lock().unwrap() = None;
        crate::sealed::stop::stop(&f.state_dir(), &f.keys, f.id, "It asked")
            .await
            .unwrap();
        let there = f.agora.chain.lock().unwrap().len();
        let before = f.agora.calls.lock().unwrap().len();
        let settled = f.at_start().await;
        assert!(
            matches!(settled, AtStart::Settled(_)),
            "{taken}: {settled:?}"
        );
        assert_eq!(f.agora.chain.lock().unwrap().len(), there);
        let calls = f.agora.calls.lock().unwrap()[before..].to_vec();
        assert!(!calls.is_empty());
        assert!(calls.iter().all(|c| c.starts_with("GET ")), "{calls:?}");
        assert!(!f.seal().is_erasing().await.unwrap());
        assert_eq!(told::load(&f.dir).unwrap().len(), usize::from(taken));
        let line = f.line().await;
        let versions = Versions::of(&line);
        for n in [2, 3] {
            assert_eq!(versions.is_erased(&line[n].entry_hash()), taken);
        }
        save(&f.root, f.id, state(7, false)).await;
        assert!(f.seal().seal_failed().await.unwrap().is_none());
    }
}

/// A record that doesn't verify, beside an erase another machine made: what is
/// here of it stays, the operator is told which record, once, the command says
/// so too, and the next erase that goes on without it takes the rest along.
#[tokio::test]
async fn a_record_that_holds_up_the_removal_is_told_once() {
    let f = Fleet::new(true).await;
    let backup = f.files();
    f.erase(&["2"], KEY).await.unwrap();
    for (path, _) in f.files() {
        std::fs::remove_file(path).unwrap();
    }
    for (path, bytes) in &backup {
        std::fs::write(path, bytes).unwrap();
    }
    let line = f.line().await;
    let sent = std::fs::read_dir(f.dir.join("sealed/sent")).unwrap();
    let last = sent.map(|f| f.unwrap().path()).max().unwrap();
    let mut item: serde_json::Value =
        serde_json::from_slice(&std::fs::read(last).unwrap()).unwrap();
    item["entry"]["entry"]["seq"] = json!(9);
    item["entry"]["entry"]["prev_hash"] = json!(line[5].entry_hash());
    let bad: SignedStateEntry = serde_json::from_value(item["entry"].clone())
        .unwrap_or_else(|_| panic!("{:?}", item["entry"].as_object().unwrap().keys()));
    std::fs::write(
        f.dir.join("sealed/outbox/00000000000000000099-x.displaced"),
        serde_json::to_vec(&item).unwrap(),
    )
    .unwrap();
    let erased_here = |line: &[SignedStateEntry]| {
        let blobs = Versions::of(line).erased_blobs().into_iter();
        let blobs = blobs.filter(|b| f.dir.join("sealed/blobs").join(b.to_hex()).exists());
        blobs.count()
    };
    let sent = crate::alerts::testing::Recorder::default();
    let alerter = crate::alerts::testing::recording(&f.root, &sent);
    for start in 0..2 {
        assert!(f.start_check(&alerter).await, "it runs");
        assert!(erased_here(&f.line().await) > 0, "{start}");
    }
    alerter.flush(std::time::Duration::from_secs(5)).await;
    let mails: Vec<String> = sent
        .sent()
        .iter()
        .map(|m| m.replace("=\r\n", "").replace("=\n", ""))
        .collect();
    let head = bad.entry_hash().to_hex();
    let named = mails.iter().filter(|m| m.contains(&head)).count();
    assert_eq!(named, 1, "{mails:#?}");
    assert!(
        !mails.iter().any(|m| m.contains("cut short")),
        "not in the summary too: {mails:#?}"
    );
    let e = format!("{:#}", f.erase(&["3"], KEY).await.unwrap_err());
    assert!(e.contains("don't verify"), "{e}");
    let report = f.erase_with(&["3"], KEY, &[&head[..12]]).await.unwrap();
    assert_eq!(erased_here(&f.line().await), 0, "{report:?}");
}

/// What an erase needs and this machine lacks (a runner before this one swept
/// it): the start finds that, and fetches it.
#[tokio::test]
async fn a_start_fetches_what_an_erase_needs() {
    let f = Fleet::new(true).await;
    f.erase(&["2", "3"], KEY).await.unwrap();
    let line = f.line().await;
    let marks = line
        .iter()
        .filter(|e| crate::sealed::acts::is_mark(e.entry.kind));
    let blobs: Vec<_> = marks
        .map(|e| {
            f.dir
                .join("sealed/blobs")
                .join(e.entry.blob.as_ref().unwrap().sha256.to_hex())
        })
        .filter(|b| b.exists())
        .collect();
    assert!(blobs.len() >= 2, "{blobs:?}");
    for b in &blobs {
        std::fs::remove_file(b).unwrap();
    }
    let (_, found) = f.starts(6, false).await;
    let u = found.unfinished.unwrap();
    assert_eq!((u.owed, u.left, u.unread), (0, 0, false));
    assert!(u.to_fetch > 0 && u.to_fetch <= blobs.len(), "{u:?}");
    let settled = f.at_start_with(true).await;
    assert!(matches!(settled, AtStart::Settled(_)), "{settled:?}");
    let (_, found) = f.starts(6, false).await;
    assert_eq!((found.unfinished, found.unopenable), (None, None));
    let k = f.keys.seal_keys(f.id).unwrap();
    for e in line
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted)
    {
        f.seal().open_tombstone(&k, &e.entry).await.unwrap();
    }
}

/// A state that is in no version would be lost: neither command begins, and it
/// says what to do.
#[tokio::test]
async fn a_state_never_saved_comes_first() {
    use agora_agentkit::reactor::FsStorage;
    let f = Fleet::new(true).await;
    let mut store = FsStorage::new(f.state_dir());
    store.save_sealed_raw(f.id, state(7, false)).await.unwrap();
    let refused = async |says: &str| {
        for e in [
            f.restore("5").await.err().unwrap(),
            f.erase(&["2"], KEY).await.unwrap_err(),
        ] {
            let e = format!("{e:#}");
            assert!(e.contains(says) && e.contains("Nothing was changed"), "{e}");
        }
    };
    refused("Start the runner first").await;
    let now = agora_agentkit::state::storage::plaintext_hash(&state(7, false));
    f.seal()
        .record_seal_failed(now, agora_agentkit::state::storage::SealFailureKind::Io)
        .await
        .unwrap();
    refused("Let the runner load the agent first").await;
    assert!(!f.seal().is_erasing().await.unwrap());
}

/// Agora that still serves what it said it erased is found out.
#[tokio::test]
async fn an_agora_that_keeps_the_content_is_not_done() {
    let f = Fleet::new(true).await;
    *f.agora.keeps.lock().unwrap() = true;
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.done && !report.closed);
    assert!(
        report
            .left
            .join("\n")
            .contains("Agora still serves 2 file(s)"),
        "{:?}",
        report.left
    );
}

/// What the agent has now can't go, nor what is the same; and the operator is
/// told what to do instead. Nothing changes until it is typed out.
#[tokio::test]
async fn what_cannot_go_is_said_before_anything_changes() {
    let nothing = async |f: &Fleet, versions: &[&str], says: &str| {
        let before = f.files();
        let e = format!("{:#}", f.erase(versions, KEY).await.unwrap_err());
        assert!(e.contains(says), "{says}: {e}");
        assert!(!holds(e.as_bytes()), "{e}");
        assert_eq!(f.files(), before, "{says}");
    };
    let f = Fleet::new(true).await;
    nothing(&f, &["6"], "which can't be erased").await;
    nothing(&f, &["6"], "memory-restore").await;
    nothing(&f, &["3", "3"], "named twice").await;
    nothing(&f, &["9"], "no version 9 here").await;
    let no = Fleet {
        hand: Typist::new(false),
        ..Fleet::new(true).await
    };
    nothing(&no, &["3"], "not confirmed").await;
    // The words are in the newest too
    let f = Fleet::with(false, |n| n == 3 || n == 6).await;
    nothing(&f, &["3"], "the words are in the state the agent has now").await;
    // Saved twice
    let f = Fleet::new(false).await;
    save(&f.root, f.id, state(3, true)).await;
    save(&f.root, f.id, state(8, false)).await;
    nothing(&f, &["3"], "same state as one you named").await;
    assert!(f.erase(&["2", "3", "7"], KEY).await.unwrap().done);
    f.no_name();
    // The state now, saved before too
    let f = Fleet::new(false).await;
    save(&f.root, f.id, state(4, false)).await;
    nothing(&f, &["4"], "is the same as version 7").await;
}

/// A version not named that has the words keeps them, and that isn't "done".
#[tokio::test]
async fn a_version_not_named_is_named_as_left() {
    let f = Fleet::new(true).await;
    let report = f.erase(&["3"], KEY).await.unwrap();
    assert!(!report.done && report.closed);
    assert!(report.left[0].contains("version 2 "), "{:?}", report.left);
    let shown = f.hand.shown.lock().unwrap().clone();
    assert!(shown.contains("NOT NAMED, SO THEY STAY"), "{shown}");
    assert!(!shown.contains("Done:"));
    // The rest later, as an erase of its own
    assert!(f.erase(&["2"], KEY).await.unwrap().done);
    f.no_name();
}

/// Records and copies that can't be read stop it, by name; the operator can
/// go on without them, and the report says so.
#[tokio::test]
async fn what_cannot_be_read_stops_it_until_the_operator_says() {
    let f = Fleet::new(false).await;
    let archive = f.dir.join("state.20260101T000000Z.json");
    std::fs::write(&archive, b"{ damaged").unwrap();
    let e = format!("{:#}", f.erase(&["2", "3"], KEY).await.unwrap_err());
    assert!(
        e.contains("state.20260101T000000Z.json") && e.contains("--go-on-without"),
        "{e}"
    );
    let report = f
        .erase_with(&["2", "3"], KEY, &["state.20260101T000000Z.json"])
        .await
        .unwrap();
    assert!(report.done, "{report:?}");
    assert!(
        report
            .besides
            .join("\n")
            .contains("went on without the file"),
        "{report:?}"
    );
    // A sealed record
    let f = Fleet::new(false).await;
    let bad = f.dir.join("sealed/outbox/00000000000000000099-x.displaced");
    std::fs::write(&bad, b"{ damaged").unwrap();
    let before = f.files();
    let e = format!("{:#}", f.erase(&["2", "3"], KEY).await.unwrap_err());
    assert!(e.contains("99-x.displaced"), "{e}");
    assert_eq!(f.files(), before);
    // One that reads, of no line that verifies
    let line = f.line().await;
    let mut item = f.seal().outbox().await.unwrap().pop().unwrap();
    item.entry.entry.seq += 1;
    item.entry.entry.prev_hash = Some(line[5].entry_hash());
    std::fs::write(&bad, serde_json::to_vec(&item).unwrap()).unwrap();
    let before = f.files();
    let e = format!("{:#}", f.erase(&["2", "3"], KEY).await.unwrap_err());
    assert!(e.contains("don't verify"), "{e}");
    assert_eq!(f.files(), before);
    let head = item.entry.entry_hash().to_hex();
    let report = f
        .erase_with(&["2", "3"], KEY, &[&head[..12]])
        .await
        .unwrap();
    assert!(report.done, "{report:?}");
    assert!(
        report.besides.join("\n").contains("went on without these"),
        "{report:?}"
    );
    // Its own list of what goes with the versions, damaged: written again from
    // what is prepared and what was moved
    let f = Fleet::new(false).await;
    crash::at("erase:files");
    f.erase(&["2", "3"], KEY).await.unwrap_err();
    let pending = f.dir.join("sealed/erase/pending.json");
    std::fs::write(&pending, "{\"at\": 5}").unwrap();
    assert!(f.erase(&[], KEY).await.unwrap().done);
    f.erased().await;
}

/// Two commands at once, a session, a directory that isn't an agent's, and an
/// agent that stopped uploading.
#[tokio::test]
async fn only_an_agent_that_is_free_and_known() {
    let f = Fleet::new(true).await;
    let state_dir = f.state_dir();
    let before = f.files();
    let held = crate::sealed::session::agent_lock(&state_dir, f.id).unwrap();
    for e in [
        f.erase(&["3"], KEY).await.unwrap_err(),
        f.restore("4").await.err().unwrap(),
        f.find(true).await.err().unwrap(),
    ] {
        assert!(e.to_string().contains("held by another process"), "{e}");
    }
    drop(held);
    let journal = f.dir.join("session_journal.jsonl");
    std::fs::write(&journal, b"{}\n").unwrap();
    let e = f.find(false).await.err().unwrap().to_string();
    assert!(e.contains("session in progress"), "{e}");
    std::fs::remove_file(&journal).unwrap();
    assert_eq!(f.files(), before);
    // Two that began at the same moment: one of them did it
    let (a, b) = tokio::join!(f.erase(&["2", "3"], KEY), f.erase(&["2", "3"], KEY));
    let done = [&a, &b]
        .iter()
        .filter(|r| r.as_ref().is_ok_and(|r| r.done))
        .count();
    assert_eq!(done, 1, "{a:?} {b:?}");
    f.erased().await;

    let f = Fleet::new(true).await;
    let chained = f.dir.join("sealed/chained");
    let bytes = std::fs::read(&chained).unwrap();
    std::fs::remove_file(&chained).unwrap();
    let e = f.erase(&["3"], KEY).await.unwrap_err().to_string();
    assert!(e.contains("isn't the directory of an agent"), "{e}");
    std::fs::write(&chained, bytes).unwrap();
    crate::sealed::stop::stop(&f.state_dir(), &f.keys, f.id, "It asked")
        .await
        .unwrap();
    let before = f.files();
    let e = f.erase(&["3"], KEY).await.unwrap_err().to_string();
    assert!(e.contains("Agora still holds part of its history"), "{e}");
    assert!(f.restore("4").await.is_err());
    assert_eq!(f.files(), before);
}

/// Beside a restore that is under way, an erase waits, and says what finishes
/// it; the last steps of one that is done, it does itself.
#[tokio::test]
async fn an_erase_waits_for_a_restore() {
    let f = Fleet::new(true).await;
    crash::at("bring-back:prepared");
    f.restore("5").await.err().unwrap();
    for versions in [&["2", "3"][..], &[]] {
        let e = format!("{:#}", f.erase(versions, KEY).await.unwrap_err());
        assert!(e.contains("`memory-restore` finishes it"), "{e}");
    }
    f.restore("5").await.unwrap();
    assert!(f.erase(&["2", "3"], KEY).await.unwrap().done);
    let f = Fleet::new(true).await;
    crash::at("bring-back:finished");
    f.restore("5").await.err().unwrap();
    assert!(f.erase(&["2", "3"], KEY).await.unwrap().done);
    let told = told::line(&told::load(&f.dir).unwrap()).unwrap();
    assert!(told.contains("brought back version 5"), "{told}");
}

/// The way out where the agent's own state has it: back to before, then every
/// version with it goes.
#[tokio::test]
async fn back_to_before_and_then_erased() {
    for uploads in [true, false] {
        let f = Fleet::with(uploads, |n| n >= 5).await;
        if uploads {
            f.send().await;
        }
        f.erase(&["5"], KEY).await.unwrap_err();
        f.restore("4").await.unwrap();
        assert!(f.erase(&["5", "6"], KEY).await.unwrap().done);
        f.no_name();
        let (seat, _) = f.starts(4, false).await;
        let seat = seat.join("\n");
        assert!(seat.contains("brought back version 4") && seat.contains("erased versions 5"));
    }
}

/// A version that only a line set aside has: found, erased there, and read as
/// that.
#[tokio::test]
async fn what_only_a_line_set_aside_has_goes_too() {
    use agora_agentkit::reactor::{FsStorage, Storage as _};
    use agora_agentkit::state::storage::Mirrored;
    let f = Fleet::with(false, |_| false).await;
    let enrolment = Arc::new(SealedEnrolment::new(f.state_dir(), f.root.join("secrets")));
    let mut store = Mirrored::new(FsStorage::new(f.state_dir()), (), enrolment);
    let base = store.load_raw(f.id).await.unwrap().base;
    let aside = store
        .save_raw(f.id, state(7, true), base.as_ref())
        .await
        .unwrap()
        .unwrap();
    store
        .save_raw(f.id, state(8, false), base.as_ref())
        .await
        .unwrap();
    let e = f.erase(&["7"], KEY).await.unwrap_err().to_string();
    assert!(e.contains("has a fork"), "{e}");
    crate::sealed::accept::keep_line(
        &f.state_dir(),
        &f.keys,
        &f.api,
        f.id,
        crate::sealed::accept::Keep::Head,
        "a note",
    )
    .await
    .unwrap();
    let e = f.erase(&["7"], KEY).await.unwrap_err().to_string();
    assert!(e.contains("names 2 versions"), "{e}");
    let head = aside.entry_hash.to_hex();
    crash::at("erase:files");
    f.erase(&[&head[..12]], KEY).await.unwrap_err();
    let report = f.erase(&[], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    f.no_name();
    let (_, found) = f.starts(8, false).await;
    assert_eq!((found.unfinished, found.unopenable), (None, None));
}

/// Old notices that quote it and the search index go with the versions, and a
/// rescued state whose name is typed; a notice not shown yet stays, and is named.
#[tokio::test]
async fn plain_files_with_the_words_go_too() {
    let mut f = Fleet::new(false).await;
    f.hand.deletes = vec![
        "unsaved.20260101T000000Z.json",
        "state.json.tmp.20260101T000000Z.aside",
    ];
    let quoted = format!("{{\"diff\": {{\"text\": \"+ met {NAME}\"}}}}");
    let envelope = json!({ "format": 1, "state": state(40, true) }).to_string();
    let gone = [
        ("sealed/notice.shown.20260101T000000Z.json", &quoted),
        ("sealed/notice.superseded.20260101T000000Z.json", &quoted),
        ("sealed/history_index.json", &quoted),
        ("unsaved.20260101T000000Z.json", &envelope),
        ("state.json.tmp.20260101T000000Z.aside", &envelope),
    ];
    for (name, text) in gone {
        std::fs::write(f.dir.join(name), text).unwrap();
    }
    std::fs::write(f.dir.join("other.txt"), "Erika  MUSTERMANN\n").unwrap();
    let report = f.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.closed && !report.done);
    assert_eq!(report.left, ["the words are still in other.txt"]);
    for (name, _) in gone {
        assert!(!f.dir.join(name).exists(), "{name}");
    }
    std::fs::remove_file(f.dir.join("other.txt")).unwrap();
    f.erased().await;
}

/// Not one that is erased.
#[tokio::test]
async fn an_erased_version_is_not_brought_back() {
    let f = Fleet::new(false).await;
    f.erase(&["2", "3"], KEY).await.unwrap();
    let e = format!("{:#}", f.restore("2").await.err().unwrap());
    assert!(e.contains("was erased"), "{e}");
}

/// The words, and what the versions say, are in no log line. In a process of
/// its own: tests that run beside it decide what is logged at all.
#[test]
fn no_log_line_of_an_erase_holds_the_words() {
    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "--ignored",
            "sealed::memory::tests::erasing::the_log_of_an_erase",
        ])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&done.stdout);
    assert!(done.status.success() && said.contains("1 passed"), "{said}");
}

#[tokio::test]
#[ignore = "run by no_log_line_of_an_erase_holds_the_words"]
async fn the_log_of_an_erase() {
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Log {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let log = Log::default();
    let to = log.clone();
    let _logs = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_writer(move || to.clone())
            .finish(),
    );
    let f = Fleet::new(true).await;
    f.find(true).await.unwrap();
    f.restore("5").await.unwrap();
    f.erase(&["9"], KEY).await.unwrap_err();
    f.erase(&["2", "3"], KEY).await.unwrap();
    let log = log.0.lock().unwrap().clone();
    let text = String::from_utf8_lossy(&log);
    assert!(text.contains("operator_memory_erase"), "{}", text.len());
    assert!(!holds(&log) && !text.contains(WHY) && !text.contains("made-up thread"));
}
