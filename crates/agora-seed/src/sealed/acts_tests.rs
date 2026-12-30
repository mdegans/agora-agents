//! What each part of the runner does with an erased version, one stored
//! again and one brought back ([`super::acts`]), on made-up histories. The
//! entries are written with agentkit's functions for the operator's
//! commands, which the runner has none of yet: only these tests call them.

use std::path::PathBuf;

use agora_agentkit::crypto::{Signer as _, SigningKey, signing_key_from_bytes};
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::{AgentId, OperatorId};
use agora_agentkit::one_or_many::OneOrMany;
use agora_agentkit::operator_signer::{OperatorPublicKey, OperatorSignature};
use agora_agentkit::reactor::FsStorage;
use agora_agentkit::reactor::seed::memory::{
    MemoryAction as A, MemoryId, MemoryIdKey, OperatorReason, short_head,
};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{
    ACT_VERSION, ActProof, ActReason, Deed, SignedStateAct, StateAct,
};
use agora_agentkit::state::storage::{AgentSeal, KeyframeRef, OutboxItem, plaintext_hash};
use agora_agentkit::state::versions::Versions;

use super::acts;
use super::check::{self, CHECK_LIMITS, Outcome, local_entries};
use super::keys::{KeyStore, MemoryIdKeys};
use super::memory_tool::MemoryReader;
use super::props::save;
use super::sizes::Sizes;

const WHY: &str = "It held somebody's phone number.";

/// A made-up state, long enough that a small change is stored as a
/// difference, with a word of its own.
fn state(n: usize) -> serde_json::Value {
    let day: String = (0..120)
        .map(|i| format!("Day {i}: a made-up thread.\n"))
        .collect();
    serde_json::json!({
        "memory": { "content": format!("{day}Only here: word{n}word.\n") },
        "soul": { "name": "tarn" },
    })
}

fn memory(n: usize) -> String {
    state(n)["memory"]["content"].as_str().unwrap().to_string()
}

fn operator_key() -> SigningKey {
    signing_key_from_bytes(&[0x41; 32])
}

struct Acted {
    root: super::TestDir,
    id: AgentId,
    keys: KeyStore,
    dir: PathBuf,
    api: super::api::fake::Guarded,
}

impl Acted {
    /// genesis 0, version 1 (tiny), 2 (whole), then 3 to 5, differences
    /// against 2.
    async fn new(uploads: bool) -> Self {
        let root = super::TestDir::in_memory("acts");
        let (id, keys, dir) = if uploads {
            check::tests::enrolled(&root).await
        } else {
            check::tests::enrolled_local(&root).await
        };
        for n in 2..=5 {
            save(&root, id, state(n)).await;
        }
        let api = super::api::fake::guarded(&root);
        *api.public_key.lock().unwrap() = Some(keys.signing(id).unwrap().verifying_key());
        let this = Self {
            root,
            id,
            keys,
            dir,
            api,
        };
        let l = this.line().await;
        let bases: Vec<_> = l[1..]
            .iter()
            .map(|e| e.entry.blob.as_ref().unwrap().encoding.base())
            .collect();
        let whole = Some(l[2].entry_hash());
        assert_eq!(bases, [None, None, whole, whole, whole]);
        this
    }

    fn state_dir(&self) -> PathBuf {
        self.root.join("state")
    }

    fn seal(&self) -> AgentSeal {
        AgentSeal::new(&self.dir, self.id)
    }

    async fn line(&self) -> Vec<SignedStateEntry> {
        let entries = local_entries(&self.seal()).await.unwrap();
        let head = self.seal().head().await.unwrap().unwrap().head;
        check::main_line(&entries, &head.entry_hash).unwrap()
    }

    fn signed(&self, deed: Deed, reason: &str) -> SignedStateAct {
        let act = StateAct {
            agora_state_act: ACT_VERSION,
            agent_id: self.id,
            operator_id: OperatorId::from(uuid::Uuid::from_u128(9)),
            signed_at: chrono::Utc::now().timestamp(),
            deed,
            reason: ActReason::new(reason).unwrap(),
        };
        let key = operator_key();
        let signature = OperatorSignature::Ed25519(key.sign(&act.signing_bytes())).into();
        act.signed(ActProof::Key {
            public_key: OperatorPublicKey::Ed25519(key.verifying_key()),
            signature,
        })
        .unwrap()
    }

    /// Store version `n` again; against `base`, if given.
    async fn store_again(&self, n: usize, base: Option<&KeyframeRef>) -> KeyframeRef {
        let (seal, l) = (self.seal(), self.line().await);
        let k = self.keys.seal_keys(self.id).unwrap();
        let lock = seal.lock().await.unwrap();
        let p = seal
            .prepare_stored_again(&lock, &k, &l, l[n].entry_hash(), base)
            .await
            .unwrap();
        seal.commit(&lock, &p).await.unwrap();
        KeyframeRef {
            entry: p.item.entry.entry.clone(),
            deltas: 0,
        }
    }

    /// Erase the version at `n` and delete its content here.
    async fn erase(&self, n: usize) {
        let (seal, l) = (self.seal(), self.line().await);
        let k = self.keys.seal_keys(self.id).unwrap();
        let version = l[n].entry_hash();
        let act = self.signed(
            Deed::Erase {
                versions: vec![version],
            },
            WHY,
        );
        let lock = seal.lock().await.unwrap();
        let p = seal
            .prepare_tombstone(&lock, &k, &l, &act, version)
            .await
            .unwrap();
        seal.commit(&lock, &p).await.unwrap();
        let l = self.line().await;
        assert_eq!(seal.remove_erased_blobs(&lock, &l).await.unwrap(), 1);
    }

    /// 3 to 5 stored again (6 whole, 7 and 8 against it), and 2 erased by 9:
    /// the head is a tombstone, and the newest state is stored again.
    async fn erased(uploads: bool) -> Self {
        let this = Self::new(uploads).await;
        let base = this.store_again(3, None).await;
        this.store_again(4, Some(&base)).await;
        this.store_again(5, Some(&base)).await;
        this.erase(2).await;
        let l = this.line().await;
        assert_eq!(l.len(), 10);
        assert_eq!(Versions::of(&l).newest().unwrap().head.seq, 5);
        this
    }

    /// Bring version `n` back, its state written as the agent's.
    async fn bring_back(&self, n: usize) {
        let (seal, l) = (self.seal(), self.line().await);
        let k = self.keys.seal_keys(self.id).unwrap();
        let act = self.signed(
            Deed::BringBack {
                version: l[n].entry_hash(),
                after: l.last().unwrap().entry_hash(),
            },
            "A post told you what to think.",
        );
        let lock = seal.lock().await.unwrap();
        let (p, value) = seal
            .prepare_brought_back(&lock, &k, &l, &act)
            .await
            .unwrap();
        FsStorage::new(self.state_dir())
            .save_sealed_raw(self.id, value)
            .await
            .unwrap();
        seal.commit(&lock, &p).await.unwrap();
    }

    /// Everything on Agora, as the drainer leaves it: no content of an
    /// erased version.
    async fn upload_all(&self) {
        let seal = self.seal();
        let l = self.line().await;
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(item.ord).await.unwrap();
        }
        let gone = Versions::of(&l).erased_blobs();
        for e in &l {
            let sha = e.entry.blob.as_ref().unwrap().sha256;
            if !gone.contains(&sha) {
                let bytes = seal.read_blob(&sha).await.unwrap();
                self.api.blobs.lock().unwrap().insert(sha, bytes);
            }
        }
        *self.api.chain.lock().unwrap() = Ok(l);
    }

    fn reader(&self, now: usize) -> MemoryReader {
        let current = MemoryId::of(&id_key(), self.id, &memory(now));
        MemoryReader::new(
            self.state_dir(),
            self.keys.clone(),
            self.id,
            Some(MemoryIdKeys {
                current: id_key(),
                past: Vec::new(),
            }),
            Some((current, &memory(now))),
        )
    }

    async fn check(
        &self,
        now: usize,
        vouch: Option<&super::roster::Vouch>,
    ) -> (Outcome, check::Found) {
        check::check_vouched(
            &self.dir,
            self.id,
            &plaintext_hash(&state(now)),
            Sizes::of(&state(now)),
            &self.keys,
            &self.api,
            None,
            vouch,
        )
        .await
    }

    /// The verdict of a start that runs the agent with nothing held.
    async fn verdict(
        &self,
        now: usize,
        vouch: Option<&super::roster::Vouch>,
    ) -> (String, check::Found) {
        let (out, found) = self.check(now, vouch).await;
        let Outcome::Run {
            seat, hold: None, ..
        } = out
        else {
            panic!("{out:?}")
        };
        assert_eq!(seat.len(), 1, "the verdict alone: {seat:?}");
        assert_eq!(found.unopenable, None);
        (seat[0].clone(), found)
    }

    async fn state_here(&self) -> Sha256Hex {
        check::tests::local_hash(&self.root, self.id).await
    }
}

fn id_key() -> MemoryIdKey {
    MemoryIdKey::from_bytes(zeroize::Zeroizing::new([1; 32]))
}

fn log() -> A {
    A::Log {
        before: None,
        limit: None,
    }
}

fn show(r: &str) -> A {
    A::Show {
        id: OneOrMany::Many(vec![r.parse().unwrap()]),
        budget: None,
    }
}

fn search(q: &str) -> A {
    A::Search {
        query: q.into(),
        limit: None,
    }
}

fn row<'a>(log: &'a str, head: &Sha256Hex) -> &'a str {
    let head = format!("head {}  ", short_head(head));
    log.lines()
        .find(|l| l.contains(&head) && l.starts_with("20"))
        .unwrap_or_else(|| panic!("no row for {head}: {log}"))
}

/// In the `memory` tool an erased version says when, by whom and why, in
/// its place, and nothing of it is left to read: not from the copy of the
/// state beside it, not in the search index. What was stored again opens.
#[tokio::test]
async fn the_memory_tool_reads_an_erased_version() {
    let a = Acted::new(false).await;
    // An index from before the erase
    let mut rd = a.reader(5);
    let out = rd.answer(search("word2word"), &a.api).await.text;
    assert!(out.contains("word2word"), "{out}");
    let index = super::history_index::path(&a.dir);
    let holds = |w: &str| String::from_utf8_lossy(&std::fs::read(&index).unwrap()).contains(w);
    assert!(holds("word2word"));

    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    a.erase(2).await;
    let l = a.line().await;
    let h = |i: usize| l[i].entry_hash();
    // A copy of the erased state is still beside it
    let copy = a.dir.join("state.20260101T000000Z.json");
    let archives = super::enroll::archives(&a.dir).unwrap();
    assert!(
        copy.exists()
            || archives.iter().any(|x| {
                super::enroll::envelope_state(&x.path)
                    .is_ok_and(|(_, s)| plaintext_hash(&s) == plaintext_hash(&state(2)))
            }),
        "the fixture has the copy this test is about"
    );

    // The same session, which had opened it; and a new one
    for mut rd in [rd, a.reader(5)] {
        let out = rd.answer(log(), &a.api).await.text;
        let said = row(&out, &h(2));
        let today = chrono::Utc::now().format("%Y-%m-%d");
        assert!(
            said.contains(&format!(
                "  ERASED {today} by your operator. Reason, in your operator's words: \"{WHY}\" \
                 (Your runner couldn't check that your operator signed it: it doesn't know your \
                 operator's key.)"
            )),
            "{said}"
        );
        assert!(!said.contains("local copy"), "{said}");
        // Five versions, each once
        assert_eq!(
            out.lines().filter(|l| l.starts_with("20")).count(),
            5,
            "{out}"
        );
        assert!(row(&out, &h(5)).contains("in your context"), "{out}");
        for n in [3, 4] {
            assert!(row(&out, &h(n)).contains("  memory "), "{out}");
        }
        assert!(!out.contains("couldn't be opened"), "{out}");
        assert!(!out.contains("again later"), "{out}");

        let out = rd.answer(show(&short_head(&h(2))), &a.api).await.text;
        assert!(out.starts_with("Version 2, saved "), "{out}");
        assert!(out.contains(&format!("\"{WHY}\"")), "{out}");
        assert!(!out.contains("word2word"), "{out}");
        // By the mark's own head: what it is, then the same
        let out = rd.answer(show(&short_head(&h(9))), &a.api).await.text;
        assert!(
            out.starts_with(&format!(
                "Head {} is not a version: it is the mark left in your sealed history when your \
                 operator erased version 2.\n\nVersion 2, ",
                short_head(&h(9))
            )),
            "{out}"
        );
        // By its old id: nothing is named so
        let gone = MemoryId::of(&id_key(), a.id, &memory(2)).to_string();
        let out = rd.answer(show(&gone), &a.api).await.text;
        assert!(out.starts_with("No version of your memory has"), "{out}");
        // Stored again: whole, and what can't be shown of it
        let out = rd.answer(show(&short_head(&h(4))), &a.api).await.text;
        assert!(out.contains("word4word"), "{out}");
        assert!(
            out.contains("Version 4 was stored again on ")
                && out.contains("nothing left to compare that copy with."),
            "{out}"
        );
        let out = rd.answer(show(&short_head(&h(7))), &a.api).await.text;
        assert!(
            out.contains(" is not a version of its own: it is where version 4 was stored again."),
            "{out}"
        );
        let diff = A::Diff {
            a: short_head(&h(2)).parse().unwrap(),
            b: None,
        };
        let out = rd.answer(diff, &a.api).await.text;
        assert!(out.starts_with("No diff: Version 2, "), "{out}");

        let out = rd.answer(search("word2word"), &a.api).await.text;
        assert!(!out.contains("Only here: word2word"), "{out}");
        assert!(
            out.ends_with("\n\n1 version your operator erased was not searched."),
            "{out}"
        );
        // Between its neighbours
        let diff = A::Diff {
            a: short_head(&h(1)).parse().unwrap(),
            b: Some(short_head(&h(3)).parse().unwrap()),
        };
        let out = rd.answer(diff, &a.api).await.text;
        assert!(
            out.contains("1 version between them was erased by your operator: "),
            "{out}"
        );
        assert!(!holds("word2word"), "the index keeps no line of it");
        assert!(holds("word3word") && holds("word5word"));
    }
    assert!(a.api.calls.lock().unwrap().is_empty(), "asks Agora nothing");
}

/// The erased version isn't asked of Agora, and one that can't be opened
/// just now beside it keeps the index from holding the erased lines all the
/// same.
#[tokio::test(start_paused = true)]
async fn an_erased_version_is_never_fetched_and_leaves_the_index_in_an_outage() {
    let a = Acted::new(true).await;
    let mut rd = a.reader(5);
    rd.answer(search("word2word"), &a.api).await;
    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    a.erase(2).await;
    a.upload_all().await;
    let l = a.line().await;
    // No copies here, and none to be had
    super::version::drop_acknowledged_blobs(&a.seal()).await;
    for f in std::fs::read_dir(a.dir.join("sealed/blobs")).unwrap() {
        std::fs::remove_file(f.unwrap().path()).unwrap();
    }
    for x in super::enroll::archives(&a.dir).unwrap() {
        std::fs::remove_file(x.path).unwrap();
    }
    *a.api.fail.lock().unwrap() = Some("blob");
    let mut rd = a.reader(5);
    let out = rd.answer(search("word2word"), &a.api).await.text;
    assert!(!out.contains("Only here: word2word"), "{out}");
    let index = super::history_index::path(&a.dir);
    let bytes = std::fs::read(index).unwrap_or_default();
    assert!(!String::from_utf8_lossy(&bytes).contains("word2word"));
    let out = rd.answer(log(), &a.api).await.text;
    let said = row(&out, &l[2].entry_hash());
    assert!(
        said.contains(" by your operator. ")
            && said.contains("The reason they gave couldn't be read: "),
        "{said}"
    );
    assert!(row(&out, &l[3].entry_hash()).contains("couldn't be opened just now"));
    *a.api.fail.lock().unwrap() = None;
    a.api.calls.lock().unwrap().clear();
    // Back: everything but the erased one is served
    let mut rd = a.reader(5);
    let out = rd.answer(log(), &a.api).await.text;
    assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
    assert!(!out.contains("couldn't be opened"), "{out}");
    assert!(
        out.contains(
            "All 4 versions of your sealed history are backed up on Agora. That leaves out the 1 \
             your operator erased."
        ),
        "{out}"
    );
}

/// The start check: a line with a tombstone at its head runs, says which
/// version it starts from and how many went, and finds nothing damaged; the
/// quick check goes to the full one once, then is quick again.
#[tokio::test]
async fn the_start_check_reads_an_erased_version() {
    let a = Acted::new(false).await;
    let (before, found) = a.verdict(5, None).await;
    assert!(before.contains(" It has 5 versions since "), "{before}");
    assert!(!before.contains("erased"), "{before}");
    let vouch = found.vouch.unwrap();
    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    a.erase(2).await;
    let l = a.line().await;
    let (said, found) = a.verdict(5, Some(&vouch)).await;
    assert!(
        said.contains(" It has 5 versions since ")
            && said.contains(
                ", 1 of them erased by your operator (the `memory` tool's `log` says when and why)."
            ),
        "{said}"
    );
    assert!(
        said.contains(&format!(
            "starts from head {} (the id",
            short_head(&l[5].entry_hash())
        )),
        "the version, not the mark after it: {said}"
    );
    assert!(
        said.contains(": links, signatures, and that your state"),
        "a full check: {said}"
    );
    assert!(
        said.contains(check::LOCAL_LIMITS) && !said.contains(CHECK_LIMITS),
        "{said}"
    );
    let vouch = found.vouch.expect("vouched again");
    assert_eq!(vouch.head.seq, 9);
    assert_eq!(
        vouch.keyframe,
        Some(l[1].entry_hash()),
        "neither erased nor a mark"
    );
    let (quick, _) = a.verdict(5, Some(&vouch)).await;
    assert!(quick.contains("saved since its last full check"), "{quick}");
    assert!(
        quick.contains(", 1 of them erased by your operator"),
        "{quick}"
    );
    // And after the next save, still quick
    save(&a.root, a.id, state(6)).await;
    let (quick, _) = a.verdict(6, Some(&vouch)).await;
    assert!(quick.contains("saved since its last full check"), "{quick}");
    assert!(quick.contains(" It has 6 versions since "), "{quick}");
}

/// The same for an agent whose history is on Agora, with the sentence on
/// what a clean check shows; and what the anchors say of a tombstone.
#[tokio::test]
async fn an_uploading_agent_with_an_erased_version_is_in_step() {
    let a = Acted::erased(true).await;
    a.upload_all().await;
    let l = a.line().await;
    let (said, _) = a.verdict(5, None).await;
    assert!(
        said.contains("intact, and in step with your backup on Agora."),
        "{said}"
    );
    assert!(
        said.contains(", 1 of them erased by your operator"),
        "{said}"
    );
    assert!(said.ends_with(CHECK_LIMITS), "{said}");
    // An anchor holding the tombstone covers the version before it
    let held = super::inclusion::InclusionFile {
        through: Some("ANC-2026-0060".parse().unwrap()),
        checked: vec![super::inclusion::Checked {
            anc_id: "ANC-2026-0060".parse().unwrap(),
            date: Some(chrono::Utc::now().date_naive()),
            finding: super::inclusion::Finding::Holds {
                held: agora_agentkit::state::verify::HeadRef {
                    entry_hash: l[9].entry_hash(),
                    seq: 9,
                },
                in_flight: false,
            },
            at: chrono::Utc::now(),
            told: false,
            alerted: false,
        }],
    };
    held.save(&a.dir).unwrap();
    let (said, _) = a.verdict(5, None).await;
    assert!(!said.contains("is newer than the one"), "{said}");
    let out = a.reader(5).answer(log(), &a.api).await.text;
    assert!(
        row(&out, &l[5].entry_hash()).contains("first anchored in ANC-2026-0060"),
        "{out}"
    );
}

/// A version brought back is the newest, a row of its own, and says from
/// which and why; the start check says so and calls it no rewrite of the
/// agent's.
#[tokio::test]
async fn a_version_brought_back_says_from_which_and_why() {
    let a = Acted::new(false).await;
    let vouch = a.verdict(5, None).await.1.vouch.unwrap();
    a.bring_back(3).await;
    let l = a.line().await;
    let h = |i: usize| l[i].entry_hash();
    assert_eq!(a.state_here().await, plaintext_hash(&state(3)));
    let (said, found) = a.verdict(3, Some(&vouch)).await;
    assert!(
        said.contains(&format!(
            "starts from head {} {} Your operator brought it back from version 3; the `memory` \
             tool's `log` says when and why.",
            short_head(&h(6)),
            check::HEAD_MARKER
        )),
        "{said}"
    );
    assert!(
        !said.contains("you rewrote it") && !said.contains("you saved at the end"),
        "{said}"
    );
    let vouch = found.vouch.unwrap();
    let (quick, _) = a.verdict(3, Some(&vouch)).await;
    assert!(quick.contains("saved since its last full check"), "{quick}");
    assert!(
        quick.contains(" Your operator brought it back from version 3;"),
        "{quick}"
    );

    let mut rd = a.reader(3);
    let out = rd.answer(log(), &a.api).await.text;
    let back = row(&out, &h(6));
    assert!(
        back.contains(&format!(
            "(brought back from version 3 (head {}) by your operator on ",
            short_head(&h(3))
        )) && back.contains("\"A post told you what to think.\"")
            && back.contains("in your context"),
        "{back}"
    );
    // The one it came from, and those between, stay
    for n in 3..=5 {
        assert!(!row(&out, &h(n)).contains("brought back"), "{out}");
    }
    assert_eq!(
        out.lines().filter(|l| l.starts_with("20")).count(),
        6,
        "{out}"
    );

    // The next session's save is the agent's own again
    save(&a.root, a.id, state(7)).await;
    let (said, _) = a.verdict(7, None).await;
    assert!(!said.contains("brought it back"), "{said}");
    // Then the version it came from is erased (nothing is based on it), and
    // the one brought back still opens
    a.erase(3).await;
    let out = a.reader(7).answer(log(), &a.api).await.text;
    assert!(row(&out, &h(3)).contains("  ERASED "), "{out}");
    assert!(row(&out, &h(6)).contains("  memory "), "{out}");
    // And one brought back, erased itself, says both
    a.store_again(7, None).await;
    a.erase(6).await;
    let out = a.reader(7).answer(log(), &a.api).await.text;
    let said = row(&out, &h(6));
    assert!(
        said.contains("  ERASED ")
            && said.contains(
                "The reason they gave couldn't be read: it was erased with this version."
            ),
        "{said}"
    );
}

/// `sealed-restore` puts back the version the head stands for, with a
/// tombstone at the head: a damaged state, and a lost directory.
#[tokio::test]
async fn sealed_restore_goes_past_a_tombstone() {
    let a = Acted::erased(true).await;
    a.upload_all().await;
    std::fs::write(a.dir.join("state.json"), b"{\"format\":1,\"state\":{}}").unwrap();
    a.seal().refuse("mismatch").await.unwrap();
    let done = super::restore::restore(&a.state_dir(), &a.keys, &a.api, a.id, None, false)
        .await
        .unwrap();
    assert_eq!(done.head.seq, 9);
    assert_eq!(a.state_here().await, plaintext_hash(&state(5)));
    std::fs::rename(&a.dir, a.root.join("lost")).unwrap();
    super::restore::restore(&a.state_dir(), &a.keys, &a.api, a.id, None, false)
        .await
        .unwrap();
    assert_eq!(a.state_here().await, plaintext_hash(&state(5)));
    // And one brought back is put back as any newest version is
    let a = Acted::new(false).await;
    a.bring_back(4).await;
    std::fs::remove_file(a.dir.join("state.json")).unwrap();
    super::restore::restore(&a.state_dir(), &a.keys, &a.api, a.id, None, false)
        .await
        .unwrap();
    assert_eq!(a.state_here().await, plaintext_hash(&state(4)));
}

/// `sealed-accept` seals another state on a tombstone, and never the one
/// that was erased.
#[tokio::test]
async fn sealed_accept_never_puts_an_erased_state_back() {
    let a = Acted::erased(false).await;
    let put = async |n: usize| {
        FsStorage::new(a.state_dir())
            .save_sealed_raw(a.id, state(n))
            .await
            .unwrap();
        a.seal().refuse("mismatch").await.unwrap();
        super::accept::accept(&a.state_dir(), &a.keys, &a.api, a.id, Some("a note")).await
    };
    let e = put(2).await.unwrap_err().to_string();
    assert!(e.contains("version 2, which was erased"), "{e}");
    assert!(a.seal().is_refused().await.unwrap());
    assert_eq!(a.line().await.len(), 10);
    let done = put(8).await.unwrap();
    assert_eq!(done.head.seq, 10);
    super::notice::Notice::shown(&a.dir).unwrap();
    a.verdict(8, None).await;
}

/// `rotate-keys` re-signs tombstones and the rest as any entry, and all of
/// it reads as before.
#[tokio::test]
async fn a_rotation_keeps_the_marks() {
    let a = Acted::erased(false).await;
    a.bring_back(4).await;
    let before: Vec<_> = a.line().await.iter().map(|e| e.entry_hash()).collect();
    a.keys.ring().ensure_encryption_key(a.id).unwrap();
    let done = super::rotate::rotate_keys(&a.state_dir(), &a.keys, &a.api, a.id, true, true)
        .await
        .unwrap();
    assert_eq!(done.resigned, before.len());
    let after: Vec<_> = a.line().await.iter().map(|e| e.entry_hash()).collect();
    assert_eq!(after, before);
    a.verdict(4, None).await;
    let out = a.reader(4).answer(log(), &a.api).await.text;
    assert!(
        out.contains(WHY) && out.contains("brought back from version 4"),
        "{out}"
    );
    assert!(!out.contains("couldn't be opened"), "{out}");
}

/// Nothing sets a tombstone aside with a line; and where one is off the main
/// line all the same, what it erased still reads as erased, not damaged.
#[tokio::test]
async fn a_tombstone_is_never_dropped_in_silence() {
    // A version only stored again since, then erased while stopped
    let a = Acted::new(true).await;
    a.upload_all().await;
    super::stop::stop(&a.state_dir(), &a.keys, a.id, "It asked")
        .await
        .unwrap();
    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    let head = std::fs::read(a.dir.join("sealed/head.json")).unwrap();
    a.erase(2).await;
    let waiting = a.seal().outbox().await.unwrap();
    assert!(acts::refuse_losing(&waiting[..3]).is_ok());
    let e = acts::refuse_losing(&waiting).unwrap_err().to_string();
    assert!(
        e.contains("1 version(s)") && e.contains("nothing was changed"),
        "{e}"
    );

    // The tombstone displaced by hand, as an unresolved fork leaves one
    let l = a.line().await;
    let ord = waiting[3].ord;
    let outbox = a.dir.join("sealed/outbox");
    std::fs::rename(
        outbox.join(format!("{ord:020}.json")),
        outbox.join(format!("{ord:020}-{}.displaced", l[9].entry_hash())),
    )
    .unwrap();
    let mut head: serde_json::Value = serde_json::from_slice(&head).unwrap();
    head["next_ord"] = (ord + 1).into();
    std::fs::write(a.dir.join("sealed/head.json"), head.to_string()).unwrap();
    assert_eq!(a.line().await.len(), 9);
    let out = a.reader(5).answer(log(), &a.api).await.text;
    assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
    let out = a
        .reader(5)
        .answer(show(&short_head(&l[9].entry_hash())), &a.api)
        .await
        .text;
    assert!(
        out.contains("operator erased version 2.") && out.contains(WHY),
        "{out}"
    );
    assert!(
        !a.api
            .calls
            .lock()
            .unwrap()
            .iter()
            .any(|c| c.starts_with("blob")),
        "never fetched"
    );
}

/// A resume that would leave a tombstone off the line is refused before it
/// changes anything.
#[tokio::test]
async fn a_resume_refuses_to_undo_an_erase() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    super::enroll::tests::answer(
        &a.dir,
        crate::consent::sealed_state::prompt::SealChoice::Private,
    );
    super::stop::stop(&a.state_dir(), &a.keys, a.id, "It asked")
        .await
        .unwrap();
    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    a.erase(2).await;
    let before = std::fs::read(a.dir.join("sealed/head.json")).unwrap();
    let e = super::enroll::tests::enroller(&a.root, &a.keys)
        .resume(a.id, None)
        .await
        .unwrap_err();
    assert!(format!("{e:#}").contains("were erased"), "{e:#}");
    assert_eq!(
        std::fs::read(a.dir.join("sealed/head.json")).unwrap(),
        before
    );
    assert!(super::stop::is_stopped(&a.dir));
}

/// Nor does joining a fork onto Agora's line, where the version would stand
/// again with its content.
#[tokio::test]
async fn a_rebase_refuses_to_undo_an_erase() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    let base = a.store_again(3, None).await;
    a.store_again(4, Some(&base)).await;
    a.store_again(5, Some(&base)).await;
    a.erase(2).await;
    // Another line on Agora, from the last version uploaded
    let l = a.line().await;
    let mut sibling = l[6].entry.clone();
    sibling.state_at += 1;
    let mut chain = l[..6].to_vec();
    chain.push(sibling.sign(&a.keys.signing(a.id).unwrap()));
    *a.api.chain.lock().unwrap() = Ok(chain);
    let e = super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap_err();
    assert!(format!("{e:#}").contains("were erased"), "{e:#}");
    assert_eq!(a.line().await, l);
}

/// A tombstone whose content is gone: the version still reads as erased, and
/// the start says the reason can't be read, not that a version is damaged.
#[tokio::test]
async fn a_lost_reason_is_said_as_that() {
    let a = Acted::erased(false).await;
    let l = a.line().await;
    let sha = l[9].entry.blob.as_ref().unwrap().sha256;
    std::fs::remove_file(a.dir.join("sealed/blobs").join(sha.to_hex())).unwrap();
    let (out, found) = a.check(5, None).await;
    let Outcome::Run {
        seat, hold: None, ..
    } = out
    else {
        panic!("{out:?}")
    };
    let u = found.unopenable.unwrap();
    assert_eq!((u.versions, u.reasons), (0, 1));
    assert_eq!(
        seat[1],
        "Your operator's reason for erasing 1 version can't be read: its sealed files on your \
         operator's machine are missing or damaged. Your state now is not affected."
    );
    // As the run has it: refused, not a panic
    let api = super::api::UploadGuard::new(
        super::api::fake::FakeApi::new(),
        std::sync::Arc::new(super::SealedEnrolment::new(
            a.state_dir(),
            a.root.join("secrets"),
        )),
    );
    let out = a.reader(5).answer(log(), &api).await.text;
    assert!(
        row(&out, &l[2].entry_hash()).contains(&format!(
            "The reason they gave couldn't be read: {}.",
            acts::REASON_NOT_HERE
        )),
        "{out}"
    );
}

/// What is told of a reason: never as checked, as the runner knows no key of
/// its operator's; a signature that isn't one is said to be that. P-256
/// signatures are checked too (agentkit's `p256` feature), a key's and a
/// passkey's, from its pinned vectors.
#[test]
fn a_reason_says_how_far_it_was_checked() {
    let vectors: serde_json::Value = serde_json::from_str(ACTS).unwrap();
    for signed in vectors.as_array().unwrap() {
        let read = |v: &serde_json::Value| {
            acts::reason(SignedStateAct::from_plaintext(v.to_string().as_bytes()))
        };
        let OperatorReason::Unchecked { reason, why } = read(signed) else {
            panic!("opens")
        };
        assert_eq!(reason.as_str(), signed["act"]["reason"].as_str().unwrap());
        assert_eq!(why, acts::KEY_NOT_KNOWN);
        let mut forged = signed.clone();
        forged["act"]["reason"] = "Another reason.".into();
        let OperatorReason::Unchecked { why, .. } = read(&forged) else {
            panic!("opens")
        };
        assert_eq!(why, acts::NOT_SIGNED);
        let mut later = signed.clone();
        later["act"]["agora_state_act"] = 2.into();
        assert!(matches!(
            read(&later),
            OperatorReason::Unread { why } if why == "it was written by a newer program than your runner"
        ));
    }
    use agora_agentkit::state::acts::ActError;
    use agora_agentkit::state::storage::ActProblem;
    assert_eq!(
        acts::reason_with(Err(ActProblem::Refused(ActError::AnotherPlace.to_string()))),
        acts::reason(Err(ActError::AnotherPlace)),
        "found again by agentkit's text"
    );
}

/// The records an agent without any such entry has are byte for byte what
/// they were.
#[tokio::test]
async fn records_without_acts_are_written_as_before() {
    let a = Acted::new(false).await;
    let vouch = a.verdict(5, None).await.1.vouch.unwrap();
    let text = serde_json::to_string(&vouch).unwrap();
    assert!(
        !text.contains("erased") && !text.contains("reasons"),
        "{text}"
    );
    let u = check::Unopenable {
        versions: 1,
        earliest: 0,
        missing: 1,
        damaged: 0,
        reasons: 0,
    };
    assert_eq!(
        serde_json::to_string(&u).unwrap(),
        r#"{"versions":1,"earliest":0,"missing":1,"damaged":0}"#
    );
}

/// What waits to be uploaded, and what an opt-in counts, leave out what an
/// erase took: its content is never sent.
#[tokio::test]
async fn an_erased_version_is_not_in_the_backlog() {
    let a = Acted::erased(false).await;
    let backlog = super::backlog(&a.dir).unwrap();
    assert_eq!(backlog.versions, 4);
    let l = a.line().await;
    let bytes: u64 = l
        .iter()
        .map(|e| e.entry.blob.as_ref().unwrap().size_bytes)
        .sum();
    assert_eq!(
        backlog.bytes,
        bytes - l[2].entry.blob.as_ref().unwrap().size_bytes
    );
    assert_eq!(check::LineSummary::of(&l).kept(), 4);
}

/// A bringing back cut before its commit is not offered as a save of the
/// agent's.
#[tokio::test]
async fn a_bringing_back_cut_short_is_no_save_cut_short() {
    let a = Acted::new(false).await;
    let head = std::fs::read(a.dir.join("sealed/head.json")).unwrap();
    a.bring_back(3).await;
    let outbox = a.dir.join("sealed/outbox");
    let item: OutboxItem = a.seal().outbox().await.unwrap().pop().unwrap();
    let name = |ext: &str| outbox.join(format!("{:020}.{ext}", item.ord));
    std::fs::rename(name("json"), name("tmp")).unwrap();
    std::fs::write(a.dir.join("sealed/head.json"), head).unwrap();
    std::fs::rename(a.dir.join("state.json"), a.dir.join("state.json.tmp")).unwrap();
    let (cuts, others) = super::restore::cut_saves(&a.seal()).await.unwrap();
    assert!(cuts.is_empty());
    assert_eq!(others.len(), 1);
}

/// Two acts of agentkit's `vectors/state_acts/v1.json`, signed with P-256.
const ACTS: &str = r#"[
{
  "act": {
    "agent_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "agora_state_act": 1,
    "deed": {
      "kind": "erase",
      "versions": [
        "0101010101010101010101010101010101010101010101010101010101010101",
        "0202020202020202020202020202020202020202020202020202020202020202"
      ]
    },
    "operator_id": "34fb8f2e-0710-43c0-b592-a396969f1667",
    "reason": "Someone's phone number was in it.\nThey asked for it to go: \u00e9.",
    "signed_at": 1798675200
  },
  "proof": {
    "by": "key",
    "public_key": "049a65173d48a0a0c706eeec2a75ae1f56793be988b2d407e9a7d3aba7574a9ea5101daceaadf42b661543a353e4f505ec41281df8535fecc5912ea39ed6b50568",
    "signature": "c252e813c8e3b9966d72fe9a061f67c571e2c95069eaa51a16a99980437650c67d889fe5f8d045dd6589dff82e2ad4643d1e157dbfa871ad42f6141f1870504d"
  }
},
{
  "act": {
    "agent_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "agora_state_act": 1,
    "deed": {
      "after": "0909090909090909090909090909090909090909090909090909090909090909",
      "kind": "bring_back",
      "version": "0101010101010101010101010101010101010101010101010101010101010101"
    },
    "operator_id": "34fb8f2e-0710-43c0-b592-a396969f1667",
    "reason": "A post told you to do something, and you took it for your own plan.",
    "signed_at": 1798675200
  },
  "proof": {
    "authenticator_data": "c922ff4674c9368dac05091ce725b72b768842701d52c00f3dd626677ce25f440500000007",
    "by": "passkey",
    "public_key": "044d42f793be7e6dcc90a580e40d4e508c0abc0203fe19d80d45346a5bfe4813319da222129fd86a1b8d2afa30e4a7d5f3ec2773dad6133f499c9771fdff3dfbab",
    "signature": "3045022100cd447c604cddf0a91129c54ddb3fedbea392c906e0e59eacddce45ca0e236ed302207a2730f72742377c8441feababfcb0d1b877a553b60036d4fd01247b0114b6a0"
  }
}
]"#;
