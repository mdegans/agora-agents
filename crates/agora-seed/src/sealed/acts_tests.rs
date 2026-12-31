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
    ACT_VERSION, ActProof, ActReason, Deed, PasskeySite, SealedStateAct, SignedStateAct, StateAct,
};
use agora_agentkit::state::storage::{
    AgentSeal, Erase, EraseApi, EraseError, Erased, OutboxItem, SetAside, plaintext_hash,
};
use agora_agentkit::state::versions::Versions;

use super::acts;
use super::api::SealedApi as _;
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

fn site() -> PasskeySite {
    PasskeySite::of(&"https://subliminal.technology".parse().unwrap()).unwrap()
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
        let this = Self::begun(uploads).await;
        this.saves(2..=5).await;
        let l = this.line().await;
        let bases: Vec<_> = l[1..]
            .iter()
            .map(|e| e.entry.blob.as_ref().unwrap().encoding.base())
            .collect();
        let whole = Some(l[2].entry_hash());
        assert_eq!(bases, [None, None, whole, whole, whole]);
        this
    }

    async fn saves(&self, versions: std::ops::RangeInclusive<usize>) {
        for n in versions {
            save(&self.root, self.id, state(n)).await;
        }
    }

    /// genesis 0 and version 1.
    async fn begun(uploads: bool) -> Self {
        let root = super::TestDir::in_memory("acts");
        let (id, keys, dir) = if uploads {
            check::tests::enrolled(&root).await
        } else {
            check::tests::enrolled_local(&root).await
        };
        let api = super::api::fake::guarded(&root);
        *api.public_key.lock().unwrap() = Some(keys.signing(id).unwrap().verifying_key());
        Self {
            root,
            id,
            keys,
            dir,
            api,
        }
    }

    /// `head.json` names `entry`, as before what came after it.
    fn head_back_to(&self, entry: &SignedStateEntry) {
        let path = self.dir.join("sealed/head.json");
        let mut head: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        head["head"] = serde_json::json!({
            "entry_hash": entry.entry_hash(), "seq": entry.entry.seq,
        });
        std::fs::write(path, head.to_string()).unwrap();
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

    fn signed(&self, deed: Deed, reason: &str) -> SealedStateAct {
        let (reason, salt) = (ActReason::new(reason).unwrap(), [7; 32].into());
        let act = StateAct {
            agora_state_act: ACT_VERSION,
            agent_id: self.id,
            operator_id: OperatorId::from(uuid::Uuid::from_u128(9)),
            signed_at: chrono::Utc::now().timestamp(),
            deed,
            reason_sha256: reason.hash(&salt),
        };
        let key = operator_key();
        let signature = OperatorSignature::Ed25519(key.sign(&act.signing_bytes())).into();
        let proof = ActProof::Key {
            public_key: OperatorPublicKey::Ed25519(key.verifying_key()),
            signature,
        };
        SealedStateAct::new(SignedStateAct { act, proof }, reason, salt).unwrap()
    }

    async fn aside(&self, line: &[SignedStateEntry]) -> SetAside {
        let trusted = self.keys.trusted(self.id).unwrap().unwrap();
        self.seal().set_aside(line, &trusted).await.unwrap()
    }

    /// Erase the version at `n` as the command does: those read through it
    /// are stored again first.
    async fn erase(&self, n: usize) -> Erased {
        if super::uploads(&self.dir, &self.keys, self.id) {
            self.upload_all().await;
        }
        let version = self.line().await[n].entry_hash();
        self.erase_named(version, true).await.unwrap()
    }

    async fn erase_named(&self, version: Sha256Hex, go_on: bool) -> Result<Erased, EraseError> {
        let deed = Deed::Erase {
            versions: vec![version],
        };
        let act = self.signed(deed, WHY);
        let (seal, k) = (self.seal(), self.keys.seal_keys(self.id).unwrap());
        let trusted = self.keys.trusted(self.id).unwrap().unwrap();
        let signing = self.keys.signing(self.id).unwrap();
        let agora = super::uploads(&self.dir, &self.keys, self.id)
            .then(|| self.api.erases(self.id, &signing).unwrap());
        let agora = agora.as_ref().map(|a| &**a as &dyn EraseApi);
        let ready = seal.erase_ready(agora, &trusted).await?;
        {
            let lock = seal.lock().await.unwrap();
            seal.prepare_erase(&lock, &k, &ready, &[], Erase::By(&act), &site())
                .await?;
        }
        if !go_on {
            return Ok(Erased::default());
        }
        let local = &mut FsStorage::new(self.state_dir());
        seal.finish_erase(
            &k,
            agora,
            &trusted,
            acts::Signers::new(Some(site()), None).operator(),
            local,
            true,
        )
        .await
    }

    /// 3 to 5 stored again (6 whole, 7 and 8 against it), and 2 erased by 9:
    /// the head is a tombstone, and the newest state is stored again.
    async fn erased(uploads: bool) -> Self {
        let this = Self::new(uploads).await;
        if uploads {
            this.upload_all().await;
        }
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
        let trusted = self.keys.trusted(self.id).unwrap().unwrap();
        let ready = seal.erase_ready(None, &trusted).await.unwrap();
        {
            let lock = seal.lock().await.unwrap();
            let local = &FsStorage::new(self.state_dir());
            seal.prepare_brought_back(&lock, &k, &ready, &act, &site(), local)
                .await
                .unwrap();
        }
        let local = &mut FsStorage::new(self.state_dir());
        seal.finish_erase(
            &k,
            None,
            &trusted,
            acts::Signers::new(Some(site()), None).operator(),
            local,
            true,
        )
        .await
        .unwrap();
    }

    /// Everything on Agora, as the drainer leaves it: no content of an
    /// erased version.
    async fn upload_all(&self) {
        let seal = self.seal();
        let l = self.line().await;
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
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

    /// Only the first `n` entries sent: what Agora has. Its content is here
    /// still, but for what was erased.
    async fn send_first(&self, n: usize) {
        let seal = self.seal();
        for item in &seal.outbox().await.unwrap()[..n] {
            let sha = item.entry.entry.blob.as_ref().unwrap().sha256;
            let bytes = seal.read_blob(&sha).await.unwrap_or_default();
            self.api.blobs.lock().unwrap().insert(sha, bytes);
            seal.mark_sent(item).await.unwrap();
        }
        *self.api.chain.lock().unwrap() = Ok(self.line().await[..n].to_vec());
    }

    /// [`Self::upload_all`] of an agent whose line runs through `server`,
    /// what Agora holds.
    async fn upload_all_onto(&self, server: &[SignedStateEntry]) {
        let seal = self.seal();
        let mut chain = server.to_vec();
        for item in seal.outbox().await.unwrap() {
            let sha = item.entry.entry.blob.as_ref().unwrap().sha256;
            let bytes = seal.read_blob(&sha).await.unwrap();
            self.api.blobs.lock().unwrap().insert(sha, bytes);
            seal.mark_sent(&item).await.unwrap();
            chain.push(item.entry);
        }
        *self.api.chain.lock().unwrap() = Ok(chain);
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
    for (session, mut rd) in [rd, a.reader(5)].into_iter().enumerate() {
        let out = rd.answer(log(), &a.api).await.text;
        let said = row(&out, &h(2));
        let today = chrono::Utc::now().format("%Y-%m-%d");
        assert!(
            said.contains(&format!(
                "  ERASED {today}. The record says by your operator, but that couldn't be \
                 checked: your runner doesn't know your operator's key. Reason given: \"{WHY}\""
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
                "Head {} is not a version: it is the mark left in your sealed history when \
                 version 2 was erased.\n\nVersion 2, ",
                short_head(&h(9))
            )),
            "{out}"
        );
        // By its old id: nothing is named so
        let gone = MemoryId::of(&id_key(), a.id, &memory(2)).to_string();
        let out = rd.answer(show(&gone), &a.api).await.text;
        assert!(out.starts_with("No version of your memory has"), "{out}");
        // Stored again: whole, and what can't be shown of it (the first
        // session read it from its own place, before the erase)
        let out = rd.answer(show(&short_head(&h(4))), &a.api).await.text;
        assert!(out.contains("word4word"), "{out}");
        assert!(
            session == 0 || out.contains("Read from entry 7, where it was stored again before something it depended on was erased."),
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
            out.ends_with("\n\n1 erased version was not searched."),
            "{out}"
        );
        // Between its neighbours
        let diff = A::Diff {
            a: short_head(&h(1)).parse().unwrap(),
            b: Some(short_head(&h(3)).parse().unwrap()),
        };
        let out = rd.answer(diff, &a.api).await.text;
        assert!(out.contains("1 version between them was erased: "), "{out}");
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
        said.contains("  ERASED ") && said.contains("the reason couldn't be read: "),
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
             erased."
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
    a.erase(2).await;
    let l = a.line().await;
    let (said, found) = a.verdict(5, Some(&vouch)).await;
    assert!(
        said.contains(" It has 5 versions since ")
            && said.contains(", 1 of them erased (the `memory` tool's `log` says when and why)."),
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
    assert!(quick.contains(", 1 of them erased"), "{quick}");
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
    assert!(said.contains(", 1 of them erased"), "{said}");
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
            marks: Vec::new(),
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
            "starts from head {} {} It was brought back from version 3; the `memory` \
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
        quick.contains(" It was brought back from version 3;"),
        "{quick}"
    );

    let mut rd = a.reader(3);
    let out = rd.answer(log(), &a.api).await.text;
    let back = row(&out, &h(6));
    assert!(
        back.contains(&format!(
            "(Version 3 (head {}) was brought back as this one on ",
            short_head(&h(3))
        )) && back.contains("\"A post told you what to think.\"")
            && back.contains("in your context"),
        "{back}"
    );
    // The one it came from, and those between, stay
    for n in 3..=5 {
        assert!(
            !row(&out, &h(n)).contains("was brought back as this one"),
            "{out}"
        );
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
    a.erase(6).await;
    let out = a.reader(7).answer(log(), &a.api).await.text;
    let said = row(&out, &h(6));
    assert!(
        said.contains("  ERASED ")
            && said.contains("the reason couldn't be read: it was erased with this version."),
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
        out.contains(WHY) && out.contains("Version 4 (head "),
        "{out}"
    );
    assert!(!out.contains("couldn't be opened"), "{out}");
}

/// Nothing sets a tombstone aside with a line; and where one is off the main
/// line all the same, what it erased still reads as erased, not damaged.
#[tokio::test]
async fn a_tombstone_is_never_dropped_in_silence() {
    let a = Acted::new(false).await;
    a.erase(2).await;
    let waiting = a.seal().outbox().await.unwrap();
    // The tombstone displaced by hand, as an unresolved fork leaves one
    let l = a.line().await;
    let ord = waiting[9].ord;
    let outbox = a.dir.join("sealed/outbox");
    std::fs::rename(
        outbox.join(format!("{ord:020}.json")),
        outbox.join(format!("{ord:020}-{}.displaced", l[9].entry_hash())),
    )
    .unwrap();
    a.head_back_to(&l[8]);
    assert_eq!(a.line().await.len(), 9);
    let out = a.reader(5).answer(log(), &a.api).await.text;
    assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
    let out = a
        .reader(5)
        .answer(show(&short_head(&l[9].entry_hash())), &a.api)
        .await
        .text;
    assert!(
        out.contains("version 2 was erased.") && out.contains(WHY),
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

fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in std::fs::read_dir(from).unwrap() {
        let f = f.unwrap();
        let to = to.join(f.file_name());
        match f.file_type().unwrap().is_dir() {
            true => copy_tree(&f.path(), &to),
            false => drop(std::fs::copy(f.path(), to).unwrap()),
        }
    }
}

/// Another line on Agora from the head on, from another machine, of a version
/// that stands on its own. Everything of `a`'s is on Agora before.
async fn fork_on_agora(a: &Acted) {
    let there = super::TestDir::in_memory("acts-there");
    copy_tree(&a.root, &there);
    let tiny = serde_json::json!({ "memory": { "content": "Elsewhere." }, "soul": {} });
    save(&there, a.id, tiny).await;
    let other = AgentSeal::new(&there.join("state").join(a.id.to_string()), a.id);
    let entry = other.outbox().await.unwrap().remove(0).entry;
    let sha = entry.entry.blob.as_ref().unwrap().sha256;
    let bytes = other.read_blob(&sha).await.unwrap();
    a.api.blobs.lock().unwrap().insert(sha, bytes);
    let mut chain = a.line().await;
    chain.push(entry);
    *a.api.chain.lock().unwrap() = Ok(chain);
}

/// Agora's `chain` goes on from another machine: an entry signed by the
/// agent's key after its last, its content of no matter.
async fn fork_after(a: &Acted, mut chain: Vec<SignedStateEntry>) {
    let last = chain.last().unwrap();
    let mut entry = last.entry.clone();
    entry.seq += 1;
    entry.prev_hash = Some(last.entry_hash());
    entry.created_at += 1;
    entry.blob.as_mut().unwrap().sha256 = Sha256Hex::from([0xaa; 32]);
    entry.blob.as_mut().unwrap().encoding = agora_agentkit::state::BlobEncoding::Keyframe;
    chain.push(entry.sign(&a.keys.signing(a.id).unwrap()));
    *a.api.chain.lock().unwrap() = Ok(chain);
}

/// Run what a message tells the operator to: all between backticks.
fn follow(message: &str) {
    let command = message.split('`').nth(1).unwrap();
    let done = std::process::Command::new("sh")
        .args(["-ec", command])
        .status()
        .unwrap();
    assert!(done.success(), "{command}");
}

/// What an operator's rebase or resume left: the state sealed on Agora's
/// line, version 2 erased on it again, everything that isn't erased open.
async fn erased_again(a: &Acted, onto: usize) {
    let l = a.line().await;
    let versions = Versions::of(&l);
    assert_eq!(versions.newest().unwrap().head.seq, onto as u64 + 1);
    assert!(versions.is_erased(&l[2].entry_hash()), "{}", l.len());
    assert!(a.seal().owed_tombstones(&l).await.unwrap().is_empty());
    let out = a.reader(5).answer(log(), &a.api).await.text;
    assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
    assert!(!out.contains("couldn't be opened"), "{out}");
    let (_, found) = a.check(5, None).await;
    assert_eq!((found.unopenable, found.unfinished), (None, None));
}

/// An agent whose history was kept here, with a version erased, then uploaded
/// in part and stopped: the resume goes on from what Agora has, sends the
/// state, and has the tombstone taken after it.
#[tokio::test]
async fn a_resume_writes_the_tombstone_again() {
    let a = Acted::new(false).await;
    a.erase(2).await;
    a.bring_back(5).await;
    super::uploading::set(&a.dir, &a.keys, a.id, super::uploading::UploadingBy::OptIn).unwrap();
    let l = a.line().await;
    a.send_first(6).await;
    super::enroll::tests::answer(
        &a.dir,
        crate::consent::sealed_state::prompt::SealChoice::Private,
    );
    super::stop::stop(&a.state_dir(), &a.keys, a.id, "It asked")
        .await
        .unwrap();
    super::enroll::tests::enroller(&a.root, &a.keys)
        .resume(a.id, None, &a.api)
        .await
        .unwrap();
    erased_again(&a, 5).await;
    let on_agora = a.api.chain.lock().unwrap().clone().unwrap();
    assert_eq!(on_agora, a.line().await, "Agora took it all");
    let sha = l[2].entry.blob.as_ref().unwrap().sha256;
    assert!(!a.api.blobs.lock().unwrap().contains_key(&sha));
    // One version was set aside, the one brought back; the marks aren't
    let said = super::notice::Notice::load(&a.dir).unwrap().unwrap();
    let said = said.line().unwrap();
    assert!(
        said.contains(" The version not backed up before the stop"),
        "{said}"
    );
    assert!(said.ends_with(acts::BACK_SET_ASIDE), "{said}");
}

/// Agora's database put back from before an erase: resolving that seals the
/// state on Agora's line, sends it, and has the tombstone taken again. Cut
/// anywhere in between, the version reads as erased, the start tells the
/// operator, and the same command does the rest.
#[tokio::test]
async fn a_rebase_writes_the_tombstone_again_and_a_cut_one_is_finished() {
    for cut in [None, Some("owed:sent"), Some("owed:prepared")] {
        let (a, chain) = elsewhere_against_the_erased(true).await;
        let rebase =
            async || super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note").await;
        if let Some(point) = cut {
            super::crash::at(point);
            let e = format!("{:#}", rebase().await.unwrap_err());
            assert!(e.contains("the rebase is done"), "{e}");
            super::notice::Notice::shown(&a.dir).unwrap();
            let out = a.reader(5).answer(log(), &a.api).await.text;
            assert!(row(&out, &chain[2].entry_hash()).contains(WHY), "{out}");
            if point == "owed:sent" {
                let u = a.check(5, None).await.1.unfinished.unwrap();
                assert_eq!((u.owed, u.left), (1, 0));
                let alert = check::unfinished_summary(&[(a.id, "tarn".into(), u)]).unwrap();
                assert!(
                    format!("{alert:?}").contains("1 tombstone(s) to write again"),
                    "{alert:?}"
                );
            } else {
                // The start lets go of what Agora hasn't seen
                let state_dir = a.state_dir();
                let start = super::memory::erase::at_start(
                    &state_dir,
                    &a.keys,
                    &a.api,
                    a.id,
                    false,
                    false,
                    &mut Vec::new(),
                )
                .await;
                assert!(matches!(start, super::memory::erase::AtStart::Settled(_)));
            }
        }
        rebase().await.unwrap();
        assert!(!erased_blob_here(&a, &chain), "{cut:?}");
        let head = a.seal().head().await.unwrap().unwrap();
        let l = super::version::verified_line(&a.seal(), &a.keys, &a.api, a.id, &head)
            .await
            .unwrap();
        assert!(Versions::of(&l).is_erased(&l[2].entry_hash()), "{cut:?}");
        assert_eq!(a.api.chain.lock().unwrap().clone().unwrap(), l, "{cut:?}");
        let out = a.reader(5).answer(log(), &a.api).await.text;
        assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
        assert!(!out.contains("couldn't be opened"), "{cut:?}: {out}");
        // The other machine's, which hung on the erased one, still opens
        let theirs = short_head(&chain[6].entry_hash());
        let out = a.reader(5).answer(show(&theirs), &a.api).await.text;
        assert!(out.contains("word9word"), "{cut:?}: {out}");
        let (_, found) = a.check(5, None).await;
        assert_eq!(found.unfinished, None, "{cut:?}");
    }
}

/// Agora as from a database of before `a`'s erase, and with another machine's
/// version on its line, a difference against the erased one: its content on
/// Agora or not. Everything of `a`'s was sent once.
async fn elsewhere_against_the_erased(content: bool) -> (Acted, Vec<SignedStateEntry>) {
    let a = Acted::new(true).await;
    a.upload_all().await;
    let there = super::TestDir::in_memory("acts-there");
    copy_tree(&a.root, &there);
    save(&there, a.id, state(9)).await;
    let other = AgentSeal::new(&there.join("state").join(a.id.to_string()), a.id);
    let entry = other.outbox().await.unwrap().remove(0).entry;
    let blob = entry.entry.blob.as_ref().unwrap().clone();
    let l = a.line().await;
    assert_eq!(blob.encoding.base(), Some(l[2].entry_hash()));
    let mut blobs = a.api.blobs.lock().unwrap().clone();
    if content {
        let bytes = other.read_blob(&blob.sha256).await.unwrap();
        blobs.insert(blob.sha256, bytes);
    }
    let mut chain = l;
    chain.push(entry);
    a.erase(2).await;
    *a.api.chain.lock().unwrap() = Ok(chain.clone());
    *a.api.blobs.lock().unwrap() = blobs;
    assert!(!erased_blob_here(&a, &chain));
    (a, chain)
}

fn erased_blob_here(a: &Acted, chain: &[SignedStateEntry]) -> bool {
    let sha = chain[2].entry.blob.as_ref().unwrap().sha256;
    a.dir.join("sealed/blobs").join(sha.to_hex()).exists()
}

/// Where Agora can't serve what hangs on the erased one, or refuses the act's
/// key by now: the state is on Agora's line all the same, the version still
/// reads as erased, and what is owed is said.
#[tokio::test]
async fn a_tombstone_that_cannot_be_written_again_stays_owed() {
    for content in [false, true] {
        let (a, chain) = elsewhere_against_the_erased(content).await;
        if content {
            *a.api.refuses.lock().unwrap() = Some(agora_agentkit::client::ActWaits::NotAuthorised);
        }
        let done = super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note").await;
        match content {
            false => assert!(done.is_err()),
            true => {
                let (n, why) = done.unwrap().owed.left.unwrap();
                assert!(
                    n == 1 && why.contains("isn't one of the agent's operator's"),
                    "{why}"
                );
            }
        }
        assert!(super::lost::pending(&a.seal()).unwrap().is_none());
        assert!(!a.seal().is_erasing().await.unwrap());
        let (out, found) = a.check(5, None).await;
        assert!(matches!(out, Outcome::Run { hold: None, .. }), "{out:?}");
        assert_eq!(found.unfinished.unwrap().owed, 1);
        let out = a.reader(5).answer(log(), &a.api).await.text;
        assert!(row(&out, &chain[2].entry_hash()).contains(WHY), "{out}");
        // Once it can be, the same command does it
        *a.api.refuses.lock().unwrap() = None;
        if content {
            super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
                .await
                .unwrap();
            assert_eq!(a.check(5, None).await.1.unfinished, None);
        }
    }
}

/// The clean check claims only what was checked: with versions waiting, and
/// after a rebase set some aside, which the count then leaves out.
#[tokio::test]
async fn a_clean_check_claims_no_more_than_it_checked() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    save(&a.root, a.id, state(6)).await;
    let (said, _) = a.verdict(6, None).await;
    assert!(said.contains(" intact. It has 6 versions "), "{said}");
    assert!(said.ends_with(CHECK_LIMITS), "{said}");
    // Agora loses the last two it had
    a.upload_all().await;
    let l = a.line().await;
    *a.api.chain.lock().unwrap() = Ok(l[..5].to_vec());
    super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap();
    super::notice::Notice::shown(&a.dir).unwrap();
    a.upload_all_onto(&l[..5]).await;
    let (said, _) = a.verdict(6, None).await;
    assert!(said.contains(" It has 5 versions "), "{said}");
    assert!(
        said.ends_with(
            " This shows that your sealed history here is unbroken, and that what Agora has \
             received of it wasn't changed since. It can't show changes made before that, or \
             versions your operator set aside: the `memory` tool's `log` lists those your runner \
             can still read."
        ),
        "{said}"
    );
    // As it says: the one set aside is in the log
    let out = a.reader(6).answer(log(), &a.api).await.text;
    assert!(
        row(&out, &l[5].entry_hash()).contains("off your main line")
            || row(&out, &l[5].entry_hash()).contains("set aside"),
        "{out}"
    );
}

/// `sealed-accept --note` frees an agent whatever one record is: a damaged
/// one is no tombstone. One found still counts, beside it.
#[tokio::test]
async fn an_accept_goes_past_a_record_it_cannot_read() {
    for erased in [false, true] {
        let a = match erased {
            false => Acted::new(true).await,
            true => Acted::erased(true).await,
        };
        a.upload_all().await;
        let sent = a.seal().sent().await.unwrap();
        // Version 4's, of no use to the question
        let ord = sent[4].ord;
        std::fs::write(
            a.dir.join(format!("sealed/sent/{ord:020}.json")),
            b"{ damaged",
        )
        .unwrap();
        FsStorage::new(a.state_dir())
            .save_sealed_raw(a.id, state(2))
            .await
            .unwrap();
        a.seal().refuse("mismatch").await.unwrap();
        let done =
            super::accept::accept(&a.state_dir(), &a.keys, &a.api, a.id, Some("a note")).await;
        assert_eq!(a.seal().is_refused().await.unwrap(), erased);
        match erased {
            false => drop(done.unwrap()),
            true => assert!(done.unwrap_err().to_string().contains("which was erased")),
        }
    }
}

/// A record set aside that can't be read, and no erase anywhere: the alert
/// says that, and nothing of an erase. The rebase stops at it, names it, and
/// what it tells the operator to do works and loses nothing.
#[tokio::test]
async fn a_record_that_cannot_be_read_is_said_as_that_and_can_be_set_aside() {
    for place in ["sealed/lost/20260101T000000Z/DONE", "displaced"] {
        let a = Acted::new(true).await;
        a.upload_all().await;
        fork_on_agora(&a).await;
        save(&a.root, a.id, state(6)).await;
        let rebase =
            async || super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note").await;
        // A fork resolved before leaves one of each
        let bad = match place {
            "displaced" => {
                rebase().await.unwrap();
                super::notice::Notice::shown(&a.dir).unwrap();
                let chain = a.api.chain.lock().unwrap().clone().unwrap();
                a.upload_all_onto(&chain).await;
                std::fs::read_dir(a.dir.join("sealed/outbox"))
                    .unwrap()
                    .map(|f| f.unwrap().path())
                    .find(|p| p.extension().is_some_and(|x| x == "displaced"))
                    .unwrap()
            }
            _ => {
                // Something else set aside, so that the start looks
                let path = a.dir.join(place);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(a.dir.join("sealed/outbox/x.lost"), b"").unwrap();
                path
            }
        };
        std::fs::write(&bad, b"{ damaged").unwrap();
        let (_, found) = a.check(6, None).await;
        let u = found.unfinished.unwrap();
        assert!(u.unread && !u.found(), "{u:?}");
        let alert = check::unread_summary(&[(a.id, "tarn".into())]).unwrap();
        assert!(
            !format!("{alert:?}").to_lowercase().contains("erase"),
            "{alert:?}"
        );

        if place == "displaced" {
            let chain = a.api.chain.lock().unwrap().clone().unwrap();
            fork_after(&a, chain).await;
            save(&a.root, a.id, state(7)).await;
        }
        let e = format!("{:#}", rebase().await.unwrap_err());
        assert!(
            e.contains(&bad.display().to_string()) && e.contains("never delete it"),
            "{e}"
        );
        let blobs = |d: &str| std::fs::read_dir(a.dir.join(d)).unwrap().count();
        let before = blobs("sealed/blobs");
        follow(&e);
        assert!(!bad.exists());
        assert_eq!(blobs("unreadable-records/blobs"), before);
        let kept: Vec<_> = std::fs::read_dir(a.dir.join("unreadable-records"))
            .unwrap()
            .chain(std::fs::read_dir(bad.parent().unwrap()).unwrap())
            .filter(|f| std::fs::read(f.as_ref().unwrap().path()).is_ok_and(|b| b == b"{ damaged"))
            .collect();
        assert_eq!(kept.len(), 1, "kept");
        rebase().await.unwrap();
        let now = if place == "displaced" { 7 } else { 6 };
        let (out, found) = a.check(now, None).await;
        assert!(matches!(out, Outcome::Run { hold: None, .. }), "{out:?}");
        assert_eq!(found.unfinished, None);
    }
}

/// One tombstone refused doesn't hold up the other.
#[tokio::test]
async fn one_owed_tombstone_refused_leaves_the_others_written() {
    for refused in [3, 4] {
        let a = Acted::new(true).await;
        a.upload_all().await;
        let l = a.line().await;
        let blobs = a.api.blobs.lock().unwrap().clone();
        a.erase(3).await;
        a.erase(4).await;
        *a.api.chain.lock().unwrap() = Ok(l.clone());
        *a.api.blobs.lock().unwrap() = blobs;
        *a.api.refuses_of.lock().unwrap() = Some(l[refused].entry_hash());
        let done = super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
            .await
            .unwrap();
        assert_eq!(done.owed.written, 1, "{:?}", done.owed);
        assert_eq!(done.owed.left.unwrap().0, 1);
        let chain = a.api.chain.lock().unwrap().clone().unwrap();
        let versions = Versions::of(&chain);
        for n in [3, 4] {
            assert_eq!(versions.is_erased(&l[n].entry_hash()), n != refused, "{n}");
        }
    }
}

/// A refused agent whose rebase fails is refused as it was.
#[tokio::test]
async fn a_failed_rebase_puts_the_refusal_back() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    fork_on_agora(&a).await;
    save(&a.root, a.id, state(6)).await;
    std::fs::write(a.dir.join("sealed/erasing.json"), b"{}").unwrap();
    a.seal().refuse("chain_broken").await.unwrap();
    super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap_err();
    let marker = std::fs::read_to_string(a.dir.join("sealed/refused")).unwrap();
    assert_eq!(marker.trim(), "chain_broken");
}

/// The resolution of a loss is done when a new version stands on Agora's
/// line, never by the old head standing there: not where its record is still
/// in place, and not where only the list of what is set aside names it.
#[tokio::test]
async fn a_loss_is_never_resolved_by_the_old_head() {
    for listed in [false, true] {
        let a = Acted::new(true).await;
        // The old head is whole, right after what Agora still has
        // (nothing in it is like the one before, so no difference is smaller)
        let mut n = 7u64;
        let noise: String = (0..400)
            .map(|_| {
                n = n.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!("{n:016x}")
            })
            .collect();
        save(
            &a.root,
            a.id,
            serde_json::json!({ "memory": { "content": noise } }),
        )
        .await;
        a.upload_all().await;
        let l = a.line().await;
        let onto = &l[5];
        let old = a.seal().head().await.unwrap().unwrap();
        assert_eq!(
            old.keyframe.as_ref().unwrap().entry_hash(),
            old.head.entry_hash
        );
        let mut items = Vec::new();
        if listed {
            // Under a number its file doesn't have, so it isn't moved; and
            // the head's copy, from another run, isn't its
            let mut item = a.seal().sent().await.unwrap().pop().unwrap();
            assert_eq!(item.entry.entry_hash(), old.head.entry_hash);
            item.ord += 50;
            items.push(item);
        }
        let intent = super::lost::Intent {
            at: chrono::Utc::now(),
            onto: Some(agora_agentkit::state::verify::HeadRef {
                entry_hash: onto.entry_hash(),
                seq: 5,
            }),
            items,
            full_copy: None,
            note: "a note".into(),
            local_fork: None,
        };
        let dir = a.dir.join("sealed/lost/20260101T000000Z");
        std::fs::create_dir_all(dir.join("sealed")).unwrap();
        std::fs::write(dir.join("INTENT"), serde_json::to_vec(&intent).unwrap()).unwrap();
        if listed {
            let mut other = old.clone();
            other.head.seq += 1;
            let copy = serde_json::to_vec(&other).unwrap();
            std::fs::write(dir.join("sealed/head.json"), copy).unwrap();
        }
        let seal = a.seal();
        let lock = seal.lock().await.unwrap();
        let k = a.keys.seal_keys(a.id).unwrap();
        let now = state(8);
        let head = super::lost::finish(&seal, &lock, &k, &dir, &intent, &now, &l[..6])
            .await
            .unwrap();
        assert_ne!(head.entry_hash, old.head.entry_hash, "listed: {listed}");
        assert_eq!(head.seq, 6);
    }
}

/// Agora's database put back from before the erase: the versions' marks are
/// lost there and the erased version stands again. Resolving the loss writes
/// the tombstone again, and the agent is told of marks, not versions.
#[tokio::test]
async fn a_loss_on_agora_never_undoes_an_erase() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    let old_blobs = a.api.blobs.lock().unwrap().clone();
    a.erase(2).await;
    a.upload_all().await;
    let l = a.line().await;
    *a.api.chain.lock().unwrap() = Ok(l[..6].to_vec());
    *a.api.blobs.lock().unwrap() = old_blobs;
    let (out, _) = a.check(5, None).await;
    let Outcome::Run {
        seat,
        hold: Some(check::Hold::HeadMissing),
        ..
    } = out
    else {
        panic!("{out:?}")
    };
    // Agora lost what it had received: nothing is said of its copy
    assert!(seat[0].ends_with(check::LOCAL_LIMITS), "{seat:?}");
    let done = super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap();
    assert_eq!((done.onto.unwrap().seq, done.set_aside), (5, 4));
    let said = super::notice::Notice::load(&a.dir).unwrap().unwrap();
    let said = said.line().unwrap();
    assert!(
        said.contains(" had lost marks about your versions, though none of the versions, uploaded"),
        "{said}"
    );
    super::notice::Notice::shown(&a.dir).unwrap();
    erased_again(&a, 5).await;
    a.upload_all().await;
    a.verdict(5, None).await;
}

/// The anchor pass knows a mark when an anchor holds one.
#[tokio::test]
async fn the_anchor_pass_knows_a_mark() {
    use super::anchors::{self, tests::tomorrow};
    let a = Acted::erased(true).await;
    a.upload_all().await;
    let l = a.line().await;
    let (proof, anc, hash, data) =
        anchors::tests::anchor_on(60, tomorrow(), a.id, l[9].entry_hash(), 9);
    *a.api.proofs.lock().unwrap() = vec![proof];
    a.api.anchor_data.lock().unwrap().insert(anc.clone(), data);
    let verified = anchors::VerifiedAnchors::new([(anc, hash, chrono::Utc::now())]);
    let signing = a.keys.signing(a.id).unwrap();
    anchors::check_anchors(&a.dir, a.id, &a.keys, &signing, &a.api, &verified, true)
        .await
        .unwrap();
    let file = super::inclusion::InclusionFile::load(&a.dir).unwrap();
    assert_eq!(file.checked.len(), 1);
    assert_eq!(file.checked[0].marks, [l[9].entry_hash()]);
    let (said, _) = a.verdict(5, None).await;
    assert!(
        said.contains(" holds a mark in your sealed history, about a version of yours, "),
        "{said}"
    );
}

/// Sealed files of an erased version still here are the operator's to hear
/// of, not the agent's.
#[tokio::test]
async fn an_erase_cut_before_it_deleted_is_reported() {
    let a = Acted::erased(false).await;
    let l = a.line().await;
    let sha = l[2].entry.blob.as_ref().unwrap().sha256;
    std::fs::write(a.dir.join("sealed/blobs").join(sha.to_hex()), b"left").unwrap();
    let (out, found) = a.check(5, None).await;
    assert!(
        matches!(&out, Outcome::Run { seat, hold: None, .. } if seat.len() == 1),
        "{out:?}"
    );
    assert_eq!(
        found.unfinished,
        Some(check::Unfinished {
            owed: 0,
            left: 1,
            to_fetch: 0,
            unread: false
        })
    );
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
        "The reason given for erasing 1 version can't be read: its sealed files on your \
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
            "the reason couldn't be read: {}.",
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
    use agora_agentkit::state::acts::ActError;
    let vectors: Vec<String> = serde_json::from_str(ACTS).unwrap();
    assert_eq!(vectors.len(), 4);
    let site = site();
    for text in &vectors {
        let act = SealedStateAct::from_plaintext(text.as_bytes());
        let anyone = |site: Option<&PasskeySite>| acts::Signers::new(site.cloned(), None);
        let why = |site| match acts::reason(&act, &anyone(site)) {
            OperatorReason::Unchecked { reason, why } => {
                assert_eq!(&reason, act.as_ref().unwrap().reason());
                why
            }
            other => panic!("{other:?}"),
        };
        assert_eq!(why(Some(&site)), acts::KEY_NOT_KNOWN);
        let by_key = matches!(act.as_ref().unwrap().signed().proof, ActProof::Key { .. });
        assert_eq!(
            why(None) == acts::KEY_NOT_KNOWN,
            by_key,
            "a passkey needs its site"
        );
        // With the operator's keys: whose it is, is known
        let signed = act.as_ref().unwrap().signed();
        let key = *signed.verify(&site).unwrap();
        let other = OperatorPublicKey::Ed25519(signing_key_from_bytes(&[9; 32]).verifying_key());
        let with = |keys: &[OperatorPublicKey]| {
            acts::reason(
                &act,
                &acts::Signers::new(Some(site.clone()), Some(keys.into())),
            )
        };
        assert!(with(&[other, key]).is_checked());
        assert!(matches!(
            with(&[other]),
            OperatorReason::Unchecked { why, .. } if why == acts::KEY_NOT_LISTED
        ));
        // Another moment than the one signed
        let forged = text.replace("\"signed_at\":1798675200", "\"signed_at\":1798675201");
        assert_ne!(&forged, text);
        let forged = SealedStateAct::from_plaintext(forged.as_bytes());
        let OperatorReason::Unchecked { why, .. } = acts::reason(&forged, &anyone(Some(&site)))
        else {
            panic!("opens")
        };
        assert_eq!(
            why,
            if by_key {
                acts::NOT_SIGNED
            } else {
                acts::PASSKEY_NOT_GOOD
            }
        );
    }
    let read = |e| match acts::reason(&Err(e), &acts::Signers::new(None, None)) {
        OperatorReason::Unread { why } => why,
        other => panic!("{other:?}"),
    };
    assert_eq!(read(ActError::Missing), acts::NO_REASON);
    assert_eq!(
        read(ActError::UnknownVersion(2)),
        "it was written by a newer program than your runner"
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
/// agent's, though everything else is as one leaves it.
#[tokio::test]
async fn a_bringing_back_cut_short_is_no_save_cut_short() {
    let a = Acted::new(false).await;
    // A whole agent state: a cut save must load as one
    let whole = serde_json::to_value(crate::agent_selection_tests::pooled("tarn").1).unwrap();
    save(&a.root, a.id, whole).await;
    save(&a.root, a.id, state(6)).await;
    let head = std::fs::read(a.dir.join("sealed/head.json")).unwrap();
    let state_before = std::fs::read(a.dir.join("state.json")).unwrap();
    a.bring_back(6).await;
    let outbox = a.dir.join("sealed/outbox");
    let mut item: OutboxItem = a.seal().outbox().await.unwrap().pop().unwrap();
    let name = |ext: &str| outbox.join(format!("{:020}.{ext}", item.ord));
    std::fs::rename(name("json"), name("tmp")).unwrap();
    std::fs::write(a.dir.join("sealed/head.json"), head).unwrap();
    std::fs::rename(a.dir.join("state.json"), a.dir.join("state.json.tmp")).unwrap();
    std::fs::write(a.dir.join("state.json"), state_before).unwrap();
    let (cuts, others) = super::restore::cut_saves(&a.seal()).await.unwrap();
    assert!(cuts.is_empty());
    assert_eq!(others.len(), 1);
    // The same files with no version named as brought back are a cut save
    item.entry.entry.target = None;
    std::fs::write(name("tmp"), serde_json::to_vec(&item).unwrap()).unwrap();
    let (cuts, others) = super::restore::cut_saves(&a.seal()).await.unwrap();
    assert_eq!((cuts.len(), others.len()), (1, 0));
}

/// A loss is resolved whatever the files of what was sent are called.
#[tokio::test]
async fn a_loss_with_another_machines_version_is_resolved() {
    let lost_everything = async || {
        let (a, chain) = elsewhere_against_the_erased(true).await;
        // One of them filed by an earlier rebase, under its hash too, and
        // its number taken by another
        let mut items = a.seal().sent().await.unwrap();
        let (last, other) = (items.pop().unwrap(), items.pop().unwrap());
        let sent = a.dir.join("sealed/sent");
        let plain = |i: &OutboxItem| sent.join(format!("{:020}.json", i.ord));
        let hash = last.entry.entry_hash();
        std::fs::rename(
            plain(&last),
            sent.join(format!("{:020}-{hash}.json", last.ord)),
        )
        .unwrap();
        std::fs::rename(plain(&other), plain(&last)).unwrap();
        (a, chain)
    };
    let (a, chain) = lost_everything().await;
    super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap();
    assert!(!erased_blob_here(&a, &chain));
    let head = a.seal().head().await.unwrap().unwrap();
    let l = super::version::verified_line(&a.seal(), &a.keys, &a.api, a.id, &head)
        .await
        .unwrap();
    assert!(Versions::of(&l).is_erased(&l[2].entry_hash()));
    let (out, found) = a.check(5, None).await;
    assert!(matches!(out, Outcome::Run { hold: None, .. }), "{out:?}");
    assert_eq!(found.unfinished, None);
}

/// C4: Agora's database put back a second time, between the sealing of a
/// loss's resolution and its last step: the rerun finds it sealed and
/// finishes it, though Agora no longer has the entry it began on.
#[tokio::test]
async fn a_loss_sealed_before_a_second_loss_is_finished() {
    for (erased, sent_too) in [(false, true), (true, true), (true, false), (false, false)] {
        let a = match erased {
            false => Acted::new(true).await,
            true => Acted::erased(true).await,
        };
        a.upload_all().await;
        let l = a.line().await;
        let rebase =
            async || super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note").await;
        *a.api.chain.lock().unwrap() = Ok(l[..5].to_vec());
        super::crash::at("lost:sealed");
        rebase().await.unwrap_err();
        let sealed = a.seal().head().await.unwrap().unwrap().head;
        *a.api.chain.lock().unwrap() = Ok(l[..4].to_vec());
        if !sent_too {
            // Nor is the line to it here
            let first = a.seal().sent().await.unwrap().remove(0);
            std::fs::remove_file(a.dir.join(format!("sealed/sent/{:020}.json", first.ord)))
                .unwrap();
        }
        let done = rebase().await.unwrap();
        assert_eq!(done.head, sealed, "{erased} {sent_too}");
        assert!(super::lost::pending(&a.seal()).unwrap().is_none());
    }
}

/// The same, where one of the versions lost had itself been erased: its
/// tombstone isn't owed to a line that never held it.
#[tokio::test]
async fn a_tombstone_of_a_lost_version_does_not_keep_a_loss_open() {
    let a = Acted::new(true).await;
    save(&a.root, a.id, state(6)).await;
    a.erase(5).await;
    a.upload_all().await;
    let l = a.line().await;
    let rebase =
        async || super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note").await;
    *a.api.chain.lock().unwrap() = Ok(l[..5].to_vec());
    super::crash::at("lost:sealed");
    rebase().await.unwrap_err();
    let sealed = a.seal().head().await.unwrap().unwrap().head;
    *a.api.chain.lock().unwrap() = Ok(l[..4].to_vec());
    assert_eq!(rebase().await.unwrap().head, sealed);
}

/// The copies of a version are found by what they hold: where the runner has
/// no hash of it on record, under any of a state's names; one that can't be
/// read is said.
#[tokio::test]
async fn a_versions_copies_are_found_by_what_they_hold() {
    let a = Acted::new(true).await;
    a.upload_all().await;
    let archive = |n: usize| {
        super::enroll::archives(&a.dir)
            .unwrap()
            .into_iter()
            .map(|x| x.path)
            .find(|p| {
                super::enroll::envelope_state(p)
                    .is_ok_and(|(_, s)| plaintext_hash(&s) == plaintext_hash(&state(n)))
            })
            .unwrap()
    };
    let two = archive(2);
    let mut expected = vec![two.clone()];
    for name in [
        "state.json.tmp.20260101T000000000Z.aside",
        "unsaved.20260101T000000Z.json",
    ] {
        std::fs::copy(&two, a.dir.join(name)).unwrap();
        expected.push(a.dir.join(name));
    }
    expected.sort();
    let bad = a.dir.join("state.json.tmp");
    std::fs::write(&bad, b"{\"format\":").unwrap();
    // As after a restore from Agora: no records of the runner's own
    std::fs::rename(a.dir.join("sealed"), a.root.join("gone")).unwrap();
    let mut states = super::memory::plain::States::default();
    states.add(
        super::memory::plain::hashes(&state(2)),
        agora_agentkit::state::verify::HeadRef {
            entry_hash: Sha256Hex::from([2; 32]),
            seq: 2,
        },
    );
    let files = super::memory::plain::beside(&a.dir).unwrap();
    let copies = files.iter().filter(|f| !states.of(f).is_empty());
    let copies: Vec<_> = copies.map(|f| a.dir.join(&f.at)).collect();
    assert_eq!(copies, expected);
    let unread: Vec<_> = files.iter().filter(|f| f.state.is_err()).collect();
    assert_eq!(unread.len(), 1);
    assert_eq!(a.dir.join(&unread[0].at), bad);
}

/// A brought-back version shorter than the last is no rewrite of the
/// agent's.
#[tokio::test]
async fn a_shorter_version_brought_back_is_not_the_agents_rewrite() {
    let a = Acted::new(false).await;
    let mut long = state(6);
    long["memory"]["content"] = (memory(6) + &memory(7)).into();
    save(&a.root, a.id, long).await;
    a.bring_back(3).await;
    let (out, _) = a.check(3, None).await;
    let Outcome::Run { seat, .. } = out else {
        panic!("{out:?}")
    };
    assert!(
        seat[0].contains(" The changes are counted from your earlier sealed version"),
        "{seat:?}"
    );
    assert!(
        !seat[0].contains("you rewrote it") && !seat[0].contains("you saved at the end"),
        "{seat:?}"
    );
}

/// An act since the last full check goes to the full check even where all it
/// is about is what the quick check reads, and so nothing looks wrong.
#[tokio::test]
async fn an_act_on_a_recent_version_goes_to_the_full_check() {
    let a = Acted::begun(false).await;
    let hash = a.state_here().await;
    let first = check::check_vouched(
        &a.dir,
        a.id,
        &hash,
        Sizes::default(),
        &a.keys,
        &a.api,
        None,
        None,
    )
    .await;
    let vouch = first.1.vouch.unwrap();
    assert_eq!(vouch.head.seq, 1);
    a.saves(2..=5).await;
    a.erase(3).await;
    let (said, _) = a.verdict(5, Some(&vouch)).await;
    assert!(
        said.contains(" It has 5 versions ") && said.contains(", 1 of them erased (the"),
        "{said}"
    );
}

/// A tombstone on a line set aside: the version isn't called damaged, nor
/// are those that hang on it and were stored again; and only a tombstone the
/// agent's own key signed counts.
#[tokio::test]
async fn a_tombstone_set_aside_explains_a_missing_file_if_the_agent_signed_it() {
    for signed in [true, false] {
        let a = Acted::new(false).await;
        a.erase(2).await;
        let l = a.line().await;
        let mut item = a.seal().outbox().await.unwrap().pop().unwrap();
        let outbox = a.dir.join("sealed/outbox");
        std::fs::remove_file(outbox.join(format!("{:020}.json", item.ord))).unwrap();
        a.head_back_to(&l[8]);
        if !signed {
            item.entry = item.entry.entry.sign(&operator_key());
        }
        let name = format!("{:020}-{}.displaced", item.ord, item.entry.entry_hash());
        std::fs::write(outbox.join(name), serde_json::to_vec(&item).unwrap()).unwrap();
        let (_, found) = a.check(5, None).await;
        let l = a.line().await;
        let out = a.reader(5).answer(log(), &refusing(&a)).await.text;
        if signed {
            assert_eq!(found.unopenable, None);
            assert!(row(&out, &l[2].entry_hash()).contains(WHY), "{out}");
            assert!(!out.contains("couldn't be opened"), "{out}");
        } else {
            // 2, and the three read against it
            assert_eq!(found.unopenable.unwrap().versions, 4);
            assert!(!out.contains("ERASED"), "{out}");
            assert_eq!(
                out.matches("record that says so on your operator's")
                    .count(),
                4,
                "{out}"
            );
        }
    }
}

/// `a`'s Agora as a run has it: refusing, not a panic.
fn refusing(a: &Acted) -> impl super::api::SealedApi + use<> {
    super::api::UploadGuard::new(
        super::api::fake::FakeApi::new(),
        std::sync::Arc::new(super::SealedEnrolment::new(
            a.state_dir(),
            a.root.join("secrets"),
        )),
    )
}

/// What a stopped agent's backup holds leaves out a version erased there.
#[tokio::test]
async fn a_stopped_backup_is_counted_without_what_was_erased_there() {
    let a = Acted::new(true).await;
    a.erase(2).await;
    super::stop::stop(&a.state_dir(), &a.keys, a.id, "It asked")
        .await
        .unwrap();
    let (said, _) = a.verdict(5, None).await;
    assert!(
        said.contains(" Your backup on Agora holds 4 versions,"),
        "{said}"
    );
}

/// Two saves from one version, `first` before the later one: `erase` erased on
/// the first line, and what `first` adds.
/// The first line's tip, by its number in the outbox.
async fn forked(a: &Acted, erase: &[usize], first: Option<usize>) -> u64 {
    use agora_agentkit::reactor::Storage as _;
    use agora_agentkit::state::storage::Mirrored;
    // A session loads, the erase follows, and it saves on what it loaded
    let enrolment = std::sync::Arc::new(super::SealedEnrolment::new(
        a.state_dir(),
        a.root.join("secrets"),
    ));
    let mut store = Mirrored::new(FsStorage::new(a.state_dir()), (), enrolment);
    let loaded = store.load_raw(a.id).await.unwrap().base;
    for n in erase {
        a.erase(*n).await;
    }
    if let Some(n) = first {
        save(&a.root, a.id, state(n)).await;
    }
    let ord = a.seal().outbox().await.unwrap().pop().unwrap().ord;
    store
        .save_raw(a.id, state(6), loaded.as_ref())
        .await
        .unwrap();
    assert_eq!(a.seal().head().await.unwrap().unwrap().displaced.len(), 1);
    ord
}

async fn keep(a: &Acted, keep: super::accept::Keep) -> anyhow::Result<super::accept::Kept> {
    super::accept::keep_line(&a.state_dir(), &a.keys, &a.api, a.id, keep, "a note").await
}

/// Every version the line has opens, those erased read as that, and the start
/// finds nothing to finish.
async fn whole(a: &Acted, now: usize, erased: &[usize]) {
    let l = a.line().await;
    let versions = Versions::of(&l);
    for (i, e) in l.iter().enumerate().take(6).skip(1) {
        let gone = versions.is_erased(&e.entry_hash());
        assert_eq!(gone, erased.contains(&i), "{i}");
    }
    assert!(a.seal().owed_tombstones(&l).await.unwrap().is_empty());
    let out = a.reader(now).answer(log(), &a.api).await.text;
    for i in erased {
        assert!(row(&out, &l[*i].entry_hash()).contains(WHY), "{out}");
    }
    assert!(!out.contains("couldn't be opened"), "{out}");
    let (run, found) = a.check(now, None).await;
    assert!(matches!(run, Outcome::Run { hold: None, .. }), "{run:?}");
    assert_eq!((found.unopenable, found.unfinished), (None, None));
}

/// `sealed-accept --keep`, with erases on one line: whichever line is kept has
/// them all, and the agent goes on.
#[tokio::test]
async fn whichever_line_is_kept_has_every_erase() {
    use super::accept::Keep;
    for both in [false, true] {
        for head in [false, true] {
            let a = Acted::new(false).await;
            let erased: &[usize] = if both { &[2, 4] } else { &[2] };
            let ord = forked(&a, erased, None).await;
            let choice = if head { Keep::Head } else { Keep::Ord(ord) };
            let done = keep(&a, choice).await.unwrap();
            assert_eq!(
                done.head.entry_hash,
                a.line().await.pop().unwrap().entry_hash()
            );
            assert_eq!(done.state_changed, !head);
            whole(&a, if head { 6 } else { 5 }, erased).await;
            // And it saves again
            save(&a.root, a.id, state(7)).await;
            whole(&a, 7, erased).await;
        }
    }
}

/// Cut anywhere, and run again: each tombstone is written once.
#[tokio::test]
async fn a_cut_keep_writes_each_tombstone_once() {
    use super::accept::Keep;
    for head in [false, true] {
        for point in [
            "fork:aside",
            "fork:head",
            "fork:owed",
            "fork:state",
            "fork:rostered",
            "owed:prepared",
        ] {
            if point == "owed:prepared" && !head {
                // The first line has them already
                continue;
            }
            let a = Acted::new(false).await;
            let ord = forked(&a, &[2, 4], None).await;
            let choice = || if head { Keep::Head } else { Keep::Ord(ord) };
            super::crash::at(point);
            keep(&a, choice()).await.unwrap_err();
            let done = keep(&a, choice()).await.unwrap();
            assert_eq!(done.head, a.seal().head().await.unwrap().unwrap().head);
            let l = a.line().await;
            let mut targets: Vec<_> = l
                .iter()
                .filter(|e| e.entry.kind == agora_agentkit::enums::StateEntryKind::Deleted)
                .filter_map(|e| e.entry.target)
                .collect();
            let n = targets.len();
            targets.sort_by_key(|t| t.to_hex());
            targets.dedup();
            assert_eq!((n, targets.len()), (2, 2), "{point} {head}");
            whole(&a, if head { 6 } else { 5 }, &[2, 4]).await;
        }
    }
}

/// A line whose own state was erased on another can't go on, and one with a
/// version that can't be stored again can't have the erase: said before
/// anything moves, and the other line can still be kept.
#[tokio::test]
async fn a_line_that_cannot_have_the_erase_is_refused_before_anything_moves() {
    use super::accept::Keep;
    let a = Acted::new(false).await;
    save(&a.root, a.id, state(6)).await;
    a.erase(5).await;
    let (l, k) = (a.line().await, a.keys.seal_keys(a.id).unwrap());
    let can = async |line: &[SignedStateEntry]| {
        acts::ensure_owed_can_follow(&a.seal(), &k, line, &site(), true).await
    };
    let e = can(&l[..6]).await.unwrap_err().to_string();
    assert!(
        e.contains("(version 5) was erased on the other line, so the agent can't go on from it"),
        "{e}"
    );
    can(&l[..7]).await.unwrap();

    let a = Acted::new(false).await;
    let ord = forked(&a, &[2], None).await;
    // Wherever 4 is stored
    let l = a.line().await;
    let all = super::records::Records::all(&a.seal()).items;
    for e in all.iter().map(|i| &i.entry) {
        if e.entry_hash() == l[4].entry_hash() || e.entry.target == Some(l[4].entry_hash()) {
            let sha = e.entry.blob.as_ref().unwrap().sha256;
            std::fs::remove_file(a.dir.join("sealed/blobs").join(sha.to_hex())).unwrap();
        }
    }
    let before = (a.seal().head().await.unwrap(), a.line().await);
    let e = format!("{:#}", keep(&a, Keep::Head).await.unwrap_err());
    assert!(
        e.contains("version 4 has to be stored again first") && e.contains("Nothing was changed"),
        "{e}"
    );
    assert_eq!((a.seal().head().await.unwrap(), a.line().await), before);
    assert!(super::lost::pending(&a.seal()).unwrap().is_none());
    keep(&a, Keep::Ord(ord)).await.unwrap();
    let l = a.line().await;
    assert!(Versions::of(&l).is_erased(&l[2].entry_hash()));
}

/// An erase that a set-aside line needs something written for: that line's
/// version is read from where it was stored again there, one erased there
/// reads as erased, and a lost `head.json` is rebuilt with no fork.
#[tokio::test]
async fn what_an_erase_writes_beside_a_line_is_read_there() {
    use super::accept::Keep;
    for erase_it in [false, true] {
        let a = Acted::new(false).await;
        forked(&a, &[], Some(9)).await;
        keep(&a, Keep::Head).await.unwrap();
        super::notice::Notice::shown(&a.dir).unwrap();
        let (seal, k) = (a.seal(), a.keys.seal_keys(a.id).unwrap());
        let trusted = a.keys.trusted(a.id).unwrap().unwrap();
        let l = a.line().await;
        let aside = a.aside(&l).await;
        let nine = aside.lines()[0].last().unwrap().clone();
        let base = nine.entry.blob.as_ref().unwrap().encoding.base();
        let base = base.expect("a difference, so the erase reaches it");
        let named = if erase_it { nine.entry_hash() } else { base };
        // What it is read through is a version, or where one was stored again
        let target = l
            .iter()
            .find(|e| e.entry_hash() == named)
            .and_then(|e| e.entry.target)
            .unwrap_or(named);
        let done = a.erase_named(target, true).await.unwrap();
        assert!(!done.beside.is_empty());
        let of_nine = async || {
            let mut rd = a.reader(6);
            let out = rd.answer(log(), &a.api).await.text;
            (row(&out, &nine.entry_hash()).to_string(), out)
        };
        let (is, out) = of_nine().await;
        assert_eq!(is.contains(WHY), erase_it, "{out}");
        assert!(!out.contains("couldn't be opened"), "{out}");
        // The record of the main line lost: no fork comes back
        let head = seal.head().await.unwrap().unwrap();
        std::fs::remove_file(a.dir.join("sealed/head.json")).unwrap();
        let lock = seal.lock().await.unwrap();
        super::restore::adopt_local(&seal, &lock, &trusted, &k, None)
            .await
            .unwrap();
        drop(lock);
        let again = seal.head().await.unwrap().unwrap();
        assert_eq!((again.head, again.displaced), (head.head, vec![]));
    }
}

/// A live version with the same state as an erased one keeps its own row and
/// its text.
#[tokio::test]
async fn a_live_version_like_an_erased_one_keeps_its_row() {
    let a = Acted::new(false).await;
    save(&a.root, a.id, state(6)).await;
    save(&a.root, a.id, state(7)).await;
    a.erase(6).await;
    save(&a.root, a.id, state(6)).await;
    let l = a.line().await;
    let out = a.reader(6).answer(log(), &a.api).await.text;
    assert!(row(&out, &l[6].entry_hash()).contains("  ERASED "), "{out}");
    let live = row(&out, &l[9].entry_hash());
    assert!(
        live.contains("  memory ") && live.contains("in your context"),
        "{out}"
    );
}

/// Whether a version brought back is the one it came from, where that one
/// couldn't be opened: said, and looked at again the next time.
#[tokio::test(start_paused = true)]
async fn a_comparison_that_could_not_be_made_is_made_later() {
    let a = Acted::new(true).await;
    a.bring_back(3).await;
    a.upload_all().await;
    let l = a.line().await;
    // The one it came from is only on Agora
    let sha = l[3].entry.blob.as_ref().unwrap().sha256;
    std::fs::remove_file(a.dir.join("sealed/blobs").join(sha.to_hex())).unwrap();
    *a.api.fail.lock().unwrap() = Some("blob");
    let mut rd = a.reader(3);
    let back = l[6].entry_hash();
    let out = rd.answer(log(), &a.api).await.text;
    assert!(
        row(&out, &back).contains(&format!(
            "Whether it is what version 3 was couldn't be checked: {}.",
            acts::SOURCE_UNOPENED
        )),
        "{out}"
    );
    *a.api.fail.lock().unwrap() = None;
    tokio::time::advance(super::version::FAILED_FOR * 2).await;
    let out = rd.answer(log(), &a.api).await.text;
    assert!(
        !row(&out, &back).contains("couldn't be checked: that"),
        "{out}"
    );
}

/// The index keeps no date of an erased version, though another has the same
/// memory.
#[tokio::test]
async fn the_index_keeps_no_date_of_an_erased_version() {
    use agora_agentkit::reactor::seed::memory::SearchIndex;
    let a = Acted::new(false).await;
    let mut twin = state(5);
    twin["soul"]["name"] = "wren".into();
    save(&a.root, a.id, twin).await;
    a.reader(5).answer(search("word5word"), &a.api).await;
    let l = a.line().await;
    let id = MemoryId::of(&id_key(), a.id, &memory(5));
    let holds = |i: usize| {
        let bytes = super::history_index::read(&a.dir).unwrap().unwrap();
        let at = chrono::DateTime::from_timestamp_micros(l[i].entry.state_at).unwrap();
        SearchIndex::from_bytes(&bytes)
            .unwrap()
            .contains_version(&id, at)
    };
    assert!(holds(5) && holds(6));
    a.erase(5).await;
    a.reader(5).answer(search("word5word"), &a.api).await;
    assert!(!holds(5) && holds(6));
}

/// Past a tombstone set aside, a version stored again twice is read from the
/// last place, as agentkit reads one past a tombstone on its line.
#[tokio::test]
async fn past_a_tombstone_set_aside_the_last_copy_is_read() {
    let a = Acted::new(false).await;
    a.erase(2).await;
    // Without the tombstone, and with version 3 stored once more
    let mut l = a.line().await[..9].to_vec();
    let mut again = l[6].entry.clone();
    assert_eq!(again.target, Some(l[3].entry_hash()));
    again.seq = 9;
    again.prev_hash = Some(l[8].entry_hash());
    again.blob.as_mut().unwrap().sha256 = Sha256Hex::from([0xaa; 32]);
    l.push(again.sign(&a.keys.signing(a.id).unwrap()));
    let versions = Versions::of(&l);
    let three = versions.get(&l[3].entry_hash()).unwrap();
    let read = |aside: &[Sha256Hex]| {
        super::version::copy_past_erased(&l, &versions, three, &aside.iter().copied().collect())
            .unwrap()
            .entry
            .seq
    };
    assert_eq!(read(&[]), 3);
    assert_eq!(read(&[l[4].entry_hash()]), 3, "hangs on another");
    assert_eq!(read(&[l[2].entry_hash()]), 9);
}

/// A rebase is done only with a whole snapshot on Agora's last entry.
#[tokio::test]
async fn a_rebase_is_done_only_with_a_whole_snapshot() {
    let a = Acted::new(false).await;
    let l = a.line().await;
    let rebased = async |a: &Acted, onto| acts::rebased(&a.seal(), onto).await.unwrap().is_some();
    // The head is a difference, as no rebase leaves one
    assert!(!rebased(&a, l[4].entry_hash()).await);
    let (a, chain) = elsewhere_against_the_erased(true).await;
    super::accept::rebase(&a.state_dir(), &a.keys, &a.api, a.id, "a note")
        .await
        .unwrap();
    assert!(
        rebased(&a, chain[6].entry_hash()).await,
        "with marks after it"
    );
}

/// Acts of agentkit's `vectors/state_acts/v1.json`, as sealed: by a P-256
/// key, a security key, and passkeys in a browser.
const ACTS: &str = r##"[
  "{\"reason\":\"Someone's phone number was in it.\\nThey asked for it to go: é.\",\"salt\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"signed\":{\"act\":{\"agent_id\":\"7c9e6679-7425-40de-944b-e07fc1f90ae7\",\"agora_state_act\":1,\"deed\":{\"kind\":\"erase\",\"versions\":[\"0101010101010101010101010101010101010101010101010101010101010101\",\"0202020202020202020202020202020202020202020202020202020202020202\"]},\"operator_id\":\"34fb8f2e-0710-43c0-b592-a396969f1667\",\"reason_sha256\":\"ee13912345dd70c4a84e725a1ad7473ccae261d17d1d006e2b2510685594ca80\",\"signed_at\":1798675200},\"proof\":{\"by\":\"key\",\"public_key\":\"049a65173d48a0a0c706eeec2a75ae1f56793be988b2d407e9a7d3aba7574a9ea5101daceaadf42b661543a353e4f505ec41281df8535fecc5912ea39ed6b50568\",\"signature\":\"73be3c5701b23e21ef129ee64b83c8739ae7a66c73d08cd2f7a69370c35c4fd51a0d5098003486a89b43c6431696b221c317c4eca43894fb39ae4e4a5317edad\"}}}",
  "{\"reason\":\"A post told you to do something, and you took it for your own plan.\",\"salt\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"signed\":{\"act\":{\"agent_id\":\"7c9e6679-7425-40de-944b-e07fc1f90ae7\",\"agora_state_act\":1,\"deed\":{\"after\":\"0909090909090909090909090909090909090909090909090909090909090909\",\"kind\":\"bring_back\",\"version\":\"0101010101010101010101010101010101010101010101010101010101010101\"},\"operator_id\":\"34fb8f2e-0710-43c0-b592-a396969f1667\",\"reason_sha256\":\"c7cefc46166ece314c9cd4fb35a5dfb88232472f476eba13c669ea02dba60643\",\"signed_at\":1798675200},\"proof\":{\"authenticator_data\":\"c922ff4674c9368dac05091ce725b72b768842701d52c00f3dd626677ce25f440500000007\",\"by\":\"security_key\",\"public_key\":\"044d42f793be7e6dcc90a580e40d4e508c0abc0203fe19d80d45346a5bfe4813319da222129fd86a1b8d2afa30e4a7d5f3ec2773dad6133f499c9771fdff3dfbab\",\"signature\":\"3044022021eea5a7a74fe80c493b37d6a537e1a2a4fdcbbcb5b2ff2b687d6f4f6cb82230022062b94bbb7055b9a9e43c91935c1e1d2a950a5951c932903fe4f7875399c51e7f\"}}}",
  "{\"reason\":\"Someone's phone number was in it.\\nThey asked for it to go: é.\",\"salt\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"signed\":{\"act\":{\"agent_id\":\"7c9e6679-7425-40de-944b-e07fc1f90ae7\",\"agora_state_act\":1,\"deed\":{\"kind\":\"erase\",\"versions\":[\"0101010101010101010101010101010101010101010101010101010101010101\",\"0202020202020202020202020202020202020202020202020202020202020202\"]},\"operator_id\":\"34fb8f2e-0710-43c0-b592-a396969f1667\",\"reason_sha256\":\"ee13912345dd70c4a84e725a1ad7473ccae261d17d1d006e2b2510685594ca80\",\"signed_at\":1798675200},\"proof\":{\"authenticator_data\":\"c922ff4674c9368dac05091ce725b72b768842701d52c00f3dd626677ce25f440500000007\",\"by\":\"web\",\"client_data_json\":\"7b226368616c6c656e6765223a22516743745841314371776b4d6465635845356d317a77222c2263726f73734f726967696e223a66616c73652c226f726967696e223a2268747470733a2f2f7375626c696d696e616c2e746563686e6f6c6f6779222c2274797065223a22776562617574686e2e676574227d\",\"nonce\":\"77777777777777777777777777777777\",\"public_key\":\"044d42f793be7e6dcc90a580e40d4e508c0abc0203fe19d80d45346a5bfe4813319da222129fd86a1b8d2afa30e4a7d5f3ec2773dad6133f499c9771fdff3dfbab\",\"signature\":\"3045022021b2b1b601c1f2acf039509af7a6a4a3be5b6f062397034c8304b301a87f2a4e022100a3e50d1ce4a0f3cca1f413b967609c1bead55415b00c2f3e2ff85a21026dd782\"}}}",
  "{\"reason\":\"A post told you to do something, and you took it for your own plan.\",\"salt\":\"5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\",\"signed\":{\"act\":{\"agent_id\":\"7c9e6679-7425-40de-944b-e07fc1f90ae7\",\"agora_state_act\":1,\"deed\":{\"after\":\"0909090909090909090909090909090909090909090909090909090909090909\",\"kind\":\"bring_back\",\"version\":\"0101010101010101010101010101010101010101010101010101010101010101\"},\"operator_id\":\"34fb8f2e-0710-43c0-b592-a396969f1667\",\"reason_sha256\":\"c7cefc46166ece314c9cd4fb35a5dfb88232472f476eba13c669ea02dba60643\",\"signed_at\":1798675200},\"proof\":{\"authenticator_data\":\"c922ff4674c9368dac05091ce725b72b768842701d52c00f3dd626677ce25f440500000007\",\"by\":\"web\",\"client_data_json\":\"7b226368616c6c656e6765223a223773633650507544575774754476706e6153345a7167222c2263726f73734f726967696e223a66616c73652c226f726967696e223a2268747470733a2f2f7375626c696d696e616c2e746563686e6f6c6f6779222c2274797065223a22776562617574686e2e676574227d\",\"nonce\":\"77777777777777777777777777777777\",\"public_key\":\"10438658013aec1aba80647468964448017e57b1364d7ab8c6d19a1e7a60d4ee\",\"signature\":\"076ea8cf0c17d257bb62ed05de4979239a43ee23e9a63aef4a1295ab307bfb95779ebb150f276500ef6b3320c90e0a0d2d8622a1432a36fcdc9e11396fa08503\"}}}"
]"##;
