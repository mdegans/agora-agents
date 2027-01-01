//! The operator's commands on made-up histories, against an Agora over HTTP
//! that keeps what it is sent, cut at every step.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use agora_agent_lib::act_to_sign::ActToSign;
use agora_agentkit::client::Client;
use agora_agentkit::crypto::signing_key_from_bytes;
use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::{AgentId, OperatorId};
use agora_agentkit::operator_signer::{OperatorPublicKey, OperatorSigner as _, SoftwareKeySigner};
use agora_agentkit::requests::PostStateEntryPayload;
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActProof, ActReason, PasskeySite, SignedStateAct};
use agora_agentkit::state::outbox::AgoraOutbox;
use agora_agentkit::state::storage::AgentSeal;
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use serde_json::json;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::words::Words;
use super::{Env, Hand, Operator, Signs, VersionName, ask, bring_back, erase, look, told};
use crate::sealed::check::{self, Outcome};
use crate::sealed::props::save;
use crate::sealed::sizes::Sizes;
use crate::sealed::{KeyStore, SealedEnrolment, TestDir, crash};

mod before_switch;
mod eighth;
mod erasing;
mod generations;
mod prompt_logs;
mod seventh;

/// What must go, in every form a leak could have.
const NAME: &str = "Erika Mustermann";
const WHY: &str = "It held a private person's name.";

fn state(n: usize, name: bool) -> serde_json::Value {
    let day: String = (0..120)
        .map(|i| format!("Day {i}: a made-up thread.\n"))
        .collect();
    let who = if name {
        format!("I talked to {NAME} today.\n")
    } else {
        String::new()
    };
    json!({
        "memory": { "content": format!("{day}{who}Only here: word{n}word.\n") },
        "soul": { "name": "tarn" },
    })
}

fn words() -> Words {
    Words::read("erika mustermann").unwrap()
}

fn why() -> ActReason {
    ActReason::new(WHY).unwrap()
}

/// Agora's part of it: what the state routes keep.
#[derive(Default)]
struct Agora {
    chain: Mutex<Vec<SignedStateEntry>>,
    blobs: Mutex<HashMap<Sha256Hex, Vec<u8>>>,
    erased: Mutex<HashSet<Sha256Hex>>,
    /// Whether it takes acts, and from which keys.
    off: Mutex<bool>,
    says_off: Mutex<bool>,
    keys: Mutex<Vec<OperatorPublicKey>>,
    too_new: Mutex<bool>,
    /// How many tombstones it still takes; then the key is no longer theirs.
    takes: Mutex<Option<usize>>,
    /// It takes a tombstone and serves the content all the same.
    keeps: Mutex<bool>,
    /// It answers, and refuses this agent every call.
    denies: Mutex<bool>,
    calls: Mutex<Vec<String>>,
    /// The call, counted from 0, whose answer is lost, and whether nothing is
    /// answered, or done, after it.
    lose: Mutex<Option<(usize, bool)>>,
    /// Everything that was sent to it.
    got: Mutex<Vec<u8>>,
}

type Answer = (u16, Vec<u8>);

fn said(status: u16, body: serde_json::Value) -> Answer {
    (status, body.to_string().into_bytes())
}

impl Agora {
    async fn start() -> (Arc<Self>, url::Url) {
        let this = Arc::new(Self::default());
        this.keys.lock().unwrap().push(public(KEY));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let serves = this.clone();
        tokio::spawn(async move {
            while let Ok((sock, _)) = listener.accept().await {
                tokio::spawn(serves.clone().serve(sock));
            }
        });
        (this, url.parse().unwrap())
    }

    async fn serve(self: Arc<Self>, mut sock: tokio::net::TcpStream) {
        let mut got = Vec::new();
        let mut buf = vec![0u8; 65536];
        let (head, body) = loop {
            let n = sock.read(&mut buf).await.unwrap_or(0);
            if n == 0 {
                return;
            }
            got.extend_from_slice(&buf[..n]);
            let Some(at) = got.windows(4).position(|w| w == b"\r\n\r\n") else {
                continue;
            };
            let head = String::from_utf8_lossy(&got[..at]).into_owned();
            let length = head
                .lines()
                .filter_map(|l| l.split_once(": "))
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .map_or(0, |(_, n)| n.trim().parse().unwrap());
            if got.len() >= at + 4 + length {
                break (head, got[at + 4..].to_vec());
            }
        };
        self.got.lock().unwrap().extend_from_slice(&got);
        let mut line = head.lines().next().unwrap().split(' ');
        let (method, path) = (line.next().unwrap(), line.next().unwrap());
        let n = {
            let mut calls = self.calls.lock().unwrap();
            calls.push(format!("{method} {path}"));
            calls.len() - 1
        };
        let lose = *self.lose.lock().unwrap();
        if lose.is_some_and(|(at, gone)| gone && n > at) {
            return;
        }
        let (status, body) = self.answer(method, path, &body);
        if lose.is_some_and(|(at, _)| n == at) {
            return;
        }
        let head = format!(
            "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: \
             {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _ = sock.write_all(head.as_bytes()).await;
        let _ = sock.write_all(&body).await;
    }

    fn head(&self) -> serde_json::Value {
        let chain = self.chain.lock().unwrap();
        let head = chain.last().map(|e| {
            json!({ "entry_hash": e.entry_hash(), "seq": e.entry.seq, "updated_at": chrono::Utc::now() })
        });
        json!({ "head": head, "takes_acts": !*self.says_off.lock().unwrap() })
    }

    fn act_allowed(&self, act: &SignedStateAct) -> Result<(), Answer> {
        if *self.off.lock().unwrap() {
            return Err(said(
                428,
                json!({ "error": "off", "code": "acts_not_taken" }),
            ));
        }
        let site = PasskeySite {
            rp_id: String::new(),
            origins: vec![],
        };
        let key = *act.verify(&site).unwrap();
        if !self.keys.lock().unwrap().contains(&key) {
            return Err(said(
                403,
                json!({ "error": "not theirs", "code": "act_not_authorised" }),
            ));
        }
        if *self.too_new.lock().unwrap() {
            return Err(said(
                403,
                json!({ "error": "new", "code": "act_key_too_new", "until": "2027-01-04T05:06:00Z" }),
            ));
        }
        Ok(())
    }

    fn answer(&self, method: &str, path: &str, body: &[u8]) -> Answer {
        if *self.denies.lock().unwrap() {
            return said(401, json!({ "error": "who is that" }));
        }
        let route = path.rsplit("/api/state/").next().unwrap();
        let sha = || -> Sha256Hex { route.rsplit('/').next().unwrap().parse().unwrap() };
        match (method, route.split(['/', '?']).next().unwrap()) {
            ("GET", "head") => said(200, self.head()),
            ("GET", "entries") => {
                let entries: Vec<_> = self
                    .chain
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|e| {
                        let mut v = serde_json::to_value(e).unwrap();
                        v["id"] = json!(uuid::Uuid::nil());
                        v["received_at"] = json!(chrono::Utc::now());
                        v
                    })
                    .collect();
                said(200, json!({ "entries": entries, "next_after": null }))
            }
            ("GET", "blobs") if self.erased.lock().unwrap().contains(&sha()) => {
                said(410, json!({ "error": "erased", "code": "blob_erased" }))
            }
            ("GET", "blobs") => match self.blobs.lock().unwrap().get(&sha()) {
                Some(b) => (200, b.clone()),
                None => said(404, json!({ "error": "no such blob" })),
            },
            ("PUT", "blobs") => {
                if self.erased.lock().unwrap().contains(&sha()) {
                    return said(410, json!({ "error": "erased", "code": "blob_erased" }));
                }
                self.blobs.lock().unwrap().insert(sha(), body.to_vec());
                said(
                    200,
                    json!({ "id": uuid::Uuid::nil(), "sha256": sha(), "size_bytes": body.len() }),
                )
            }
            ("POST", "erase_check") => {
                let asked: serde_json::Value = serde_json::from_slice(body).unwrap();
                let act = serde_json::from_value(asked["act"].clone()).unwrap();
                match self.act_allowed(&act) {
                    Ok(()) => said(200, json!({ "held": [], "erased": [], "unknown": [] })),
                    Err(no) => no,
                }
            }
            ("POST", "entries") => {
                let sent: PostStateEntryPayload = {
                    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
                    let part = |k: &str| v.get(k).cloned().unwrap_or_default();
                    serde_json::from_value(json!({
                        "entry": part("entry"), "act": part("act"), "erased_by": part("erased_by"),
                    }))
                    .unwrap()
                };
                self.take(sent)
            }
            other => panic!("{other:?}"),
        }
    }

    fn take(&self, sent: PostStateEntryPayload) -> Answer {
        let e = &sent.entry.entry;
        // Taken before: the answer was lost
        if self.chain.lock().unwrap().last() == Some(&sent.entry) {
            return said(
                200,
                json!({ "id": uuid::Uuid::nil(), "head": self.head()["head"] }),
            );
        }
        let head = self.chain.lock().unwrap().last().map(|e| e.entry_hash());
        if e.prev_hash != head {
            return said(409, self.head());
        }
        if (e.target.is_some()) && *self.off.lock().unwrap() {
            return said(428, json!({ "error": "off", "code": "acts_not_taken" }));
        }
        if let Some(by) = &sent.erased_by {
            if let Err(no) = self.act_allowed(&by.act) {
                return no;
            }
            let sha = e.blob.as_ref().unwrap().sha256;
            self.erased.lock().unwrap().insert(sha);
            self.blobs.lock().unwrap().remove(&sha);
        }
        if e.kind == StateEntryKind::Snapshot && e.target.is_some() {
            let Some(act) = &sent.act else {
                return said(400, json!({ "error": "no act came with it" }));
            };
            act.fits(e).unwrap();
            if let Err(no) = self.act_allowed(act) {
                return no;
            }
        }
        if e.kind == StateEntryKind::Deleted {
            let act = sent.act.as_ref().expect("a tombstone comes with its act");
            act.fits(e).unwrap();
            if let Err(no) = self.act_allowed(act) {
                return no;
            }
            if let Some(n) = &mut *self.takes.lock().unwrap() {
                if *n == 0 {
                    let no = json!({ "error": "not theirs", "code": "act_not_authorised" });
                    return said(403, no);
                }
                *n -= 1;
            }
            let chain = self.chain.lock().unwrap();
            for old in chain.iter().filter(|_| !*self.keeps.lock().unwrap()) {
                if old.entry_hash() == e.target.unwrap()
                    || (old.entry.kind == StateEntryKind::Reencoded && old.entry.target == e.target)
                {
                    let sha = old.entry.blob.as_ref().unwrap().sha256;
                    self.blobs.lock().unwrap().remove(&sha);
                    self.erased.lock().unwrap().insert(sha);
                }
            }
        }
        let made = json!({
            "id": uuid::Uuid::nil(),
            "head": { "entry_hash": sent.entry.entry_hash(), "seq": e.seq, "updated_at": chrono::Utc::now() },
        });
        self.chain.lock().unwrap().push(sent.entry);
        said(200, made)
    }
}

const KEY: u8 = 0x41;
const OTHER_KEY: u8 = 0x42;

fn public(key: u8) -> OperatorPublicKey {
    OperatorPublicKey::Ed25519(signing_key_from_bytes(&[key; 32]).verifying_key())
}

/// Signs as `agora-operator sign-act` does, with a key here.
struct Key(u8);

#[async_trait::async_trait]
impl Signs for Key {
    async fn sign(&self, asked: &ActToSign) -> anyhow::Result<ActProof> {
        let signer = SoftwareKeySigner::new(signing_key_from_bytes(&[self.0; 32]));
        let signature = signer.sign(&asked.act.signing_bytes()).await?;
        Ok(ActProof::Key {
            public_key: signer.public_key(),
            signature: signature.into(),
        })
    }
}

/// Types what it is told to, or something else, and keeps what it was shown.
struct Typist {
    does: bool,
    /// The files it has deleted, of those in no version.
    deletes: Vec<&'static str>,
    /// Those it has shown to the agent all the same.
    shows: Vec<&'static str>,
    /// Where whoever types it stops the program instead.
    stops: Option<&'static str>,
    shown: Mutex<String>,
}

impl Typist {
    fn new(does: bool) -> Self {
        Self {
            does,
            deletes: Vec::new(),
            shows: Vec::new(),
            stops: None,
            shown: Mutex::default(),
        }
    }
}

impl Hand for Typist {
    fn say(&self, text: &str) {
        self.shown.lock().unwrap().push_str(&format!("{text}\n"));
    }
    fn types(&self, phrase: &str) -> anyhow::Result<bool> {
        Ok(match phrase.strip_prefix("delete ") {
            Some(file) if self.stops == Some(file) => anyhow::bail!("stopped"),
            Some(file) => self.deletes.contains(&file),
            None => match phrase.strip_prefix("show ") {
                Some(file) => self.shows.contains(&file),
                None => self.does,
            },
        })
    }
}

struct Fleet {
    root: TestDir,
    id: AgentId,
    keys: KeyStore,
    dir: PathBuf,
    agora: Arc<Agora>,
    api: crate::sealed::api::GuardedClient,
    outbox: AgoraOutbox<SealedEnrolment>,
    hand: Typist,
    recovered: Option<crate::consent::memory_restore::RestoreOffer>,
    logs: Option<super::prompt_logs::Dirs>,
}

impl Fleet {
    /// Genesis 0, version 1 (tiny), 2 (whole), and 3 to 6, differences
    /// against 2. The name is in 2 and 3. What uploads is on Agora.
    async fn new(uploads: bool) -> Self {
        let this = Self::with(uploads, |n| n == 2 || n == 3).await;
        if uploads {
            this.send().await;
        }
        this
    }

    /// With nobody's keys in the runner's configuration.
    async fn unlisted(uploads: bool) -> Self {
        let this = Self::new(uploads).await;
        Self {
            api: this.api.knowing(None),
            ..this
        }
    }

    async fn with(uploads: bool, name: impl Fn(usize) -> bool) -> Self {
        let root = TestDir::in_memory("memory");
        let (id, keys, dir) = match uploads {
            true => check::tests::enrolled(&root).await,
            false => check::tests::enrolled_local(&root).await,
        };
        let (agora, url) = Agora::start().await;
        let client = Client::new(url).unwrap();
        let enrolment = Arc::new(SealedEnrolment::new(
            root.join("state"),
            root.join("secrets"),
        ));
        let this = Self {
            api: crate::sealed::api::guarded(client.clone(), enrolment.clone())
                .knowing(Some(vec![public(KEY)].into())),
            outbox: AgoraOutbox::new(client, root.join("state"), enrolment),
            hand: Typist::new(true),
            recovered: None,
            logs: None,
            root,
            id,
            keys,
            dir,
            agora,
        };
        for n in 2..=6 {
            save(&this.root, id, state(n, name(n))).await;
        }
        this
    }

    fn env<'a>(&'a self, state_dir: &'a std::path::Path) -> Env<'a> {
        Env {
            state_dir,
            keys: &self.keys,
            api: &self.api,
            outbox: &self.outbox,
            recovered: self.recovered.as_ref(),
            logs: self.logs.as_ref(),
        }
    }

    fn state_dir(&self) -> PathBuf {
        self.root.join("state")
    }

    async fn send(&self) {
        self.outbox.drain(self.id).await.unwrap();
    }

    async fn restore(&self, version: &str) -> anyhow::Result<bring_back::Restored> {
        let state_dir = self.state_dir();
        let env = self.env(&state_dir);
        bring_back::run(
            &env,
            self.id,
            &version.parse().unwrap(),
            &why(),
            &Operator {
                id: OperatorId::from(uuid::Uuid::from_u128(9)),
                signs: &Key(KEY),
            },
            &self.hand,
        )
        .await
    }

    async fn find(&self, lines: bool) -> anyhow::Result<look::Looked> {
        let state_dir = self.state_dir();
        let env = self.env(&state_dir);
        look::find(&env, self.id, &words(), &why(), lines).await
    }

    fn seal(&self) -> AgentSeal {
        AgentSeal::new(&self.dir, self.id)
    }

    async fn line(&self) -> Vec<SignedStateEntry> {
        let head = self.seal().head().await.unwrap().unwrap();
        crate::sealed::version::verified_line(&self.seal(), &self.keys, &self.api, self.id, &head)
            .await
            .unwrap()
    }

    /// Every file, by its path and content, but for locks.
    fn files(&self) -> Vec<(PathBuf, Vec<u8>)> {
        fn all(dir: &std::path::Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
            for f in std::fs::read_dir(dir).unwrap() {
                let p = f.unwrap().path();
                match p.is_dir() {
                    true => all(&p, out),
                    false if p.extension().is_some_and(|x| x == "lock") => {}
                    false => out.push((p.clone(), std::fs::read(&p).unwrap())),
                }
            }
        }
        let mut out = Vec::new();
        all(&self.root, &mut out);
        out.sort();
        out
    }

    /// The runner's next start: the agent runs, on `n`'s state, and reads
    /// `seat`.
    async fn starts(&self, n: usize, name: bool) -> (Vec<String>, check::Found) {
        let now = agora_agentkit::state::storage::plaintext_hash(&state(n, name));
        let (out, found) = check::check_vouched(
            &self.dir,
            self.id,
            &now,
            Sizes::of(&state(n, name)),
            &self.keys,
            &self.api,
            None,
            None,
        )
        .await;
        let Outcome::Run { seat, hold, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(hold, None);
        (seat, found)
    }
}

fn holds(bytes: &[u8]) -> bool {
    let text = String::from_utf8_lossy(bytes).to_lowercase();
    text.contains("mustermann")
}

/// Whatever Agora doesn't take, an agent that is busy, not one, or stopped:
/// nothing is written.
#[tokio::test]
async fn going_back_is_refused_before_anything_is_written() {
    let f = Fleet::new(true).await;
    let before = f.files();
    let refused = async |says: &str| {
        let e = format!("{:#}", f.restore("4").await.err().unwrap());
        assert!(e.contains(says), "{e}");
        assert_eq!(f.files(), before, "{says}");
    };
    *f.agora.says_off.lock().unwrap() = true;
    refused("AGORA_STATE_ERASURES").await;
    *f.agora.says_off.lock().unwrap() = false;
    *f.agora.keys.lock().unwrap() = Vec::new();
    refused("isn't one of the agent's operator's").await;
    *f.agora.keys.lock().unwrap() = vec![public(KEY)];
    let held = crate::sealed::session::agent_lock(&f.state_dir(), f.id).unwrap();
    refused("held by another process").await;
    let e = f.find(true).await.err().unwrap().to_string();
    assert!(e.contains("held by another process"), "{e}");
    drop(held);
    let journal = f.dir.join("session_journal.jsonl");
    std::fs::write(&journal, b"{}\n").unwrap();
    let e = f.find(false).await.err().unwrap().to_string();
    assert!(e.contains("session in progress"), "{e}");
    std::fs::remove_file(&journal).unwrap();
    let chained = f.dir.join("sealed/chained");
    let bytes = std::fs::read(&chained).unwrap();
    std::fs::remove_file(&chained).unwrap();
    let e = f.restore("4").await.err().unwrap().to_string();
    assert!(e.contains("isn't the directory of an agent"), "{e}");
    std::fs::write(&chained, bytes).unwrap();
    crate::sealed::stop::stop(&f.state_dir(), &f.keys, f.id, "It asked")
        .await
        .unwrap();
    let e = f.restore("4").await.err().unwrap().to_string();
    assert!(e.contains("uploads are stopped"), "{e}");
    let no = Fleet {
        hand: Typist::new(false),
        ..Fleet::new(true).await
    };
    let before = no.files();
    let e = no.restore("4").await.err().unwrap().to_string();
    assert!(e.contains("not confirmed"), "{e}");
    assert_eq!(no.files(), before);
}

/// Everything is looked into: versions, archives, a save never finished. The
/// agent is told, with its reason; the words are written nowhere.
#[tokio::test]
async fn a_search_looks_everywhere_and_the_agent_is_told() {
    let f = Fleet::new(true).await;
    let start = f.starts(6, false).await.0;
    // A save cut before its commit
    save(&f.root, f.id, state(7, true)).await;
    let item = f.seal().outbox().await.unwrap().pop().unwrap();
    let outbox = f.dir.join("sealed/outbox");
    let name = |x: &str| outbox.join(format!("{:020}.{x}", item.ord));
    std::fs::rename(name("json"), name("tmp")).unwrap();
    let head = HeadRef {
        entry_hash: item.entry.entry.prev_hash.unwrap(),
        seq: 6,
    };
    let path = f.dir.join("sealed/head.json");
    let mut file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    file["head"] = json!(head);
    file["next_ord"] = json!(item.ord);
    std::fs::write(&path, file.to_string()).unwrap();
    let sealed_before: Vec<_> = f.files();
    let looked = f.find(false).await.unwrap();
    let report = looked.report(false);
    assert!(!holds(report.as_bytes()), "{report}");
    for says in [
        "version 2 (head ",
        "version 3 (head ",
        "never finished, numbered 7",
        "state.json, the state",
    ] {
        assert!(report.contains(says), "{says}: {report}");
    }
    assert_eq!(report.matches("state.20").count(), 2, "{report}");
    assert!(looked.unread.is_empty());
    assert_eq!(looked.heads().len(), 2);
    let after: Vec<_> = f
        .files()
        .into_iter()
        .filter(|(p, _)| !p.ends_with("operator_told.json"))
        .collect();
    assert_eq!(after, sealed_before, "it changes nothing else");
    let shown = f.find(true).await.unwrap().report(true);
    assert!(
        shown.contains(&format!("| I talked to {NAME} today.")),
        "{shown}"
    );
    let told = told::line(&told::load(&f.dir).unwrap()).unwrap();
    for says in [
        WHY,
        "not the text",
        "was shown the lines",
        "tell your operator",
    ] {
        assert!(told.contains(says), "{says}: {told}");
    }
    assert!(!holds(told.as_bytes()));
    assert!(
        start
            .iter()
            .all(|s| !s.contains("searched your saved history"))
    );
    // A reason that repeats it is refused, before anything
    let state_dir = f.state_dir();
    let env = f.env(&state_dir);
    let reason = ActReason::new(format!("about {NAME}")).unwrap();
    let e = look::find(&env, f.id, &words(), &reason, false)
        .await
        .err()
        .unwrap();
    assert!(!holds(format!("{e:#}").as_bytes()), "{e:#}");
}

/// The steps of a restore, in order. From the third on Agora can have it.
const BACK_CUTS: [&str; 5] = [
    "bring-back:pending",
    "bring-back:prepared",
    "bring-back:finished",
    "bring-back:told",
    "bring-back:rostered",
];

/// An earlier version becomes the newest, and nothing goes. Cut anywhere, it
/// is one new version, told once.
#[tokio::test]
async fn an_earlier_version_is_brought_back_once() {
    let cuts = std::iter::once(None).chain(BACK_CUTS.map(Some));
    let cuts: Vec<Option<&str>> = cuts.collect();
    for uploads in [true, false] {
        for &cut in &cuts {
            let f = Fleet::new(uploads).await;
            if let Some(cut) = cut {
                crash::at(cut);
                let e = format!("{:#}", f.restore("5").await.err().unwrap());
                assert!(e.contains(cut), "{cut}: {e}");
                if f.seal().is_erasing().await.unwrap() {
                    assert_eq!(cut, "bring-back:prepared");
                    let e = format!("{:#}", f.restore("4").await.err().unwrap());
                    assert!(e.contains("version 5 is being brought back"), "{e}");
                }
            }
            let done = f.restore("5").await.unwrap();
            assert_eq!((done.head.seq, done.from.seq), (7, 5), "{cut:?}");
            let line = f.line().await;
            assert_eq!(line.len(), 8, "{cut:?}");
            let k = f.keys.seal_keys(f.id).unwrap();
            for n in 2..=6 {
                let v = f
                    .seal()
                    .open_version(&k, &line, &line[n].entry_hash())
                    .await;
                assert_eq!(v.unwrap().state, state(n, n == 2 || n == 3));
            }
            let (seat, found) = f.starts(5, false).await;
            assert_eq!(found.unopenable, None);
            let seat = seat.join("\n");
            assert!(
                seat.contains("brought back version 5 (head ") && seat.contains(WHY),
                "{seat}"
            );
            assert_eq!(told::load(&f.dir).unwrap().len(), 1);
            if uploads {
                assert_eq!(f.agora.chain.lock().unwrap().len(), 8);
            }
        }
    }
    // Not the newest
    let f = Fleet::new(false).await;
    let e = format!("{:#}", f.restore("6").await.err().unwrap());
    assert!(e.contains("the state the agent has now"), "{e}");
}

/// The runner's start instead: what was taken is the agent's state, and it is
/// told; before that, nothing happened. It runs and saves.
#[tokio::test]
async fn a_start_settles_a_restore_cut_anywhere() {
    for uploads in [true, false] {
        for (n, cut) in BACK_CUTS.into_iter().enumerate() {
            let f = Fleet::new(uploads).await;
            let before = f.files();
            crash::at(cut);
            f.restore("5").await.err().unwrap();
            let settled = f.at_start().await;
            assert_eq!(
                matches!(settled, erase::AtStart::Nothing),
                // Nothing was sealed yet, or all is done
                n == 0 || n >= 3 && !matches!(cut, "bring-back:told"),
                "{cut}: {settled:?}"
            );
            assert!(!f.seal().is_erasing().await.unwrap());
            assert!(!bring_back::is_pending(&f.seal()).unwrap(), "{cut}");
            // Kept only here, the act counts as it is
            let done = n >= 2 || (n == 1 && !uploads);
            if !done {
                assert_eq!(f.files(), before, "{cut}");
            }
            let (seat, _) = f.starts(if done { 5 } else { 6 }, false).await;
            assert_eq!(
                seat.join("\n").contains("brought back version 5"),
                done,
                "{cut}"
            );
            assert_eq!(told::load(&f.dir).unwrap().len(), usize::from(done));
            assert!(matches!(f.at_start().await, erase::AtStart::Nothing));
            save(&f.root, f.id, state(7, false)).await;
            assert!(f.seal().seal_failed().await.unwrap().is_none(), "{cut}");
            f.starts(7, false).await;
        }
    }
}

/// Any one answer of Agora's lost, or none from then on: the command goes on
/// when it is run again, or the start settles it.
#[tokio::test]
async fn an_answer_lost_in_a_restore_is_made_up_for() {
    let calls = {
        let f = Fleet::new(true).await;
        let before = f.agora.calls.lock().unwrap().len();
        f.restore("5").await.unwrap();
        before..f.agora.calls.lock().unwrap().len()
    };
    assert!(calls.len() > 4, "{calls:?}");
    let one = async |lost: usize, start: bool| {
        let f = Fleet::new(true).await;
        let before = f.files();
        *f.agora.lose.lock().unwrap() = Some((lost, true));
        let done = f.restore("5").await;
        let erasing = f.seal().is_erasing().await.unwrap();
        if erasing {
            let settled = f.at_start().await;
            assert!(
                matches!(settled, erase::AtStart::Unfinished(_)),
                "{lost}: {settled:?}"
            );
        }
        *f.agora.lose.lock().unwrap() = None;
        if done.is_err() && !erasing {
            assert_eq!(f.files(), before, "{lost}: nothing was begun");
        }
        if erasing && start {
            let settled = f.at_start().await;
            assert!(matches!(settled, erase::AtStart::Settled(_)), "{settled:?}");
            let line = f.line().await;
            assert_eq!(*f.agora.chain.lock().unwrap(), line, "{lost}");
            let back = line.len() == 8;
            f.starts(if back { 5 } else { 6 }, false).await;
            assert_eq!(told::load(&f.dir).unwrap().len(), usize::from(back));
        }
        f.restore("5").await.unwrap();
        let line = f.line().await;
        assert_eq!((line.len(), line[7].entry.seq), (8, 7), "{lost}");
        assert_eq!(*f.agora.chain.lock().unwrap(), line, "{lost}");
        f.starts(5, false).await;
        assert_eq!(told::load(&f.dir).unwrap().len(), 1, "{lost}");
    };
    std::thread::scope(|threads| {
        for lost in calls {
            for start in [false, true] {
                threads.spawn(move || {
                    tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .unwrap()
                        .block_on(one(lost, start))
                });
            }
        }
    });
}

/// An agent nothing was done to reads what it read before; after a search,
/// only that it was searched, once.
#[tokio::test]
async fn where_nothing_was_done_nothing_is_said() {
    let f = Fleet::new(true).await;
    let (before, _) = f.starts(6, false).await;
    f.find(false).await.unwrap();
    assert_eq!(f.starts(6, false).await.0.len(), before.len() + 1);
    let text = told::line(&told::load(&f.dir).unwrap()).unwrap();
    told::shown(&f.dir, &text).unwrap();
    assert_eq!(f.starts(6, false).await.0, before);
}

/// The words, and what the versions say, are in no log line. In a process of
/// its own: tests that run beside it decide what is logged at all.
#[test]
fn no_log_line_holds_the_words_or_a_reason() {
    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "--ignored",
            "sealed::memory::tests::the_log_of_every_command",
        ])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&done.stdout);
    assert!(done.status.success() && said.contains("1 passed"), "{said}");
}

#[tokio::test]
#[ignore = "run by no_log_line_holds_the_words_or_a_reason"]
async fn the_log_of_every_command() {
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
    let log = log.0.lock().unwrap().clone();
    let text = String::from_utf8_lossy(&log);
    assert!(text.contains("operator_memory_restore"), "{}", text.len());
    assert!(!holds(&log) && !text.contains(WHY) && !text.contains("made-up thread"));
}

/// The message has nothing but what was typed, and goes once the operator
/// typed it out.
#[tokio::test]
async fn the_agent_is_asked_in_the_operators_words() {
    let (id, server) = (AgentId::new(), "https://example.org/".parse().unwrap());
    let typed = "A post of 12 December quoted somebody's address.";
    let sent = Mutex::new(Vec::new());
    let ask = async |typed: &str, hand: &Typist| {
        ask::run(id, &server, typed, hand, async |body: &str| {
            sent.lock().unwrap().push(body.to_string());
            Ok(())
        })
        .await
    };
    let no = Typist::new(false);
    ask(typed, &no).await.unwrap_err();
    assert!(no.shown.lock().unwrap().contains(&ask::message(typed)));
    ask(" ", &Typist::new(true)).await.unwrap_err();
    assert!(sent.lock().unwrap().is_empty());
    ask(typed, &Typist::new(true)).await.unwrap();
    assert_eq!(*sent.lock().unwrap(), [ask::message(typed)]);
}

/// The program that signs is started with nothing private in its arguments,
/// and what it answers has to be a signature of that very act.
#[tokio::test]
async fn the_operators_program_is_handed_the_act_and_checked() {
    use super::cli::OperatorProgram;
    use std::os::unix::fs::PermissionsExt as _;
    let f = Fleet::new(false).await;
    let program = f.root.join("operator");
    let install = |script: &str| {
        std::fs::write(&program, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o700)).unwrap();
        OperatorProgram::at(program.clone())
    };
    let restore = async |signs: &dyn Signs| {
        let state_dir = f.state_dir();
        let env = f.env(&state_dir);
        let operator = Operator {
            id: OperatorId::from(uuid::Uuid::from_u128(9)),
            signs,
        };
        bring_back::run(
            &env,
            f.id,
            &"5".parse().unwrap(),
            &why(),
            &operator,
            &f.hand,
        )
        .await
    };
    let line = f.line().await;
    let (args, input) = (f.root.join("args"), f.root.join("input"));
    let keeps = format!(
        "echo \"$@\" > '{}'; cat > '{}'",
        args.display(),
        input.display()
    );
    for (script, says) in [
        (format!("{keeps}; echo no >&2; exit 1"), "didn't do it"),
        (format!("{keeps}; echo nonsense"), "isn't a signature"),
    ] {
        let e = format!("{:#}", restore(&install(&script)).await.err().unwrap());
        assert!(e.contains(says) && !e.contains(WHY), "{e}");
    }
    assert_eq!(std::fs::read_to_string(&args).unwrap(), "--sudo sign-act\n");
    let asked: ActToSign = serde_json::from_slice(&std::fs::read(&input).unwrap()).unwrap();
    assert_eq!(asked.reason, why());
    // A good signature, but of the act before
    let old = serde_json::to_string(&Key(KEY).sign(&asked).await.unwrap()).unwrap();
    let e = restore(&install(&format!("cat > /dev/null; echo '{old}'"))).await;
    let e = format!("{:#}", e.err().unwrap());
    assert!(e.contains("isn't one of this act"), "{e}");
    let missing = OperatorProgram::at(f.root.join("nowhere"));
    let e = format!("{:#}", restore(&missing).await.err().unwrap());
    assert!(e.contains("has to be installed"), "{e}");
    assert_eq!(f.line().await, line);
    assert_eq!(restore(&Key(KEY)).await.unwrap().head.seq, 7);
}

#[test]
fn a_version_is_named_by_number_or_head() {
    assert_eq!("398".parse(), Ok(VersionName::Seq(398)));
    assert_eq!("AB12CD34".parse(), Ok(VersionName::Head("ab12cd34".into())));
    assert_eq!(
        "012345678901".parse(),
        Ok(VersionName::Head("012345678901".into()))
    );
    for bad in ["", "abc", "latest", "3-5"] {
        assert!(bad.parse::<VersionName>().is_err(), "{bad}");
    }
}

/// No flag confirms, takes the words, or names every agent.
#[test]
fn no_flag_says_yes_or_all() {
    use clap::{CommandFactory as _, Parser};
    fn cli_names(cli: &clap::Command) -> Vec<String> {
        let names = cli.get_subcommands().map(|c| c.get_name().to_string());
        names.filter(|n| n.starts_with("memory-")).collect()
    }
    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        _command: crate::sealed::cli::Command,
    }
    let mut cli = Cli::command();
    assert!(cli_names(&cli).len() >= 3);
    for name in cli_names(&cli) {
        let command = cli.find_subcommand_mut(name.as_str()).unwrap();
        let flags: Vec<_> = command
            .get_arguments()
            .filter_map(|a| a.get_long())
            .collect();
        for no in ["yes", "all", "words", "reason", "message", "force"] {
            assert!(!flags.contains(&no), "{name} --{no}");
        }
        assert!(command.get_positionals().next().is_none(), "{name}");
        println!("{}", command.render_long_help());
    }
}
