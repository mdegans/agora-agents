//! An agent over two generations of its state key.

use agora_agentkit::crypto::generate_keypair;
use agora_agentkit::envelope::{EncryptionPublicKey, generate_encryption_keypair};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::versions::Versions;

use std::result::Result;

use super::*;
use crate::sealed::api::fake::{FakeApi, Guarded, guarded};
use crate::sealed::check::tests::{enrolled, enrolled_local};
use crate::sealed::check::{self, Outcome};
use crate::sealed::keys::{STATE_KEY_FILE, recover_state_key, wrap_file};
use crate::sealed::props::{save, version};
use crate::sealed::restore::tests::on_agora;
use crate::sealed::{TestDir, crash};

const KEY: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";

/// What a runner from before the second form read `state_key.json` with.
#[derive(Serialize, Deserialize)]
struct Before {
    key_gen: u32,
    wrap_seq: u32,
    key: String,
}

fn key(n: u8) -> StateKey {
    StateKey::from_bytes(Zeroizing::new([n; 32]))
}

/// The keys and numbers a file holds, to compare.
fn held(file: &StateKeyFile) -> Vec<(u32, u32, [u8; 32])> {
    file.all()
        .iter()
        .map(|k| (k.key_gen, k.wrap_seq, *k.state_key().unwrap().expose()))
        .collect()
}

struct Agent {
    root: TestDir,
    id: AgentId,
    keys: KeyStore,
    dir: std::path::PathBuf,
    api: Guarded,
}

impl Agent {
    /// Genesis and version 1, sealed with generation 0, whose wrap is on
    /// Agora if it uploads.
    async fn new(uploads: bool) -> Self {
        let root = TestDir::in_memory("state-keys");
        let (id, keys, dir) = match uploads {
            true => enrolled(&root).await,
            false => enrolled_local(&root).await,
        };
        let secret = keys.ring().ensure_encryption_key(id).unwrap();
        let api = guarded(&root);
        let signing = keys.signing(id).unwrap();
        *api.public_key.lock().unwrap() = Some(signing.verifying_key());
        if uploads {
            let file = keys.state_key_file(id).unwrap().unwrap();
            let first = file.current().state_key().unwrap();
            let public = EncryptionPublicKey::from(&secret);
            let record = first.wrap(id, 0, 0, &public, &signing).unwrap();
            api.keys.lock().unwrap().push(record);
        }
        Self {
            root,
            id,
            keys,
            dir,
            api,
        }
    }

    /// Versions 1 and 2 under generation 0, 3 and 4 under generation 1, all
    /// on Agora if it uploads.
    async fn with_two(uploads: bool) -> Self {
        let a = Self::new(uploads).await;
        a.save(2).await;
        assert_eq!(a.add().await.unwrap(), 1);
        a.save(3).await;
        a.save(4).await;
        if uploads {
            a.upload().await;
        }
        a
    }

    async fn add(&self) -> anyhow::Result<u32> {
        add_generation(&self.root.join("state"), &self.keys, &self.api, self.id).await
    }

    async fn rotate(&self, signing: bool, encryption: bool) -> anyhow::Result<()> {
        let state_dir = self.root.join("state");
        crate::sealed::rotate::rotate_keys(
            &state_dir, &self.keys, &self.api, self.id, signing, encryption,
        )
        .await
        .map(drop)
    }

    async fn save(&self, n: usize) {
        save(&self.root, self.id, version(n)).await;
    }

    async fn upload(&self) {
        on_agora(self.fake(), &self.dir, self.id).await;
    }

    fn fake(&self) -> &FakeApi {
        &self.api
    }

    fn seal(&self) -> AgentSeal {
        AgentSeal::new(&self.dir, self.id)
    }

    fn file(&self) -> StateKeyFile {
        self.keys.state_key_file(self.id).unwrap().unwrap()
    }

    fn path(&self) -> std::path::PathBuf {
        self.keys.agent_dir(self.id).join(STATE_KEY_FILE)
    }

    /// The secrets tree is lost, and comes back from a backup that lacks the
    /// state keys and their wraps.
    fn lose_the_state_keys(&self) {
        let dir = self.keys.agent_dir(self.id);
        for name in [STATE_KEY_FILE.to_string(), wrap_file(0), wrap_file(1)] {
            let _ = std::fs::remove_file(dir.join(name));
        }
    }

    async fn recover(&self) -> anyhow::Result<Option<crate::sealed::keys::RecoveredStateKeys>> {
        recover_state_key(&self.keys, &self.dir, &self.api, self.id).await
    }

    async fn line(&self) -> Vec<SignedStateEntry> {
        check::local_entries(&self.seal()).await.unwrap()
    }

    /// The text of each version on the line, or why it doesn't open.
    async fn opened(&self) -> Vec<Result<serde_json::Value, String>> {
        let line = self.line().await;
        let k = self.keys.seal_keys(self.id).unwrap();
        let versions = Versions::of(&line);
        let seal = self.seal();
        // One opener, as the history and a comparison of two versions use it
        let mut opener = crate::sealed::version::Opener::new(vec![&seal], &self.api, &k);
        let mut out = Vec::new();
        for e in &line[1..] {
            let read = opener.open(&line, &versions, &e.entry).await;
            out.push(read.map(|o| o.state).map_err(|e| format!("{e:#}")));
        }
        out
    }

    async fn start(&self) -> Outcome {
        let state = agora_agentkit::reactor::FsStorage::new(self.root.join("state"));
        let now = agora_agentkit::reactor::Storage::load_raw(&state, self.id)
            .await
            .unwrap()
            .value;
        check::check(
            &self.dir,
            self.id,
            &agora_agentkit::state::storage::plaintext_hash(&now),
            Default::default(),
            &self.keys,
            &self.api,
        )
        .await
    }

    async fn starts_intact(&self) {
        let out = self.start().await;
        assert!(matches!(out, Outcome::Run { hold: None, .. }), "{out:?}");
    }

    fn records(&self) -> Vec<(u32, u32)> {
        let keys = self.api.keys.lock().unwrap();
        keys.iter().map(|r| (r.key_gen, r.wrap_seq)).collect()
    }
}

/// Today's file, byte for byte as an older runner wrote it: read, used to seal
/// and to open, and not touched. Written again, it is the same file.
#[tokio::test]
async fn a_file_with_one_key_is_read_as_it_is_and_never_rewritten() {
    let a = Agent::new(true).await;
    let was = a.file();
    let before = Before {
        key_gen: 0,
        wrap_seq: 0,
        key: was.current().key.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&before).unwrap();
    std::fs::write(a.path(), &bytes).unwrap();
    let stamp = || {
        use std::os::unix::fs::MetadataExt;
        let m = std::fs::metadata(a.path()).unwrap();
        (m.ino(), m.mtime(), m.mtime_nsec(), m.ctime_nsec())
    };
    let untouched = stamp();
    a.save(2).await;
    a.upload().await;
    a.starts_intact().await;
    assert_eq!(a.opened().await.len(), 2);
    assert_eq!(a.recover().await.unwrap(), None);
    assert_eq!(held(&a.file()), held(&was));
    assert_eq!(std::fs::read(a.path()).unwrap(), bytes);
    assert_eq!(stamp(), untouched);
    // And the first form is what one generation is written in
    a.keys.write_state_key(a.id, &a.file()).unwrap();
    assert_eq!(std::fs::read(a.path()).unwrap(), bytes);
}

#[test]
fn several_keys_round_trip_and_an_older_runner_refuses_them() {
    let root = TestDir::new("state-keys-form");
    let keys = KeyStore::new(root.path());
    let id = AgentId::new();
    keys.ring().insert(id, &generate_keypair().0).unwrap();
    let mut file = StateKeyFile::new(&key(1), 1, 4);
    file.insert(HeldKey::new(&key(0), 0, 2)).unwrap();
    file.insert(HeldKey::new(&key(2), 2, 0)).unwrap();
    assert!(file.insert(HeldKey::new(&key(9), 0, 2)).is_err());
    assert!(file.make_current(7).is_err());
    assert!(keys.create_state_key(id, &file).unwrap());
    let path = keys.agent_dir(id).join(STATE_KEY_FILE);
    let bytes = std::fs::read(&path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        json,
        serde_json::json!({ "format": 2, "current": 1, "keys": [
            { "key_gen": 0, "wrap_seq": 2, "key": "00".repeat(32) },
            { "key_gen": 1, "wrap_seq": 4, "key": "01".repeat(32) },
            { "key_gen": 2, "wrap_seq": 0, "key": "02".repeat(32) },
        ] })
    );
    // An older runner has no keys then, rather than one of them
    assert!(serde_json::from_slice::<Before>(&bytes).is_err());

    let back = keys.state_key_file(id).unwrap().unwrap();
    assert_eq!(held(&back), held(&file));
    assert_eq!(back.current().key_gen, 1);
    let ring = keys.seal_keys(id).unwrap().state_keys;
    assert_eq!((ring.current().0, ring.generations()), (1, vec![0, 1, 2]));
    for shown in [format!("{back:?}"), format!("{ring:?}")] {
        assert!(!shown.contains("0101"), "{shown}");
    }
}

/// What can't be right is refused whole, without its text, and never replaced.
#[test]
fn a_file_that_is_not_right_is_refused_and_kept() {
    let root = TestDir::new("state-keys-bad");
    let keys = KeyStore::new(root.path());
    let id = AgentId::new();
    keys.ring().insert(id, &generate_keypair().0).unwrap();
    let dir = keys.agent_dir(id);
    let one = |g: u32| format!(r#"{{"key_gen":{g},"wrap_seq":0,"key":"{KEY}"}}"#);
    let several = |current: u32, all: &[String]| {
        let all = all.join(",");
        format!(r#"{{"format":2,"current":{current},"keys":[{all}]}}"#)
    };
    let bad = [
        (several(3, &[one(0), one(1)]), "not among its keys"),
        (several(0, &[]), "not among its keys"),
        (several(1, &[one(0), one(0), one(1)]), "0 is held already"),
        (several(1, &[one(1), one(1)]), "1 is held already"),
        (several(0, &[one(0)]).replace(":2,", ":3,"), "a newer one"),
        (format!(r#"{{"key_gen":"{KEY}"}}"#), "not a state key file"),
        (one(0)[..40].to_string(), "not a state key file"),
    ];
    for (text, why) in &bad {
        std::fs::write(dir.join(STATE_KEY_FILE), text).unwrap();
        let e = keys.state_key_file(id).unwrap_err().to_string();
        assert!(e.contains(why) && !e.contains(&KEY[..8]), "{text}: {e}");
        assert!(keys.seal_keys(id).is_none());
        let new = StateKeyFile::new(&key(1), 0, 0);
        assert!(keys.write_state_key(id, &new).is_err(), "{text}");
        let there = std::fs::read(dir.join(STATE_KEY_FILE)).unwrap();
        assert_eq!(there, text.as_bytes());
    }
    // One of several malformed: none of them, rather than the others
    let text = several(1, &[one(0).replace("00112233", "zz"), one(1)]);
    std::fs::write(dir.join(STATE_KEY_FILE), &text).unwrap();
    assert!(keys.seal_keys(id).is_none());
    let file = keys.state_key_file(id).unwrap().unwrap();
    let e = file.keyring().unwrap_err().to_string();
    assert!(e.contains("generation 0") && !e.contains("4455"), "{e}");
}

/// What a runner does that can't read the keys (an older one, on several):
/// the agent's state is saved and recorded as not sealed, the sealed history
/// and the keys stay as they are, and once the keys can be read the agent is
/// in step again.
#[tokio::test]
async fn a_runner_that_cannot_read_the_keys_loses_nothing() {
    let a = Agent::with_two(true).await;
    let bytes = std::fs::read(a.path()).unwrap();
    let unknown = String::from_utf8(bytes.clone())
        .unwrap()
        .replace("\"format\": 2", "\"format\": 3");
    std::fs::write(a.path(), &unknown).unwrap();
    let line = a.line().await;
    a.save(5).await;
    assert!(a.seal().seal_failed().await.unwrap().is_some());
    assert_eq!(a.line().await, line);
    assert!(a.recover().await.is_err(), "nor is it taken for missing");
    assert!(a.add().await.is_err());
    assert_eq!(std::fs::read(a.path()).unwrap(), unknown.as_bytes());

    std::fs::write(a.path(), &bytes).unwrap();
    a.save(6).await;
    a.upload().await;
    a.starts_intact().await;
    let opened = a.opened().await;
    assert_eq!(opened.last().unwrap().as_ref().unwrap(), &version(6));
}

/// No write loses a key that is there.
#[test]
fn a_write_never_drops_a_generation() {
    let root = TestDir::new("state-keys-drop");
    let keys = KeyStore::new(root.path());
    let id = AgentId::new();
    let mut two = StateKeyFile::new(&key(1), 1, 0);
    two.insert(HeldKey::new(&key(0), 0, 0)).unwrap();
    keys.write_state_key(id, &two).unwrap();
    let mut other = StateKeyFile::new(&key(1), 1, 0);
    for lacks in [StateKeyFile::new(&key(1), 1, 5), {
        other.insert(HeldKey::new(&key(7), 0, 0)).unwrap();
        other
    }] {
        let e = keys.write_state_key(id, &lacks).unwrap_err().to_string();
        assert!(e.contains("not written"), "{e}");
        let there = keys.state_key_file(id).unwrap().unwrap();
        assert_eq!(held(&there), held(&two));
    }
    two.name_wrap(0, 3);
    keys.write_state_key(id, &two).unwrap();
    assert_eq!(held(&keys.state_key_file(id).unwrap().unwrap()), held(&two));
}

/// Every version opens, the history has them all, and the next start is
/// intact; also after a signing and encryption key rotation.
#[tokio::test]
async fn a_history_over_two_generations_is_whole() {
    for uploads in [true, false] {
        let a = Agent::with_two(uploads).await;
        let gens: Vec<u32> = a.line().await.iter().map(|e| e.entry.key_gen).collect();
        assert_eq!(gens, [0, 0, 0, 1, 1]);
        a.starts_intact().await;
        for rotated in [false, true] {
            if rotated {
                a.rotate(true, true).await.unwrap();
                a.starts_intact().await;
            }
            let opened = a.opened().await;
            assert_eq!(opened.len(), 4);
            for (n, read) in opened.into_iter().enumerate().skip(1) {
                assert_eq!(read.unwrap(), version(n + 1));
            }
            let state_dir = a.root.join("state");
            let history = crate::sealed::history::resolve(
                &state_dir,
                &a.keys,
                &a.api,
                a.id,
                &mut Default::default(),
            )
            .await
            .unwrap();
            assert!(history.left_out.is_empty(), "{:?}", history.left_out);
            assert!(history.versions.iter().all(|v| v.unopened.is_none()));
        }
    }
}

/// Everything but the signing and encryption keys is lost, and comes back:
/// both generations, the state, and a save after it.
#[tokio::test]
async fn a_lost_directory_and_lost_state_keys_come_back() {
    let a = Agent::with_two(true).await;
    // The wraps are to a retired key and to the current one
    a.rotate(true, true).await.unwrap();
    let was = held(&a.file());
    assert_eq!(was.iter().map(|k| k.1).collect::<Vec<_>>(), [1, 1]);
    a.lose_the_state_keys();
    std::fs::rename(&a.dir, a.root.join("lost")).unwrap();
    let state_dir = a.root.join("state");
    let done = crate::sealed::restore::restore(&state_dir, &a.keys, &a.api, a.id, None, false)
        .await
        .unwrap();
    let recovered = done.recovered_key.unwrap();
    assert_eq!(recovered.recovered, [(0, 1), (1, 1)]);
    assert_eq!((recovered.current, recovered.lost.len()), (1, 0));
    assert_eq!(held(&a.file()), was);
    a.starts_intact().await;
    a.save(5).await;
    let newest = a.seal().outbox().await.unwrap().pop().unwrap();
    assert_eq!(newest.entry.entry.key_gen, 1);
}

/// A rotation of the encryption key wraps every generation again, also cut
/// between any two of its files, and the wraps alone bring both back.
#[tokio::test]
async fn a_rotation_wraps_every_generation() {
    for uploads in [true, false] {
        for cut in [None, Some("wrap:kept"), Some("wrap:posted")] {
            if !uploads && cut == Some("wrap:posted") {
                continue;
            }
            // Cut at the first generation, or at the second
            for first in [true, false] {
                let a = Agent::with_two(uploads).await;
                let was = held(&a.file());
                if let Some(cut) = cut {
                    if !first {
                        // The first was done by an attempt cut after it
                        crash::at("wrap:kept");
                        assert!(a.rotate(false, true).await.is_err());
                        let next = a.keys.next_secrets(a.id).unwrap().unwrap();
                        let secret = next.encryption().unwrap().unwrap();
                        let signing = a.keys.signing(a.id).unwrap();
                        let mut w =
                            Wrapping::new(&a.keys, &a.api, a.id, &secret, &signing, uploads);
                        let mut file = a.file();
                        let r = w.kept_or_new(&file, 0, 1).await.unwrap();
                        if uploads {
                            w.post(&r).await.unwrap();
                        }
                        file.name_wrap(0, r.wrap_seq);
                        a.keys.write_state_key(a.id, &file).unwrap();
                    }
                    crash::at(cut);
                    assert!(a.rotate(false, true).await.is_err());
                    // Both keys are there whatever was written
                    let now = held(&a.file());
                    let same = |k: &[(u32, u32, [u8; 32])]| -> Vec<_> {
                        k.iter().map(|k| (k.0, k.2)).collect()
                    };
                    assert_eq!(same(&now), same(&was), "{cut:?}");
                }
                a.rotate(false, true).await.unwrap();
                let now = held(&a.file());
                for (was, now) in was.iter().zip(&now) {
                    let again = (was.0, was.1 + 1, was.2);
                    assert_eq!(*now, again, "{uploads} {cut:?} {first}");
                }
                // Each opens with the new key alone
                let secret = a.keys.encryption(a.id).unwrap();
                for (key_gen, wrap_seq, key) in now {
                    let r = a.keys.wrap_record(a.id, key_gen).unwrap().unwrap();
                    assert_eq!((r.key_gen, r.wrap_seq), (key_gen, wrap_seq));
                    assert_eq!(StateKey::unwrap(&r, &secret).unwrap().expose(), &key);
                    assert_eq!(a.api.keys.lock().unwrap().contains(&r), uploads);
                }
                assert_eq!(a.records().len(), if uploads { 4 } else { 0 });
            }
        }
    }
}

/// One generation whose wraps nothing here opens: the other comes back, and
/// that one is named, with what is sealed with it.
#[tokio::test]
async fn a_generation_that_cannot_be_recovered_is_named() {
    let a = Agent::with_two(true).await;
    let signing = a.keys.signing(a.id).unwrap();
    // Generation 0 was only ever wrapped to a key that is gone
    let (_, gone) = generate_encryption_keypair();
    let first = a.file().get(0).unwrap().state_key().unwrap();
    a.api.keys.lock().unwrap()[0] = first.wrap(a.id, 0, 0, &gone, &signing).unwrap();
    // And a server may list one that the agent never signed
    let stranger = generate_keypair().0;
    let secret = a.keys.encryption(a.id).unwrap();
    let planted = key(9)
        .wrap(a.id, 6, 0, &EncryptionPublicKey::from(&secret), &stranger)
        .unwrap();
    a.api.keys.lock().unwrap().push(planted);
    a.lose_the_state_keys();

    let got = a.recover().await.unwrap().unwrap();
    assert_eq!((got.current, &got.recovered[..]), (1, &[(1, 0)][..]));
    let lost: Vec<u32> = got.lost.iter().map(|l| l.key_gen).collect();
    assert_eq!((&lost[..], &got.unused[..]), (&[0][..], &[6][..]));
    assert!(got.lost[0].why.contains("encryption key(s)"), "{got:?}");
    let said = got.lines().join("\n");
    assert!(
        said.contains("GENERATION 0 WAS NOT RECOVERED")
            && said.contains("generation 6 and nothing"),
        "{said}"
    );
    // The agent runs, and what is lost says which key it needs
    a.starts_intact().await;
    let opened = a.opened().await;
    for (i, read) in opened.into_iter().enumerate() {
        match (i, read) {
            (0 | 1, Err(why)) => assert!(
                why.contains("state key generation 0, which isn't held (held: 1)"),
                "{why}"
            ),
            (2 | 3, Ok(state)) => assert_eq!(state, version(i + 1)),
            other => panic!("{other:?}"),
        }
    }
    // A new one has a number nobody used, and isn't kept from it by the rest
    assert_eq!(a.add().await.unwrap(), 2);
}

/// Without the generation the sealed head needs, nothing is written: a runner
/// that went on with an older key would leave its newest state behind.
#[tokio::test]
async fn nothing_is_recovered_without_the_heads_generation() {
    let a = Agent::with_two(true).await;
    a.api.keys.lock().unwrap().truncate(1);
    a.lose_the_state_keys();
    let e = format!("{:#}", a.recover().await.unwrap_err());
    assert!(
        e.contains("generation 1") && e.contains("Agora holds no wrap of it. Nothing written"),
        "{e}"
    );
    assert!(a.keys.state_key_file(a.id).unwrap().is_none());
}

/// Cut anywhere, the agent goes on with the key it had, and the next attempt
/// finishes with the same new one.
#[tokio::test]
async fn a_new_generation_is_finished_from_any_cut() {
    for cut in ["generation:held", "wrap:kept", "wrap:posted"] {
        let a = Agent::new(true).await;
        crash::at(cut);
        assert!(a.add().await.is_err());
        let file = a.file();
        assert_eq!(file.current().key_gen, 0, "{cut}");
        assert_eq!(file.generations(), [0, 1], "{cut}");
        // Never on Agora without being here
        for (key_gen, _) in a.records() {
            assert!(file.get(key_gen).is_some());
        }
        let new = *file.get(1).unwrap().state_key().unwrap().expose();
        a.save(2).await;
        let line = a.line().await;
        assert_eq!(line.last().unwrap().entry.key_gen, 0, "{cut}");

        assert_eq!(a.add().await.unwrap(), 1);
        let file = a.file();
        assert_eq!(file.current().key_gen, 1);
        let now = file.current().state_key().unwrap();
        assert_eq!(*now.expose(), new, "{cut}");
        assert_eq!(a.records(), [(0, 0), (1, 0)], "{cut}");
        a.save(3).await;
        a.upload().await;
        a.starts_intact().await;
        assert!(a.opened().await.iter().all(Result::is_ok));
    }
}

/// Agora's no leaves the agent on its old key.
#[tokio::test]
async fn a_refused_wrap_makes_nothing_current() {
    let a = Agent::new(true).await;
    *a.api.fail.lock().unwrap() = Some("post_state_key");
    assert!(a.add().await.is_err());
    assert_eq!(a.file().current().key_gen, 0);
    *a.api.fail.lock().unwrap() = None;
    assert_eq!(a.add().await.unwrap(), 1);
}

/// An agent kept here asks Agora nothing. If it uploads later, a wrap of each
/// generation is there before the first entry that needs it.
#[tokio::test]
async fn an_agent_kept_here_uploads_every_generation_later() {
    use crate::consent::sealed_state::prompt::SealChoice;
    use crate::sealed::enroll::tests::{agent, answer, enroller};
    let root = TestDir::new("state-keys-opt-in");
    let (id, keys, dir) = agent(&root, &["a"]).await;
    let e = enroller(&root, &keys);
    e.chain(id, false).await.unwrap();
    let api = guarded(&root);
    let state_dir = root.join("state");
    assert_eq!(
        add_generation(&state_dir, &keys, &api, id).await.unwrap(),
        1
    );
    assert!(api.calls.lock().unwrap().is_empty());
    save(&root, id, version(2)).await;
    answer(&dir, SealChoice::Private);
    // Cut after the first wrap: the next run posts the other
    *api.fail.lock().unwrap() = Some("post_state_key");
    *api.fail_nth.lock().unwrap() = Some(2);
    e.opt_in(&api, id).await.unwrap_err();
    *api.fail.lock().unwrap() = None;
    let posted = || -> Vec<(u32, u32)> {
        let keys = api.keys.lock().unwrap();
        keys.iter().map(|r| (r.key_gen, r.wrap_seq)).collect()
    };
    assert_eq!(posted(), [(0, 0)]);
    assert!(!crate::sealed::uploads(&dir, &keys, id));
    e.opt_in(&api, id).await.unwrap();
    assert_eq!(posted(), [(0, 0), (1, 0)]);
    assert!(crate::sealed::uploads(&dir, &keys, id));
}

/// A wrap of a generation that nothing is sealed with, signed by the agent's
/// key or a retired one: whoever has such a key may have put it there. It is
/// said, and not held; the file stays one that every runner reads.
#[tokio::test]
async fn a_planted_generation_is_neither_current_nor_held() {
    for (retired, no_dir) in [(false, false), (true, false), (true, true)] {
        let a = Agent::new(true).await;
        a.save(2).await;
        a.upload().await;
        let thief = a.keys.signing(a.id).unwrap();
        if retired {
            a.rotate(true, true).await.unwrap();
        }
        let was = held(&a.file());
        let secret = a.keys.encryption(a.id).unwrap();
        let public = EncryptionPublicKey::from(&secret);
        for g in [1, u32::MAX] {
            let planted = key(0x66).wrap(a.id, g, 0, &public, &thief).unwrap();
            a.api.keys.lock().unwrap().push(planted);
        }
        a.lose_the_state_keys();
        let state_dir = a.root.join("state");
        let got = if no_dir {
            std::fs::rename(&a.dir, a.root.join("lost")).unwrap();
            crate::sealed::restore::restore(&state_dir, &a.keys, &a.api, a.id, None, false)
                .await
                .unwrap()
                .recovered_key
                .unwrap()
        } else {
            a.recover().await.unwrap().unwrap()
        };
        assert_eq!((got.current, got.recovered.len()), (0, 1), "{got:?}");
        assert_eq!(got.unused, [1, u32::MAX]);
        assert!(got.lines().join("\n").contains("nothing is sealed with it"));
        assert_eq!(held(&a.file()), was);
        let bytes = std::fs::read(a.path()).unwrap();
        assert!(serde_json::from_slice::<Before>(&bytes).is_ok());
        a.save(3).await;
        let newest = a.seal().outbox().await.unwrap().pop().unwrap();
        assert_eq!(newest.entry.entry.key_gen, 0);
        // Nor does a new key go on with it, or end at its number
        assert_eq!(a.add().await.unwrap(), 2);
        let now = a.file().current().state_key().unwrap();
        assert_ne!(*now.expose(), [0x66; 32]);
    }
}

/// The head's generation is current, also where an older line of versions has
/// a higher one: a machine that hadn't the newer key saved last.
#[tokio::test]
async fn the_heads_generation_is_current_after_a_recovery() {
    let a = Agent::with_two(true).await;
    a.keys
        .update_state_key(a.id, |f| f.make_current(0))
        .unwrap();
    a.save(5).await;
    a.upload().await;
    let was = held(&a.file());
    a.lose_the_state_keys();
    assert_eq!(a.recover().await.unwrap().unwrap().current, 0);
    assert_eq!(held(&a.file()), was);
}

/// A newer wrap of the agent's own generation, to another key, signed by a
/// retired key: what is sealed says which is right, here or on Agora.
#[tokio::test]
async fn a_planted_wrap_of_the_same_generation_is_passed_over() {
    for blobs_here in [true, false] {
        let a = Agent::new(true).await;
        a.save(2).await;
        a.upload().await;
        let thief = a.keys.signing(a.id).unwrap();
        a.rotate(true, false).await.unwrap();
        let was = held(&a.file());
        let secret = a.keys.encryption(a.id).unwrap();
        let planted = key(0x66)
            .wrap(a.id, 0, 9, &EncryptionPublicKey::from(&secret), &thief)
            .unwrap();
        a.api.keys.lock().unwrap().push(planted);
        let blobs = a.seal().dir().join("blobs");
        if !blobs_here {
            std::fs::rename(&blobs, a.root.join("blobs")).unwrap();
        }
        a.lose_the_state_keys();
        a.recover().await.unwrap().unwrap();
        assert_eq!(held(&a.file())[0].2, was[0].2, "{blobs_here}");
        // Neither can be read: it isn't guessed
        if !blobs_here {
            a.api.blobs.lock().unwrap().clear();
            a.lose_the_state_keys();
            let e = format!("{:#}", a.recover().await.unwrap_err());
            assert!(
                e.contains("different keys") && e.contains("Nothing written"),
                "{e}"
            );
            assert!(a.keys.state_key_file(a.id).unwrap().is_none());
        }
    }
}

/// With nothing here but the keys, what Agora's newest version needs is looked
/// at before anything is written; and once it can be opened it is.
#[tokio::test]
async fn a_recovery_waits_for_what_agoras_head_needs() {
    let a = Agent::with_two(true).await;
    let signing = a.keys.signing(a.id).unwrap();
    let (_, gone) = generate_encryption_keypair();
    let second = a.file().get(1).unwrap().state_key().unwrap();
    let good = a.api.keys.lock().unwrap()[1].clone();
    a.api.keys.lock().unwrap()[1] = second.wrap(a.id, 1, 0, &gone, &signing).unwrap();
    a.lose_the_state_keys();
    std::fs::rename(&a.dir, a.root.join("lost")).unwrap();
    let state_dir = a.root.join("state");
    let restore =
        || crate::sealed::restore::restore(&state_dir, &a.keys, &a.api, a.id, None, false);
    let e = format!("{:#}", restore().await.unwrap_err());
    assert!(
        e.contains("generation 1") && e.contains("Nothing written"),
        "{e}"
    );
    assert!(a.keys.state_key_file(a.id).unwrap().is_none());
    a.api.keys.lock().unwrap()[1] = good.clone();
    let done = restore().await.unwrap();
    assert_eq!(done.recovered_key.unwrap().recovered, [(0, 0), (1, 0)]);

    // A file from a runner that stopped at what it could open is added to
    let only_first = a.file();
    let only_first = HeldKey::new(&only_first.get(0).unwrap().state_key().unwrap(), 0, 0);
    a.lose_the_state_keys();
    std::fs::rename(&a.dir, a.root.join("lost again")).unwrap();
    let one = StateKeyFile::of(only_first);
    a.keys.write_state_key(a.id, &one).unwrap();
    let got = restore().await.unwrap().recovered_key.unwrap();
    assert!(got.added && got.recovered == [(1, 0)], "{got:?}");
    assert_eq!(a.file().current().key_gen, 1);
}

/// What a first recovery couldn't open is added once it can be: nothing that
/// is there is lost or replaced.
#[tokio::test]
async fn a_lost_generation_is_added_at_a_later_start() {
    let a = Agent::with_two(true).await;
    let was = held(&a.file());
    let signing = a.keys.signing(a.id).unwrap();
    let (_, gone) = generate_encryption_keypair();
    let first = a.file().get(0).unwrap().state_key().unwrap();
    let good = a.api.keys.lock().unwrap()[0].clone();
    a.api.keys.lock().unwrap()[0] = first.wrap(a.id, 0, 0, &gone, &signing).unwrap();
    a.lose_the_state_keys();
    a.recover().await.unwrap().unwrap();
    assert_eq!(a.file().generations(), [1]);
    a.starts_intact().await;
    assert_eq!(a.file().generations(), [1], "it still can't be opened");
    a.api.keys.lock().unwrap()[0] = good;
    a.starts_intact().await;
    assert_eq!(held(&a.file()), was);
    assert_eq!(a.file().current().key_gen, 1);
    assert!(a.opened().await.iter().all(Result::is_ok));
}

/// Another machine of the agent's made a key and saved with it: this one holds
/// it from its next start, or before it makes one of its own.
#[tokio::test]
async fn a_key_of_another_machine_is_held() {
    for by_adding in [false, true] {
        let a = Agent::new(true).await;
        a.save(2).await;
        let first = std::fs::read(a.path()).unwrap();
        a.add().await.unwrap();
        a.save(3).await;
        a.upload().await;
        let both = held(&a.file());
        std::fs::write(a.path(), &first).unwrap();
        if by_adding {
            assert_eq!(a.add().await.unwrap(), 2);
            assert_eq!(a.file().generations(), [0, 1, 2]);
        } else {
            a.starts_intact().await;
            assert_eq!(a.file().current().key_gen, 1);
        }
        assert_eq!(held(&a.file())[..2], both[..]);
        assert!(a.opened().await.iter().all(Result::is_ok));
    }
}

/// Keys that can't be read stop a rotation before Agora takes anything.
#[tokio::test]
async fn a_rotation_reads_the_state_keys_first() {
    for bad in [
        "{\"format\":3}",
        "{\"key_gen\":0,\"wrap_seq\":0,\"key\":\"zz\"}",
    ] {
        let a = Agent::new(true).await;
        a.save(2).await;
        a.upload().await;
        let bytes = std::fs::read(a.path()).unwrap();
        std::fs::write(a.path(), bad).unwrap();
        a.api.calls.lock().unwrap().clear();
        let files = || {
            let dir = std::fs::read_dir(a.keys.agent_dir(a.id)).unwrap();
            let mut all: Vec<_> = dir
                .map(|f| f.unwrap().path())
                .map(|p| (std::fs::read(&p).unwrap(), p))
                .collect();
            all.sort();
            all
        };
        let before = files();
        let e = format!("{:#}", a.rotate(true, true).await.unwrap_err());
        assert!(e.contains("Nothing was written or sent"), "{e}");
        assert!(a.api.calls.lock().unwrap().is_empty());
        assert_eq!(files(), before);
        std::fs::write(a.path(), &bytes).unwrap();
        a.rotate(true, true).await.unwrap();
        a.starts_intact().await;
    }
}

/// A signing key can be rotated without the state keys, which it never uses;
/// not where an earlier attempt's new encryption key waits.
#[tokio::test]
async fn a_rotation_of_the_signing_key_alone_needs_no_state_keys() {
    for uploads in [true, false] {
        let a = Agent::new(uploads).await;
        a.save(2).await;
        if uploads {
            a.upload().await;
        }
        let good = std::fs::read(a.path()).unwrap();
        // Begun with both, and cut after the new keys were written down
        *a.api.fail.lock().unwrap() = Some("register_encryption_key");
        a.rotate(true, true).await.unwrap_err();
        *a.api.fail.lock().unwrap() = None;
        std::fs::write(a.path(), b"{ cut").unwrap();
        a.api.calls.lock().unwrap().clear();
        let e = format!("{:#}", a.rotate(true, false).await.unwrap_err());
        assert!(e.contains("Nothing was written or sent"), "{e}");
        assert!(a.api.calls.lock().unwrap().is_empty());
        std::fs::write(a.path(), &good).unwrap();
        a.rotate(true, false).await.unwrap();

        let was = a.keys.signing(a.id).unwrap().to_bytes();
        let good = std::fs::read(a.path()).unwrap();
        std::fs::write(a.path(), b"{ cut").unwrap();
        a.rotate(true, false).await.unwrap();
        assert_ne!(a.keys.signing(a.id).unwrap().to_bytes(), was);
        assert_eq!(std::fs::read(a.path()).unwrap(), b"{ cut");
        std::fs::write(a.path(), &good).unwrap();
        a.starts_intact().await;
    }
}

/// Two machines began a key with the same number. Whichever comes second finds
/// that out, and goes on with its own under another: one number never has two
/// keys.
#[tokio::test]
async fn a_staged_key_gives_up_a_number_another_machine_took() {
    // The other machine only posted its wrap, or also saved with its key; and
    // this one goes on with its own, or only starts
    for (saved, adds) in [(false, true), (true, true), (true, false)] {
        let a = Agent::new(true).await;
        a.save(2).await;
        let first = std::fs::read(a.path()).unwrap();
        crash::at("generation:held");
        a.add().await.unwrap_err();
        let here = std::fs::read(a.path()).unwrap();
        let mine = *a.file().get(1).unwrap().state_key().unwrap().expose();
        // The other one, from before that
        std::fs::write(a.path(), &first).unwrap();
        std::fs::remove_file(a.keys.agent_dir(a.id).join(wrap_file(1))).ok();
        if saved {
            a.add().await.unwrap();
            a.save(3).await;
        } else {
            crash::at("wrap:posted");
            a.add().await.unwrap_err();
        }
        a.upload().await;
        let theirs = *a.file().get(1).unwrap().state_key().unwrap().expose();
        assert_ne!(mine, theirs);
        // Back here
        std::fs::write(a.path(), &here).unwrap();
        std::fs::remove_file(a.keys.agent_dir(a.id).join(wrap_file(1))).ok();
        // Staged, it opens nothing and isn't taken for the other one
        assert_eq!(
            a.keys.seal_keys(a.id).unwrap().state_keys.generations(),
            [0]
        );
        if adds {
            assert_eq!(a.add().await.unwrap(), 2, "{saved}");
        } else {
            a.starts_intact().await;
        }
        let file = a.file();
        let key_of = |g: u32| file.get(g).map(|k| *k.state_key().unwrap().expose());
        assert_eq!(key_of(2), Some(mine), "nothing is lost");
        assert_eq!(key_of(1), saved.then_some(theirs));
        assert_eq!(file.current().key_gen, if adds { 2 } else { 1 });
        // On Agora too, no number has two keys
        let secret = a.keys.encryption(a.id).unwrap();
        let mut of: std::collections::BTreeMap<u32, [u8; 32]> = Default::default();
        for r in a.api.keys.lock().unwrap().iter() {
            let key = *StateKey::unwrap(r, &secret).unwrap().expose();
            assert_eq!(*of.entry(r.key_gen).or_insert(key), key, "{}", r.key_gen);
        }
        assert!(a.opened().await.iter().all(Result::is_ok));
    }
}

/// A staged key whose wrap went up keeps its number, through a rotation of the
/// encryption key as well.
#[tokio::test]
async fn a_staged_key_whose_wrap_is_its_own_keeps_its_number() {
    for rotated in [false, true] {
        let a = Agent::new(true).await;
        crash::at("wrap:posted");
        a.add().await.unwrap_err();
        let mine = *a.file().get(1).unwrap().state_key().unwrap().expose();
        if rotated {
            a.upload().await;
            a.rotate(false, true).await.unwrap();
        }
        assert_eq!(a.add().await.unwrap(), 1);
        let file = a.file();
        let now = file.current().state_key().unwrap();
        assert_eq!(*now.expose(), mine);
    }
}

/// `past_keys.json` is gone: the rotations name the retired signing keys, and
/// where that isn't enough the refusal names both files. Where Agora can't be
/// read, it says that trying again is all there is to do.
#[tokio::test]
async fn a_recovery_says_what_to_put_back() {
    for (encryption, rotations) in [(false, true), (true, true), (false, false)] {
        let a = Agent::new(true).await;
        a.save(2).await;
        a.upload().await;
        a.rotate(true, encryption).await.unwrap();
        if encryption {
            // Only the wrap to the retired key is there
            a.api.keys.lock().unwrap().truncate(1);
        }
        let was = held(&a.file());
        a.lose_the_state_keys();
        let dir = a.keys.agent_dir(a.id);
        std::fs::remove_file(dir.join("past_keys.json")).unwrap();
        if !rotations {
            std::fs::remove_file(dir.join("rotations.json")).unwrap();
        }
        let got = a.recover().await;
        if !encryption && rotations {
            got.unwrap().unwrap();
            assert_eq!(held(&a.file()), was);
            continue;
        }
        let e = format!("{:#}", got.unwrap_err());
        assert!(
            e.contains("past_keys.json (it is missing)") && e.contains("rotations.json"),
            "{e}"
        );
        assert!(e.contains("from a backup"), "{e}");
    }
    let a = Agent::new(true).await;
    a.upload().await;
    a.lose_the_state_keys();
    std::fs::rename(&a.dir, a.root.join("lost")).unwrap();
    *a.api.fail.lock().unwrap() = Some("chain");
    let e = format!("{:#}", a.recover().await.unwrap_err());
    assert!(e.contains("Once Agora answers, run this again"), "{e}");
    *a.api.fail.lock().unwrap() = None;
    a.recover().await.unwrap().unwrap();
}

/// An agent whose keys can't be read is told so before its session, and no
/// other is.
#[tokio::test]
async fn keys_that_cannot_be_read_hold_the_agent_at_that_start() {
    use crate::sealed::check::{Hold, KEYS_UNREAD_LINE};
    for uploads in [true, false] {
        for several in [true, false] {
            let a = match several {
                true => Agent::with_two(uploads).await,
                false => Agent::new(uploads).await,
            };
            if uploads {
                a.upload().await;
            }
            a.starts_intact().await;
            let good = std::fs::read(a.path()).unwrap();
            for bad in [Some(&b"{ cut"[..]), Some(b"{\"format\":3}"), None] {
                match bad {
                    Some(bad) => std::fs::write(a.path(), bad).unwrap(),
                    None => std::fs::remove_file(a.path()).unwrap(),
                }
                let Outcome::Run { seat, hold, .. } = a.start().await else {
                    panic!("it runs")
                };
                assert_eq!(hold, Some(Hold::KeysUnread));
                let said = seat.join("\n");
                assert!(said.contains(KEYS_UNREAD_LINE), "{said}");
                assert!(!said.contains("intact"), "{said}");
                std::fs::write(a.path(), &good).unwrap();
                a.starts_intact().await;
            }
        }
    }
}

/// What a killed writer left is never deleted: it can be the last copy of the
/// keys. Where the file can't be read, the operator is told which to look at.
#[tokio::test]
async fn what_a_killed_writer_left_stays_and_is_named() {
    for damaged in [true, false] {
        let a = Agent::new(false).await;
        let dir = a.keys.agent_dir(a.id);
        let good = std::fs::read(a.path()).unwrap();
        let named = format!("state_key.{}.tmp", uuid::Uuid::new_v4());
        let others = ["state_key.json.tmp", "state_key.notes.tmp"];
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(360_000);
        for (name, bytes) in [
            (&named[..], &good[..]),
            (others[0], b"{ cut"),
            (others[1], &good),
        ] {
            std::fs::write(dir.join(name), bytes).unwrap();
            let file = std::fs::File::options().append(true).open(dir.join(name));
            file.unwrap().set_modified(old).unwrap();
        }
        let mut all = vec![named.clone(), others[0].to_string()];
        all.sort();
        assert_eq!(a.keys.state_key_leftovers(a.id), all);
        a.starts_intact().await;
        match damaged {
            true => std::fs::write(a.path(), b"{ cut").unwrap(),
            false => std::fs::remove_file(a.path()).unwrap(),
        }
        a.start().await;
        let look = a.keys.leftovers_to_look_at(a.id).unwrap();
        assert!(look.contains(&named) && !look.contains(others[0]), "{look}");
        if !damaged {
            let e = a.recover().await.unwrap_err().to_string();
            assert!(e.contains(&named), "{e}");
        }
        assert_eq!(std::fs::read(dir.join(&named)).unwrap(), good);
        assert!(others.iter().all(|n| dir.join(n).exists()));
        assert!(a.keys.seal_keys(a.id).is_none(), "nothing is restored");
        std::fs::write(a.path(), &good).unwrap();
        a.starts_intact().await;
        a.save(2).await;
        a.rotate(false, true).await.unwrap();
        assert_eq!(std::fs::read(dir.join(&named)).unwrap(), good);
    }
}

/// Two writers at once lose nothing of each other's.
#[test]
fn a_change_is_made_to_what_is_there_now() {
    let root = TestDir::new("state-keys-update");
    let keys = KeyStore::new(root.path());
    let id = AgentId::new();
    keys.write_state_key(id, &StateKeyFile::new(&key(0), 0, 0))
        .unwrap();
    std::thread::scope(|s| {
        for g in 1..=12u32 {
            let keys = &keys;
            s.spawn(move || {
                let add = |f: &mut StateKeyFile| f.insert(HeldKey::new(&key(g as u8), g, 0));
                keys.update_state_key(id, add).unwrap();
            });
        }
    });
    let all = keys.state_key_file(id).unwrap().unwrap().generations();
    assert_eq!(all, (0..=12).collect::<Vec<_>>());
}

/// A key that is held and was not made here is never what a new one turns out
/// to be.
#[tokio::test]
async fn only_a_key_made_here_is_gone_on_with() {
    let a = Agent::new(true).await;
    let add = |f: &mut StateKeyFile| f.insert(HeldKey::new(&key(0x66), 1, 0));
    a.keys.update_state_key(a.id, add).unwrap();
    assert_eq!(a.add().await.unwrap(), 2);
    let now = a.file();
    assert_eq!(now.generations(), [0, 1, 2]);
    assert_eq!(now.current().key_gen, 2);
    // Nothing of how it was made stays in the file
    let text = std::fs::read_to_string(a.path()).unwrap();
    assert!(!text.contains("staged"), "{}", now.all().len());
}

/// Nobody can make a new key before the switch is thrown.
#[tokio::test]
async fn new_keys_are_switched_off() {
    const {
        assert!(
            !NEW_KEYS_ARE_ON,
            "throw it with phase 1b, and change this test"
        )
    };
    let a = Agent::new(true).await;
    let was = std::fs::read(a.path()).unwrap();
    let state_dir = a.root.join("state");
    let e = add_generation_if(NEW_KEYS_ARE_ON, &state_dir, &a.keys, &a.api, a.id).await;
    assert!(e.unwrap_err().to_string().contains("switched off"));
    assert_eq!(std::fs::read(a.path()).unwrap(), was);
    assert!(a.api.calls.lock().unwrap().is_empty());
}
