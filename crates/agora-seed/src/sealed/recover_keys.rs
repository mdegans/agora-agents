//! An agent's state keys from the wraps Agora holds: all of them when
//! `state_key.json` is gone ([`recover_state_key`]), or the generations it
//! lacks ([`hold_every_generation`]: another machine made one, or an earlier
//! recovery couldn't open one).
//!
//! **What a wrap proves.** Each record is signed by a signing key of the
//! agent's. Agora takes one only from the key of that moment, but a record has
//! no date, so one that is signed by a retired key could be newer than that
//! key's rotation: whoever holds a retired key, and can write into Agora's
//! database, could plant one. So a wrap counts by what its key **opens**: an
//! entry of its generation on the agent's own line, here or on Agora. A
//! generation that nothing is sealed with is never held, let alone current.
//! Where nothing of a generation can be read, its key is taken only if every
//! wrap of it, or every one the current signing key signed, holds the same.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use agora_agentkit::crypto::VerifyingKey;
use agora_agentkit::envelope::EncryptionSecretKey;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::state::crypto::{EntryBlobError, StateKey, open_entry_blob};
use agora_agentkit::state::storage::AgentSeal;
use agora_agentkit::state::verify::verify_chain;
use agora_agentkit::state::versions::Versions;
use agora_agentkit::state::{SignedStateEntry, StateEntry};
use anyhow::Context as _;

use super::KeyStore;
use super::api::SealedApi;
use super::keys::{HeldKey, PAST_KEYS_FILE, ROTATIONS_FILE, STATE_KEY_FILE, StateKeyFile};

/// What was recovered, and what couldn't be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredStateKeys {
    /// `state_key.json` was there, and lacked generations.
    pub added: bool,
    /// The generation new versions are sealed with.
    pub current: u32,
    /// Each generation recovered and the wrap it was taken from, lowest
    /// first.
    pub recovered: Vec<(u32, u32)>,
    /// Generations that versions are sealed with and that weren't recovered,
    /// lowest first: nothing sealed with one can be opened here.
    pub lost: Vec<LostGeneration>,
    /// Generations that Agora has a wrap of and nothing is sealed with. Not
    /// held: a new key whose first use was cut short, or a planted one.
    pub unused: Vec<u32>,
}

/// A state key generation that couldn't be recovered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostGeneration {
    pub key_gen: u32,
    pub why: String,
}

fn list(all: impl IntoIterator<Item = u32>) -> String {
    let all: Vec<String> = all.into_iter().map(|g| g.to_string()).collect();
    all.join(", ")
}

impl RecoveredStateKeys {
    /// What the operator is told.
    pub fn lines(&self) -> Vec<String> {
        let recovered = list(self.recovered.iter().map(|(g, _)| *g));
        let mut out = Vec::new();
        if !self.recovered.is_empty() {
            out.push(match self.added {
                false => format!(
                    "state_key.json was missing and was recovered from Agora (generation \
                     {recovered}; {} is current)",
                    self.current
                ),
                true => format!(
                    "state_key.json lacked state key generation {recovered}, which was recovered \
                     from Agora ({} is current)",
                    self.current
                ),
            });
        }
        out.extend(self.lost.iter().map(|l| {
            format!(
                "STATE KEY GENERATION {} WAS NOT RECOVERED: {}. What is sealed with it can't be \
                 opened here. Look for its key in a backup of the agent's secrets directory",
                l.key_gen, l.why
            )
        }));
        if !self.unused.is_empty() {
            out.push(format!(
                "Agora has a wrap of state key generation {} and nothing is sealed with it: it \
                 was left out. A new key may have been cut short. If none was being made, whoever \
                 has one of the agent's signing keys may have put it there",
                list(self.unused.iter().copied())
            ));
        }
        out
    }

    fn log(&self, id: AgentId) {
        if !self.recovered.is_empty() {
            tracing::warn!(
                event_type = "sealed_state_key_recovered",
                agent_id = %id,
                key_gen = self.current,
                generations = ?self.recovered.iter().map(|(g, _)| *g).collect::<Vec<_>>(),
                added = self.added,
                lost = self.lost.len(),
                "state keys recovered from the agent's verified wraps on Agora"
            );
        }
        for l in &self.lost {
            tracing::error!(
                event_type = "sealed_state_key_generation_lost",
                agent_id = %id,
                key_gen = l.key_gen,
                why = %l.why,
                "a state key generation couldn't be recovered: what is sealed with it can't be \
                 opened here. Look for its key in a backup of the agent's secrets directory"
            );
        }
        if !self.unused.is_empty() {
            tracing::error!(
                event_type = "sealed_state_key_generation_unused",
                agent_id = %id,
                generations = ?self.unused,
                "Agora has wraps of state key generations that nothing is sealed with: left out. \
                 A new key that was cut short, or one somebody else put there"
            );
        }
    }
}

/// A wrap that verifies and opens.
struct Opened {
    wrap_seq: u32,
    key: StateKey,
    /// Signed by the agent's signing key of now, not a retired one.
    by_current: bool,
}

/// The records of one generation.
#[derive(Default)]
struct Wraps {
    records: usize,
    signed: usize,
    /// The newest first.
    opened: Vec<Opened>,
}

/// What [`gather`] works from, and what it found.
struct Gathered {
    /// The generations wanted whose key is known now.
    keys: BTreeMap<u32, HeldKey>,
    lost: Vec<LostGeneration>,
    unused: Vec<u32>,
    /// Of the newest entry known: what new versions go on with.
    head: Option<u32>,
    /// What the newest state needs to be read, and the head.
    needed: BTreeSet<u32>,
    /// Every number that a wrap or an entry has.
    numbers: BTreeSet<u32>,
}

/// The generations the end of `line` needs: of its last entry, and of where
/// its newest state is read from.
fn needs(line: &[SignedStateEntry]) -> (Option<u32>, BTreeSet<u32>) {
    let head = line.last().map(|e| e.entry.key_gen);
    let mut needed: BTreeSet<u32> = head.into_iter().collect();
    let versions = Versions::of(line);
    let copy = versions
        .newest()
        .and_then(|v| versions.copy_of(&v.head.entry_hash));
    if let Some(copy) = copy {
        let of = |hash: Sha256Hex| {
            line.iter()
                .find(|e| e.entry_hash() == hash)
                .map(|e| e.entry.key_gen)
        };
        needed.extend(of(copy.entry.entry_hash));
        needed.extend(copy.base.and_then(of));
    }
    (head, needed)
}

/// Every generation but those in `have`, from the wraps on Agora. `line`:
/// Agora's, if the caller has it verified already.
async fn gather(
    keys: &KeyStore,
    agent_dir: &Path,
    api: &dyn SealedApi,
    id: AgentId,
    have: &[u32],
    line: &[SignedStateEntry],
) -> anyhow::Result<Gathered> {
    let signing = keys
        .signing(id)
        .with_context(|| format!("agent {id} has no signing key in the secrets directory"))?;
    let trusted = keys
        .trusted(id)?
        .context("no signing key to verify the state key records with")?;
    let past = keys.past_keys(id)?;
    let now: VerifyingKey = signing.verifying_key();
    let mut signers = vec![now];
    signers.extend(past.signing_public());
    // The retired ones' public halves are in the rotations too, which say
    // whether they are trusted: past_keys.json may be gone
    signers.extend(
        keys.rotations(id)?
            .iter()
            .filter_map(|r| r.old_public_key.to_verifying_key().ok()),
    );
    signers.retain(|k| trusted.trusts(k));
    let mut secrets: Vec<EncryptionSecretKey> = keys
        .secrets(id)?
        .map(|s| s.encryption())
        .transpose()?
        .flatten()
        .into_iter()
        .collect();
    let past_secrets = past.encryption_secrets();
    // Retired keys that don't parse: one may be what a wrap needs
    let unread = past.encryption.len() - past_secrets.len();
    secrets.extend(past_secrets);
    let records = api
        .state_keys(id, &signing)
        .await
        .map_err(anyhow::Error::msg)
        .context("reading the agent's state key records on Agora")?;
    let mut wraps: BTreeMap<u32, Wraps> = BTreeMap::new();
    for r in records.iter().filter(|r| r.agent_id == id) {
        let w = wraps.entry(r.key_gen).or_default();
        w.records += 1;
        if !signers.iter().any(|k| r.verify(k)) {
            continue;
        }
        w.signed += 1;
        if let Some(key) = secrets.iter().find_map(|s| StateKey::unwrap(r, s).ok()) {
            w.opened.push(Opened {
                wrap_seq: r.wrap_seq,
                key,
                by_current: r.verify(&now),
            });
        }
    }
    for w in wraps.values_mut() {
        w.opened.sort_by_key(|o| std::cmp::Reverse(o.wrap_seq));
    }
    anyhow::ensure!(
        !have.is_empty() || wraps.values().any(|w| !w.opened.is_empty()),
        "Agora holds {} state key record(s) for agent {id}, and none is signed by a key this \
         runner trusts and opens with its X25519 key: nothing written. {}",
        records.len(),
        put_back(keys, id)
    );

    // What is sealed here, to try each key on, the newest first. The head's
    // keyframe before the rest: the next save may be read through it
    let seal = AgentSeal::new(agent_dir, id);
    let unreadable = |what: &str, error: String| {
        tracing::warn!(
            event_type = "sealed_state_key_untried",
            agent_id = %id,
            what,
            error = %error,
            "a sealed record here can't be read: recovered state keys are tried on fewer"
        );
    };
    let local_head = seal.head().await.unwrap_or_else(|e| {
        unreadable("head.json", e.to_string());
        None
    });
    let local = super::check::local_entries(&seal)
        .await
        .unwrap_or_else(|e| {
            unreadable("the entries", e);
            Vec::new()
        });
    let mut sealed: Vec<StateEntry> = Vec::new();
    let keyframe = local_head.as_ref().and_then(|h| h.keyframe.as_ref());
    sealed.extend(keyframe.map(|kf| kf.entry.clone()));
    let newest_first = |all: &[SignedStateEntry]| -> Vec<StateEntry> {
        all.iter().rev().map(|e| e.entry.clone()).collect()
    };
    sealed.extend(newest_first(&local));
    sealed.extend(newest_first(line));
    let (mut head, mut needed) = match &local_head {
        Some(h) => {
            let entry = sealed
                .iter()
                .find(|e| e.entry_hash() == h.head.entry_hash)
                .map(|e| e.key_gen);
            let keyframe = keyframe.map(|kf| kf.entry.key_gen);
            (
                entry.or(keyframe),
                entry.into_iter().chain(keyframe).collect(),
            )
        }
        None => needs(line),
    };
    // Agora's line: whenever nothing here says what the head needs, and where
    // a wrap is of a generation nothing here is sealed with
    let known = |sealed: &[StateEntry], g: u32| sealed.iter().any(|e| e.key_gen == g);
    let strange = wraps
        .keys()
        .any(|g| !have.contains(g) && !known(&sealed, *g));
    let mut asked = !line.is_empty();
    if line.is_empty() && (head.is_none() || strange) {
        let chain = async || -> anyhow::Result<Vec<SignedStateEntry>> {
            let chain = super::api::chain(api, id, &signing)
                .await
                .map_err(anyhow::Error::msg)
                .context(
                    "reading the agent's chain on Agora. Once Agora answers, run this again: \
                     nothing else has to be done",
                )?;
            let report = verify_chain(id, &chain, &trusted);
            anyhow::ensure!(
                chain.is_empty() || report.intact,
                "Agora's chain does not verify ({:?}). {}",
                report.problems,
                put_back(keys, id)
            );
            Ok(chain)
        };
        match chain().await {
            Ok(chain) => {
                asked = true;
                if head.is_none() {
                    (head, needed) = needs(&chain);
                }
                sealed.extend(newest_first(&chain));
            }
            Err(e) if head.is_none() => {
                return Err(e.context(
                    "which state key the agent's newest version needs can't be told: nothing \
                     written",
                ));
            }
            Err(e) => unreadable("Agora's chain", format!("{e:#}")),
        }
    }

    let mut out = Gathered {
        keys: BTreeMap::new(),
        lost: Vec::new(),
        unused: Vec::new(),
        head,
        needed,
        numbers: wraps
            .keys()
            .copied()
            .chain(sealed.iter().map(|e| e.key_gen))
            .collect(),
    };
    let wanted: BTreeSet<u32> = wraps
        .keys()
        .copied()
        .chain(sealed.iter().map(|e| e.key_gen))
        .filter(|g| !have.contains(g))
        .collect();
    for key_gen in wanted {
        let w = wraps.remove(&key_gen).unwrap_or_default();
        if !known(&sealed, key_gen) && (asked || !sealed.is_empty()) {
            // Said as unknown where Agora's line couldn't be asked
            if asked {
                out.unused.push(key_gen);
            } else {
                out.lost.push(LostGeneration {
                    key_gen,
                    why: "nothing here is sealed with it, and Agora couldn't be asked whether \
                          anything is"
                        .into(),
                });
            }
            continue;
        }
        let why = if w.records == 0 {
            "versions are sealed with it, and Agora holds no wrap of it".to_string()
        } else if w.signed == 0 {
            format!(
                "none of the {} wrap(s) Agora holds of it is signed by a key this runner trusts \
                 for the agent. {}",
                w.records,
                put_back(keys, id)
            )
        } else if w.opened.is_empty() {
            let more = match unread {
                0 => String::new(),
                n => format!("; {n} more in {PAST_KEYS_FILE} can't be read"),
            };
            format!(
                "none of the agent's {} encryption key(s) here opens any of its {} wrap(s){more}. \
                 {}",
                secrets.len(),
                w.signed,
                put_back(keys, id)
            )
        } else {
            let entries: Vec<&StateEntry> =
                sealed.iter().filter(|e| e.key_gen == key_gen).collect();
            match right_one(&seal, api, id, &signing, &entries, &w.opened).await {
                Ok(o) => {
                    let held = HeldKey::new(&o.key, key_gen, o.wrap_seq);
                    out.keys.insert(key_gen, held);
                    continue;
                }
                Err(why) => why,
            }
        };
        out.lost.push(LostGeneration { key_gen, why });
    }
    Ok(out)
}

/// What to put back when a wrap or a chain isn't believed, or doesn't open.
fn put_back(keys: &KeyStore, id: AgentId) -> String {
    let dir = keys.agent_dir(id);
    let state = |name: &str| match std::fs::exists(dir.join(name)) {
        Ok(false) => " (it is missing)",
        _ => "",
    };
    format!(
        "The agent's retired keys are in {PAST_KEYS_FILE}{} and {ROTATIONS_FILE}{} in {}: if it \
         ever rotated its keys, put both files back from a backup of that directory, and run this \
         again",
        state(PAST_KEYS_FILE),
        state(ROTATIONS_FILE),
        dir.display()
    )
}

/// How many blobs are looked for to try the keys of one generation on.
const SAMPLES: usize = 3;

/// The wrap among `opened` whose key is the generation's, by what it opens of
/// `entries`. Else why it can't be told.
async fn right_one<'a>(
    seal: &AgentSeal,
    api: &dyn SealedApi,
    id: AgentId,
    signing: &agora_agentkit::crypto::SigningKey,
    entries: &[&StateEntry],
    opened: &'a [Opened],
) -> Result<&'a Opened, String> {
    let with_blob = entries
        .iter()
        .filter_map(|e| Some((*e, e.blob.as_ref()?.sha256)));
    // Those here first, whichever they are
    let (mut here, mut there) = (Vec::new(), Vec::new());
    for (e, sha) in with_blob {
        match seal.read_blob(&sha).await {
            Ok(bytes) if here.len() < SAMPLES => here.push((e, bytes)),
            Ok(_) => {}
            Err(_) => there.push((e, sha)),
        }
        if here.len() == SAMPLES {
            break;
        }
    }
    // `None`: the blob is damaged, which says nothing about the key
    let tried = |e: &StateEntry, bytes: &[u8]| -> Option<Option<&'a Opened>> {
        let mut told = false;
        for o in opened {
            match open_entry_blob(&o.key, e, bytes) {
                Ok(_) => return Some(Some(o)),
                Err(EntryBlobError::Open(_)) => told = true,
                Err(_) => {}
            }
        }
        told.then_some(None)
    };
    let none = || {
        format!(
            "its {} wrap(s) open, to a key that doesn't open what is sealed with it",
            opened.len()
        )
    };
    for (e, bytes) in &here {
        if let Some(found) = tried(e, bytes) {
            return found.ok_or_else(none);
        }
    }
    for (e, sha) in there.iter().take(SAMPLES) {
        let Ok(bytes) = api.blob(id, signing, sha).await else {
            continue;
        };
        if let Some(found) = tried(e, &bytes) {
            return found.ok_or_else(none);
        }
    }
    // Nothing to try them on
    let same = |all: &[&Opened]| all.iter().all(|o| o.key.expose() == all[0].key.expose());
    let all: Vec<&Opened> = opened.iter().collect();
    let by_current: Vec<&Opened> = opened.iter().filter(|o| o.by_current).collect();
    let taken = if same(&all) {
        Some(&opened[0])
    } else if !by_current.is_empty() && same(&by_current) {
        Some(by_current[0])
    } else {
        None
    };
    if let Some(o) = taken {
        tracing::warn!(
            event_type = "sealed_state_key_untried",
            agent_id = %id,
            wrap_seq = o.wrap_seq,
            "nothing sealed with a recovered state key could be read to try it on"
        );
    }
    taken.ok_or_else(|| {
        "its wraps hold different keys, and nothing sealed with it can be read now to tell which \
         is right"
            .to_string()
    })
}

/// `state_key.json` is the runner's only usable copy of an agent's state
/// keys. When it is missing and Agora holds the agent's chain (it uploads,
/// or did before it was stopped), it is written again from the wraps Agora
/// holds (the module's docs): **every generation** that anything is sealed
/// with. One that can't be recovered is named
/// ([`RecoveredStateKeys::lost`]), and the others are written all the same;
/// but what the agent's head and its newest state are sealed with (here, or
/// on Agora where there is no head here) must be among them, or nothing is
/// written. The head's generation is current.
///
/// A file that is here is only added to, and only if something here is sealed
/// with a generation it lacks. `Ok(None)`: nothing was to do.
///
/// An agent that never uploaded has no copy on Agora: refused, saying the
/// key went with the secrets directory and only a backup restores it.
pub async fn recover_state_key(
    keys: &KeyStore,
    agent_dir: &Path,
    api: &dyn SealedApi,
    id: AgentId,
) -> anyhow::Result<Option<RecoveredStateKeys>> {
    let on_agora = super::version::reach(agent_dir, keys, id).on_agora();
    if keys.state_key_file(id)?.is_some() {
        let here = super::check::local_entries(&AgentSeal::new(agent_dir, id)).await;
        return match here {
            Ok(here) if on_agora => hold_every_generation(keys, agent_dir, api, id, &here).await,
            // Nobody to ask; or whoever reads the entries says what is wrong
            _ => Ok(None),
        };
    }
    anyhow::ensure!(
        on_agora,
        "agent {id}'s state key ({}) is gone, and nothing of this agent is on Agora to \
         recover it from: it went with the secrets directory. Only a backup of `secrets/{id}/` \
         restores it; without it nothing sealed for the agent can be opened{}",
        keys.agent_dir(id).join(STATE_KEY_FILE).display(),
        keys.leftovers_to_look_at(id)
            .map(|l| format!(". But {l}"))
            .unwrap_or_default()
    );
    let found = gather(keys, agent_dir, api, id, &[], &[]).await?;
    let why = |l: &LostGeneration| format!("generation {}: {}", l.key_gen, l.why);
    if let Some(l) = found
        .lost
        .iter()
        .find(|l| found.needed.contains(&l.key_gen))
    {
        anyhow::bail!(
            "no state key record on Agora opens agent {id}'s newest sealed version, which needs \
             {}. Nothing written. Once what opens it is back, run this again",
            why(l)
        );
    }
    // Nothing is sealed anywhere: the first
    let current = found.head.or(found.keys.keys().next().copied());
    let mut recovered = Vec::new();
    let mut file: Option<StateKeyFile> = None;
    for (key_gen, held) in found.keys {
        recovered.push((key_gen, held.wrap_seq));
        match &mut file {
            None => file = Some(StateKeyFile::of(held)),
            Some(file) => file.insert(held)?,
        }
    }
    let (Some(mut file), Some(current)) = (file, current) else {
        anyhow::bail!(
            "no state key record on Agora opens agent {id}'s sealed versions ({}): nothing written",
            found.lost.iter().map(why).collect::<Vec<_>>().join("; ")
        );
    };
    file.make_current(current)?;
    if !keys.create_state_key(id, &file)? {
        return Ok(None);
    }
    let out = RecoveredStateKeys {
        added: false,
        current,
        recovered,
        lost: found.lost,
        unused: found.unused,
    };
    out.log(id);
    Ok(Some(out))
}

/// Add to `state_key.json` the generations that entries of `line` are sealed
/// with and it lacks, from the wraps on Agora. `line` is the agent's, verified
/// or its own here. Nothing is asked where it lacks none, and no key that is
/// there is lost or replaced. If the line goes on with a newer generation than
/// the current one, that one is current from here on: another machine of the
/// agent's made it.
pub async fn hold_every_generation(
    keys: &KeyStore,
    agent_dir: &Path,
    api: &dyn SealedApi,
    id: AgentId,
    line: &[SignedStateEntry],
) -> anyhow::Result<Option<RecoveredStateKeys>> {
    let Some(file) = keys.state_key_file(id)? else {
        return Ok(None);
    };
    let have = file.in_use();
    if line.iter().all(|e| have.contains(&e.entry.key_gen)) {
        return Ok(None);
    }
    let found = gather(keys, agent_dir, api, id, &have, line).await?;
    let recovered: Vec<(u32, u32)> = found
        .keys
        .iter()
        .map(|(g, held)| (*g, held.wrap_seq))
        .collect();
    let newest = line.last().map(|e| e.entry.key_gen);
    let file = match recovered.is_empty() {
        true => file,
        false => keys.update_state_key(id, |file| {
            // Another process may have been here first
            for (_, held) in found.keys {
                file.insert_in_use(held, &found.numbers)?;
            }
            match newest {
                Some(g) if g > file.current().key_gen && file.get(g).is_some() => {
                    file.make_current(g)
                }
                _ => Ok(()),
            }
        })?,
    };
    let out = RecoveredStateKeys {
        added: true,
        current: file.current().key_gen,
        recovered,
        lost: found.lost,
        unused: found.unused,
    };
    out.log(id);
    Ok(Some(out))
}
