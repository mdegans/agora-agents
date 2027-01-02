//! `<secrets>/<id>/state_key.json`: every generation of an agent's state key,
//! one of them current ([`StateKeyFile`]).
//!
//! **Two forms.**
//!
//! - One generation, as it always was:
//!   `{"key_gen": 0, "wrap_seq": 0, "key": "<hex>"}`.
//! - Several, [`FORMAT`]: `{"format": 2, "current": 1, "keys": [{"key_gen": 0,
//!   "wrap_seq": 3, "key": "<hex>"}, …]}`, lowest generation first.
//!
//! Reading never writes. A file with one generation is always written in the
//! first form, so the second appears only once an agent has a second
//! generation ([`add_generation`], or a recovery that finds several). A
//! runner from before the second form can't parse it (it has no top-level
//! `key_gen`) and has then no keys for the agent: it says so at error level
//! and never writes over the file. That is why the second form doesn't keep
//! the current key where the first has it: such a runner would read that one
//! and, at the next rotation, drop the others.
//!
//! Every write is whole or not at all, fsynced, 0600
//! ([`write_secret`](super::keys::write_secret)), and is refused if it would
//! lose a key the file holds ([`KeyStore::write_state_key`]).
//!
//! [`KeyStore::write_state_key`]: super::KeyStore::write_state_key

use std::collections::BTreeSet;
use std::io::{Error, Result};
use std::path::Path;

use agora_agentkit::crypto::SigningKey;
use agora_agentkit::envelope::EncryptionSecretKey;
use agora_agentkit::ids::AgentId;
use agora_agentkit::state::StateKeyRecord;
use agora_agentkit::state::crypto::StateKey;
use agora_agentkit::state::keyring::StateKeyring;
use agora_agentkit::state::storage::AgentSeal;
use agora_agentkit::state::verify::verify_chain;
use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use super::KeyStore;
use super::api::SealedApi;

/// The form that holds several generations.
const FORMAT: u32 = 2;

/// One generation of the state key, as `state_key.json` has it.
#[derive(Serialize, Deserialize)]
pub struct HeldKey {
    pub key_gen: u32,
    /// Which wrap of this generation is the newest: for an agent that
    /// uploads, the last posted; for one that doesn't, the one to post at
    /// its opt-in (kept in [`wrap_file`](super::keys::wrap_file) when
    /// `rotate-keys` made it).
    pub wrap_seq: u32,
    /// 64 hex characters.
    key: String,
    /// Made on this machine, and not current yet ([`add_generation`]): the
    /// only one that a new attempt goes on with.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    staged: bool,
}

impl std::fmt::Debug for HeldKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "HeldKey {{ key_gen: {}, wrap_seq: {}, key: [REDACTED] }}",
            self.key_gen, self.wrap_seq
        )
    }
}

impl Drop for HeldKey {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.key.zeroize();
    }
}

impl HeldKey {
    pub fn new(key: &StateKey, key_gen: u32, wrap_seq: u32) -> Self {
        Self {
            key_gen,
            wrap_seq,
            key: hex::encode(key.expose()),
            staged: false,
        }
    }

    /// Made on this machine and not current yet: nothing was ever sealed with
    /// it, and its number can still be another machine's.
    pub fn is_staged(&self) -> bool {
        self.staged
    }

    pub fn state_key(&self) -> Result<StateKey> {
        super::keys::key_from_hex(&self.key, "a state key").map(StateKey::from_bytes)
    }
}

/// `state_key.json`: a current key, and the other generations held. There is
/// always a current one, and never two keys for one generation.
#[derive(Debug)]
pub struct StateKeyFile {
    current: HeldKey,
    /// Never of the current one's generation, nor two of one.
    others: Vec<HeldKey>,
}

/// The second form, to read.
#[derive(Deserialize)]
struct Several {
    current: u32,
    keys: Vec<HeldKey>,
}

/// And to write.
#[derive(Serialize)]
struct SeveralRef<'a> {
    format: u32,
    current: u32,
    keys: Vec<&'a HeldKey>,
}

/// Which form a file has: the first has no `format`.
#[derive(Deserialize)]
struct Form {
    format: Option<u32>,
}

impl StateKeyFile {
    /// Of one generation.
    pub fn new(key: &StateKey, key_gen: u32, wrap_seq: u32) -> Self {
        Self::of(HeldKey::new(key, key_gen, wrap_seq))
    }

    pub fn of(current: HeldKey) -> Self {
        Self {
            current,
            others: Vec::new(),
        }
    }

    /// What new versions are sealed with.
    pub fn current(&self) -> &HeldKey {
        &self.current
    }

    /// Every generation held, lowest first.
    pub fn all(&self) -> Vec<&HeldKey> {
        let mut all: Vec<&HeldKey> = self.others.iter().chain([&self.current]).collect();
        all.sort_by_key(|k| k.key_gen);
        all
    }

    /// The numbers of [`all`](Self::all).
    pub fn generations(&self) -> Vec<u32> {
        self.all().iter().map(|k| k.key_gen).collect()
    }

    pub fn get(&self, key_gen: u32) -> Option<&HeldKey> {
        self.all().into_iter().find(|k| k.key_gen == key_gen)
    }

    /// Hold one more generation; the current one stays current.
    pub fn insert(&mut self, key: HeldKey) -> Result<()> {
        if self.get(key.key_gen).is_some() {
            return Err(Error::other(format!(
                "state key generation {} is held already",
                key.key_gen
            )));
        }
        self.others.push(key);
        Ok(())
    }

    /// Seal new versions with `key_gen`, which must be held.
    pub fn make_current(&mut self, key_gen: u32) -> Result<()> {
        if self.current.key_gen == key_gen {
            return Ok(());
        }
        let other = self
            .others
            .iter_mut()
            .find(|k| k.key_gen == key_gen)
            .ok_or_else(|| Error::other(format!("state key generation {key_gen} isn't held")))?;
        std::mem::swap(&mut self.current, other);
        self.current.staged = false;
        Ok(())
    }

    /// `wrap_seq` is the newest wrap of `key_gen` now.
    pub fn name_wrap(&mut self, key_gen: u32, wrap_seq: u32) {
        for k in self.others.iter_mut().chain([&mut self.current]) {
            if k.key_gen == key_gen {
                k.wrap_seq = wrap_seq;
            }
        }
    }

    /// Whether every key `other` holds is here, the same: a staged one under
    /// any number.
    pub fn holds_all_of(&self, other: &Self) -> bool {
        other.all().iter().all(|k| match k.staged {
            true => self.all().iter().any(|mine| mine.key == k.key),
            false => self.get(k.key_gen).is_some_and(|mine| mine.key == k.key),
        })
    }

    /// The generations that entries can be sealed with: not a staged one.
    pub fn in_use(&self) -> Vec<u32> {
        let used = |k: &&&HeldKey| !k.staged;
        self.all().iter().filter(used).map(|k| k.key_gen).collect()
    }

    /// Hold `key`, which entries are sealed with. If a staged key has its
    /// number, that one is the same and no longer only staged, or it gives the
    /// number up. One that is in use already stays as it is.
    pub fn insert_in_use(&mut self, key: HeldKey, used: &BTreeSet<u32>) -> Result<()> {
        match self.get(key.key_gen) {
            None => self.insert(key),
            Some(k) if !k.staged => Ok(()),
            Some(k) if k.key == key.key => {
                for k in &mut self.others {
                    if k.key_gen == key.key_gen {
                        (k.staged, k.wrap_seq) = (false, key.wrap_seq);
                    }
                }
                Ok(())
            }
            Some(_) => {
                self.renumber_staged(used)?;
                self.insert(key)
            }
        }
    }

    /// Give the staged key a number that is neither held nor in `used`.
    pub fn renumber_staged(&mut self, used: &BTreeSet<u32>) -> Result<u32> {
        let held = self.generations();
        let free = (self.current.key_gen..=u32::MAX)
            .find(|g| !used.contains(g) && !held.contains(g))
            .ok_or_else(|| Error::other("there is no state key generation left"))?;
        for k in self.others.iter_mut().filter(|k| k.staged) {
            (k.key_gen, k.wrap_seq) = (free, 0);
        }
        Ok(free)
    }

    /// Every generation, to seal and open with. `Err` if any is malformed:
    /// never fewer than the file says.
    pub fn keyring(&self) -> Result<StateKeyring> {
        let named = |k: &HeldKey| {
            k.state_key()
                .map_err(|e| Error::other(format!("generation {}: {e}", k.key_gen)))
        };
        let mut ring = StateKeyring::new(self.current.key_gen, named(&self.current)?);
        for k in &self.others {
            let key = named(k)?;
            // No entry is sealed with a staged one: one of its number is
            // another machine's, and has to read as not held
            if !k.staged {
                ring.insert(k.key_gen, key).map_err(Error::other)?;
            }
        }
        Ok(ring)
    }

    /// Either form. What doesn't parse is said without its text.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        fn read<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Result<T> {
            serde_json::from_slice(bytes).map_err(|e| {
                Error::other(format!(
                    "not a state key file ({:?} error at line {} column {})",
                    e.classify(),
                    e.line(),
                    e.column()
                ))
            })
        }
        match read::<Form>(bytes)?.format {
            None => Ok(Self {
                current: read(bytes)?,
                others: Vec::new(),
            }),
            Some(FORMAT) => {
                let Several { current, mut keys } = read(bytes)?;
                let at = keys
                    .iter()
                    .position(|k| k.key_gen == current)
                    .ok_or_else(|| {
                        Error::other(format!(
                            "its current generation, {current}, is not among its keys"
                        ))
                    })?;
                let mut file = Self {
                    current: keys.swap_remove(at),
                    others: Vec::with_capacity(keys.len()),
                };
                for key in keys {
                    file.insert(key)?;
                }
                Ok(file)
            }
            Some(n) => Err(Error::other(format!(
                "state key file format {n}, which this runner doesn't know: a newer one wrote \
                 it. Upgrade the runner; don't replace the file"
            ))),
        }
    }

    /// The first form for one generation, the second for several.
    pub fn to_bytes(&self) -> Result<Zeroizing<Vec<u8>>> {
        // Room for all of it: a buffer that grows leaves copies behind
        let mut out = Zeroizing::new(Vec::with_capacity(256 * (self.others.len() + 2)));
        if self.others.is_empty() {
            serde_json::to_writer_pretty(&mut *out, &self.current)?;
        } else {
            let several = SeveralRef {
                format: FORMAT,
                current: self.current.key_gen,
                keys: self.all(),
            };
            serde_json::to_writer_pretty(&mut *out, &several)?;
        }
        Ok(out)
    }
}

/// Wraps an agent's state keys to one X25519 key, a generation at a time, so
/// that a run cut anywhere is finished by the next: each record is kept
/// before it is posted, and named in `state_key.json` after.
pub struct Wrapping<'a> {
    pub keys: &'a KeyStore,
    pub api: &'a dyn SealedApi,
    pub id: AgentId,
    /// The X25519 key wrapped to.
    pub secret: &'a EncryptionSecretKey,
    pub signing: &'a SigningKey,
    /// `false`: nothing is sent, and the opt-in posts what is kept.
    pub on_agora: bool,
    /// What Agora holds, once it was asked.
    on_record: Option<Vec<StateKeyRecord>>,
}

impl<'a> Wrapping<'a> {
    pub fn new(
        keys: &'a KeyStore,
        api: &'a dyn SealedApi,
        id: AgentId,
        secret: &'a EncryptionSecretKey,
        signing: &'a SigningKey,
        on_agora: bool,
    ) -> Self {
        Self {
            keys,
            api,
            id,
            secret,
            signing,
            on_agora,
            on_record: None,
        }
    }

    async fn on_record(&mut self) -> anyhow::Result<&[StateKeyRecord]> {
        if self.on_record.is_none() {
            let held = if self.on_agora {
                self.api
                    .state_keys(self.id, self.signing)
                    .await
                    .map_err(anyhow::Error::msg)
                    .context("reading the agent's state key records on Agora")?
            } else {
                Vec::new()
            };
            self.on_record = Some(held);
        }
        Ok(self.on_record.as_deref().unwrap_or_default())
    }

    /// Whether Agora has a wrap of `held`'s generation that isn't known to be
    /// of its key: then that number is another's. `past`: the agent's retired
    /// X25519 secrets, which an earlier wrap of it may need.
    async fn is_taken(
        &mut self,
        held: &HeldKey,
        past: &[EncryptionSecretKey],
    ) -> anyhow::Result<bool> {
        let key = held.state_key()?;
        let secret = self.secret;
        let ours = |r: &StateKeyRecord| {
            std::iter::once(secret)
                .chain(past)
                .any(|s| StateKey::unwrap(r, s).is_ok_and(|opened| opened.expose() == key.expose()))
        };
        let on_record = self.on_record().await?;
        Ok(on_record
            .iter()
            .any(|r| r.key_gen == held.key_gen && !ours(r)))
    }

    /// The wrap of generation `key_gen`: the one an earlier attempt kept, or
    /// one made now at `from_seq`, or past the newest Agora holds.
    async fn kept_or_new(
        &mut self,
        file: &StateKeyFile,
        key_gen: u32,
        from_seq: u32,
    ) -> anyhow::Result<StateKeyRecord> {
        let (keys, id, secret, signing) = (self.keys, self.id, self.secret, self.signing);
        let held = file
            .get(key_gen)
            .with_context(|| format!("state key generation {key_gen} isn't held"))?;
        let vk = signing.verifying_key();
        let record = match super::keys::kept_wrap(keys, id, held, held.wrap_seq, secret, &vk)? {
            Some(r) => r,
            None => {
                let on_record = self.on_record().await?;
                super::keys::new_wrap(keys, id, held, from_seq, secret, signing, on_record)
                    .with_context(|| format!("wrapping state key generation {key_gen}"))?
            }
        };
        super::crash::point("wrap:kept")?;
        Ok(record)
    }

    async fn post(&self, record: &StateKeyRecord) -> anyhow::Result<()> {
        if let Err(e) = self.api.post_state_key(self.id, self.signing, record).await {
            // Taken by an earlier attempt whose answer was lost: these bytes
            let held = self
                .api
                .state_keys(self.id, self.signing)
                .await
                .map_err(anyhow::Error::msg)
                .context("asking Agora which state key records it holds")?;
            anyhow::ensure!(
                held.contains(record),
                "the server refused the wrap of state key generation {} ({e})",
                record.key_gen
            );
            tracing::warn!(
                event_type = "sealed_rewrap_already_taken",
                agent_id = %self.id,
                key_gen = record.key_gen,
                wrap_seq = record.wrap_seq,
                "Agora already holds this wrap: an earlier attempt's answer was lost"
            );
        }
        super::crash::point("wrap:posted")
    }

    /// Every generation in `file`, wrapped again to a new X25519 key. One that
    /// an earlier attempt finished is left as it is.
    pub async fn again(&mut self, file: &mut StateKeyFile) -> anyhow::Result<()> {
        // A staged one is wrapped when it is gone on with, and only then is
        // its number sure
        for key_gen in file.in_use() {
            let was = file.get(key_gen).map_or(0, |k| k.wrap_seq);
            let record = self.kept_or_new(file, key_gen, was + 1).await?;
            if record.wrap_seq == was {
                // Named, and so posted, by an earlier attempt
                continue;
            }
            if self.on_agora {
                self.post(&record).await?;
            }
            *file = self.keys.update_state_key(self.id, |file| {
                file.name_wrap(key_gen, record.wrap_seq);
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// The switch for phase 1b. **Turn it on only once everything that reads
/// `state_key.json` reads its second form:** the continuous runner, the daily
/// timer's runner, a bridge's, and the `agora-seed` that operators run
/// commands with (`sealed-*`, `memory-*`, `rotate-keys`), on every machine the
/// agents have. One from before it has no keys for an agent with two: its
/// sessions are saved unsealed, and `rotate-keys` fails after Agora took the
/// new keys. From the first new key on, nobody goes back to one
/// (`LOCAL-CHAIN-IMPACT.md`, "Several state keys").
const NEW_KEYS_ARE_ON: bool = false;

/// Give the agent a new generation of its state key and make it current: what
/// it saves from then on is sealed with it, and every older version still
/// opens with its own. Returns its number.
///
/// In this order, so that a run cut anywhere leaves the agent running on the
/// key it had, and the next finishes with the same new key:
///
/// 1. the generations another machine made are held first
///    ([`hold_every_generation`](super::recover_keys::hold_every_generation));
/// 2. the new key is held in `state_key.json`, staged. Agora never holds a
///    wrap of a key that this machine could lose;
/// 3. if Agora holds the agent's chain, its wrap is kept here and posted:
///    Agora refuses an entry of a generation it has no wrap of;
/// 4. it is made current.
///
/// Only a key staged here is gone on with. One that merely came from Agora may
/// be anybody's who had a signing key of the agent's.
///
/// **Nothing calls this, and it refuses** ([`NEW_KEYS_ARE_ON`]; phase 1a of
/// the move to post-quantum keys): no agent gets a second key until phase 1b.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "phase 1b is the first to give an agent a new key")
)]
pub async fn add_generation(
    state_dir: &Path,
    keys: &KeyStore,
    api: &dyn SealedApi,
    id: AgentId,
) -> anyhow::Result<u32> {
    add_generation_if(NEW_KEYS_ARE_ON || cfg!(test), state_dir, keys, api, id).await
}

async fn add_generation_if(
    on: bool,
    state_dir: &Path,
    keys: &KeyStore,
    api: &dyn SealedApi,
    id: AgentId,
) -> anyhow::Result<u32> {
    anyhow::ensure!(
        on,
        "new state keys are switched off: no runner from before they can be read may be left \
         (`state_keys::NEW_KEYS_ARE_ON`). Nothing was written or sent"
    );
    let agent_dir = state_dir.join(id.to_string());
    anyhow::ensure!(
        super::is_enrolled(&agent_dir),
        "agent {id} has no finished sealed history: `sealed-enroll` makes its first state key"
    );
    anyhow::ensure!(
        super::check::Upload::of(&agent_dir, keys, id) != super::check::Upload::InDoubt,
        "agent {id}'s uploading marker is in doubt: settle it first. Nothing was written or sent"
    );
    let _lock = super::session::take_idle(state_dir, id).await?;
    let seal = AgentSeal::new(&agent_dir, id);
    if let Some(command) = super::memory::under_way(&seal).await? {
        anyhow::bail!(
            "agent {id} has an erase or a restore that isn't finished: finish that (`{command}`) \
             first. Nothing was written or sent"
        );
    }
    anyhow::ensure!(
        keys.next_secrets(id)?.is_none(),
        "a key rotation is in progress (secrets.next.json): finish it (`rotate-keys`) first. \
         Nothing was written or sent"
    );
    let signing = keys
        .signing(id)
        .with_context(|| format!("agent {id} has no signing key in the secrets directory"))?;
    let secret = keys.secrets(id)?.map(|s| s.encryption()).transpose()?;
    let secret = secret.flatten();
    let on_agora = super::version::reach(&agent_dir, keys, id).on_agora();
    let mut used: BTreeSet<u32> = super::check::local_entries(&seal)
        .await
        .map_err(anyhow::Error::msg)?
        .iter()
        .map(|e| e.entry.key_gen)
        .collect();
    let mut used_by_entries = used.clone();
    let mut wrapping = None;
    if on_agora {
        let secret = secret.as_ref().with_context(|| {
            format!(
                "agent {id} has no encryption key to wrap a state key to. Nothing was written or \
                 sent"
            )
        })?;
        let chain = super::api::chain(api, id, &signing)
            .await
            .map_err(anyhow::Error::msg)
            .context("reading the agent's chain on Agora")?;
        let trusted = keys
            .trusted(id)?
            .context("no signing key to verify Agora's chain with")?;
        anyhow::ensure!(
            chain.is_empty() || verify_chain(id, &chain, &trusted).intact,
            "Agora's chain of agent {id} does not verify. Nothing was written or sent"
        );
        used.extend(chain.iter().map(|e| e.entry.key_gen));
        used_by_entries.clone_from(&used);
        super::recover_keys::hold_every_generation(keys, &agent_dir, api, id, &chain)
            .await
            .context("holding the state keys that another machine made")?;
        let mut w = Wrapping::new(keys, api, id, secret, &signing, true);
        used.extend(w.on_record().await?.iter().map(|r| r.key_gen));
        wrapping = Some(w);
    }

    let file = keys
        .state_key_file(id)?
        .with_context(|| format!("agent {id}'s state_key.json is missing"))?;
    let was = file.current().key_gen;
    let staged = file.all().into_iter().find(|k| k.staged);
    let key_gen = match staged {
        // An earlier attempt's, if its number is still nobody else's: another
        // machine may have made one since. The same records are what its wrap
        // is numbered by, so that one posted after this look is a conflict
        Some(staged) => {
            let taken = used_by_entries.contains(&staged.key_gen)
                || match &mut wrapping {
                    Some(w) => {
                        let past = keys.past_keys(id)?.encryption_secrets();
                        w.is_taken(staged, &past).await?
                    }
                    None => false,
                };
            match taken {
                false => staged.key_gen,
                true => {
                    let mut free = 0;
                    keys.update_state_key(id, |file| {
                        free = file.renumber_staged(&used)?;
                        Ok(())
                    })
                    .context("giving the new state key another number")?;
                    free
                }
            }
        }
        None => {
            // Never a number that was used, also by a key that couldn't be
            // recovered here: two keys for one generation could never be told
            // apart. The next one that is free, not the one after the highest,
            // or a planted record of the highest there is would end this
            used.extend(file.generations());
            let next = (was..=u32::MAX)
                .find(|g| !used.contains(g))
                .context("there is no state key generation left")?;
            let mut made = HeldKey::new(&StateKey::generate(), next, 0);
            made.staged = true;
            keys.update_state_key(id, |file| file.insert(made))
                .context("holding the new state key")?;
            next
        }
    };
    super::crash::point("generation:held")?;
    let mut posted = None;
    if let Some(w) = &mut wrapping {
        let file = keys
            .state_key_file(id)?
            .context("state_key.json vanished")?;
        let record = w.kept_or_new(&file, key_gen, 0).await?;
        w.post(&record).await?;
        posted = Some(record.wrap_seq);
    }
    let file = keys
        .update_state_key(id, |file| {
            if let Some(wrap_seq) = posted {
                file.name_wrap(key_gen, wrap_seq);
            }
            file.make_current(key_gen)
        })
        .context("making the new state key current")?;
    tracing::warn!(
        event_type = "sealed_state_key_added",
        agent_id = %id,
        key_gen,
        was,
        held = ?file.generations(),
        posted = on_agora,
        "the agent has a new state key; its older ones are kept"
    );
    Ok(key_gen)
}

#[cfg(test)]
#[path = "state_keys_tests.rs"]
mod tests;
