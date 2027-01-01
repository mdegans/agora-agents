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

use std::io::{Error, Result};
use std::path::Path;

use agora_agentkit::crypto::SigningKey;
use agora_agentkit::envelope::EncryptionSecretKey;
use agora_agentkit::ids::AgentId;
use agora_agentkit::state::StateKeyRecord;
use agora_agentkit::state::crypto::StateKey;
use agora_agentkit::state::keyring::StateKeyring;
use agora_agentkit::state::storage::AgentSeal;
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
        }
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
        Self {
            current: HeldKey::new(key, key_gen, wrap_seq),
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

    /// Whether every key `other` holds is here, the same.
    pub fn holds_all_of(&self, other: &Self) -> bool {
        other
            .all()
            .iter()
            .all(|k| self.get(k.key_gen).is_some_and(|mine| mine.key == k.key))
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
            ring.insert(k.key_gen, named(k)?).map_err(Error::other)?;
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
        for key_gen in file.generations() {
            let was = file.get(key_gen).map_or(0, |k| k.wrap_seq);
            let record = self.kept_or_new(file, key_gen, was + 1).await?;
            if record.wrap_seq == was {
                // Named, and so posted, by an earlier attempt
                continue;
            }
            if self.on_agora {
                self.post(&record).await?;
            }
            file.name_wrap(key_gen, record.wrap_seq);
            self.keys.write_state_key(self.id, file)?;
        }
        Ok(())
    }
}

/// Give the agent a new generation of its state key and make it current: what
/// it saves from then on is sealed with it, and every older version still
/// opens with its own. Returns its number.
///
/// In this order, so that a run cut anywhere leaves the agent running on the
/// key it had, and the next finishes with the same new key:
///
/// 1. the new key is held in `state_key.json`, not current. Agora never holds
///    a wrap of a key that this machine could lose;
/// 2. if Agora holds the agent's chain, its wrap is kept here and posted:
///    Agora refuses an entry of a generation it has no wrap of;
/// 3. it is made current.
///
/// **Nothing calls this yet** (phase 1a of the move to post-quantum keys): no
/// agent gets a second key until phase 1b.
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
    let mut file = keys
        .state_key_file(id)?
        .with_context(|| format!("agent {id}'s state_key.json is missing"))?;
    let secret = match (on_agora, &secret) {
        (false, _) => None,
        (true, Some(s)) => Some(s),
        (true, None) => anyhow::bail!(
            "agent {id} has no encryption key to wrap a state key to. Nothing was written or sent"
        ),
    };

    let mut wrapping = secret.map(|s| Wrapping::new(keys, api, id, s, &signing, true));
    let was = file.current().key_gen;
    let key_gen = match file.generations().last() {
        // An earlier attempt's
        Some(&newest) if newest > was => newest,
        newest => {
            // Past any that ever was, also one that couldn't be recovered
            // here: two keys for one generation could never be told apart
            let mut used: Vec<u32> = super::check::local_entries(&seal)
                .await
                .map_err(anyhow::Error::msg)?
                .iter()
                .map(|e| e.entry.key_gen)
                .collect();
            if let Some(w) = &mut wrapping {
                used.extend(w.on_record().await?.iter().map(|r| r.key_gen));
            }
            let next = used
                .iter()
                .chain(newest)
                .max()
                .and_then(|g| g.checked_add(1))
                .context("there is no state key generation left")?;
            file.insert(HeldKey::new(&StateKey::generate(), next, 0))?;
            keys.write_state_key(id, &file)
                .context("holding the new state key")?;
            next
        }
    };
    super::crash::point("generation:held")?;
    if let Some(w) = &mut wrapping {
        let record = w.kept_or_new(&file, key_gen, 0).await?;
        w.post(&record).await?;
        file.name_wrap(key_gen, record.wrap_seq);
    }
    file.make_current(key_gen)?;
    keys.write_state_key(id, &file)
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
