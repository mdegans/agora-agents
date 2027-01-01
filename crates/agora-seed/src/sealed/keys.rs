//! The runner's own key files, in the secrets tree beside `secrets.json`
//! (never in the state dir):
//!
//! - `<secrets>/<id>/state_key.json`: every generation of the agent's state
//!   key, and which wrap of each the server holds ([`StateKeyFile`]);
//! - `<secrets>/<id>/past_keys.json`: every key the agent ever retired
//!   ([`PastKeys`]). Nothing here deletes one: a past X25519 secret opens
//!   old wraps and messages;
//! - `<secrets>/<id>/rotations.json`: the agent-signed rotations of its
//!   signing key, in order. Trust in old chain entries follows them
//!   ([`KeyStore::trusted`]): a key is trusted only until its rotation.
//! - `<secrets>/<id>/memory_id_key.json`: the key memory ids are made with
//!   ([`MemoryIdKeys`]), and any it replaced. Never in the agent's state:
//!   a field added outside a sealing save would trip the start check, and a
//!   restored pre-key archive would silently mint a new key.
//!
//! All `0600`. Every type that holds a secret prints `[REDACTED]`.

use std::path::{Path, PathBuf};

use agora_agentkit::crypto::SigningKey;
use agora_agentkit::envelope::{EncryptionPublicKey, EncryptionSecretKey};
use agora_agentkit::govlog::PublicKeyHex;
use agora_agentkit::ids::AgentId;
use agora_agentkit::reactor::seed::{FsKeyring, Keyring, MemoryIdKey};
use agora_agentkit::state::crypto::StateKey;
use agora_agentkit::state::storage::SealKeys;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

pub use super::state_keys::{HeldKey, StateKeyFile};

/// The state key cache's file name.
pub const STATE_KEY_FILE: &str = "state_key.json";
/// Retired keys' file name.
pub const PAST_KEYS_FILE: &str = "past_keys.json";
/// agentkit's `FsKeyring` file.
pub const SECRETS_FILE: &str = "secrets.json";
/// Where `rotate-keys` stages the new secrets until the server takes them.
pub const NEXT_SECRETS_FILE: &str = "secrets.next.json";
/// The signing key's rotations.
pub const ROTATIONS_FILE: &str = "rotations.json";
/// A rotation sent, its answer not yet in hand.
pub const PENDING_ROTATION_FILE: &str = "rotation.pending.json";
/// The key memory ids are made with ([`MemoryIdKeys`]).
pub const MEMORY_ID_KEY_FILE: &str = "memory_id_key.json";
/// The newest wrap of the state key `rotate-keys` made: kept before it is
/// posted, so a rerun posts the same bytes ([`KeyStore::wrap_record`]). Of
/// generation 0; each other generation has a file of its own ([`wrap_file`]).
pub const WRAP_FILE: &str = "state_key.wrap.json";

/// Where the newest wrap of state key generation `key_gen` is kept.
pub fn wrap_file(key_gen: u32) -> String {
    match key_gen {
        0 => WRAP_FILE.to_string(),
        n => format!("state_key.wrap.{n}.json"),
    }
}

/// The name of a file `sealed-forget` set aside under a stamp
/// ([`super::STAMP_FORMAT`]): one place to make and to parse each.
#[derive(Debug, Clone, Copy)]
pub struct SetAsideName {
    prefix: &'static str,
    suffix: &'static str,
}

impl SetAsideName {
    pub fn name(&self, stamp: &str) -> String {
        format!("{}{stamp}{}", self.prefix, self.suffix)
    }

    /// The stamp in `name`, if it is this kind of name with a well-formed
    /// stamp (so a note's name is never read as a key's).
    pub fn stamp<'a>(&self, name: &'a str) -> Option<&'a str> {
        let stamp = name.strip_prefix(self.prefix)?.strip_suffix(self.suffix)?;
        chrono::NaiveDateTime::parse_from_str(stamp, super::STAMP_FORMAT)
            .is_ok()
            .then_some(stamp)
    }

    /// Every stamp of this kind in `dir`, oldest first.
    pub fn stamps(&self, dir: &Path) -> std::io::Result<Vec<String>> {
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut out = Vec::new();
        for entry in entries {
            let name = entry?.file_name();
            if let Some(stamp) = name.to_str().and_then(|n| self.stamp(n)) {
                out.push(stamp.to_string());
            }
        }
        out.sort();
        Ok(out)
    }
}

/// `state_key.forgotten.<utc>.json`.
pub const FORGOTTEN_STATE_KEY: SetAsideName = SetAsideName {
    prefix: "state_key.forgotten.",
    suffix: ".json",
};
/// `state_key.forgotten.<utc>.note.json`: why, and what that forget moves.
pub const FORGOTTEN_NOTE: SetAsideName = SetAsideName {
    prefix: "state_key.forgotten.",
    suffix: ".note.json",
};
/// `sealed_uploading.forgotten.<utc>`: the durable uploading marker
/// `sealed-forget` set aside.
pub const FORGOTTEN_UPLOADING: SetAsideName = SetAsideName {
    prefix: "sealed_uploading.forgotten.",
    suffix: "",
};
/// `sealed_stopped.forgotten.<utc>`: the durable stop `sealed-forget` set
/// aside.
pub const FORGOTTEN_STOP: SetAsideName = SetAsideName {
    prefix: "sealed_stopped.forgotten.",
    suffix: "",
};
/// `memory_id_key.forgotten.<utc>.json`.
pub const FORGOTTEN_MEMORY_ID_KEY: SetAsideName = SetAsideName {
    prefix: "memory_id_key.forgotten.",
    suffix: ".json",
};

/// One retired key.
#[derive(Clone, Serialize, Deserialize)]
pub struct PastKey {
    /// The public half, hex.
    pub public_key: String,
    /// The secret half, hex.
    pub secret: String,
    pub retired_at: DateTime<Utc>,
}

impl std::fmt::Debug for PastKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PastKey {{ public_key: {}, secret: [REDACTED], retired_at: {} }}",
            self.public_key, self.retired_at
        )
    }
}

impl Drop for PastKey {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.secret.zeroize();
    }
}

/// `past_keys.json`: append-only.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PastKeys {
    #[serde(default)]
    pub signing: Vec<PastKey>,
    #[serde(default)]
    pub encryption: Vec<PastKey>,
}

impl PastKeys {
    /// Past signing keys' public halves.
    pub fn signing_public(&self) -> Vec<agora_agentkit::crypto::VerifyingKey> {
        self.signing
            .iter()
            .filter_map(|k| {
                let bytes: [u8; 32] = hex::decode(&k.public_key).ok()?.try_into().ok()?;
                agora_agentkit::crypto::VerifyingKey::from_bytes(&bytes).ok()
            })
            .collect()
    }

    /// Past X25519 secrets, newest first, to open an older wrap.
    pub fn encryption_secrets(&self) -> Vec<EncryptionSecretKey> {
        self.encryption
            .iter()
            .rev()
            .filter_map(|k| agora_agentkit::envelope::encryption_secret_from_hex(&k.secret).ok())
            .collect()
    }
}

/// An agent's memory-id keys (agentkit's [`MemoryIdKey`]): the one new
/// ids are made with, and every one it replaced, newest first, so an id
/// made with an old key still resolves. Nothing replaces a key yet; the
/// file can hold them.
#[derive(Debug)]
pub struct MemoryIdKeys {
    pub current: MemoryIdKey,
    pub past: Vec<MemoryIdKey>,
}

impl MemoryIdKeys {
    /// Every key, the current first: the order to try an id against.
    pub fn all(&self) -> impl Iterator<Item = &MemoryIdKey> {
        std::iter::once(&self.current).chain(self.past.iter())
    }
}

/// The 32 bytes of `what` from their hex, with no copy left behind. An error
/// never quotes the text.
pub fn key_from_hex(hex_key: &str, what: &str) -> std::io::Result<Zeroizing<[u8; 32]>> {
    let mut arr = Zeroizing::new([0u8; 32]);
    hex::decode_to_slice(hex_key.trim(), arr.as_mut_slice())
        .map_err(|_| std::io::Error::other(format!("{what} is 32 bytes in hex")))?;
    Ok(arr)
}

fn memory_id_key_from_hex(hex_key: &str) -> std::io::Result<MemoryIdKey> {
    key_from_hex(hex_key, "a memory-id key").map(MemoryIdKey::from_bytes)
}

/// One key in `memory_id_key.json`, hex.
#[derive(Serialize, Deserialize)]
struct MemoryIdKeyRecord {
    key: String,
    created_at: DateTime<Utc>,
    /// When it was replaced; `None` for the current key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retired_at: Option<DateTime<Utc>>,
}

impl Drop for MemoryIdKeyRecord {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.key.zeroize();
    }
}

/// `memory_id_key.json`. Append-only in `past`, like `past_keys.json`.
#[derive(Serialize, Deserialize)]
struct MemoryIdKeyFile {
    current: MemoryIdKeyRecord,
    /// Replaced keys, oldest first.
    #[serde(default)]
    past: Vec<MemoryIdKeyRecord>,
}

impl MemoryIdKeyFile {
    fn keys(&self) -> std::io::Result<MemoryIdKeys> {
        Ok(MemoryIdKeys {
            current: memory_id_key_from_hex(&self.current.key)?,
            past: self
                .past
                .iter()
                .rev()
                .map(|r| memory_id_key_from_hex(&r.key))
                .collect::<std::io::Result<_>>()?,
        })
    }
}

/// `secrets.json`'s wire shape, as agentkit's `FsKeyring` reads it
/// (pinned by `the_secrets_file_is_what_fskeyring_reads`).
#[derive(Serialize, Deserialize)]
pub struct SecretsFile {
    pub signing_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encryption_key: Option<String>,
}

impl std::fmt::Debug for SecretsFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecretsFile([REDACTED])")
    }
}

impl Drop for SecretsFile {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.signing_key.zeroize();
        self.encryption_key.zeroize();
    }
}

impl SecretsFile {
    pub fn new(signing: &SigningKey, encryption: Option<&EncryptionSecretKey>) -> Self {
        Self {
            signing_key: agora_agentkit::crypto::signing_key_to_hex(signing),
            encryption_key: encryption.map(agora_agentkit::envelope::encryption_secret_to_hex),
        }
    }

    pub fn signing(&self) -> std::io::Result<SigningKey> {
        agora_agentkit::crypto::signing_key_from_hex(&self.signing_key)
            .map_err(|e| std::io::Error::other(e.to_string()))
    }

    pub fn encryption(&self) -> std::io::Result<Option<EncryptionSecretKey>> {
        self.encryption_key
            .as_deref()
            .map(agora_agentkit::envelope::encryption_secret_from_hex)
            .transpose()
            .map_err(|e| std::io::Error::other(e.to_string()))
    }
}

/// The secrets tree, for sealed state.
#[derive(Debug, Clone)]
pub struct KeyStore {
    dir: PathBuf,
    ring: FsKeyring,
}

/// Write `bytes` to `path` with mode 0600: a `.tmp` sibling, fsync, rename.
pub fn write_secret(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("a file in a directory");
    let tmp = path.with_extension("json.tmp");
    write_secret_tmp(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    std::fs::File::open(dir)?.sync_all()
}

/// Write `bytes` to `path` (0600) only if nothing is there: `Ok(false)`
/// when a file already is, which is left as it was. Never replaces one,
/// so two processes creating the same key at once agree on the first.
/// Never creates the directory: a missing one is `Err` (NotFound). The
/// new file is whole or absent: a uniquely named `.tmp` sibling, fsynced,
/// hard-linked into place, the directory fsynced whichever way the link
/// went. The `.tmp` name is then removed (a warning if it can't be): after
/// a link it is a second name for the same file; after a lost race, a key
/// nothing ever used.
pub fn create_secret(path: &Path, bytes: &[u8]) -> std::io::Result<bool> {
    let dir = path.parent().expect("a file in a directory");
    let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    write_tmp(&tmp, bytes)?;
    let linked = std::fs::hard_link(&tmp, path);
    let synced = std::fs::File::open(dir).and_then(|d| d.sync_all());
    if let Err(e) = std::fs::remove_file(&tmp) {
        tracing::warn!(
            path = %tmp.display(),
            error = %e,
            "a key's temporary name couldn't be removed"
        );
    }
    match linked {
        Ok(()) => synced.map(|()| true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => synced.map(|()| false),
        Err(e) => Err(e),
    }
}

/// `bytes` at `tmp` (0600, its directory made 0700), fsynced.
fn write_secret_tmp(tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = tmp.parent().expect("a file in a directory");
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    write_tmp(tmp, bytes)
}

/// `bytes` at `tmp` (0600) in a directory that exists, fsynced.
fn write_tmp(tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(tmp)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> std::io::Result<Option<T>> {
    match std::fs::read(path) {
        Ok(bytes) => {
            let bytes = Zeroizing::new(bytes);
            serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| std::io::Error::other(format!("{}: {e}", path.display())))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn to_json<T: Serialize>(value: &T) -> std::io::Result<Zeroizing<Vec<u8>>> {
    serde_json::to_vec_pretty(value)
        .map(Zeroizing::new)
        .map_err(std::io::Error::other)
}

impl KeyStore {
    /// Over `<data_dir>/secrets`.
    pub fn new(secrets_dir: impl Into<PathBuf>) -> Self {
        let dir = secrets_dir.into();
        Self {
            ring: FsKeyring::new(dir.clone()),
            dir,
        }
    }

    pub fn agent_dir(&self, id: AgentId) -> PathBuf {
        self.dir.join(id.to_string())
    }

    pub fn ring(&self) -> &FsKeyring {
        &self.ring
    }

    pub fn signing(&self, id: AgentId) -> Option<SigningKey> {
        self.ring.signing_key(id)
    }

    #[cfg(test)]
    pub fn encryption(&self, id: AgentId) -> Option<EncryptionSecretKey> {
        self.ring.encryption_key(id)
    }

    /// Every agent with a state key here: enrolled (or enrolling) in
    /// sealed state, by its keys, whatever its state directory says.
    pub fn with_state_keys(&self) -> std::io::Result<Vec<AgentId>> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry?;
            let Some(id) = entry
                .file_name()
                .to_str()
                .and_then(|n| n.parse::<AgentId>().ok())
            else {
                continue;
            };
            if std::fs::exists(entry.path().join(STATE_KEY_FILE))? {
                ids.push(id);
            }
        }
        ids.sort();
        Ok(ids)
    }

    pub fn state_key_file(&self, id: AgentId) -> std::io::Result<Option<StateKeyFile>> {
        let path = self.agent_dir(id).join(STATE_KEY_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        StateKeyFile::parse(&bytes)
            .map(Some)
            .map_err(|e| std::io::Error::other(format!("{}: {e}", path.display())))
    }

    /// Write the state key cache. Before a key is posted: the server must
    /// never hold a wrap of a key the runner could lose. Refused where it
    /// would lose one: every key in the file there must be in `file`, and a
    /// file that can't be read is never replaced.
    pub fn write_state_key(&self, id: AgentId, file: &StateKeyFile) -> std::io::Result<()> {
        let path = self.agent_dir(id).join(STATE_KEY_FILE);
        if let Some(there) = self.state_key_file(id)?
            && !file.holds_all_of(&there)
        {
            return Err(std::io::Error::other(format!(
                "{} holds state key generations {:?}, and what would replace it ({:?}) lacks one \
                 or has another key for it: not written",
                path.display(),
                there.generations(),
                file.generations()
            )));
        }
        write_secret(&path, &file.to_bytes()?)
    }

    /// The wrap record of generation `key_gen` that was made here last
    /// ([`wrap_file`]), if any. Public material, kept 0600 like the rest.
    pub fn wrap_record(
        &self,
        id: AgentId,
        key_gen: u32,
    ) -> std::io::Result<Option<agora_agentkit::state::StateKeyRecord>> {
        read_json(&self.agent_dir(id).join(wrap_file(key_gen)))
    }

    /// Keep `record` as the newest wrap of its generation, before it is
    /// posted (if it ever is): a rerun then posts these bytes, never a second
    /// wrap at the same `(key_gen, wrap_seq)`.
    pub fn write_wrap_record(
        &self,
        id: AgentId,
        record: &agora_agentkit::state::StateKeyRecord,
    ) -> std::io::Result<()> {
        write_secret(
            &self.agent_dir(id).join(wrap_file(record.key_gen)),
            &to_json(record)?,
        )
    }

    /// Write the state key cache only if there is none: `Ok(false)` when
    /// a file is already there, which is left as it was.
    pub fn create_state_key(&self, id: AgentId, file: &StateKeyFile) -> std::io::Result<bool> {
        let dir = self.agent_dir(id);
        std::fs::create_dir_all(&dir)?;
        create_secret(&dir.join(STATE_KEY_FILE), &file.to_bytes()?)
    }

    pub fn past_keys(&self, id: AgentId) -> std::io::Result<PastKeys> {
        Ok(read_json(&self.agent_dir(id).join(PAST_KEYS_FILE))?.unwrap_or_default())
    }

    /// Append to `past_keys.json`. Never removes an entry.
    pub fn retire(
        &self,
        id: AgentId,
        signing: Option<&SigningKey>,
        encryption: Option<&EncryptionSecretKey>,
    ) -> std::io::Result<()> {
        let mut past = self.past_keys(id)?;
        let now = Utc::now();
        let seen = |list: &[PastKey], public: &str| list.iter().any(|k| k.public_key == public);
        if let Some(key) = signing {
            let public = hex::encode(key.verifying_key().to_bytes());
            if !seen(&past.signing, &public) {
                past.signing.push(PastKey {
                    public_key: public,
                    secret: agora_agentkit::crypto::signing_key_to_hex(key),
                    retired_at: now,
                });
            }
        }
        if let Some(key) = encryption {
            let public = hex::encode(EncryptionPublicKey::from(key).as_bytes());
            if !seen(&past.encryption, &public) {
                past.encryption.push(PastKey {
                    public_key: public,
                    secret: agora_agentkit::envelope::encryption_secret_to_hex(key),
                    retired_at: now,
                });
            }
        }
        write_secret(&self.agent_dir(id).join(PAST_KEYS_FILE), &to_json(&past)?)
    }

    pub fn secrets(&self, id: AgentId) -> std::io::Result<Option<SecretsFile>> {
        read_json(&self.agent_dir(id).join(SECRETS_FILE))
    }

    pub fn next_secrets(&self, id: AgentId) -> std::io::Result<Option<SecretsFile>> {
        read_json(&self.agent_dir(id).join(NEXT_SECRETS_FILE))
    }

    pub fn write_next_secrets(&self, id: AgentId, file: &SecretsFile) -> std::io::Result<()> {
        write_secret(&self.agent_dir(id).join(NEXT_SECRETS_FILE), &to_json(file)?)
    }

    /// `secrets.next.json` becomes `secrets.json`; the replaced file is
    /// kept as `secrets.<utc>.json`. Only after the server took the change.
    pub fn promote_next_secrets(&self, id: AgentId) -> std::io::Result<()> {
        let dir = self.agent_dir(id);
        let at = Utc::now().format(crate::sealed::STAMP_FORMAT);
        std::fs::hard_link(
            dir.join(SECRETS_FILE),
            dir.join(format!("secrets.{at}.json")),
        )?;
        std::fs::rename(dir.join(NEXT_SECRETS_FILE), dir.join(SECRETS_FILE))?;
        std::fs::File::open(&dir)?.sync_all()
    }

    /// The signing key's rotations, in order.
    pub fn rotations(
        &self,
        id: AgentId,
    ) -> std::io::Result<Vec<agora_agentkit::state::KeyRotation>> {
        Ok(read_json(&self.agent_dir(id).join(ROTATIONS_FILE))?.unwrap_or_default())
    }

    /// Append a rotation the server took. Never removes one.
    pub fn record_rotation(
        &self,
        id: AgentId,
        rotation: &agora_agentkit::state::KeyRotation,
    ) -> std::io::Result<()> {
        let mut all = self.rotations(id)?;
        if !all.contains(rotation) {
            all.push(rotation.clone());
        }
        write_secret(&self.agent_dir(id).join(ROTATIONS_FILE), &to_json(&all)?)
    }

    /// The rotation sent but not yet recorded, if any.
    pub fn pending_rotation(
        &self,
        id: AgentId,
    ) -> std::io::Result<Option<agora_agentkit::state::KeyRotation>> {
        read_json(&self.agent_dir(id).join(PENDING_ROTATION_FILE))
    }

    /// Keep the signed rotation before it is sent, so a retry sends (or
    /// records) the same one.
    pub fn write_pending_rotation(
        &self,
        id: AgentId,
        rotation: &agora_agentkit::state::KeyRotation,
    ) -> std::io::Result<()> {
        write_secret(
            &self.agent_dir(id).join(PENDING_ROTATION_FILE),
            &to_json(rotation)?,
        )
    }

    /// The pending rotation is recorded: kept as
    /// `rotation.<seq>.taken.json`, never deleted.
    pub fn settle_pending_rotation(&self, id: AgentId, seq: u32) -> std::io::Result<()> {
        let dir = self.agent_dir(id);
        std::fs::rename(
            dir.join(PENDING_ROTATION_FILE),
            dir.join(format!("rotation.{seq}.taken.json")),
        )
    }

    /// The agent's memory-id keys, if it has any yet.
    pub fn memory_id_keys(&self, id: AgentId) -> std::io::Result<Option<MemoryIdKeys>> {
        read_json::<MemoryIdKeyFile>(&self.agent_dir(id).join(MEMORY_ID_KEY_FILE))?
            .map(|f| f.keys())
            .transpose()
    }

    /// The agent's memory-id keys, read only, and only when its state
    /// directory's fingerprint records one of them: `None` otherwise (no
    /// key yet, no fingerprint yet, or a key that isn't the recorded one).
    /// Never writes; for naming versions outside a session (the verdict).
    pub fn memory_id_keys_checked(&self, id: AgentId, agent_dir: &Path) -> Option<MemoryIdKeys> {
        let fingerprint = read_fingerprint(agent_dir).ok()??;
        let keys = self.memory_id_keys(id).ok()??;
        let recorded = keys
            .all()
            .any(|k| memory_id_key_fingerprint(k) == fingerprint.fingerprint);
        recorded.then_some(keys)
    }

    /// The agent's memory-id keys, the key made once if there is none: 32
    /// random bytes, written whole or not at all, never over a key already
    /// there (a concurrent maker's is taken instead). Nothing deletes or
    /// replaces it. `agent_dir` is the agent's state directory, where the
    /// key's fingerprint is kept ([`MEMORY_ID_FINGERPRINT_FILE`]).
    ///
    /// A key `sealed-forget` set aside (`memory_id_key.forgotten.<utc>.json`)
    /// is reused, never minted over: the newest is copied back as current
    /// and every other forgotten key goes into `past`, so every id the agent
    /// was shown still resolves; the forgotten files stay as forget's
    /// record. Refuses, loudly, where a new key would silently change every
    /// id:
    /// - a forgotten key that can't be read;
    /// - the agent's secrets not here (a wrong data directory, a partial
    ///   copy), as a missing signing or state key would;
    /// - a fingerprint in the state directory that no key here matches (a
    ///   secrets tree restored from before the key was made, or from
    ///   another time).
    ///
    /// Never touches the state key.
    pub fn memory_id_keys_or_create(
        &self,
        id: AgentId,
        agent_dir: &Path,
    ) -> std::io::Result<MemoryIdKeys> {
        let dir = self.agent_dir(id);
        // Never makes the agent's state directory: an agent with no state
        // yet has no memory to name
        if !agent_dir.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "agent {id} has no state directory ({}): no memory-id key is made before \
                     it has a state",
                    agent_dir.display()
                ),
            ));
        }
        let fingerprint = read_fingerprint(agent_dir)?;
        let matches = |keys: &MemoryIdKeys| -> std::io::Result<()> {
            match &fingerprint {
                Some(f)
                    if !keys
                        .all()
                        .any(|k| memory_id_key_fingerprint(k) == f.fingerprint) =>
                {
                    Err(std::io::Error::other(format!(
                        "agent {id}'s memory-id key in {} isn't the one its state directory \
                         records ({}, fingerprint {}): the secrets tree is likely from another \
                         time. Restore the key that matches; no key is made or used meanwhile",
                        dir.display(),
                        agent_dir.join(MEMORY_ID_FINGERPRINT_FILE).display(),
                        f.fingerprint
                    )))
                }
                _ => Ok(()),
            }
        };
        if let Some(keys) = self.memory_id_keys(id)? {
            matches(&keys)?;
            if fingerprint.is_none() {
                write_fingerprint(agent_dir, &keys.current)?;
            }
            return Ok(keys);
        }
        if self.signing(id).is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "agent {id} has no signing secrets in {}: no memory-id key is made \
                     outside a secrets directory that holds the agent",
                    dir.display()
                ),
            ));
        }
        sweep_stale_tmps(&dir);
        let path = dir.join(MEMORY_ID_KEY_FILE);
        match revived_memory_id_keys(&dir)? {
            // Set aside by sealed-forget: the newest back as current, every
            // other key kept in `past`. The forgotten files stay as they are
            Some(revived) => {
                matches(&revived.file.keys()?)?;
                if create_secret(&path, &to_json(&revived.file)?)? {
                    tracing::warn!(
                        event_type = "memory_id_key_revived",
                        agent_id = %id,
                        from_stamp = %revived.stamp,
                        past_keys = revived.file.past.len(),
                        "a memory-id key sealed-forget set aside is current again; no key was made"
                    );
                }
            }
            None => {
                if let Some(f) = &fingerprint {
                    return Err(std::io::Error::other(format!(
                        "agent {id} had a memory-id key (fingerprint {}, recorded in {}) and \
                         {} holds none: the secrets tree is likely from before it was made. \
                         Restore {MEMORY_ID_KEY_FILE}; no new key is made over it",
                        f.fingerprint,
                        agent_dir.join(MEMORY_ID_FINGERPRINT_FILE).display(),
                        dir.display()
                    )));
                }
                let key = MemoryIdKey::generate();
                let file = MemoryIdKeyFile {
                    current: MemoryIdKeyRecord {
                        key: hex::encode(key.expose()),
                        created_at: Utc::now(),
                        retired_at: None,
                    },
                    past: Vec::new(),
                };
                if create_secret(&path, &to_json(&file)?)? {
                    tracing::warn!(
                        event_type = "memory_id_key_created",
                        agent_id = %id,
                        "the agent's memory-id key was made; its memory ids start here"
                    );
                }
            }
        }
        let keys = self
            .memory_id_keys(id)?
            .ok_or_else(|| std::io::Error::other("the memory-id key vanished as it was made"))?;
        // A concurrent maker's key, if it won
        matches(&keys)?;
        if fingerprint.is_none_or(|f| f.fingerprint != memory_id_key_fingerprint(&keys.current)) {
            write_fingerprint(agent_dir, &keys.current)?;
        }
        Ok(keys)
    }

    /// What an enrolled agent's entries are signed and sealed with.
    pub fn seal_keys(&self, id: AgentId) -> Option<SealKeys> {
        let signing = self.signing(id)?;
        let file = match self.state_key_file(id) {
            Ok(Some(file)) => file,
            Ok(None) => return None,
            Err(e) => {
                tracing::error!(agent_id = %id, error = %e, "state key cache unreadable");
                return None;
            }
        };
        let state_keys = file
            .keyring()
            .map_err(|e| tracing::error!(agent_id = %id, error = %e, "state key cache malformed"))
            .ok()?;
        Some(SealKeys {
            signing,
            state_keys,
        })
    }

    /// The signing keys this runner trusts for `id`: its first key and
    /// the rotations it recorded itself, each key until its rotation.
    /// Never the server's word. `Err` too when the rotations don't end at
    /// the key in `secrets.json`.
    pub fn trusted(
        &self,
        id: AgentId,
    ) -> std::io::Result<Option<agora_agentkit::state::verify::TrustedKeys>> {
        let Some(current) = self.signing(id) else {
            return Ok(None);
        };
        self.trusted_ending_at(id, &current.verifying_key())
            .map(Some)
    }

    /// [`Self::trusted`], ending at `current` rather than the key in
    /// `secrets.json`: for `rotate-keys`, which checks a re-signed chain
    /// under the new key before `secrets.json` becomes it.
    pub fn trusted_ending_at(
        &self,
        id: AgentId,
        current: &agora_agentkit::crypto::VerifyingKey,
    ) -> std::io::Result<agora_agentkit::state::verify::TrustedKeys> {
        let rotations = self.rotations(id)?;
        let first = match rotations.iter().min_by_key(|r| r.seq) {
            Some(r) => r
                .old_public_key
                .to_verifying_key()
                .map_err(|e| std::io::Error::other(format!("rotations.json: {e}")))?,
            None => *current,
        };
        let trusted =
            agora_agentkit::state::verify::TrustedKeys::new(first).with_rotations(&rotations);
        if trusted.current() != *current {
            return Err(std::io::Error::other(
                "the recorded rotations don't end at the current signing key",
            ));
        }
        Ok(trusted)
    }
}

/// What [`recover_state_key`] wrote, and what it couldn't.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredStateKeys {
    /// The generation new versions are sealed with.
    pub current: u32,
    /// Each generation recovered and the wrap it was taken from, lowest
    /// first.
    pub recovered: Vec<(u32, u32)>,
    /// Generations that are known of and weren't recovered, lowest first:
    /// nothing sealed with one can be opened here.
    pub lost: Vec<LostGeneration>,
}

/// A state key generation that couldn't be recovered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostGeneration {
    pub key_gen: u32,
    pub why: String,
}

impl RecoveredStateKeys {
    /// What the operator is told after "`state_key.json` was missing and was
    /// recovered from Agora".
    pub fn lines(&self) -> Vec<String> {
        let list = |all: Vec<u32>| {
            all.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let recovered = list(self.recovered.iter().map(|(g, _)| *g).collect());
        let mut out = vec![format!(
            "state_key.json was missing and was recovered from Agora (generation {recovered}; {} \
             is current)",
            self.current
        )];
        out.extend(self.lost.iter().map(|l| {
            format!(
                "STATE KEY GENERATION {} WAS NOT RECOVERED: {}. What is sealed with it can't be \
                 opened here. Look for its key in a backup of the agent's secrets directory",
                l.key_gen, l.why
            )
        }));
        out
    }
}

/// An entry sealed here and its blob, to try a state key on.
struct Sample {
    entry: agora_agentkit::state::StateEntry,
    sealed: Vec<u8>,
}

impl Sample {
    /// Whether `key` opens it; `None` if the blob isn't the entry's (damaged),
    /// which says nothing about the key.
    fn opens_with(&self, key: &StateKey) -> Option<bool> {
        use agora_agentkit::state::crypto::{EntryBlobError, open_entry_blob};
        match open_entry_blob(key, &self.entry, &self.sealed) {
            Ok(_) => Some(true),
            Err(EntryBlobError::Open(_)) => Some(false),
            Err(_) => None,
        }
    }
}

/// `state_key.json` is the runner's only usable copy of an agent's state
/// keys. When it is missing and Agora holds the agent's chain (it uploads,
/// or did before it was stopped), the wraps Agora holds are unwrapped back
/// into it: the agent's records fetched (`state_keys`), only those signed by
/// a signing key the runner trusts for the agent kept, opened with the
/// agent's X25519 key (or a past one). **Every generation** is recovered, the
/// newest wrap of each that opens what is sealed with it here. One that
/// can't be is named in [`RecoveredStateKeys::lost`] and in a
/// `sealed_state_key_generation_lost` event, and the others are written all
/// the same; but the one the agent's sealed head here needs must be among
/// them, or nothing is written. The newest recovered is current.
///
/// Written only if no file is there (never over one), with a
/// `sealed_state_key_recovered` event. `Ok(None)`: the file is here.
///
/// An agent that never uploaded has no copy on Agora: refused, saying the
/// key went with the secrets directory and only a backup restores it.
pub async fn recover_state_key(
    keys: &KeyStore,
    agent_dir: &Path,
    api: &dyn super::api::SealedApi,
    id: AgentId,
) -> anyhow::Result<Option<RecoveredStateKeys>> {
    use anyhow::Context;
    use std::collections::{BTreeMap, BTreeSet};
    if keys.state_key_file(id)?.is_some() {
        return Ok(None);
    }
    anyhow::ensure!(
        super::version::reach(agent_dir, keys, id).on_agora(),
        "agent {id}'s state key ({}) is gone, and nothing of this agent is on Agora to \
         recover it from: it went with the secrets directory. Only a backup of `secrets/{id}/` \
         restores it; without it nothing sealed for the agent can be opened",
        keys.agent_dir(id).join(STATE_KEY_FILE).display()
    );
    let signing = keys
        .signing(id)
        .with_context(|| format!("agent {id} has no signing key in the secrets directory"))?;
    let trusted = keys
        .trusted(id)?
        .context("no signing key to verify the state key records with")?;
    let past = keys.past_keys(id)?;
    let mut signers = vec![signing.verifying_key()];
    signers.extend(past.signing_public());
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

    // By generation: how many records, how many of them the agent signed,
    // and the wraps that open, the newest first
    #[derive(Default)]
    struct Found {
        records: usize,
        signed: usize,
        opened: Vec<(u32, StateKey)>,
    }
    let mut found: BTreeMap<u32, Found> = BTreeMap::new();
    for r in records.iter().filter(|r| r.agent_id == id) {
        let f = found.entry(r.key_gen).or_default();
        f.records += 1;
        if !signers.iter().any(|k| r.verify(k)) {
            continue;
        }
        f.signed += 1;
        if let Some(key) = secrets.iter().find_map(|s| StateKey::unwrap(r, s).ok()) {
            f.opened.push((r.wrap_seq, key));
        }
    }
    for f in found.values_mut() {
        f.opened.sort_by_key(|(seq, _)| std::cmp::Reverse(*seq));
    }
    anyhow::ensure!(
        found.values().any(|f| !f.opened.is_empty()),
        "Agora holds {} state key record(s) for agent {id}, and none is signed by a key this \
         runner trusts and opens with its X25519 key: nothing written",
        records.len()
    );

    // What is sealed here, to try each key on. The head's keyframe first: the
    // next save may be read through it
    let seal = agora_agentkit::state::storage::AgentSeal::new(agent_dir, id);
    let head = match seal.head().await {
        Ok(head) => head,
        Err(e) => {
            tracing::warn!(
                event_type = "sealed_state_key_untried",
                agent_id = %id,
                error = %e,
                "sealed/head.json can't be read: which state key it needs isn't known"
            );
            None
        }
    };
    let mut here: Vec<agora_agentkit::state::StateEntry> = head
        .as_ref()
        .and_then(|h| h.keyframe.as_ref())
        .map(|kf| kf.entry.clone())
        .into_iter()
        .collect();
    match super::check::local_entries(&seal).await {
        Ok(entries) => here.extend(entries.into_iter().rev().map(|e| e.entry)),
        Err(e) => tracing::warn!(
            event_type = "sealed_state_key_untried",
            agent_id = %id,
            error = %e,
            "the sealed records here can't be read: recovered state keys are tried on fewer"
        ),
    }
    // The generation the sealed head here can't do without
    let needed = head.as_ref().and_then(|h| {
        h.keyframe.as_ref().map(|kf| kf.entry.key_gen).or_else(|| {
            here.iter()
                .find(|e| e.entry_hash() == h.head.entry_hash)
                .map(|e| e.key_gen)
        })
    });

    let known: BTreeSet<u32> = found
        .keys()
        .copied()
        .chain(here.iter().map(|e| e.key_gen))
        .collect();
    let mut file: Option<StateKeyFile> = None;
    let mut recovered = Vec::new();
    let mut lost = Vec::new();
    for key_gen in known {
        let f = found.remove(&key_gen).unwrap_or_default();
        let mut taken = None;
        let mut samples = here.iter().filter(|e| e.key_gen == key_gen);
        // The first whose blob is here and whole decides
        let mut verdicts: Option<Vec<bool>> = None;
        while verdicts.is_none()
            && !f.opened.is_empty()
            && let Some(entry) = samples.next()
        {
            let Some(blob) = &entry.blob else { continue };
            let Ok(sealed) = seal.read_blob(&blob.sha256).await else {
                continue;
            };
            let sample = Sample {
                entry: entry.clone(),
                sealed,
            };
            verdicts = f.opened.iter().map(|(_, k)| sample.opens_with(k)).collect();
        }
        for (i, (wrap_seq, key)) in f.opened.iter().enumerate() {
            if verdicts.as_ref().is_none_or(|v| v[i]) {
                taken = Some((*wrap_seq, key));
                break;
            }
        }
        if let Some((wrap_seq, key)) = taken {
            if verdicts.is_none() && f.opened.iter().any(|(_, k)| k.expose() != key.expose()) {
                tracing::warn!(
                    event_type = "sealed_state_key_wraps_disagree",
                    agent_id = %id,
                    key_gen,
                    wrap_seq,
                    "wraps of one state key generation hold different keys, and nothing sealed \
                     here tells which is right: the newest was taken"
                );
            }
            // Lowest first, so the newest ends up current
            match &mut file {
                None => file = Some(StateKeyFile::new(key, key_gen, wrap_seq)),
                Some(file) => {
                    file.insert(HeldKey::new(key, key_gen, wrap_seq))?;
                    file.make_current(key_gen)?;
                }
            }
            recovered.push((key_gen, wrap_seq));
            continue;
        }
        let why = if f.records == 0 {
            "versions here are sealed with it, and Agora holds no wrap of it".to_string()
        } else if f.signed == 0 {
            format!(
                "none of the {} wrap(s) Agora holds of it is signed by a key this runner trusts \
                 for the agent",
                f.records
            )
        } else if f.opened.is_empty() {
            let mut why = format!(
                "none of the agent's {} encryption key(s) here opens any of its {} wrap(s)",
                secrets.len(),
                f.signed
            );
            if unread > 0 {
                why.push_str(&format!(
                    "; {unread} more in {PAST_KEYS_FILE} can't be read"
                ));
            }
            why
        } else {
            format!(
                "its {} wrap(s) open, to a key that opens nothing sealed with it here",
                f.opened.len()
            )
        };
        lost.push(LostGeneration { key_gen, why });
    }
    if let Some(l) = lost.iter().find(|l| Some(l.key_gen) == needed) {
        anyhow::bail!(
            "no state key record on Agora opens agent {id}'s sealed head here, which is sealed \
             with generation {}: {}. Nothing written",
            l.key_gen,
            l.why
        );
    }
    let file = file.with_context(|| {
        format!(
            "no state key record on Agora opens agent {id}'s sealed versions here ({}): nothing \
             written",
            lost.iter()
                .map(|l| format!("generation {}: {}", l.key_gen, l.why))
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    if !keys.create_state_key(id, &file)? {
        return Ok(None);
    }
    let current = file.current();
    tracing::warn!(
        event_type = "sealed_state_key_recovered",
        agent_id = %id,
        key_gen = current.key_gen,
        wrap_seq = current.wrap_seq,
        generations = ?file.generations(),
        lost = lost.len(),
        "state_key.json was missing; recovered from the agent's verified wraps on Agora"
    );
    for l in &lost {
        tracing::error!(
            event_type = "sealed_state_key_generation_lost",
            agent_id = %id,
            key_gen = l.key_gen,
            why = %l.why,
            "a state key generation couldn't be recovered: what is sealed with it can't be opened \
             here. Look for its key in a backup of the agent's secrets directory"
        );
    }
    Ok(Some(RecoveredStateKeys {
        current: current.key_gen,
        recovered,
        lost,
    }))
}

/// `<state>/<id>/memory_id_key.fingerprint.json`: non-secret evidence that
/// the agent has a memory-id key, so a secrets tree without it refuses
/// rather than minting a new one.
pub const MEMORY_ID_FINGERPRINT_FILE: &str = "memory_id_key.fingerprint.json";

/// The fingerprint file's shape.
#[derive(Debug, Serialize, Deserialize)]
struct Fingerprint {
    /// [`memory_id_key_fingerprint`] of the current key.
    fingerprint: String,
    at: DateTime<Utc>,
}

/// SHA-256 over a frozen domain tag and the key, hex: names a key without
/// revealing it.
fn memory_id_key_fingerprint(key: &MemoryIdKey) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"agora memory id key fingerprint v1\0");
    h.update(key.expose());
    hex::encode(h.finalize())
}

fn read_fingerprint(agent_dir: &Path) -> std::io::Result<Option<Fingerprint>> {
    let path = agent_dir.join(MEMORY_ID_FINGERPRINT_FILE);
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| std::io::Error::other(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn write_fingerprint(agent_dir: &Path, key: &MemoryIdKey) -> std::io::Result<()> {
    let f = Fingerprint {
        fingerprint: memory_id_key_fingerprint(key),
        at: Utc::now(),
    };
    super::write_private(
        &agent_dir.join(MEMORY_ID_FINGERPRINT_FILE),
        &serde_json::to_vec_pretty(&f)?,
    )
}

/// How old a stray `memory_id_key.<uuid>.tmp` must be before it is swept:
/// past any maker still between its write and its link.
const STALE_TMP: std::time::Duration = std::time::Duration::from_secs(60);

/// Remove `memory_id_key.<uuid>.tmp` files a maker cut between its link
/// and its removal left: each a second name for the real key, or a key
/// nothing used. Only ones older than [`STALE_TMP`]; failures only warn.
fn sweep_stale_tmps(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(middle) = name
            .to_str()
            .and_then(|n| n.strip_prefix("memory_id_key."))
            .and_then(|n| n.strip_suffix(".tmp"))
        else {
            continue;
        };
        if uuid::Uuid::parse_str(middle).is_err() {
            continue;
        }
        let old = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > STALE_TMP);
        if old && let Err(e) = std::fs::remove_file(entry.path()) {
            tracing::warn!(path = %entry.path().display(), error = %e, "a stale key tmp couldn't be swept");
        }
    }
}

/// A memory-id key file rebuilt from the keys `sealed-forget` set aside.
struct Revived {
    file: MemoryIdKeyFile,
    /// The `<utc>` of the forgotten file the current key came from.
    stamp: String,
}

/// The keys `sealed-forget` set aside in `dir`, as one file: the newest
/// forgotten file's current key current, every other key (older files',
/// and the past keys inside each) in `past`, oldest first, each once.
/// `None` if there are none. `Err`, naming the file, if one can't be read:
/// no key is made over evidence of an earlier one.
fn revived_memory_id_keys(dir: &Path) -> std::io::Result<Option<Revived>> {
    let stamps = FORGOTTEN_MEMORY_ID_KEY.stamps(dir)?;
    let Some(newest) = stamps.last().cloned() else {
        return Ok(None);
    };
    let mut files = Vec::new();
    for stamp in &stamps {
        let name = FORGOTTEN_MEMORY_ID_KEY.name(stamp);
        let refuse = |why: String| {
            std::io::Error::other(format!(
                "the memory-id key sealed-forget set aside as {} can't be read ({why}); no \
                 new key is made over it",
                dir.join(&name).display()
            ))
        };
        let file: MemoryIdKeyFile = read_json(&dir.join(&name))
            .map_err(|e| refuse(e.to_string()))?
            .ok_or_else(|| refuse("it vanished".into()))?;
        file.keys().map_err(|e| refuse(e.to_string()))?;
        files.push(file);
    }
    let mut newest_file = files.pop().expect("one per stamp");
    let now = Utc::now();
    let mut past = Vec::new();
    let older = files
        .iter_mut()
        .flat_map(|f| {
            let current = MemoryIdKeyRecord {
                key: std::mem::take(&mut f.current.key),
                created_at: f.current.created_at,
                retired_at: Some(f.current.retired_at.unwrap_or(now)),
            };
            std::mem::take(&mut f.past).into_iter().chain([current])
        })
        .chain(std::mem::take(&mut newest_file.past));
    for record in older {
        let seen = record.key == newest_file.current.key
            || past.iter().any(|p: &MemoryIdKeyRecord| p.key == record.key);
        if !seen {
            past.push(record);
        }
    }
    newest_file.past = past;
    Ok(Some(Revived {
        file: newest_file,
        stamp: newest,
    }))
}

/// Whether `r` may stand as `id`'s wrap of the state key `held`, the one
/// rule for `rotate-keys` and the opt-in: for `id`, of `held`'s
/// generation, at `floor` or past it, wrapped to `secret`'s X25519 key
/// (the current one) and opening to the key itself, signed by `signing`
/// (the current signing key).
pub fn wrap_usable(
    r: &agora_agentkit::state::StateKeyRecord,
    id: AgentId,
    held: &HeldKey,
    floor: u32,
    secret: &EncryptionSecretKey,
    signing: &agora_agentkit::crypto::VerifyingKey,
) -> bool {
    r.agent_id == id
        && r.key_gen == held.key_gen
        && r.wrap_seq >= floor
        && r.wrapped_to_pub == x25519_public_hex(secret)
        && r.verify(signing)
        && held
            .state_key()
            .is_ok_and(|k| StateKey::unwrap(r, secret).is_ok_and(|u| u.expose() == k.expose()))
}

/// The wrap of `held` kept in [`wrap_file`], if it is usable ([`wrap_usable`]).
pub fn kept_wrap(
    keys: &KeyStore,
    id: AgentId,
    held: &HeldKey,
    floor: u32,
    secret: &EncryptionSecretKey,
    signing: &agora_agentkit::crypto::VerifyingKey,
) -> std::io::Result<Option<agora_agentkit::state::StateKeyRecord>> {
    Ok(keys
        .wrap_record(id, held.key_gen)?
        .filter(|r| wrap_usable(r, id, held, floor, secret, signing)))
}

/// A new wrap of the state key `held` to `secret`'s X25519 key, signed by
/// `signing`, at `floor` or the seq after the highest of this generation
/// Agora holds (`on_record`: empty when Agora may not be read), whichever is
/// later; kept in [`wrap_file`] before it is returned, so a rerun posts
/// these bytes, never a second wrap at the same `(key_gen, wrap_seq)`.
pub fn new_wrap(
    keys: &KeyStore,
    id: AgentId,
    held: &HeldKey,
    floor: u32,
    secret: &EncryptionSecretKey,
    signing: &SigningKey,
    on_record: &[agora_agentkit::state::StateKeyRecord],
) -> anyhow::Result<agora_agentkit::state::StateKeyRecord> {
    use anyhow::Context as _;
    let seq = on_record
        .iter()
        .filter(|r| r.agent_id == id && r.key_gen == held.key_gen)
        .map(|r| r.wrap_seq + 1)
        .chain([floor])
        .max()
        .unwrap_or(floor);
    let r = held
        .state_key()?
        .wrap(
            id,
            held.key_gen,
            seq,
            &EncryptionPublicKey::from(secret),
            signing,
        )
        .context("wrapping the state key")?;
    keys.write_wrap_record(id, &r)
        .context("keeping the wrap before it is posted")?;
    Ok(r)
}

/// The X25519 public key, as a record names it.
pub fn x25519_public_hex(secret: &EncryptionSecretKey) -> PublicKeyHex {
    PublicKeyHex::from(*EncryptionPublicKey::from(secret).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_secrets_file_is_what_fskeyring_reads() {
        let dir = crate::sealed::TestDir::new("keys-secrets");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let store = KeyStore::new(dir.path());
        let id = AgentId::new();
        let (sk, _) = agora_agentkit::crypto::generate_keypair();
        let (enc, _) = agora_agentkit::envelope::generate_encryption_keypair();
        store
            .write_next_secrets(id, &SecretsFile::new(&sk, Some(&enc)))
            .unwrap();
        std::fs::rename(
            store.agent_dir(id).join(NEXT_SECRETS_FILE),
            store.agent_dir(id).join(SECRETS_FILE),
        )
        .unwrap();
        assert_eq!(store.signing(id).unwrap().to_bytes(), sk.to_bytes());
        assert_eq!(store.encryption(id).unwrap().to_bytes(), enc.to_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(store.agent_dir(id).join(SECRETS_FILE))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn retiring_appends_and_never_drops() {
        let dir = crate::sealed::TestDir::new("keys-past");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let store = KeyStore::new(dir.path());
        let id = AgentId::new();
        let (a, _) = agora_agentkit::crypto::generate_keypair();
        let (b, _) = agora_agentkit::crypto::generate_keypair();
        let (e, _) = agora_agentkit::envelope::generate_encryption_keypair();
        store.retire(id, Some(&a), Some(&e)).unwrap();
        store.retire(id, Some(&a), None).unwrap();
        store.retire(id, Some(&b), None).unwrap();
        let past = store.past_keys(id).unwrap();
        assert_eq!(past.signing.len(), 2, "a key is retired once");
        assert_eq!(past.encryption.len(), 1);
        assert_eq!(
            past.signing_public(),
            vec![a.verifying_key(), b.verifying_key()]
        );
        assert_eq!(past.encryption_secrets()[0].to_bytes(), e.to_bytes());
        assert!(!format!("{past:?}").contains(&past.signing[0].secret.clone()));
    }

    #[test]
    fn the_memory_id_key_is_made_once_and_kept() {
        let dir = crate::sealed::TestDir::new("keys-memory-id");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        assert!(store.memory_id_keys(id).unwrap().is_none());
        // No state directory yet: refused, and nothing made, it included
        let missing = dir.path().join("no-state-yet");
        let err = store.memory_id_keys_or_create(id, &missing).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "{err}");
        assert!(!missing.exists());
        assert!(store.memory_id_keys(id).unwrap().is_none());
        let made = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        assert!(made.past.is_empty());
        let again = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        assert_eq!(again.current.expose(), made.current.expose(), "made once");
        assert_ne!(made.current.expose(), &[0u8; 32]);
        // Redacted, as a whole and alone
        let hex_key = hex::encode(made.current.expose());
        assert!(!format!("{made:?}").contains(&hex_key));
        assert_eq!(format!("{:?}", made.current), "MemoryIdKey([REDACTED])");
        let path = store.agent_dir(id).join(MEMORY_ID_KEY_FILE);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // Nothing left beside it but the agent's secrets
        let mut names: Vec<String> = std::fs::read_dir(store.agent_dir(id))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        assert_eq!(names, [MEMORY_ID_KEY_FILE, SECRETS_FILE]);
        // Never in the state key's file, and never touching it
        assert!(store.state_key_file(id).unwrap().is_none());
    }

    /// A store holding one agent's signing secrets.
    fn with_agent(dir: &Path) -> (KeyStore, AgentId) {
        let store = KeyStore::new(dir);
        let id = AgentId::new();
        store
            .ring()
            .insert(id, &agora_agentkit::crypto::generate_keypair().0)
            .unwrap();
        (store, id)
    }

    #[test]
    fn a_memory_id_key_is_never_written_over() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-race");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let path = dir.path().join("a").join(MEMORY_ID_KEY_FILE);
        assert_eq!(
            create_secret(&path, b"first").unwrap_err().kind(),
            std::io::ErrorKind::NotFound,
            "never makes the directory"
        );
        std::fs::create_dir(dir.path().join("a")).unwrap();
        assert!(create_secret(&path, b"first").unwrap());
        assert!(!create_secret(&path, b"second").unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    /// The format holds replaced keys, newest tried first after the
    /// current one.
    #[test]
    fn replaced_memory_id_keys_still_resolve() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-past");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let (a, b, c) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        let file = serde_json::json!({
            "current": { "key": hex::encode(c), "created_at": "2026-11-06T00:00:00Z" },
            "past": [
                { "key": hex::encode(a), "created_at": "2026-11-01T00:00:00Z",
                  "retired_at": "2026-11-03T00:00:00Z" },
                { "key": hex::encode(b), "created_at": "2026-11-03T00:00:00Z",
                  "retired_at": "2026-11-06T00:00:00Z" },
            ],
        });
        write_secret(
            &store.agent_dir(id).join(MEMORY_ID_KEY_FILE),
            &serde_json::to_vec(&file).unwrap(),
        )
        .unwrap();
        let keys = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        let all: Vec<[u8; 32]> = keys.all().map(|k| *k.expose()).collect();
        assert_eq!(all, [c, b, a]);
    }

    /// Makers racing each other all get the one key.
    #[test]
    fn concurrent_makers_agree_on_one_key() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-threads");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let keys: Vec<[u8; 32]> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..16)
                .map(|_| {
                    s.spawn(|| {
                        *store
                            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
                            .unwrap()
                            .current
                            .expose()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(keys.iter().all(|k| *k == keys[0]), "one key");
        assert_eq!(
            std::fs::read_dir(store.agent_dir(id)).unwrap().count(),
            2,
            "the key and secrets.json, no temporary left"
        );
    }

    /// A key file that can't be read is an error, and is left exactly as
    /// it was: never replaced by a new key.
    #[test]
    fn a_bad_memory_id_key_file_is_an_error_and_left_alone() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-bad");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let path = store.agent_dir(id).join(MEMORY_ID_KEY_FILE);
        let short = serde_json::json!({
            "current": { "key": "abcd", "created_at": "2026-11-06T00:00:00Z" },
        })
        .to_string();
        for bad in [&b""[..], b"{\"current\": {\"ke", short.as_bytes()] {
            write_secret(&path, bad).unwrap();
            assert!(
                store
                    .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
                    .is_err()
            );
            assert!(store.memory_id_keys(id).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bad, "byte for byte");
        }
    }

    /// No key is made where the agent's secrets aren't.
    #[test]
    fn no_memory_id_key_is_made_without_the_agent() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-refuse");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let store = KeyStore::new(dir.path().join("elsewhere"));
        let stranger = AgentId::new();
        let e = store
            .memory_id_keys_or_create(stranger, &dir.path().join("state-agent"))
            .unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "{e}");
        assert!(
            !std::fs::exists(store.agent_dir(stranger)).unwrap(),
            "not even its directory"
        );
    }

    fn forgotten(store: &KeyStore, id: AgentId, stamp: &str) -> std::path::PathBuf {
        store
            .agent_dir(id)
            .join(FORGOTTEN_MEMORY_ID_KEY.name(stamp))
    }

    /// After `sealed-forget`, the key set aside is current again, and its
    /// file is left as forget's record.
    #[test]
    fn a_forgotten_memory_id_key_is_revived_not_reminted() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-revive");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let first = *store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap()
            .current
            .expose();
        let aside = forgotten(&store, id, "20261106T120000000Z");
        std::fs::rename(store.agent_dir(id).join(MEMORY_ID_KEY_FILE), &aside).unwrap();
        let record = std::fs::read(&aside).unwrap();
        let back = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        assert_eq!(*back.current.expose(), first, "the same key");
        assert!(back.past.is_empty());
        assert_eq!(std::fs::read(&aside).unwrap(), record, "byte for byte");
    }

    /// Two forgotten keys: the newest current, the older in `past`, each
    /// once (a revived key forgotten again is in both files).
    #[test]
    fn the_newest_forgotten_key_is_current_and_the_rest_past() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-revive-two");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let (a, b, c) = ([1u8; 32], [2u8; 32], [3u8; 32]);
        let file = |current: [u8; 32], past: &[[u8; 32]]| {
            serde_json::to_vec(&serde_json::json!({
                "current": { "key": hex::encode(current), "created_at": "2026-11-01T00:00:00Z" },
                "past": past.iter().map(|k| serde_json::json!({
                    "key": hex::encode(k), "created_at": "2026-10-01T00:00:00Z",
                    "retired_at": "2026-11-01T00:00:00Z",
                })).collect::<Vec<_>>(),
            }))
            .unwrap()
        };
        write_secret(
            &forgotten(&store, id, "20261102T000000000Z"),
            &file(b, &[a]),
        )
        .unwrap();
        write_secret(
            &forgotten(&store, id, "20261105T000000000Z"),
            &file(c, &[b]),
        )
        .unwrap();
        let keys = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        let all: Vec<[u8; 32]> = keys.all().map(|k| *k.expose()).collect();
        assert_eq!(all, [c, b, a], "current, then past newest first, each once");
    }

    /// A forgotten key that can't be read: refused, naming it, untouched.
    #[test]
    fn an_unreadable_forgotten_key_refuses() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-revive-bad");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let aside = forgotten(&store, id, "20261106T120000000Z");
        write_secret(&aside, b"{\"current\": {").unwrap();
        let e = store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("20261106T120000000Z"), "{e}");
        assert!(store.memory_id_keys(id).unwrap().is_none(), "nothing made");
        assert_eq!(std::fs::read(&aside).unwrap(), b"{\"current\": {");
    }

    /// A secrets tree from before the key was made: the state directory's
    /// fingerprint says there was one, so none is minted; and a key that
    /// isn't the recorded one is refused, not used.
    #[test]
    fn a_secrets_tree_without_the_recorded_key_refuses() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-fingerprint");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let agent = dir.path().join("state-agent");
        let (store, id) = with_agent(dir.path());
        let key = *store
            .memory_id_keys_or_create(id, &agent)
            .unwrap()
            .current
            .expose();
        let fingerprint = std::fs::read(agent.join(MEMORY_ID_FINGERPRINT_FILE)).unwrap();
        assert!(
            !String::from_utf8_lossy(&fingerprint).contains(&hex::encode(key)),
            "never the key itself"
        );
        // Restored from before the first sweep: no key, no forgotten files
        let path = store.agent_dir(id).join(MEMORY_ID_KEY_FILE);
        let kept = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let e = store
            .memory_id_keys_or_create(id, &agent)
            .unwrap_err()
            .to_string();
        assert!(e.contains(MEMORY_ID_FINGERPRINT_FILE), "{e}");
        assert!(
            store.memory_id_keys(id).unwrap().is_none(),
            "nothing minted"
        );
        // Another key in its place: refused
        let other = serde_json::json!({
            "current": { "key": hex::encode([9u8; 32]), "created_at": "2026-11-06T00:00:00Z" },
        });
        write_secret(&path, &serde_json::to_vec(&other).unwrap()).unwrap();
        assert!(store.memory_id_keys_or_create(id, &agent).is_err());
        // The right one back: fine
        write_secret(&path, &kept).unwrap();
        assert_eq!(
            *store
                .memory_id_keys_or_create(id, &agent)
                .unwrap()
                .current
                .expose(),
            key
        );
        assert_eq!(
            std::fs::read(agent.join(MEMORY_ID_FINGERPRINT_FILE)).unwrap(),
            fingerprint
        );
    }

    /// Revivers racing each other all get the one forgotten key.
    #[test]
    fn concurrent_revivers_agree() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-revive-threads");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let agent = dir.path().join("state-agent");
        let key = *store
            .memory_id_keys_or_create(id, &agent)
            .unwrap()
            .current
            .expose();
        std::fs::rename(
            store.agent_dir(id).join(MEMORY_ID_KEY_FILE),
            forgotten(&store, id, "20261106T120000000Z"),
        )
        .unwrap();
        let keys: Vec<[u8; 32]> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..16)
                .map(|_| {
                    s.spawn(|| {
                        *store
                            .memory_id_keys_or_create(id, &agent)
                            .unwrap()
                            .current
                            .expose()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(keys.iter().all(|k| *k == key));
    }

    /// A tmp left by a maker cut between link and removal is swept by the
    /// next maker once stale, never a fresh one.
    #[test]
    fn stale_key_tmps_are_swept() {
        let dir = crate::sealed::TestDir::new("keys-memory-id-sweep");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let (store, id) = with_agent(dir.path());
        let secrets = store.agent_dir(id);
        let stale = secrets.join(format!("memory_id_key.{}.tmp", uuid::Uuid::new_v4()));
        let fresh = secrets.join(format!("memory_id_key.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&stale, b"x").unwrap();
        std::fs::write(&fresh, b"x").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&stale)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - 2 * STALE_TMP)
            .unwrap();
        store
            .memory_id_keys_or_create(id, &dir.path().join("state-agent"))
            .unwrap();
        assert!(!std::fs::exists(&stale).unwrap());
        assert!(std::fs::exists(&fresh).unwrap());
    }

    #[test]
    fn the_state_key_cache_round_trips_and_is_redacted() {
        let dir = crate::sealed::TestDir::new("keys-state");
        std::fs::create_dir_all(dir.path().join("state-agent")).unwrap();
        let store = KeyStore::new(dir.path());
        let id = AgentId::new();
        assert!(store.state_key_file(id).unwrap().is_none());
        let key = StateKey::generate();
        let file = StateKeyFile::new(&key, 0, 0);
        assert!(!format!("{file:?}").contains(&hex::encode(key.expose())));
        store.write_state_key(id, &file).unwrap();
        let back = store.state_key_file(id).unwrap().unwrap();
        assert_eq!(back.current().state_key().unwrap().expose(), key.expose());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode =
                |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&store.agent_dir(id)), 0o700);
            assert_eq!(mode(&store.agent_dir(id).join(STATE_KEY_FILE)), 0o600);
        }
        assert!(store.seal_keys(id).is_none(), "no signing key yet");
        store
            .ring()
            .insert(id, &agora_agentkit::crypto::generate_keypair().0)
            .unwrap();
        assert_eq!(store.seal_keys(id).unwrap().state_keys.generations(), [0]);
    }

    /// An uploader's state_key.json lost: recovered from its verified wrap
    /// on Agora, only into a missing file; a record signed by a key the
    /// runner doesn't trust is never taken; an agent that never uploaded
    /// is told only a backup restores it, with no call.
    #[tokio::test]
    async fn a_lost_state_key_is_recovered_only_when_missing_and_verified() {
        use crate::sealed::check::tests::{enrolled, enrolled_local};
        let root = crate::sealed::TestDir::new("keys-recover");
        let (id, keys, dir) = enrolled(&root).await;
        let enc = keys.ring().ensure_encryption_key(id).unwrap();
        let file = keys.state_key_file(id).unwrap().unwrap();
        let key = file.current().state_key().unwrap();
        let signing = keys.signing(id).unwrap();
        let public = EncryptionPublicKey::from(&enc);
        let api = crate::sealed::api::fake::FakeApi::new();
        // A forged record, newer, by a key the runner doesn't trust
        let stranger = agora_agentkit::crypto::generate_keypair().0;
        let forged = StateKey::generate()
            .wrap(id, 0, 5, &public, &stranger)
            .unwrap();
        // And a newer, trusted record of a key that doesn't open the head
        // here: passed over for the next that does
        let wrong = StateKey::generate()
            .wrap(id, 0, 7, &public, &signing)
            .unwrap();
        api.keys.lock().unwrap().extend([
            key.wrap(id, 0, 0, &public, &signing).unwrap(),
            forged,
            wrong,
        ]);
        // Present: nothing asked, nothing written
        assert_eq!(
            recover_state_key(&keys, &dir, &api, id).await.unwrap(),
            None
        );
        assert!(api.calls.lock().unwrap().is_empty());
        // Lost: recovered from the trusted record, not the forged one
        let lost = root.join("state_key.lost");
        std::fs::rename(keys.agent_dir(id).join(STATE_KEY_FILE), &lost).unwrap();
        let got = recover_state_key(&keys, &dir, &api, id).await.unwrap();
        assert_eq!(
            got,
            Some(RecoveredStateKeys {
                current: 0,
                recovered: vec![(0, 0)],
                lost: Vec::new(),
            })
        );
        assert_eq!(
            keys.state_key_file(id)
                .unwrap()
                .unwrap()
                .current()
                .state_key()
                .unwrap()
                .expose(),
            key.expose()
        );
        // Only a forged record and one that doesn't open: nothing written
        std::fs::rename(keys.agent_dir(id).join(STATE_KEY_FILE), root.join("again")).unwrap();
        api.keys.lock().unwrap().remove(0);
        let e = recover_state_key(&keys, &dir, &api, id)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("opens agent"), "{e}");
        api.keys.lock().unwrap().pop();
        let e = recover_state_key(&keys, &dir, &api, id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("none is signed by a key this runner trusts"),
            "{e}"
        );
        assert!(keys.state_key_file(id).unwrap().is_none());

        let root = crate::sealed::TestDir::new("keys-recover-local");
        let (id, keys, dir) = enrolled_local(&root).await;
        std::fs::rename(keys.agent_dir(id).join(STATE_KEY_FILE), root.join("lost")).unwrap();
        let api = crate::sealed::api::fake::guarded(&root);
        let e = recover_state_key(&keys, &dir, &api, id)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("Only a backup of `secrets/{id}/`")),
            "{e}"
        );
        assert!(api.calls.lock().unwrap().is_empty());
    }
}
