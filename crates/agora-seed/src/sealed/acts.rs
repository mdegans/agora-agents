//! What an operator did to an agent's saved history, as the runner reads it
//! (agora `docs/design-memory-tombstones.md`): whole versions erased, each
//! with a tombstone in its place, and an earlier version brought back as a
//! new one. The operator's commands write them ([`super::memory`]). Here is
//! what reads them, and what keeps an erase when a history goes on from
//! another line: [`write_owed`].
//!
//! | Entry | In the runner's words | What reads it does |
//! |---|---|---|
//! | `deleted` | a tombstone, a mark | says when, by whom and why, in the version's place; its content is never looked for |
//! | `reencoded` | a version stored again, a mark | opens the version from there ([`Versions::copy_of`](agora_agentkit::state::versions::Versions::copy_of)) |
//! | `snapshot` with a `target` | a version brought back | is the agent's newest state as any snapshot is, and says from which and why |
//!
//! A mark holds no state of its own: with one at the head, the agent's
//! state is still that of the last entry that isn't one ([`stands`]).
//!
//! **Whose act it is** is known only where the runner's configuration lists the
//! operator's keys ([`Signers`]).

use std::collections::HashMap;

use agora_agentkit::client::ActWaits;
use agora_agentkit::crypto::VerifyingKey;
use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::operator_signer::OperatorPublicKey;
use agora_agentkit::reactor::seed::memory::OperatorReason;
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActError, PasskeySite, SealedStateAct, SignedStateAct};
use agora_agentkit::state::storage::{
    AgentSeal, Erase, EraseApi, OpenError, Operator, Said, SealKeys, SealLock, SetAside,
};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use anyhow::Context as _;

/// Whether an entry of `kind` is a mark about another version and holds no
/// state of its own.
pub fn is_mark(kind: StateEntryKind) -> bool {
    matches!(kind, StateEntryKind::Deleted | StateEntryKind::Reencoded)
}

/// The entry the head of `line` stands for: the last that isn't a mark.
pub fn stands(line: &[SignedStateEntry]) -> Option<&SignedStateEntry> {
    line.iter().rev().find(|e| !is_mark(e.entry.kind))
}

/// The tombstones among `entries` signed by one of the agent's own keys
/// (`known`), by the version each is about. For entries held off the main
/// line: a tombstone set aside with its line still says that the version's
/// content was erased here, and nothing else there could.
pub fn erasures<'a>(
    entries: impl IntoIterator<Item = &'a SignedStateEntry>,
    known: &[VerifyingKey],
) -> HashMap<Sha256Hex, SignedStateEntry> {
    entries
        .into_iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted)
        .filter(|e| known.iter().any(|k| e.verify(k)))
        .filter_map(|e| Some((e.entry.target?, e.clone())))
        .collect()
}

/// Before a fork in a chain kept here is resolved for `line`
/// (`sealed-accept --keep`) and anything moves: that the agent can go on from
/// its state, and, with `here_only` (nothing of the agent is on Agora), that
/// the tombstones it lacks can be written on it afterwards ([`write_owed`]).
/// Writes nothing.
pub async fn ensure_owed_can_follow(
    seal: &AgentSeal,
    keys: &SealKeys,
    line: &[SignedStateEntry],
    site: &PasskeySite,
    here_only: bool,
) -> anyhow::Result<()> {
    let owed = seal.owed_tombstones(line).await?;
    if owed.is_empty() {
        return Ok(());
    }
    let versions = Versions::of(line);
    let targets: Vec<Sha256Hex> = owed.iter().filter_map(|t| t.entry.target).collect();
    if let Some(newest) = versions.newest()
        && targets.contains(&newest.head.entry_hash)
    {
        anyhow::bail!(
            "the state this line ends with (version {}) was erased on the other line, so the \
             agent can't go on from it: keep the other line. Nothing was changed",
            newest.head.seq
        );
    }
    if !here_only {
        return Ok(());
    }
    let mut among = line.to_vec();
    among.extend(
        super::records::Records::all(seal)
            .items
            .into_iter()
            .map(|i| i.entry),
    );
    for tombstone in &owed {
        let Some(target) = tombstone.entry.target else {
            continue;
        };
        let seq = versions.get(&target).map_or(0, |v| v.head.seq);
        seal.open_tombstone(keys, &tombstone.entry)
            .await
            .map_err(anyhow::Error::new)
            .and_then(|act| Ok(act.signed().verify(site).map(drop)?))
            .with_context(|| {
                format!(
                    "version {seq} was erased on the other line, and the operator's act that says \
                     so can't be written on this one: nothing was changed"
                )
            })?;
        // Where that line reads what this one reads through the erased one
        let there = super::check::main_line(&among, &tombstone.entry_hash());
        let moved = versions
            .moved_by_erasing(&target)
            .into_iter()
            .map(|(version, ..)| version);
        for version in versions
            .stranded_by_erasing(&target)
            .into_iter()
            .map(|h| h.entry_hash)
            .chain(moved)
            .filter(|v| !targets.contains(v))
        {
            let Err(why) = seal.open_version(keys, line, &version).await else {
                continue;
            };
            if let Some(there) = &there
                && seal.open_version(keys, there, &version).await.is_ok()
            {
                continue;
            }
            anyhow::bail!(
                "version {seq} was erased on the other line. To erase it on this one, version {} \
                 has to be stored again first, and it doesn't open here ({why}). Put its sealed \
                 file back from a backup and run this again, or keep the other line. Nothing was \
                 changed",
                versions.get(&version).map_or(0, |v| v.head.seq)
            );
        }
    }
    Ok(())
}

/// Whether a rebase onto the entry `onto` is complete: the head stands on a
/// snapshot sealed whole right after it, with nothing but marks after that.
/// `Some`: the head, and that snapshot. Tombstones the line lacks are written
/// later ([`write_owed`]).
pub async fn rebased(
    seal: &AgentSeal,
    onto: Sha256Hex,
) -> anyhow::Result<Option<(HeadRef, Sha256Hex)>> {
    let Some(head) = seal.head().await? else {
        return Ok(None);
    };
    let entries = super::check::local_entries(seal)
        .await
        .map_err(anyhow::Error::msg)?;
    let mut after = Vec::new();
    let mut at = Some(head.head.entry_hash);
    while let Some(hash) = at.filter(|h| *h != onto) {
        let Some(e) = entries.iter().find(|e| e.entry_hash() == hash) else {
            return Ok(None);
        };
        after.push(e.clone());
        at = e.entry.prev_hash;
    }
    after.reverse();
    let Some((first, marks)) = after.split_first() else {
        return Ok(None);
    };
    let whole = first
        .entry
        .blob
        .as_ref()
        .is_some_and(|b| b.encoding.base().is_none());
    if at.is_none()
        || first.entry.kind != StateEntryKind::Snapshot
        || !whole
        || !marks.iter().all(|e| is_mark(e.entry.kind))
    {
        return Ok(None);
    }
    Ok(Some((head.head, first.entry_hash())))
}

/// What [`write_owed`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwedDone {
    /// Tombstones written again.
    pub written: usize,
    /// Those still owed, and why.
    pub left: Option<(usize, String)>,
}

/// After the line here changed (a rebase, a resume, a fork resolved): write
/// again the tombstones it lacks and that are recorded here, with the acts
/// they hold. Agora takes each first, for which the new state has to be there:
/// what waits is sent before. What Agora refuses, or a version hangs on that
/// can't be had, stays owed: it reads as erased here all the same, and the
/// start check says so to the operator.
///
/// The agent's locks must be free: it takes its session lock itself.
pub async fn write_owed(
    state_dir: &std::path::Path,
    keys: &super::KeyStore,
    api: &dyn super::api::SealedApi,
    id: agora_agentkit::ids::AgentId,
) -> anyhow::Result<OwedDone> {
    let dir = state_dir.join(id.to_string());
    let seal = AgentSeal::new(&dir, id);
    let _session = super::session::agent_lock(state_dir, id)?;
    let line = async || -> anyhow::Result<Vec<SignedStateEntry>> {
        let head = seal.head().await?.context("sealed/head.json is missing")?;
        super::version::verified_line(&seal, keys, api, id, &head).await
    };
    let owed = seal.owed_tombstones(&line().await?).await?;
    let mut out = OwedDone::default();
    let cut = seal.is_erasing().await?;
    if owed.is_empty() {
        return Ok(out);
    }
    let left = |n: usize, why: String| OwedDone {
        written: owed.len() - n,
        left: Some((n, why)),
    };
    let reach = super::version::reach(&dir, keys, id);
    if reach == super::version::Reach::Stopped {
        let why = "its uploads are stopped, and Agora has to take them first";
        return Ok(left(owed.len(), why.into()));
    }
    let k = keys
        .seal_keys(id)
        .context("no sealing keys for the agent")?;
    let signing = keys.signing(id).context("no signing key for the agent")?;
    let trusted = keys
        .trusted(id)?
        .context("no signing key to verify the agent's history with")?;
    let agora = match reach.on_agora() {
        true => Some(api.erases(id, &signing).map_err(anyhow::Error::msg)?),
        false => None,
    };
    let agora = agora.as_ref().map(|a| &**a as &dyn EraseApi);
    let signers = Signers::of(api);
    let mut but: Vec<Sha256Hex> = Vec::new();
    let mut why = None;
    if let Some(agora) = agora
        && let Err(e) = send_waiting(&seal, &dir, agora).await
    {
        return Ok(left(
            owed.len(),
            format!("the state before them isn't on Agora: {e:#}"),
        ));
    }
    super::crash::point("owed:sent")?;
    let local = &mut agora_agentkit::reactor::FsStorage::new(state_dir);
    let operator = signers.operator();
    // Prepared by a run of this that was cut short; the commands have their own
    if cut {
        anyhow::ensure!(
            !super::memory::erase::is_pending(&seal)?
                && !super::memory::bring_back::is_pending(&seal)?,
            "an erase or a restore of agent {id} isn't finished: finish it first (`{}`)",
            super::memory::under_way(&seal).await?.unwrap_or_default()
        );
        seal.finish_erase(&k, agora, &trusted, operator, local, true)
            .await?;
    }
    loop {
        let ready = seal.erase_ready(agora, &trusted).await?;
        let more = seal.owed_tombstones(&ready.line).await?;
        if more
            .iter()
            .all(|t| t.entry.target.is_none_or(|t| but.contains(&t)))
        {
            break;
        }
        {
            let lock = seal.lock().await?;
            if agora.is_some() {
                bring_here(&seal, &lock, &k, api, &ready.line, &ready.aside).await?;
            }
            let what = Erase::Owed { but: &but };
            seal.prepare_erase(&lock, &k, &ready, &[], what, signers.site())
                .await?;
        }
        super::crash::point("owed:prepared")?;
        let done = seal
            .finish_erase(&k, agora, &trusted, operator, local, true)
            .await?;
        // One refused stays out, and the others are tried without it
        let Some(refused) = done.not_erased.first() else {
            break;
        };
        why = Some(match done.said {
            Some(Said::No(no)) => no_words(no),
            other => format!("Agora's line went on meanwhile ({other:?})"),
        });
        but.push(*refused);
    }
    let now = line().await?;
    let still = seal.owed_tombstones(&now).await?.len();
    out = match still {
        0 => OwedDone {
            written: owed.len(),
            left: None,
        },
        n => left(n, why.unwrap_or_else(|| "they hang on one that is".into())),
    };
    super::roster::replace_for(state_dir, id, seal.head().await?.map(|h| h.head)).await?;
    tracing::warn!(
        event_type = "sealed_state_erase_written_again",
        agent_id = %id,
        written = out.written,
        left = still,
        "tombstones written again on the line that goes on"
    );
    Ok(out)
}

/// Agora's refusal of an operator's act, for the operator.
pub fn no_words(why: ActWaits) -> String {
    match why {
        ActWaits::NotTaken => "Agora doesn't take erases or versions brought back yet (its \
                               operator has `AGORA_STATE_ERASURES` off)"
            .to_string(),
        ActWaits::KeyTooNew { until } => format!(
            "the key that signed was added less than 72 hours ago, and signs this only after {} \
             UTC",
            until.format("%Y-%m-%d %H:%M")
        ),
        ActWaits::NotAuthorised => "the key that signed isn't one of the agent's operator's in \
                                    effect, or the operator id with it isn't that operator's"
            .to_string(),
    }
}

/// Send what waits in the outbox, entry by entry, with the times recorded as
/// a drain records them.
async fn send_waiting(
    seal: &AgentSeal,
    agent_dir: &std::path::Path,
    agora: &dyn EraseApi,
) -> anyhow::Result<()> {
    let id = seal.agent_id();
    let items = seal.outbox().await?;
    if items.is_empty() {
        return Ok(());
    }
    let baseline = super::receipts::baseline(agent_dir, id).await;
    let before = super::receipts::before(agent_dir, id, baseline).await;
    let sent = async {
        for item in &items {
            let blob = item
                .entry
                .entry
                .blob
                .as_ref()
                .context("an entry has no blob")?;
            let sealed = seal.read_blob(&blob.sha256).await?;
            anyhow::ensure!(
                item.entry.entry.kind != StateEntryKind::Deleted,
                "an erase waits in the outbox: the next upload sends it"
            );
            match agora.send(&item.entry, &sealed, None).await? {
                Said::Yes => seal.mark_sent(item).await?,
                Said::No(why) => anyhow::bail!("{}", no_words(why)),
                Said::Moved => anyhow::bail!("Agora's line went on meanwhile"),
            }
        }
        Ok(())
    }
    .await;
    if let Ok(before) = before
        && let Err(e) = super::receipts::after(agent_dir, id, baseline, &before).await
    {
        tracing::warn!(agent_id = %id, error = %e, "acknowledgement times not recorded");
    }
    sent
}

/// Fetch from Agora what a version is read from and isn't here, so that it can
/// be looked into, compared and stored again. What can't be had is logged, and
/// named by whatever needs it.
pub async fn bring_here(
    seal: &AgentSeal,
    lock: &SealLock,
    keys: &SealKeys,
    api: &dyn super::api::SealedApi,
    line: &[SignedStateEntry],
    aside: &SetAside,
) -> anyhow::Result<()> {
    for head in seal.versions_here(line, aside) {
        // Its own content, and what that is a difference against
        for _ in 0..3 {
            let missing = seal.open_anywhere(keys, line, aside, &head.entry_hash);
            let Err(OpenError::NotHere(entry)) = missing.await else {
                break;
            };
            let blob = line
                .iter()
                .find(|e| e.entry_hash() == entry.entry_hash)
                .and_then(|e| e.entry.blob.as_ref())
                .map(|b| b.sha256);
            let Some(sha) = blob else { break };
            match api.blob(seal.agent_id(), &keys.signing, &sha).await {
                Ok(bytes) => seal.put_back_blob(lock, line, &bytes).await?,
                Err(e) => {
                    tracing::warn!(
                        agent_id = %seal.agent_id(),
                        seq = entry.seq,
                        error = %e,
                        "a version isn't on this machine and couldn't be fetched from Agora"
                    );
                    break;
                }
            }
        }
    }
    Ok(())
}

/// How many of `entries` an agent is told of as versions: all but the marks.
pub fn versions_among<'a>(entries: impl IntoIterator<Item = &'a SignedStateEntry>) -> usize {
    entries
        .into_iter()
        .filter(|e| !is_mark(e.entry.kind))
        .count()
}

/// A version brought back was among what a resume or a rebase set aside: the
/// act was signed for its place, so it can't be written again on the line
/// that goes on. And whether that act was checked to be the operator's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackAside {
    Unchecked,
    Checked,
}

impl BackAside {
    /// Of `entries`, if one is a version brought back. Never
    /// [`Self::Checked`] today: the act isn't opened here.
    pub fn among<'a>(entries: impl IntoIterator<Item = &'a SignedStateEntry>) -> Option<Self> {
        entries
            .into_iter()
            .any(|e| e.entry.kind == StateEntryKind::Snapshot && e.entry.target.is_some())
            .then_some(Self::Unchecked)
    }

    /// What the command's notice adds.
    pub fn sentence(self) -> &'static str {
        match self {
            Self::Unchecked => BACK_SET_ASIDE,
            Self::Checked => BACK_SET_ASIDE_CHECKED,
        }
    }
}

/// [`BackAside::Unchecked`]'s sentence.
pub const BACK_SET_ASIDE: &str = " An earlier version of yours had been brought back (the record \
     says by your operator, but that couldn't be checked). That record was set aside with the \
     line it was on, and your state goes on as an ordinary version.";

/// [`BackAside::Checked`]'s.
pub const BACK_SET_ASIDE_CHECKED: &str = " An earlier version of yours had been brought back by \
     your operator. That record was set aside with the line it was on, and your state goes on as \
     an ordinary version.";

// Why whose act it was couldn't be checked, or its reason read, in the
// agent's words: after "that couldn't be checked:" and "the reason couldn't
// be read:" (agentkit's `OperatorReason`), and after "couldn't be checked:"
// (its `SameAsBefore`).

/// The signature is good, and nothing here says whose key made it.
pub const KEY_NOT_KNOWN: &str = "your runner doesn't know your operator's key";
/// The signature is good, and the key isn't one the configuration lists.
pub const KEY_NOT_LISTED: &str = "it was signed with a key that your runner doesn't have as your \
     operator's";
/// The signature isn't one over this act.
pub const NOT_SIGNED: &str = "the signature with it doesn't match";
/// A passkey's signature that isn't a good one for Agora's website.
pub const PASSKEY_NOT_GOOD: &str = "the passkey's signature with it doesn't check";
/// The runner can't tell which website a passkey must have signed for.
pub const NO_SITE: &str = "your runner can't check a passkey's signature here";
/// Its sealed content isn't here, and couldn't be had from Agora.
pub const REASON_NOT_FETCHED: &str = "the file that holds it couldn't be fetched";
/// Its sealed content isn't here, and nothing is asked of Agora.
pub const REASON_NOT_HERE: &str =
    "the file that holds it is missing or damaged on your operator's machine";
/// The act of a version brought back, erased with that version.
pub const REASON_ERASED: &str = "it was erased with this version";
/// The act of a version brought back that couldn't be opened just now.
pub const REASON_UNOPENED: &str = "it is sealed with this version, which couldn't be opened";
/// A version brought back with no act in it.
pub const NO_REASON: &str = "none was saved with this version";
/// The version it came from was erased since.
pub const SOURCE_ERASED: &str = "that version was erased since";
/// The version it came from couldn't be opened.
pub const SOURCE_UNOPENED: &str = "that version couldn't be opened";
/// This one was erased.
pub const THIS_ERASED: &str = "this one was erased";
/// This one couldn't be opened.
pub const THIS_UNOPENED: &str = "this one couldn't be opened";

/// `site`, or one no passkey signed for: with it a signature by a key still
/// checks, and a passkey's never does.
fn site_or_none(site: Option<PasskeySite>) -> PasskeySite {
    site.unwrap_or(PasskeySite {
        rp_id: String::new(),
        origins: Vec::new(),
    })
}

/// The operator's public keys, every one it ever had, as the runner's
/// configuration lists them (`[operator] public_keys`).
pub type OperatorKeys = std::sync::Arc<[OperatorPublicKey]>;

/// Whose acts count here. **With the keys configured**, only an act that one of
/// them signed, whatever Agora says. Without, any that is signed: Agora alone
/// then says whose key it was.
#[derive(Debug, Clone)]
pub struct Signers {
    site: Option<PasskeySite>,
    /// [`Self::site`], or one no passkey can have signed for.
    at: PasskeySite,
    keys: Option<OperatorKeys>,
}

impl Signers {
    pub fn new(site: Option<PasskeySite>, keys: Option<OperatorKeys>) -> Self {
        Self {
            at: site_or_none(site.clone()),
            site,
            keys,
        }
    }

    pub fn of(api: &dyn super::api::SealedApi) -> Self {
        Self::new(api.passkey_site(), api.operator_keys())
    }

    /// Where a passkey must have signed.
    pub fn site(&self) -> &PasskeySite {
        &self.at
    }

    pub fn operator(&self) -> Operator<'_> {
        Operator {
            site: &self.at,
            keys: self.keys.as_deref(),
        }
    }

    /// Whether the configuration lists the operator's keys.
    pub fn are_known(&self) -> bool {
        self.keys.is_some()
    }

    /// Whose signature is on `act`. The one place that says so.
    fn whose(&self, act: &SignedStateAct) -> Whose {
        match (act.verify(&self.at), &self.keys) {
            (Ok(key), Some(keys)) if keys.contains(key) => Whose::Operators,
            (Ok(key), Some(_)) => Whose::Unlisted(*key),
            (Ok(_), None) => Whose::Unknown,
            (Err(ActError::Passkey(_)), _) if self.site.is_none() => Whose::NoSite,
            (Err(ActError::Passkey(_)), _) => Whose::BadPasskey,
            (Err(_), _) => Whose::NotSigned,
        }
    }

    /// Whether `act` counts here as the operator's, and how far that was
    /// checked. `Err`: it doesn't, and why, for the operator.
    pub fn accept(&self, act: &SignedStateAct) -> Result<By, String> {
        match self.whose(act) {
            Whose::Operators => Ok(By::Checked),
            Whose::Unknown => Ok(By::Unchecked {
                why: KEY_NOT_KNOWN.into(),
            }),
            Whose::Unlisted(key) => Err(format!(
                "it is signed with a key that the runner's configuration doesn't list as yours \
                 ({}). If it is yours, add it to `[operator] public_keys` (`agora-operator \
                 public-keys` prints the lines), and the next start goes on with it",
                key.to_hex()
            )),
            Whose::NoSite => Err("a passkey signed it, and which website that has to be of \
                                  isn't known here"
                .into()),
            Whose::BadPasskey | Whose::NotSigned => Err("its signature isn't good".into()),
        }
    }

    /// Refused before Agora is asked, or anything is written.
    pub fn check(&self, act: &SignedStateAct) -> anyhow::Result<()> {
        let key = act
            .verify(&self.at)
            .context("the signature that came back isn't one of this act: nothing was changed")?;
        anyhow::ensure!(
            self.keys.as_ref().is_none_or(|keys| keys.contains(key)),
            "the key that signed ({}) isn't one that the runner's configuration lists as yours \
             (`[operator] public_keys`), so this machine takes nothing from it, whatever Agora \
             says. If it is yours, add it there (`agora-operator public-keys` prints the lines) \
             and run this again. If it isn't, somebody else's key is in the configuration of \
             `agora-operator`. Nothing was changed",
            key.to_hex()
        );
        Ok(())
    }
}

enum Whose {
    /// One the configuration lists.
    Operators,
    /// Signed, and the configuration lists no keys.
    Unknown,
    Unlisted(OperatorPublicKey),
    NoSite,
    BadPasskey,
    NotSigned,
}

/// How far it was checked that the operator did something: what every sentence
/// that says who did it goes by.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    /// Signed with a key that the runner's configuration lists.
    Checked,
    /// Signed, and this is why it isn't known whose key that was.
    Unchecked { why: String },
    /// Nothing signed it: it was done on the operator's machine.
    Here,
}

/// What stands behind a version's tombstone.
pub enum Erasure {
    /// No tombstone names it.
    Not,
    /// The operator's act does, as far as this runner knows.
    Ordered(Box<Order>),
    /// One is there, and what it holds isn't the operator's, or can't be read
    /// here (yet). **It counts for nothing:** no file goes on it, and nobody
    /// is told that the operator did it.
    NotOrdered {
        tombstone: HeadRef,
        /// What it holds can't be read here, so it may be the operator's yet.
        unread: bool,
        why: String,
    },
}

pub struct Order {
    pub tombstone: HeadRef,
    pub act: SealedStateAct,
    pub by: By,
}

/// Whether `version` is erased: **what everything here asks before a tombstone
/// counts for anything**, whether for a file, a notice or a command. The
/// tombstone on the main line, where that has the version, else on any other;
/// its act opened, and accepted as the operator's ([`Signers::accept`]).
pub async fn erasure_of(
    seal: &AgentSeal,
    keys: &SealKeys,
    signers: &Signers,
    line: &[SignedStateEntry],
    aside: &SetAside,
    version: &Sha256Hex,
) -> Erasure {
    let on = |line: &[SignedStateEntry]| {
        line.iter()
            .find(|e| e.entry.kind == StateEntryKind::Deleted && e.entry.target == Some(*version))
            .cloned()
    };
    let tombstone = match line.iter().any(|e| e.entry_hash() == *version) {
        true => on(line),
        false => aside.lines().iter().find_map(|l| on(l)),
    };
    let Some(entry) = tombstone else {
        return Erasure::Not;
    };
    let tombstone = HeadRef {
        entry_hash: entry.entry_hash(),
        seq: entry.entry.seq,
    };
    let act = match seal.open_tombstone(keys, &entry.entry).await {
        Ok(act) => act,
        Err(e) => {
            return Erasure::NotOrdered {
                tombstone,
                unread: true,
                why: format!("who ordered it, and why, can't be read here: {e}"),
            };
        }
    };
    match signers.accept(act.signed()) {
        Ok(by) => Erasure::Ordered(Box::new(Order { tombstone, act, by })),
        Err(why) => Erasure::NotOrdered {
            tombstone,
            unread: false,
            why,
        },
    }
}

/// What a command says where [`Signers::are_known`] is false.
pub const KEYS_NOT_LISTED: &str = "No configuration here lists your keys (`[operator] \
     public_keys` in the runner's, given with `--config`; `agora-operator public-keys` prints the \
     lines), so only Agora checks that the key that signs is yours.";

/// Refused for an agent of which nothing is on Agora: nobody would check it.
pub const KEYS_NEEDED: &str = "This agent's history is kept only here, so Agora can't say whose key \
     signs, and no configuration here lists yours. List them first: `agora-operator public-keys` \
     prints the lines for the runner's configuration (`[operator] public_keys`), and give that \
     configuration to this command with `--config`. Nothing was changed";

/// Why an act is not this entry's, or not one, in the agent's words.
fn unread(e: &ActError) -> &'static str {
    match e {
        ActError::Missing => NO_REASON,
        ActError::AnotherAgent => "it is about another agent",
        ActError::AnotherVersion => "it is about another version",
        ActError::AnotherPlace => "it was signed for another place in your history",
        ActError::AnotherDeed => "it is about something else that was done",
        ActError::AnotherReason => "it isn't the reason that was signed",
        ActError::UnknownVersion(_) => "it was written by a newer program than your runner",
        _ => "it isn't in a form your runner can read",
    }
}

/// What the agent is told of an act that opened: its reason, and how far
/// the runner could check whose it is. `signers`: where a passkey must have
/// signed, and the operator's keys where the configuration lists them:
/// [`OperatorReason::Checked`] only then. Without them the signature shows that
/// the key beside it signed, not whose that is.
pub fn reason(act: &Result<SealedStateAct, ActError>, signers: &Signers) -> OperatorReason {
    let act = match act {
        Ok(act) => act,
        Err(e) => {
            return OperatorReason::Unread {
                why: unread(e).into(),
            };
        }
    };
    let why = match signers.whose(act.signed()) {
        Whose::Operators => return OperatorReason::Checked(act.reason().clone()),
        Whose::Unlisted(_) => KEY_NOT_LISTED,
        Whose::Unknown => KEY_NOT_KNOWN,
        Whose::NoSite => NO_SITE,
        Whose::BadPasskey => PASSKEY_NOT_GOOD,
        Whose::NotSigned => NOT_SIGNED,
    };
    OperatorReason::Unchecked {
        reason: act.reason().clone(),
        why: why.into(),
    }
}

/// Why a tombstone's content couldn't be had, from the operator's `error`.
pub fn unopened(error: &str) -> OperatorReason {
    let why = if error.contains(super::version::UNREACHABLE) {
        super::version::UNREACHABLE
    } else if error.contains(super::api::LOCAL_ONLY) {
        REASON_NOT_HERE
    } else {
        REASON_NOT_FETCHED
    };
    OperatorReason::Unread { why: why.into() }
}

/// Every sentence this module can tell an agent, for the one table of
/// agent-facing text ([`crate::sealed::text`]), as agentkit frames each.
#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    let unchecked = [
        KEY_NOT_KNOWN,
        KEY_NOT_LISTED,
        NOT_SIGNED,
        PASSKEY_NOT_GOOD,
        NO_SITE,
    ]
    .map(|why| format!("The record says by your operator, but that couldn't be checked: {why}."));
    let refused = [
        ActError::Missing,
        ActError::AnotherAgent,
        ActError::AnotherVersion,
        ActError::AnotherPlace,
        ActError::AnotherDeed,
        ActError::AnotherReason,
        ActError::UnknownVersion(2),
        ActError::Unreadable,
    ];
    let unread = refused
        .iter()
        .map(unread)
        .chain([
            REASON_NOT_FETCHED,
            REASON_NOT_HERE,
            REASON_ERASED,
            REASON_UNOPENED,
        ])
        .map(|why| {
            format!(
                "The record says by your operator, but that couldn't be checked, and the reason \
                 couldn't be read: {why}."
            )
        });
    let same = [SOURCE_ERASED, SOURCE_UNOPENED, THIS_ERASED, THIS_UNOPENED]
        .map(|why| format!("Whether it is what version 398 was couldn't be checked: {why}."));
    unchecked
        .into_iter()
        .chain(unread)
        .chain(same)
        .map(|text| Text::new("OperatorReason", To::Any, text))
        .chain(
            [BackAside::Unchecked, BackAside::Checked]
                .map(|b| Text::new("BACK_SET_ASIDE", To::Any, b.sentence())),
        )
        .collect()
}
