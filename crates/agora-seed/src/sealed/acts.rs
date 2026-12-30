//! What an operator did to an agent's saved history, as the runner reads it
//! (agora `docs/design-memory-tombstones.md`): whole versions erased, each
//! with a tombstone in its place, and an earlier version brought back as a
//! new one. **Readers only**: nothing here, or anywhere in the runner yet,
//! erases a version, brings one back or writes an entry that says so. The one
//! exception keeps an erase: a rebase writes a tombstone the line would lose
//! again (agentkit's `rebase_onto`), and deletes what it fetched for that
//! ([`fetch_for_rebase`], [`drop_fetched`]).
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
//! **What isn't shown.** The operator's signature is checked, but the runner
//! has nowhere to read whose key it is, so no reason is
//! [`OperatorReason::Checked`] yet ([`reason`]).

use std::collections::HashMap;

use agora_agentkit::crypto::VerifyingKey;
use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::reactor::seed::memory::OperatorReason;
use agora_agentkit::state::acts::{ActError, PasskeySite, SealedStateAct};
use agora_agentkit::state::storage::{AgentSeal, OutboxItem, SealError, SealLock};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::versions::Versions;
use agora_agentkit::state::{SignedStateEntry, StateEntry};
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

/// Refuse to set `aside` a tombstone whose version `line`, the one that goes
/// on, holds without it: the erase would be undone without a word. For a
/// fork in a chain kept here (`sealed-accept --keep`); onto Agora's line,
/// agentkit's `rebase_onto` writes such a tombstone again itself.
pub fn refuse_losing<'a>(
    aside: impl IntoIterator<Item = &'a OutboxItem>,
    line: &[SignedStateEntry],
) -> anyhow::Result<()> {
    let versions = Versions::of(line);
    let n = aside
        .into_iter()
        .map(|i| &i.entry.entry)
        .filter(|e| e.kind == StateEntryKind::Deleted)
        .filter_map(|e| e.target)
        .filter(|t| versions.get(t).is_some() && !versions.is_erased(t))
        .count();
    anyhow::ensure!(
        n == 0,
        "this would set aside the record that {n} version(s) of the agent's history were \
         erased: the line kept would hold them again with no mark. This runner can't erase them \
         there again yet, so nothing was changed. Keeping the other line keeps the record"
    );
    Ok(())
}

/// Whether a rebase onto `line` (Agora's, or as much of it as is here) is
/// complete: the head stands on a snapshot sealed whole right after `line`'s
/// last entry, with nothing but marks after it, and no tombstone set aside
/// is still owed ([`AgentSeal::owed_tombstones`]). `Some`: the head, and that
/// snapshot.
pub async fn rebased(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
) -> anyhow::Result<Option<(HeadRef, Sha256Hex)>> {
    let (Some(head), Some(onto)) = (seal.head().await?, line.last()) else {
        return Ok(None);
    };
    let onto = onto.entry_hash();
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
    let snapshot = first.entry_hash();
    let mut now = line.to_vec();
    now.extend(after);
    Ok(seal
        .owed_tombstones(&now)
        .await?
        .is_empty()
        .then_some((head.head, snapshot)))
}

/// `sealed/erase_fetched.json`: the sealed files of erased versions that a
/// rebase had to fetch from Agora ([`fetch_for_rebase`]), written before the
/// first is fetched and removed once all are deleted again, so none is left
/// by a rebase cut in between.
pub const FETCHED: &str = "erase_fetched.json";

/// Before a rebase onto `line`, Agora's: fetch what isn't here and is needed
/// to write the tombstones owed to it again. A version on it that is a
/// difference against an erased one (another machine's, say) has to be
/// stored again first, which takes its content and the erased version's.
/// Nothing, where no tombstone is owed. [`drop_fetched`] afterwards, whatever
/// came of the rebase.
pub async fn fetch_for_rebase(
    seal: &AgentSeal,
    lock: &SealLock,
    api: &dyn super::api::SealedApi,
    signing: &agora_agentkit::crypto::SigningKey,
    line: &[SignedStateEntry],
) -> anyhow::Result<()> {
    let owed = seal.owed_tombstones(line).await?;
    if owed.is_empty() {
        return Ok(());
    }
    let versions = Versions::of(line);
    let blob_of = |entry: &Sha256Hex| {
        line.iter()
            .find(|e| e.entry_hash() == *entry)
            .and_then(|e| e.entry.blob.as_ref())
            .map(|b| b.sha256)
    };
    let (mut kept, mut erased) = (Vec::new(), Vec::new());
    for target in owed.iter().filter_map(|t| t.entry.target) {
        for version in versions.stranded_by_erasing(&target) {
            let Some(copy) = versions.copy_of(&version.entry_hash) else {
                continue;
            };
            kept.extend(copy.blob);
            erased.extend(copy.base.as_ref().and_then(blob_of));
        }
    }
    let missing = |blobs: Vec<Sha256Hex>| -> std::io::Result<Vec<Sha256Hex>> {
        let mut out = Vec::new();
        for sha in blobs {
            if !out.contains(&sha) && !std::fs::exists(blob_path(seal, &sha))? {
                out.push(sha);
            }
        }
        Ok(out)
    };
    let (kept, erased) = (missing(kept)?, missing(erased)?);
    if !erased.is_empty() {
        let mut list = fetched(seal)?;
        list.extend(&erased);
        super::write_private(
            &seal.dir().join(FETCHED),
            &serde_json::to_vec_pretty(&list)?,
        )?;
    }
    super::crash::point("rebase:fetching")?;
    for sha in kept.iter().chain(&erased) {
        let bytes = api
            .blob(seal.agent_id(), signing, sha)
            .await
            .map_err(|e| anyhow::anyhow!("fetching blob {sha} from Agora: {}", e.message))?;
        seal.put_back_blob(lock, line, &bytes).await?;
    }
    super::crash::point("rebase:fetched")?;
    Ok(())
}

fn blob_path(seal: &AgentSeal, sha: &Sha256Hex) -> std::path::PathBuf {
    seal.dir().join("blobs").join(sha.to_hex())
}

/// What [`FETCHED`] lists; nothing where there is none.
pub fn fetched(seal: &AgentSeal) -> anyhow::Result<Vec<Sha256Hex>> {
    let path = seal.dir().join(FETCHED);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    serde_json::from_slice(&bytes).map_err(|e| {
        let aside = seal
            .dir()
            .parent()
            .unwrap_or(seal.dir())
            .join(super::records::ASIDE);
        anyhow::anyhow!(
            "{path} is damaged ({:?}). It lists the sealed files of an erased version that a \
             rebase had fetched and was to delete again. Set it aside, never delete it, and run \
             this again: `mkdir -p '{aside}' && mv '{path}' '{aside}/{FETCHED}'`. A sealed file \
             it listed may stay behind; the start check reports one it finds",
            e.classify(),
            path = path.display(),
            aside = aside.display(),
        )
    })
}

/// Delete again what [`fetch_for_rebase`] fetched of erased versions. How
/// many went. The list alone deletes nothing: only the content of a version
/// that a tombstone recorded here (or on `line`, Agora's) erased, and that no
/// other entry names. A listed file that isn't that is logged and stays.
pub fn drop_fetched(
    seal: &AgentSeal,
    _lock: &SealLock,
    line: &[SignedStateEntry],
) -> anyhow::Result<usize> {
    let list = fetched(seal)?;
    if list.is_empty() {
        return Ok(0);
    }
    // Every entry that could name one: with one unread, nothing goes
    let records = super::records::Records::all(seal);
    if !records.unread.is_empty() {
        records.log_unread(seal.agent_id(), "deleting what a rebase had fetched");
        return Err(super::records::with_remedy(
            seal,
            SealError::UnreadableRecord(records.unread[0].path.clone()).into(),
        ));
    }
    let entries: HashMap<Sha256Hex, &StateEntry> = records
        .items
        .iter()
        .map(|i| &i.entry)
        .chain(line)
        .map(|e| (e.entry_hash(), &e.entry))
        .collect();
    let erased: std::collections::HashSet<Sha256Hex> = entries
        .values()
        .filter(|e| e.kind == StateEntryKind::Deleted)
        .filter_map(|e| e.target)
        .collect();
    let is_erased = |hash: &Sha256Hex, e: &StateEntry| match e.kind {
        StateEntryKind::Reencoded => e.target.is_some_and(|t| erased.contains(&t)),
        _ => erased.contains(hash),
    };
    let mut gone = 0;
    for sha in &list {
        let mut naming = entries
            .iter()
            .filter(|(_, e)| e.blob.as_ref().is_some_and(|b| b.sha256 == *sha))
            .peekable();
        if naming.peek().is_none() || !naming.all(|(hash, e)| is_erased(hash, e)) {
            tracing::error!(
                event_type = "sealed_state_fetched_not_erased",
                agent_id = %seal.agent_id(),
                blob = %sha,
                "a sealed file listed as fetched of an erased version isn't one: not deleted"
            );
            continue;
        }
        match std::fs::remove_file(blob_path(seal, sha)) {
            Ok(()) => gone += 1,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
    }
    let blobs = seal.dir().join("blobs");
    if std::fs::exists(&blobs)? {
        std::fs::File::open(&blobs)?.sync_all()?;
    }
    std::fs::remove_file(seal.dir().join(FETCHED))?;
    std::fs::File::open(seal.dir())?.sync_all()?;
    Ok(gone)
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
    /// [`Self::Checked`] today, as no reason is ([`reason`]): when the runner
    /// is told its operator's keys, the act is opened and checked here too.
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
pub fn site_or_none(site: Option<PasskeySite>) -> PasskeySite {
    site.unwrap_or(PasskeySite {
        rp_id: String::new(),
        origins: Vec::new(),
    })
}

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
/// the runner could check whose it is. `site`: where a passkey must have
/// signed ([`SealedApi::passkey_site`](super::api::SealedApi::passkey_site)).
///
/// Never [`OperatorReason::Checked`] today: the signature shows that the key
/// beside it signed, not whose key that is, and the runner is told nowhere
/// what its operator's key is. When it is, this is where it is compared.
pub fn reason(
    act: &Result<SealedStateAct, ActError>,
    site: Option<&PasskeySite>,
) -> OperatorReason {
    let act = match act {
        Ok(act) => act,
        Err(e) => {
            return OperatorReason::Unread {
                why: unread(e).into(),
            };
        }
    };
    let why = match act.signed().verify(&site_or_none(site.cloned())) {
        Ok(_) => KEY_NOT_KNOWN,
        Err(ActError::Passkey(_)) if site.is_none() => NO_SITE,
        Err(ActError::Passkey(_)) => PASSKEY_NOT_GOOD,
        Err(_) => NOT_SIGNED,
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
    let unchecked = [KEY_NOT_KNOWN, NOT_SIGNED, PASSKEY_NOT_GOOD, NO_SITE].map(|why| {
        format!("The record says by your operator, but that couldn't be checked: {why}.")
    });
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
