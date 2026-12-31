//! Versions Agora lost, resolved by `sealed-accept --rebase` (a held
//! LocalMissing): the state here is sealed on top of what Agora still
//! holds, or, when it holds nothing, on a new chain whose genesis records
//! the break. Nothing sealed here is lost doing it.
//!
//! `sealed/lost/<utc>/` keeps what is set aside, outside what agentkit's
//! `remove_unnamed_blobs` scans (`sealed/blobs/` only), laid out as an agent
//! directory so agentkit's own `AgentSeal::open_state` opens it:
//!
//! - `INTENT`: written before anything moves; renamed `DONE` at the end.
//!   A rerun finds an `INTENT` and finishes the same resolution: every
//!   step below is idempotent.
//! - `sealed/head.json`: the old head;
//! - `sealed/blobs/`: copies of every blob still here that the old head's
//!   keyframe or a set-aside version names (a keyframe is a full copy);
//! - `items/`: the set-aside versions' records. On a new chain the items
//!   themselves move here, so the new numbering starts clean; on top of
//!   Agora's head they stay in `sent/` as `<ord>-<hash>.lost` too, so the
//!   numbering goes on with no gap.
//!
//! **A fork in a chain kept here** (an agent whose chain isn't uploaded,
//! `sealed-accept --keep`, [`begin_fork`] and [`finish_fork`]): two saves
//! from one version, the later recorded in `head.json`'s `displaced`. The
//! operator chooses the line that goes on; every outbox item off it is
//! kept the same way (`INTENT`, copies of the head, blobs and records,
//! then renamed `outbox/<ord>-<hash>.displaced`, as agentkit's
//! `rebase_onto` sets one aside), `head.json` names the kept line's tip
//! with its forks cleared, and, if the kept tip isn't the head, its state
//! becomes the agent's (`state.json` archived by FsStorage first). Nothing
//! is deleted.

use std::path::{Path, PathBuf};

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::state::codec::KeyframePolicy;
use agora_agentkit::state::storage::{AgentSeal, OutboxItem, SealKeys, SealLock};
use agora_agentkit::state::verify::HeadRef;
use agora_agentkit::state::{GenesisClass, GenesisOrigin, SignedStateEntry};
use anyhow::Context;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

const LOST: &str = "lost";
const INTENT: &str = "INTENT";
const DONE: &str = "DONE";

/// What a resolution will do, written before it starts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Intent {
    pub at: DateTime<Utc>,
    /// Agora's head to seal on top of; `None`: a new chain.
    pub onto: Option<HeadRef>,
    /// The versions set aside: Agora lost them (from `sent/`), or they
    /// wait (the outbox, on a new chain).
    pub items: Vec<OutboxItem>,
    /// The old head's keyframe: a full copy, if its blob is here.
    pub full_copy: Option<DateTime<Utc>>,
    pub note: String,
    /// A fork in a chain kept here, not a loss on Agora: the line kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_fork: Option<LocalFork>,
}

/// The line `sealed-accept --keep` keeps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalFork {
    /// Its tip.
    pub keep: HeadRef,
    /// The tip's outbox item, when it isn't the head `head.json` named.
    pub keep_ord: Option<u64>,
    /// That item itself, and its line's newest recorded state hash: what
    /// `head.json` will name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tip: Option<OutboxItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plaintext_sha256: Option<agora_agentkit::govlog::Sha256Hex>,
    /// Items on the kept line set aside before (`.displaced`), put back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub back: Vec<OutboxItem>,
}

/// The outbox's `.displaced` items: lines a fork set aside, or a rebase.
pub fn displaced_items(seal: &AgentSeal) -> anyhow::Result<Vec<OutboxItem>> {
    let dir = seal.dir().join("outbox");
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).context("reading sealed/outbox"),
    };
    let mut out = Vec::new();
    for e in entries {
        let path = e?.path();
        if path.extension().and_then(|x| x.to_str()) != Some("displaced") {
            continue;
        }
        out.push(
            serde_json::from_slice(&std::fs::read(&path)?)
                .with_context(|| format!("{} isn't an outbox item", path.display()))?,
        );
    }
    out.sort_by_key(|i: &OutboxItem| i.ord);
    Ok(out)
}

/// An unfinished local fork resolution that moved nothing yet (every item
/// to set aside still committed, nothing put back, `head.json` not yet the
/// kept tip's) is abandoned: `INTENT` renamed `ABANDONED.<utc>`, kept.
/// `Ok(false)`: something moved; it must be finished.
pub async fn abandon_if_untouched(
    seal: &AgentSeal,
    dir: &Path,
    intent: &Intent,
) -> anyhow::Result<bool> {
    let Some(fork) = &intent.local_fork else {
        return Ok(false);
    };
    let outbox = seal.dir().join("outbox");
    let committed = |i: &OutboxItem| std::fs::exists(outbox.join(format!("{:020}.json", i.ord)));
    for i in &intent.items {
        if !committed(i)? {
            return Ok(false);
        }
    }
    for i in &fork.back {
        if committed(i)? {
            return Ok(false);
        }
    }
    if fork.keep_ord.is_some() && seal.head().await?.is_some_and(|h| h.head == fork.keep) {
        return Ok(false);
    }
    let at = Utc::now().format(crate::sealed::STAMP_FORMAT);
    std::fs::rename(dir.join(INTENT), dir.join(format!("ABANDONED.{at}")))?;
    sync(dir)?;
    Ok(true)
}

/// The pending resolution, if one was cut short.
pub fn pending(seal: &AgentSeal) -> anyhow::Result<Option<(PathBuf, Intent)>> {
    let root = seal.dir().join(LOST);
    let Ok(dirs) = std::fs::read_dir(&root) else {
        return Ok(None);
    };
    let mut found = Vec::new();
    for d in dirs {
        let d = d?.path();
        let intent = d.join(INTENT);
        if std::fs::exists(&intent)? {
            let i: Intent = serde_json::from_slice(&std::fs::read(&intent)?)
                .with_context(|| format!("{} unreadable", intent.display()))?;
            found.push((d, i));
        }
    }
    anyhow::ensure!(
        found.len() <= 1,
        "more than one unfinished resolution under {}",
        root.display()
    );
    Ok(found.pop())
}

/// Every resolution under `sealed/lost/`, finished or not, oldest first:
/// its directory and its intent (when it began, what it set aside).
/// Read-only.
pub fn resolutions(seal: &AgentSeal) -> anyhow::Result<Vec<(PathBuf, Intent)>> {
    let root = seal.dir().join(LOST);
    let dirs = match std::fs::read_dir(&root) {
        Ok(dirs) => dirs,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", root.display())),
    };
    let mut found = Vec::new();
    for d in dirs {
        let d = d?.path();
        for marker in [DONE, INTENT] {
            let path = d.join(marker);
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let intent: Intent = serde_json::from_slice(&bytes)
                        .with_context(|| format!("{} unreadable", path.display()))?;
                    found.push((d.clone(), intent));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
            }
        }
    }
    found.sort_by_key(|f| f.1.at);
    Ok(found)
}

fn sync(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("in a directory");
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension("writing");
    std::fs::write(&tmp, bytes)?;
    std::fs::File::open(&tmp)?.sync_all()?;
    std::fs::rename(&tmp, path)?;
    sync(dir)
}

fn copy_if_missing(from: &Path, to: &Path) -> std::io::Result<bool> {
    if std::fs::exists(to)? || !std::fs::exists(from)? {
        return Ok(false);
    }
    write_new(to, &std::fs::read(from)?)?;
    Ok(true)
}

/// Step 1 of a resolution: copies of the old head, the blobs still here
/// (the items' and the old head's keyframe's) and the items' records,
/// each written once.
async fn copy_aside(seal: &AgentSeal, dir: &Path, intent: &Intent) -> anyhow::Result<()> {
    let kept = dir.join("sealed");
    copy_if_missing(&seal.dir().join("head.json"), &kept.join("head.json"))?;
    let blobs = seal.dir().join("blobs");
    let mut shas: Vec<_> = intent
        .items
        .iter()
        .filter_map(|i| i.entry.entry.blob.as_ref().map(|b| b.sha256))
        .collect();
    if let Ok(Some(h)) = seal.head().await
        && let Some(sha) = h.keyframe.as_ref().and_then(|k| k.blob_sha256())
    {
        shas.push(sha);
    }
    for sha in shas {
        copy_if_missing(
            &blobs.join(sha.to_hex()),
            &kept.join("blobs").join(sha.to_hex()),
        )?;
    }
    let records = dir.join("items");
    for item in &intent.items {
        let name = format!("{:020}-{}.json", item.ord, item.entry.entry_hash());
        if !std::fs::exists(records.join(&name))? {
            write_new(&records.join(&name), &serde_json::to_vec_pretty(item)?)?;
        }
    }
    Ok(())
}

/// Start a resolution: its directory and `INTENT`, nothing moved yet.
pub async fn begin(
    seal: &AgentSeal,
    onto: Option<HeadRef>,
    lost: &[OutboxItem],
    note: &str,
) -> anyhow::Result<(PathBuf, Intent)> {
    let at = Utc::now();
    let dir = seal
        .dir()
        .join(LOST)
        .join(at.format(crate::sealed::STAMP_FORMAT).to_string());
    let mut items = lost.to_vec();
    // On a new chain the waiting versions go too
    if onto.is_none() {
        items.extend(seal.outbox().await?);
    }
    let head = seal.head().await?;
    let full_copy = head
        .as_ref()
        .and_then(|h| h.keyframe.as_ref())
        .filter(|k| {
            k.blob_sha256().is_some_and(|sha| {
                std::fs::exists(seal.dir().join("blobs").join(sha.to_hex())).unwrap_or(false)
            })
        })
        .and_then(|k| DateTime::from_timestamp_micros(k.entry.state_at));
    let intent = Intent {
        at,
        onto,
        items,
        full_copy,
        note: note.to_string(),
        local_fork: None,
    };
    write_new(&dir.join(INTENT), &serde_json::to_vec_pretty(&intent)?)?;
    super::crash::point("lost:intent")?;
    Ok((dir, intent))
}

/// The committed items in `dir`, with the file each is in; one that doesn't
/// parse stops it.
fn committed_in(dir: &Path) -> anyhow::Result<Vec<(PathBuf, OutboxItem)>> {
    let files = match std::fs::read_dir(dir) {
        Ok(files) => files.collect::<Result<Vec<_>, _>>()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("listing {}", dir.display())),
    };
    let mut out = Vec::new();
    for path in files.into_iter().map(|f| f.path()) {
        if path.extension().is_some_and(|x| x == "json") {
            let item = serde_json::from_slice(&std::fs::read(&path)?)
                .with_context(|| format!("{} isn't an outbox item", path.display()))?;
            out.push((path, item));
        }
    }
    Ok(out)
}

/// Finish the resolution `intent` describes: each step is skipped once
/// done, so a rerun after a cut finishes it. Returns the new head.
#[allow(clippy::too_many_arguments)]
pub async fn finish(
    seal: &AgentSeal,
    lock: &SealLock,
    keys: &SealKeys,
    dir: &Path,
    intent: &Intent,
    current: &serde_json::Value,
    // Agora's line, read and verified by the caller just now
    server: &[SignedStateEntry],
) -> anyhow::Result<HeadRef> {
    let kept = dir.join("sealed");
    copy_aside(seal, dir, intent).await?;
    super::crash::point("lost:copied")?;
    let records = dir.join("items");
    // 2. Set aside
    let sent = seal.dir().join("sent");
    let outbox = seal.dir().join("outbox");
    // By the entry each file holds, not by its name: a number can be taken (a
    // new chain numbers from 0 again, so a rerun finds its own items here),
    // and a rebase files an entry under its hash too
    for dir in [&sent, &outbox] {
        for (from, item) in committed_in(dir)? {
            let hash = item.entry.entry_hash();
            if !intent.items.iter().any(|i| i.entry.entry_hash() == hash) {
                continue;
            }
            let to = match intent.onto {
                // Numbering goes on: kept under its number. `.lost` says that
                // Agora once took it, so only for what was in `sent/`
                Some(_) if dir == &sent => sent.join(format!("{:020}-{hash}.lost", item.ord)),
                Some(_) => outbox.join(format!("{:020}-{hash}.displaced", item.ord)),
                // A new chain numbers from 0: moved out
                None => records.join(format!("{:020}-{hash}.json", item.ord)),
            };
            std::fs::rename(&from, to)?;
        }
    }
    for d in [&sent, &outbox, &records] {
        if std::fs::exists(d)? {
            sync(d)?;
        }
    }
    super::crash::point("lost:aside")?;
    // 3. Seal
    let head = match intent.onto {
        Some(onto) => {
            // Done when the head stands on a new keyframe child of Agora's
            // head: never the old head (which may be one too: Agora lost
            // only it)
            let old: Option<agora_agentkit::state::storage::HeadFile> =
                std::fs::read(kept.join("head.json"))
                    .ok()
                    .and_then(|b| serde_json::from_slice(&b).ok());
            let set_aside = |h: &agora_agentkit::govlog::Sha256Hex| {
                intent.items.iter().any(|i| i.entry.entry_hash() == *h)
            };
            let done =
                super::acts::rebased(seal, onto.entry_hash)
                    .await?
                    .filter(|(head, snapshot)| {
                        old.as_ref().is_none_or(|o| o.head != *head) && !set_aside(snapshot)
                    });
            match done {
                Some((head, _)) => head,
                None => {
                    anyhow::ensure!(
                        server.last().map(SignedStateEntry::entry_hash) == Some(onto.entry_hash),
                        "Agora's head is no longer the one this resolution began on"
                    );
                    seal.rebase_onto(lock, keys, server, current)
                        .await
                        .context(super::accept::REBASE_FAILED)?
                        .head
                }
            }
        }
        None => {
            // The old head set aside (its copy is already kept)
            let head_file = seal.dir().join("head.json");
            // The old head is the one copied aside in step 1; another is the
            // new chain's, from a run cut after its genesis
            let old: Option<agora_agentkit::state::storage::HeadFile> =
                std::fs::read(kept.join("head.json"))
                    .ok()
                    .and_then(|b| serde_json::from_slice(&b).ok());
            let fresh = match seal.head().await? {
                Some(h) if old.as_ref().is_none_or(|o| o.head != h.head) => Some(h),
                Some(_) => {
                    std::fs::rename(&head_file, kept.join("head.json"))?;
                    sync(seal.dir())?;
                    None
                }
                None => None,
            };
            super::crash::point("lost:head_aside")?;
            let mut head = match fresh {
                Some(h) => h.head,
                None => {
                    let origin = GenesisOrigin {
                        class: GenesisClass::KnownBreak,
                        incident: None,
                        prior_copy_held: true,
                        verified_at: None,
                    };
                    super::session::genesis(seal, lock, keys, &origin, Utc::now())
                        .await
                        .context("sealing a new genesis")?
                }
            };
            super::crash::point("lost:genesis")?;
            if head.seq == 0 {
                head = super::session::append(
                    seal,
                    lock,
                    keys,
                    &KeyframePolicy::default(),
                    StateEntryKind::Snapshot,
                    current,
                    Utc::now(),
                )
                .await
                .context("sealing the current state on the new genesis")?;
            }
            head
        }
    };
    super::crash::point("lost:sealed")?;
    // 4. Done
    std::fs::rename(dir.join(INTENT), dir.join(DONE))?;
    sync(dir)?;
    Ok(head)
}

/// Start a local fork's resolution: `INTENT` naming the line kept and the
/// items set aside, nothing moved yet.
pub async fn begin_fork(
    seal: &AgentSeal,
    keep: LocalFork,
    aside: &[OutboxItem],
    note: &str,
) -> anyhow::Result<(PathBuf, Intent)> {
    let at = Utc::now();
    let dir = seal
        .dir()
        .join(LOST)
        .join(at.format(crate::sealed::STAMP_FORMAT).to_string());
    let head = seal.head().await?;
    let full_copy = head
        .as_ref()
        .and_then(|h| h.keyframe.as_ref())
        .filter(|k| {
            k.blob_sha256().is_some_and(|sha| {
                std::fs::exists(seal.dir().join("blobs").join(sha.to_hex())).unwrap_or(false)
            })
        })
        .and_then(|k| DateTime::from_timestamp_micros(k.entry.state_at));
    let intent = Intent {
        at,
        onto: None,
        items: aside.to_vec(),
        full_copy,
        note: note.to_string(),
        local_fork: Some(keep),
    };
    write_new(&dir.join(INTENT), &serde_json::to_vec_pretty(&intent)?)?;
    super::crash::point("fork:intent")?;
    Ok((dir, intent))
}

/// Steps 1 to 3 of the local fork resolution `intent` describes, each
/// skipped once done, so a rerun after a cut finishes it: copies, the
/// items off the kept line set aside (and the kept line's back),
/// `head.json` naming the kept tip. The caller then writes the tip's
/// state, the notice, and calls [`done`].
pub async fn finish_fork(seal: &AgentSeal, dir: &Path, intent: &Intent) -> anyhow::Result<()> {
    let keep = intent
        .local_fork
        .as_ref()
        .context("not a local fork's resolution")?;
    let (tip, plaintext_sha256) = (keep.tip.as_ref(), keep.plaintext_sha256);
    // 1. Copies
    copy_aside(seal, dir, intent).await?;
    super::crash::point("fork:copied")?;
    // 2. Set aside, as agentkit's rebase_onto does: `.displaced`
    let outbox = seal.dir().join("outbox");
    for item in &intent.items {
        let from = outbox.join(format!("{:020}.json", item.ord));
        let same = std::fs::read(&from)
            .ok()
            .and_then(|b| serde_json::from_slice::<OutboxItem>(&b).ok())
            .is_some_and(|i| i.entry.entry_hash() == item.entry.entry_hash());
        if same {
            std::fs::rename(
                &from,
                outbox.join(format!(
                    "{:020}-{}.displaced",
                    item.ord,
                    item.entry.entry_hash()
                )),
            )?;
        }
    }
    // The kept line's items set aside before: back
    for item in &keep.back {
        let from = outbox.join(format!(
            "{:020}-{}.displaced",
            item.ord,
            item.entry.entry_hash()
        ));
        let to = outbox.join(format!("{:020}.json", item.ord));
        if std::fs::exists(&from)? && !std::fs::exists(&to)? {
            std::fs::rename(&from, &to)?;
        }
    }
    if std::fs::exists(&outbox)? {
        sync(&outbox)?;
    }
    super::crash::point("fork:aside")?;
    // 3. head.json: the kept tip, its forks resolved
    let old = seal.head().await?.context("head.json is missing")?;
    // A run cut after this may have written marks after the kept tip
    // (`AgentSeal::write_owed`): the head past them stays
    let entries = super::check::local_entries(seal)
        .await
        .map_err(anyhow::Error::msg)?;
    let past = super::check::main_line(&entries, &old.head.entry_hash).is_some_and(|line| {
        line.iter()
            .rev()
            .find(|e| e.entry_hash() == keep.keep.entry_hash || !super::acts::is_mark(e.entry.kind))
            .is_some_and(|e| e.entry_hash() == keep.keep.entry_hash)
    });
    if !past || !old.displaced.is_empty() {
        let file = match tip {
            None => agora_agentkit::state::storage::HeadFile {
                displaced: Vec::new(),
                ..old
            },
            Some(tip) => agora_agentkit::state::storage::HeadFile {
                head: keep.keep,
                plaintext_sha256,
                keyframe: tip.keyframe_after.clone(),
                next_ord: old.next_ord,
                displaced: Vec::new(),
                created_at: tip.entry.entry.created_at,
            },
        };
        super::write_private(
            &seal.dir().join("head.json"),
            &serde_json::to_vec_pretty(&file)?,
        )?;
    }
    super::crash::point("fork:head")?;
    Ok(())
}

/// A resolution finished: `INTENT` renamed `DONE`.
pub fn done(dir: &Path) -> anyhow::Result<()> {
    std::fs::rename(dir.join(INTENT), dir.join(DONE))?;
    sync(dir)?;
    Ok(())
}

/// The entries a resolution's record (`INTENT` or `DONE` in `dir`)
/// holds, by file. Read-only.
pub fn record_entries(dir: &Path) -> anyhow::Result<Vec<(PathBuf, Vec<SignedStateEntry>)>> {
    let mut out = Vec::new();
    for marker in [INTENT, DONE] {
        let path = dir.join(marker);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let intent: Intent = serde_json::from_slice(&bytes)
            .with_context(|| format!("{} unreadable", path.display()))?;
        out.push((path, intent.items.into_iter().map(|i| i.entry).collect()));
    }
    Ok(out)
}

/// Re-sign the entries a resolution's record (`INTENT` or `DONE` in
/// `dir`) holds, with `resign` (`rotate-keys`, for an agent that doesn't
/// upload): the record rewritten whole if any changed. Returns how many.
pub fn resign_record(
    dir: &Path,
    mut resign: impl FnMut(&Path, &mut SignedStateEntry) -> anyhow::Result<bool>,
) -> anyhow::Result<usize> {
    let mut count = 0;
    for marker in [INTENT, DONE] {
        let path = dir.join(marker);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let mut intent: Intent = serde_json::from_slice(&bytes)
            .with_context(|| format!("{} unreadable", path.display()))?;
        let mut changed = 0;
        for item in &mut intent.items {
            if resign(&path, &mut item.entry)? {
                changed += 1;
            }
        }
        if changed > 0 {
            super::write_private(&path, &serde_json::to_vec_pretty(&intent)?)
                .with_context(|| format!("rewriting {}", path.display()))?;
            count += changed;
        }
    }
    Ok(count)
}

/// How many versions a resolution set aside, as the agent is told it: its
/// marks aren't versions ([`super::acts::is_mark`]).
pub fn versions(intent: &Intent) -> usize {
    super::acts::versions_among(intent.items.iter().map(|i| &i.entry))
}

/// What the agent is told is kept.
pub fn kept_text(intent: &Intent) -> String {
    kept_words(versions(intent), intent.full_copy)
}

/// What a line held that isn't a version: where one was erased, or stored
/// again.
pub const MARKS: &str = "the marks in it about your versions";

/// [`kept_text`], from its two facts: how many versions were set aside,
/// and when the whole state the runner still holds was sealed, if it
/// holds one. "What it has of" them: their signed entries always, their
/// content only where its sealed files are still here.
pub fn kept_words(n: usize, full_copy: Option<DateTime<Utc>>) -> String {
    let s = if n == 1 { "" } else { "s" };
    match full_copy {
        Some(at) if n == 0 => format!(
            "your whole state as sealed on {}, and {MARKS}",
            at.format(super::text::DATE)
        ),
        None if n == 0 => MARKS.to_string(),
        Some(at) => format!(
            "your whole state as sealed on {}, and what it has of the {n} version{s} after it",
            at.format(super::text::DATE)
        ),
        None => format!("what it has of {n} version{s}"),
    }
}

/// Every sentence this module can tell an agent, for the one table of
/// agent-facing text ([`crate::sealed::text`]): add a new one here, or
/// its banned-phrase test never sees it.
#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    let at = "2026-11-03T09:00:00Z".parse().ok();
    vec![
        Text::new("lost::kept_text", To::Uploaded, kept_words(1, None)),
        Text::new("lost::kept_text", To::Uploaded, kept_words(4, None)),
        Text::new("lost::kept_text", To::Uploaded, kept_words(1, at)),
        Text::new("lost::kept_text", To::Uploaded, kept_words(4, at)),
        Text::new("lost::kept_text", To::Uploaded, kept_words(0, None)),
        Text::new("lost::kept_text", To::Uploaded, kept_words(0, at)),
    ]
}
