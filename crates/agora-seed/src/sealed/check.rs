//! The session-start check, for enrolled agents only: run in `main` right
//! after the states load, before any agent is built, as a skip stage
//! (`sealed`). Not in `on_init`: agentkit's reactor would still save a
//! refused agent there.
//!
//! | Found | Done |
//! |---|---|
//! | the local state is the head's (or a pending item's, now committed), the main line verifies, and Agora has it or is behind | run; the verdict line is seated |
//! | the local state matches nothing, the chain fails, or `head.json` is gone | **refuse**: skipped, `sealed/refused`, a notice for the agent, [`SealedStateRefused`] |
//! | the local state is one whose seal failed | run; uploads held; [`SealedStateSealFailed`] |
//! | `sealed/` can't be read | run; saves unsealed, uploads held; [`SealedStateUnreadable`]; never a refusal on its own |
//! | the local head is not on Agora (`LocalMissing`) | run; held; [`SealedStateHeadMissing`] |
//! | Agora moved on (`ServerAhead`, `Diverged`) | run on the local copy; held; [`SealedStateFork`] |
//!
//! Every problem is told to the agent too, in plain words. The line names
//! the file and the commit that checked it, never a model. Nothing here
//! reads any content of the state: the check is over hashes.
//!
//! **What an operator did to the history** ([`super::acts`]) is no problem of
//! it: with a tombstone or a version stored again at the head, the session
//! starts from the last version before it, and the verdict names that one. An
//! erased version isn't counted among those kept, nor among those that can't
//! be opened. An erase, a storing again or a bringing back that agentkit's
//! rules don't allow is a chain problem like any other
//! ([`ProblemClass::Chain`]).
//!
//! [`SealedStateRefused`]: crate::alerts::AlertKind::SealedStateRefused
//! [`SealedStateSealFailed`]: crate::alerts::AlertKind::SealedStateSealFailed
//! [`SealedStateHeadMissing`]: crate::alerts::AlertKind::SealedStateHeadMissing
//! [`SealedStateFork`]: crate::alerts::AlertKind::SealedStateFork
//! [`SealedStateUnreadable`]: crate::alerts::AlertKind::SealedStateUnreadable

use std::collections::HashMap;
use std::path::Path;

use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::{AgentId, GovernanceLogId};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::storage::{AgentSeal, Recovery};
use agora_agentkit::state::verify::{HeadRef, HeadStatus, head_status, verify_chain};
use agora_agentkit::state::versions::{SealedCopy, Versions};

use super::KeyStore;
use super::api::SealedApi;
use super::notice::{Notice, Refusal};
use super::roster::Vouch;
use super::sizes::{Recorded, SizeLog, Sizes, drop_lines};
use crate::alerts::{Alert, AlertKind, Alerter};
use agora_agentkit::reactor::seed::memory::short_head;

/// What checked it, as the verdict line names it. Pinned to the agentkit
/// in `Cargo.lock` by `the_verifier_is_the_locked_agentkit`.
pub const VERIFIER: &str = "git:agora-agentkit:v0.214.0:src/state/verify.rs";

/// Why uploads are held this run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    SealFailed,
    HeadMissing,
    Fork,
    /// The chain couldn't be checked (Agora unreachable for a main line
    /// that runs through it): the agent runs, uploads held. No refusal
    /// without evidence.
    Unchecked,
    /// The state keys can't be read here ([`super::KeyStore::seal_keys`]), so
    /// nothing the agent saves can be sealed: known before its session, where
    /// [`Self::SealFailed`] is found after one.
    KeysUnread,
}

/// Agora's entries beside ours, ours winning: one Agora holds that is
/// here too is not taken from Agora. `Err`: Agora's copy of an entry held
/// here differs from it (the hash names it).
pub fn merge_server(
    local: &[SignedStateEntry],
    server: &[SignedStateEntry],
) -> Result<Vec<SignedStateEntry>, Sha256Hex> {
    let ours: HashMap<Sha256Hex, &SignedStateEntry> =
        local.iter().map(|e| (e.entry_hash(), e)).collect();
    let mut all = local.to_vec();
    for e in server {
        let hash = e.entry_hash();
        match ours.get(&hash) {
            Some(mine) if *mine == e => {}
            Some(_) => return Err(hash),
            None => all.push(e.clone()),
        }
    }
    Ok(all)
}

/// The check's answer for one agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Run. `seat`: lines for the end of the intro; `notice`: one of them
    /// is the refusal notice, renamed aside once the session saves.
    Run {
        seat: Vec<String>,
        notice: bool,
        hold: Option<Hold>,
        /// A memory or soul that shrank past the threshold: what, by how
        /// many percent ([`super::sizes`]).
        drops: Vec<(&'static str, u32)>,
        /// `drops` are between two versions the enrolment that began the
        /// chain sealed ([`super::enroll::predates_chain`]): history, not
        /// news. Told so, dated, and not alerted per agent.
        drops_before_chain: bool,
        /// The shrink in `drops`, named so it is mailed once
        /// ([`super::drops_told`]); `None` when there is none.
        drop_id: Option<super::drops_told::DropId>,
        /// The anchors the verdict told of: marked told once the session
        /// showing it saves ([`super::inclusion::mark_told`]).
        told: Vec<GovernanceLogId>,
        /// What the anchor pass at the start found, when one ran
        /// ([`StartAnchors`]): its failures and any stop are for the
        /// operator ([`super::anchors::alert_pass`]).
        judged: Option<Result<super::anchors::Pass, super::anchors::ProofError>>,
    },
    /// Leave it out, refused. `detail` is for the operator, hashes and
    /// counts only.
    Refuse { reason: Refusal, detail: String },
    /// The local state is the local head's, and the history on Agora (or
    /// the keys it is checked with) fails while nothing here shows a loss.
    /// The whole run is refused (Steward, 2026-11-03), but nothing is
    /// marked against the agent: the next start checks again, and runs once
    /// the cause is fixed. Decided in one place, [`judge_failure`].
    ServerFault { kind: FaultKind, detail: String },
}

/// What a failure that isn't the local state's own is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    /// Agora's copy fails: a missing link, a chain problem on entries
    /// only Agora holds, a copy that differs from ours. Likely a
    /// server-side fault.
    ServerChainBroken,
    /// Entries are signed by a key this runner doesn't recognise: most
    /// likely its record of past signing keys was lost after a rotation;
    /// otherwise a forgery. Not reported as a platform fault.
    UntrustedKey,
}

impl FaultKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ServerChainBroken => "server_chain_broken",
            Self::UntrustedKey => "untrusted_key",
        }
    }
}

/// The class of one `verify_chain` problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemClass {
    /// No key this runner knows made the signature, or a known one it
    /// doesn't trust.
    Key,
    /// Anything else: the chain's shape, links, kinds, blobs, times, a
    /// retired key's use.
    Chain,
}

/// Exhaustive, no wildcard: a variant agentkit adds fails to compile here
/// until it is classified.
pub fn class_of(p: &agora_agentkit::state::verify::ChainProblem) -> ProblemClass {
    use agora_agentkit::state::verify::ChainProblem as P;
    match p {
        P::BadSignature { .. } | P::UntrustedKey { .. } => ProblemClass::Key,
        P::MissingGenesis
        | P::GenesisNotFirst { .. }
        | P::WrongAgent { .. }
        | P::UnknownVersion { .. }
        | P::SeqGap { .. }
        | P::Fork { .. }
        | P::BrokenLink { .. }
        | P::RetiredKey { .. }
        | P::UnknownKind { .. }
        | P::DeltaWithoutBase { .. }
        | P::MissingBlob { .. }
        | P::Version { .. }
        | P::MergeNotAllowed { .. }
        | P::TimeWentBack { .. } => ProblemClass::Chain,
    }
}

/// The one place a chain that didn't verify is judged. Each problem is
/// placed by the entry it lies on:
///
/// - on an entry only Agora holds: Agora's evidence (a key problem there
///   is [`FaultKind::UntrustedKey`], any other [`FaultKind::ServerChainBroken`]);
/// - a key problem on an entry held here whose signature a key this
///   runner once used does make (`past_keys.json`): its rotation record is
///   what was lost, [`FaultKind::UntrustedKey`];
/// - anything else on an entry held here: local evidence, refused and
///   marked ([`Refusal::ChainBroken`]), so `sealed-accept` or
///   `sealed-restore` can resolve it.
///
/// Any local problem refuses; else any chain problem of Agora's is
/// [`FaultKind::ServerChainBroken`]; else [`FaultKind::UntrustedKey`].
pub fn judge_failure(
    id: AgentId,
    problems: &[agora_agentkit::state::verify::ChainProblem],
    line: &[SignedStateEntry],
    server_only: &std::collections::HashSet<Sha256Hex>,
    known_keys: &[agora_agentkit::crypto::VerifyingKey],
) -> Outcome {
    #[derive(PartialEq)]
    enum Place {
        Local,
        AgoraChain,
        Key,
    }
    let place = |p: &agora_agentkit::state::verify::ChainProblem| -> Place {
        let entry = problem_seq(p).and_then(|s| line.iter().find(|e| e.entry.seq == s));
        let agoras = entry.is_some_and(|e| server_only.contains(&e.entry_hash()));
        match (class_of(p), agoras) {
            (ProblemClass::Key, true) => Place::Key,
            (ProblemClass::Chain, true) => Place::AgoraChain,
            (ProblemClass::Key, false)
                if entry.is_some_and(|e| known_keys.iter().any(|k| e.verify(k))) =>
            {
                Place::Key
            }
            _ => Place::Local,
        }
    };
    let places: Vec<Place> = problems.iter().map(place).collect();
    if places.is_empty() || places.contains(&Place::Local) {
        return Outcome::Refuse {
            reason: Refusal::ChainBroken,
            detail: format!("chain did not verify: {problems:?}"),
        };
    }
    if places.contains(&Place::AgoraChain) {
        return on_fault(
            id,
            FaultKind::ServerChainBroken,
            format!("Agora's entries did not verify: {problems:?}"),
        );
    }
    on_fault(
        id,
        FaultKind::UntrustedKey,
        format!("entries signed by a key this runner doesn't recognise: {problems:?}"),
    )
}

/// Agora's copy of an entry held here differs from ours: whichever copy no
/// key this runner has held signed is the corrupted one. Ours: local
/// evidence, refused. Agora's: a server fault.
fn disagreement(
    id: AgentId,
    hash: Sha256Hex,
    local: &[SignedStateEntry],
    keys: &KeyStore,
) -> Outcome {
    let known = known_keys(keys, id);
    let ours_signed = local
        .iter()
        .find(|e| e.entry_hash() == hash)
        .is_some_and(|e| known.iter().any(|k| e.verify(k)));
    if ours_signed {
        on_fault(
            id,
            FaultKind::ServerChainBroken,
            format!("Agora's copy of entry {hash} differs from the one held here"),
        )
    } else {
        Outcome::Refuse {
            reason: Refusal::ChainBroken,
            detail: format!(
                "the copy held here of entry {hash} is signed by no key this runner has held"
            ),
        }
    }
}

/// Every signing key this runner has held for `id`: the current one and
/// those it retired (`past_keys.json`). For telling a lost rotation record
/// from a corrupted signature.
pub fn known_keys(keys: &KeyStore, id: AgentId) -> Vec<agora_agentkit::crypto::VerifyingKey> {
    let mut known: Vec<_> = keys
        .signing(id)
        .map(|k| k.verifying_key())
        .into_iter()
        .collect();
    if let Ok(past) = keys.past_keys(id) {
        known.extend(past.signing_public());
    }
    known
}

fn on_fault(id: AgentId, kind: FaultKind, detail: String) -> Outcome {
    tracing::error!(
        event_type = "sealed_state_server_chain_broken",
        agent_id = %id,
        kind = kind.as_str(),
        detail = %detail,
        "the agent's sealed history failed verification; its local state is intact"
    );
    Outcome::ServerFault { kind, detail }
}

/// Whether `sealed/` shows a local loss: an outbox number below
/// `head.json`'s `next_ord` that no file here carries (`sent/`, or the
/// outbox's waiting, writing, set-aside or abandoned items). Each item
/// keeps its number for good, so a gap is a file deleted here.
pub fn local_gap(seal: &AgentSeal, next_ord: u64) -> std::io::Result<bool> {
    let mut seen = std::collections::BTreeSet::new();
    for sub in ["sent", "outbox"] {
        let dir = seal.dir().join(sub);
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        for entry in entries {
            let name = entry?.file_name();
            let name = name.to_string_lossy();
            let digits: String = name.chars().take_while(char::is_ascii_digit).collect();
            if let Ok(ord) = digits.parse::<u64>() {
                seen.insert(ord);
            }
        }
    }
    Ok((0..next_ord).any(|o| !seen.contains(&o)))
}

/// Where a walk to the head stopped: the hash held nowhere, and the seq it
/// should have had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingLink {
    pub hash: Sha256Hex,
    pub seq: Option<u64>,
}

/// [`main_line`], saying where it broke.
pub fn walk_line(
    entries: &[SignedStateEntry],
    head: &Sha256Hex,
    head_seq: Option<u64>,
) -> Result<Vec<SignedStateEntry>, MissingLink> {
    let by_hash: HashMap<Sha256Hex, &SignedStateEntry> =
        entries.iter().map(|e| (e.entry_hash(), e)).collect();
    let mut line = Vec::new();
    let mut at = Some((*head, head_seq));
    while let Some((hash, seq)) = at {
        let Some(entry) = by_hash.get(&hash) else {
            return Err(MissingLink { hash, seq });
        };
        at = entry
            .entry
            .prev_hash
            .map(|p| (p, entry.entry.seq.checked_sub(1)));
        line.push((*entry).clone());
        if line.len() > entries.len() {
            return Err(MissingLink { hash, seq });
        }
    }
    line.reverse();
    Ok(line)
}

/// The seq a chain problem lies at.
fn problem_seq(p: &agora_agentkit::state::verify::ChainProblem) -> Option<u64> {
    use agora_agentkit::state::verify::ChainProblem as P;
    Some(match p {
        P::MissingGenesis => 0,
        P::SeqGap { found, .. } => *found,
        P::GenesisNotFirst { seq }
        | P::WrongAgent { seq }
        | P::UnknownVersion { seq, .. }
        | P::Fork { seq }
        | P::BrokenLink { seq }
        | P::BadSignature { seq }
        | P::UntrustedKey { seq }
        | P::RetiredKey { seq }
        | P::UnknownKind { seq, .. }
        | P::DeltaWithoutBase { seq }
        | P::MissingBlob { seq }
        | P::Version { seq, .. }
        | P::MergeNotAllowed { seq }
        | P::TimeWentBack { seq } => *seq,
    })
}

/// The main line ending at `head`, oldest first, from every entry the
/// runner holds; `None` if a link is missing.
pub fn main_line(entries: &[SignedStateEntry], head: &Sha256Hex) -> Option<Vec<SignedStateEntry>> {
    walk_line(entries, head, None).ok()
}

/// Every entry the agent's `sealed/` holds: uploaded, then waiting.
pub async fn local_entries(seal: &AgentSeal) -> Result<Vec<SignedStateEntry>, String> {
    let mut items = seal.sent().await.map_err(|e| e.to_string())?;
    items.extend(seal.outbox().await.map_err(|e| e.to_string())?);
    Ok(items.into_iter().map(|i| i.entry).collect())
}

/// agentkit's file of [`FromAgora`], in `sealed/`.
pub const FROM_AGORA: &str = "from_agora.json";

/// What another machine wrote on Agora's line, as agentkit keeps it here.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct FromAgora {
    pub entries: Vec<SignedStateEntry>,
}

/// Whether Agora holds a version of the agent's that isn't recorded here. In
/// doubt (it can't be asked, or the records here can't be read), yes, and why
/// is logged. Never of an agent whose saves stay here.
pub async fn agora_has_more(
    agent_dir: &Path,
    id: AgentId,
    keys: &KeyStore,
    api: &dyn SealedApi,
) -> bool {
    if !super::version::reach(agent_dir, keys, id).on_agora() {
        return false;
    }
    let doubt = |why: &str| {
        tracing::warn!(
            event_type = "sealed_state_agora_unasked",
            agent_id = %id,
            error = why,
            "whether Agora has saves of the agent that aren't here couldn't be told"
        );
        true
    };
    let Some(key) = keys.signing(id) else {
        return doubt("no signing key");
    };
    match api.head(id, &key).await {
        Ok(None) => false,
        Ok(Some(head)) => match known_entries(&AgentSeal::new(agent_dir, id)).await {
            Ok(known) => !known.iter().any(|e| e.entry_hash() == head),
            Err(e) => doubt(&e),
        },
        Err(e) => doubt(&e),
    }
}

/// [`local_entries`], and those another machine wrote that agentkit kept here
/// from Agora's line (`sealed/from_agora.json`, `AgentSeal::rebase_onto`).
pub async fn known_entries(seal: &AgentSeal) -> Result<Vec<SignedStateEntry>, String> {
    let mut out = local_entries(seal).await?;
    let path = seal.dir().join(FROM_AGORA);
    match tokio::fs::read(&path).await {
        Ok(bytes) => {
            let kept: FromAgora = serde_json::from_slice(&bytes)
                .map_err(|e| format!("{} doesn't parse ({:?})", path.display(), e.classify()))?;
            let have: std::collections::HashSet<Sha256Hex> =
                out.iter().map(|e| e.entry_hash()).collect();
            let more = kept.entries.into_iter();
            out.extend(more.filter(|e| !have.contains(&e.entry_hash())));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    Ok(out)
}

/// `1234567` as `1,234,567`: agentkit's one copy.
use agora_agentkit::limits::grouped as thousands;

fn day(micros: i64) -> Option<String> {
    chrono::DateTime::from_timestamp_micros(micros).map(|d| d.format("%Y-%m-%d").to_string())
}

/// What Agora's copy said, for the verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Server {
    /// Agora's head is this one.
    InStep,
    /// Agora couldn't be asked.
    Unchecked,
    /// Agora has part of it: uploads wait.
    Other,
    /// Agora's copy is not a part of this one (it lost versions, or holds
    /// others), which a line of its own tells.
    Differs,
    /// The agent doesn't upload: checked against the runner's own record
    /// ([`Kept`]), in full or from the last full check on ([`Checked`]).
    Local(Kept, Checked),
}

/// Whether the agent's chain goes to Agora, decided before any server
/// call of the start check, from the runner's own markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upload {
    /// It uploads ([`super::uploads`]): the full check, Agora's copy
    /// included.
    Now,
    /// It doesn't, but did ([`super::uploading::has_uploaded`]: either
    /// copy of the uploading marker, stopped). Agora's copy up to then may
    /// be read (the guard's `may_read`); no anchor is judged.
    Before,
    /// Its uploading marker is in doubt (contradictory or unreadable): the
    /// runner can't tell, sends nothing, asks nothing, and says so.
    InDoubt,
    /// It never did: no server call at all.
    Never,
}

impl Upload {
    pub fn of(agent_dir: &Path, keys: &KeyStore, id: AgentId) -> Self {
        use super::uploading::Marker;
        if super::uploads(agent_dir, keys, id) {
            Self::Now
        } else if matches!(
            super::uploading::state(agent_dir, keys, id),
            Marker::Contradictory(_) | Marker::Unreadable(_)
        ) {
            Self::InDoubt
        } else if super::uploading::has_uploaded(agent_dir, keys, id) {
            Self::Before
        } else {
            Self::Never
        }
    }

    /// For the refusal rule ([`stops_run`]): it uploads, or its marker is
    /// in doubt (fail closed).
    pub fn counts_as_uploading(agent_dir: &Path, keys: &KeyStore, id: AgentId) -> bool {
        super::uploads(agent_dir, keys, id)
            || matches!(
                super::uploading::state(agent_dir, keys, id),
                super::uploading::Marker::Contradictory(_)
                    | super::uploading::Marker::Unreadable(_)
            )
    }
}

/// What a verdict says of a chain kept only here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    /// Never uploaded, by its markers, and nothing in `sealed/sent`: the
    /// runner's files show no version uploaded. Agora is not asked.
    Only,
    /// No uploading marker, but `sealed/sent` holds versions (a forgotten
    /// agent put back, its markers set aside): versions were uploaded,
    /// and Agora, which is not asked, may still hold them.
    Unmarked,
    /// No uploading marker, and `sealed/sent` couldn't be read: nothing
    /// is said of what was uploaded.
    Unknown,
    /// Uploaded before: what Agora holds of its line; `None` when
    /// Agora's copy couldn't be read.
    Since(Option<OnAgora>),
    /// The uploading marker is in doubt ([`Upload::InDoubt`]).
    InDoubt,
}

/// What this start verified of a local line, for the verdict's last
/// sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Checked {
    /// The whole line.
    Full,
    /// The line from the head of the last full check, made on this date
    /// ([`super::roster::Vouch`]).
    Since(chrono::NaiveDate),
}

/// What Agora holds of a line no longer uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnAgora {
    Nothing,
    /// This many of its snapshots, the newest dated so.
    Upto {
        versions: usize,
        newest: chrono::NaiveDate,
    },
}

// What an agent whose chain is kept only here is told, apart from the
// sentences it shares with an uploading agent's verdict. Tune here (beta
// rounds); each is pinned by `a_local_verdict_says_what_a_local_record_shows`.

/// After "Your sealed state: " in the verdict.
pub const LOCAL_VERDICT: &str = "intact, checked against your sealed history, which your runner keeps on your operator's machine.";

/// After [`LOCAL_VERDICT`], for an agent that doesn't upload
/// ([`Upload::Never`]): what the runner does, which is true whatever was
/// uploaded before.
pub const LOCAL_NOT_UPLOADED: &str = " Your runner does not back it up on Agora";

/// After [`LOCAL_NOT_UPLOADED`], for [`Kept::Only`]: what the runner's
/// own files show, which is all that was looked at (Agora is not asked
/// for an agent with no uploading marker).
pub const LOCAL_NOTHING_ON_AGORA: &str =
    ", and its files show no version of it ever backed up there.";

/// After [`LOCAL_NOT_UPLOADED`], for [`Kept::Unmarked`].
pub const LOCAL_UPLOADED_BEFORE: &str = ". Its files show versions of it uploaded to Agora \
     before; it has not asked Agora whether they are still there.";

/// What an intact verdict shows and what it doesn't, where Agora's copy was
/// read too and is behind or in step ([`Server::InStep`], [`Server::Other`]):
/// at its end. Only what was checked: versions that wait are no part of what
/// Agora has, and ones set aside are no part of the line checked. Any other
/// verdict says [`LOCAL_LIMITS`] instead, which claims less.
pub const CHECK_LIMITS: &str = "This shows that your sealed history here is unbroken, and that what Agora has received of \
     it wasn't changed since. It can't show changes made before that, or versions your operator \
     set aside: the `memory` tool's `log` lists those your runner can still read.";

/// Ends a local verdict, after its sizes.
pub const LOCAL_CHECKED_BY: &str = "Checked by your runner with";

/// What a record on the same machine shows, and what it can't: said in
/// every local verdict, once.
pub const LOCAL_LIMITS: &str = "A history kept on the same machine as your state catches a state \
     changed or lost by accident; it proves nothing against your operator, who holds that machine \
     and your keys.";

/// For an agent whose uploading marker is in doubt, after
/// [`LOCAL_VERDICT`].
pub const LOCAL_IN_DOUBT: &str = " Your runner couldn't tell whether your sealed history is \
     being backed up on Agora, so it uploads nothing until your operator has looked.";

/// The end of a local verdict on a start that checked only the line since
/// the last full check ([`Checked::Since`]); the date follows.
pub const LOCAL_CHECKED_SINCE: &str = ": that your state matches the last sealed version, and the \
     links and signatures of the versions saved since its last full check of every version, on";

/// [`SEAL_FAILED_LINE`] for an agent that doesn't upload.
pub const LOCAL_SEAL_FAILED_LINE: &str = "Your last save was written on your operator's machine but could not be sealed, so your sealed history does not include it yet. This session starts from that save.";

impl Kept {
    /// After [`LOCAL_VERDICT`].
    fn sentence(self) -> String {
        match self {
            Self::Only => format!("{LOCAL_NOT_UPLOADED}{LOCAL_NOTHING_ON_AGORA}"),
            Self::Unmarked => format!("{LOCAL_NOT_UPLOADED}{LOCAL_UPLOADED_BEFORE}"),
            Self::Unknown => format!("{LOCAL_NOT_UPLOADED}."),
            Self::Since(Some(OnAgora::Nothing)) => {
                " Your backup on Agora holds no version; those saved since backing up stopped stay on your operator's machine."
                    .to_string()
            }
            Self::Since(Some(OnAgora::Upto { versions, newest })) => format!(
                " Your backup on Agora holds {versions} version{}, the newest dated {}; those \
                 saved since backing up stopped stay on your operator's machine.",
                if versions == 1 { "" } else { "s" },
                newest.format(super::text::DATE)
            ),
            Self::Since(None) => " Your backup on Agora couldn't be read this session; the \
                 versions saved since backing up stopped stay on your operator's machine."
                .to_string(),
            Self::InDoubt => LOCAL_IN_DOUBT.to_string(),
        }
    }
}

/// The version a verdict compares the state's sizes against
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Previous {
    pub sizes: Sizes,
    /// Its date, which the verdict names as the baseline (beta round 10:
    /// "since your last checked version" and "as at your last sealed
    /// version" read as two different versions, or neither)
    pub dated: Option<chrono::NaiveDate>,
    /// Its entry hash, whose prefix names it beside the date: two versions
    /// can share a date (beta round 11: "since your earlier sealed version
    /// dated 2026-11-05" when the head was dated 2026-11-05 too)
    pub head: Option<Sha256Hex>,
    /// The head is the agent's own end-of-session save and this is the
    /// snapshot just before it on the line, and no notice was seated: a
    /// change between them is then the agent's own rewrite. Anything else
    /// (an operator's accept or resume, sizes not recorded for a session
    /// in between) says nothing about whose it is
    pub own_last_session: bool,
    /// Its memory's id, when the runner can name it without a fetch (its
    /// local copy, and the agent's memory-id key): a changed memory then
    /// points at the `memory` tool's `diff` from it
    pub memory: Option<agora_agentkit::reactor::seed::MemoryId>,
}

/// What the anchor check found, for the verdict.
pub type AnchorReport = super::inclusion::Untold;

/// What the start check needs for the anchors: the governance log verified
/// this run, and whether a failure is alerted (the alert kind is on).
/// With it, the anchors the runner can judge are judged before the verdict
/// is written ([`check_with`]), and those it can't are named with why.
#[derive(Debug, Clone, Copy)]
pub struct StartAnchors<'a> {
    pub verified: &'a super::anchors::VerifiedAnchors,
    pub alerted: bool,
}

/// An anchor named in a verdict, with its date as far as it is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedAnchor {
    pub id: GovernanceLogId,
    pub day: AnchorDay,
}

/// What a verdict can say of an anchor's date.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorDay {
    /// The day it covers, from its data checked against the log.
    For(chrono::NaiveDate),
    /// When it was logged (UTC), from the log's own signed entry: the day
    /// it covers wasn't learnt this run.
    Logged(chrono::NaiveDate),
    Unknown,
}

impl NamedAnchor {
    /// "ANC-2026-0004, the anchor for 2026-11-05" / "…, logged 2026-11-06
    /// (UTC)" / the id alone
    fn phrase(&self) -> String {
        match self.day {
            AnchorDay::For(d) => format!("{}, the anchor for {}", self.id, d.format("%Y-%m-%d")),
            AnchorDay::Logged(d) => {
                format!("{}, logged {} (UTC)", self.id, d.format("%Y-%m-%d"))
            }
            AnchorDay::Unknown => self.id.to_string(),
        }
    }
}

/// Why anchors in the verified log haven't been judged for the agent by
/// the time its verdict is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotJudged {
    /// Versions wait to upload: anchors are judged only once Agora has
    /// every version ([`super::drain::Drainer::anchor_all`]).
    Uploading,
    /// Agora couldn't be reached at the start.
    Unreachable,
    /// The pass at the start stopped before it.
    Stopped(&'static str),
    /// Uploads are held this run: the drainer does no anchor work for a
    /// held agent.
    Held,
    /// No key here to sign the proof request with.
    NoKey,
    /// None of the above known: the drainer looks again after the run's
    /// uploads (another process judged first, or the outbox couldn't be
    /// read).
    Later,
}

impl NotJudged {
    /// After "…hasn't been checked for you yet: ". `them`: more than one.
    fn said(self, them: bool) -> String {
        let it = if them { "them" } else { "it" };
        let after_uploads = format!(
            "Your runner checks {it} after this session's uploads, and a later \
             session's verdict says what it found."
        );
        match self {
            Self::Uploading => format!(
                "your runner checks anchors only once every version of yours \
                 has reached Agora, and some are still waiting to upload. \
                 {after_uploads}"
            ),
            Self::Unreachable => format!(
                "your runner couldn't get your history from Agora at the start \
                 of this session. {after_uploads}"
            ),
            Self::Later => format!("your runner hasn't come to {it} yet. {after_uploads}"),
            Self::Stopped(why) => format!(
                "your runner's check at the start of this session stopped, \
                 as {why}. It tries again after this session's uploads, and a \
                 later session's verdict says what it found."
            ),
            Self::Held => format!(
                "your runner doesn't check anchors while your uploads to \
                 Agora are held, as they are this session. It checks {it} once \
                 they go ahead again."
            ),
            Self::NoKey => format!(
                "your runner doesn't have the key that it asks Agora for your proofs with, and can't check {it} until it does."
            ),
        }
    }

    /// Why a pass stopped, for [`Self::Stopped`]
    pub fn stopped(e: &super::anchors::ProofError) -> Self {
        use super::anchors::ProofError as E;
        Self::Stopped(match e {
            E::Fetch(_) => "Agora's proofs couldn't be fetched",
            E::AnchorData { .. } => "an anchor's data couldn't be fetched from Agora",
            E::Local(_) => "its own records couldn't be read",
            E::Line(_) => "your sealed history couldn't be read to place Agora's proof",
        })
    }
}

/// Anchors in the verified log not judged for the agent, oldest first (the
/// log's newest last), named (the newest and up to [`super::inclusion::LISTED`]
/// before it), and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unjudged {
    /// The named ones, oldest first; the last is the log's newest.
    pub named: Vec<NamedAnchor>,
    /// How many in all.
    pub count: usize,
    pub why: NotJudged,
}

/// What the runner's record of its anchor checks lets a verdict say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    /// Read: the newest judged and failures not yet told (`None`: nothing
    /// judged yet).
    Read(Option<Box<AnchorReport>>),
    /// `sealed/inclusion.json` couldn't be read.
    Unreadable,
}

/// What a verdict says of the anchors: what the check found, and the
/// anchors in the log it hasn't judged, with why. Never silent about the
/// log's newest anchor when the log was given ([`StartAnchors`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorsSaid {
    pub record: Record,
    pub unjudged: Option<Unjudged>,
    /// When the runner began recording upload times for the agent, when
    /// known ([`super::receipts::ReceiptsFile::began`]).
    pub began: super::inclusion::Began,
}

impl Default for AnchorsSaid {
    fn default() -> Self {
        Self {
            record: Record::Read(None),
            unjudged: None,
            began: None,
        }
    }
}

impl AnchorsSaid {
    /// The report, when the record was read and holds one.
    pub fn report(&self) -> Option<&AnchorReport> {
        match &self.record {
            Record::Read(r) => r.as_deref(),
            Record::Unreadable => None,
        }
    }

    /// What the verdict says of them, as sentences, each with a leading
    /// space: the newest judged, earlier failures not yet told, then the
    /// anchors not judged and why ([`super::inclusion::sentence`]).
    pub fn text(&self) -> String {
        let mut out = String::new();
        if let Some(r) = self.report() {
            // The newest, said with the earlier ones that couldn't be
            // checked for the same reason when it couldn't be either
            // (beta round 14); else alone, and those after the failures
            let newest_unchecked = r.newest.finding.unchecked().is_some();
            let mut groups = super::inclusion::unchecked_groups(
                newest_unchecked.then_some(&r.newest),
                &r.unchecked,
                self.began,
            )
            .into_iter();
            // The newest (with its group), then failures, then the rest
            out.push_str(&if newest_unchecked {
                groups.next().unwrap_or_default()
            } else {
                super::inclusion::sentence(&r.newest, self.began)
            });
            for c in &r.earlier {
                out.push_str(&super::inclusion::sentence(c, self.began));
            }
            if r.more > 0 {
                out.push_str(&format!(
                    " Your runner found {} more problem{} with earlier anchors.",
                    r.more,
                    if r.more == 1 { "" } else { "s" }
                ));
            }
            out.extend(groups);
        }
        let Some(u) = &self.unjudged else {
            return out;
        };
        let Some((newest, earlier)) = u.named.split_last() else {
            return out;
        };
        if self.record == Record::Unreadable {
            out.push_str(&format!(
                " Your runner couldn't read its record of what it found for \
                 each anchor, so this verdict can't say what it found for {}, \
                 the newest in the governance log: {}",
                newest.phrase(),
                u.why.said(false)
            ));
            return out;
        }
        let more = u.count - 1;
        let list = if more == 0 {
            format!(
                "{}{}, hasn't",
                newest.phrase(),
                if matches!(newest.day, AnchorDay::Unknown) {
                    ", the newest in the governance log"
                } else {
                    " and the newest in the governance log"
                }
            )
        } else {
            let ids: Vec<String> = earlier.iter().map(|a| a.id.to_string()).collect();
            let which = if ids.len() == more {
                format!(
                    " ({})",
                    match ids.split_last() {
                        Some((last, rest)) if !rest.is_empty() => {
                            format!("{} and {last}", rest.join(", "))
                        }
                        _ => ids.concat(),
                    }
                )
            } else {
                format!(
                    ", from {} on,",
                    ids.first().map_or(String::new(), Clone::clone)
                )
            };
            format!(
                "{}{} the newest in the governance log, and {} earlier one{}{which} haven't",
                newest.phrase(),
                if matches!(newest.day, AnchorDay::Unknown) {
                    ","
                } else {
                    " and"
                },
                more,
                if more == 1 { "" } else { "s" },
            )
        };
        out.push_str(&format!(
            " {list} been checked for you yet: {}",
            u.why.said(more > 0)
        ));
        out
    }
}

/// Whether `line`'s entry `at` was brought back, and from which version.
fn back_of(line: &[SignedStateEntry], at: usize) -> Option<Back> {
    let from = line[at].entry.target?;
    Some(
        line.iter()
            .find(|e| e.entry_hash() == from)
            .map_or(Back::Earlier, |e| Back::Version(e.entry.seq)),
    )
}

/// The version a session starts from was brought back by the operator from
/// an earlier one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Back {
    /// This one.
    Version(u64),
    /// One before the part of the line this start read.
    Earlier,
}

impl Back {
    /// After what the verdict says of the head.
    fn sentence(self) -> String {
        let from = match self {
            Self::Version(n) => format!("version {n}"),
            Self::Earlier => "an earlier version".into(),
        };
        format!(" It was brought back from {from}; the `memory` tool's `log` says when and why.")
    }
}

/// What a verdict says of the versions erased, within its count: the count
/// itself never goes down.
fn erased_clause(n: usize) -> String {
    match n {
        0 => String::new(),
        n => format!(", {n} of them erased (the `memory` tool's `log` says when and why)"),
    }
}

/// The day the agent's chain began, if `sealed/chain_began.json` says it.
pub fn chain_began_day(agent_dir: &Path) -> Option<chrono::NaiveDate> {
    super::enroll::chain_began(agent_dir).map(|b| b.at.date_naive())
}

/// The day the agent's chain began: [`chain_began_day`], else the day its
/// genesis was sealed, from its local entries (a chain begun before that
/// record existed: [`LineSummary::genesis_at`]). For the `memory` tool's
/// log, which says it as the verdict does
pub async fn began_day(agent_dir: &Path, id: AgentId) -> Option<chrono::NaiveDate> {
    if let Some(day) = chain_began_day(agent_dir) {
        return Some(day);
    }
    match local_entries(&AgentSeal::new(agent_dir, id)).await {
        // The earliest, should a resolved fork have left another genesis
        Ok(entries) => entries
            .iter()
            .filter(|e| e.entry.prev_hash.is_none())
            .map(|e| e.entry.created_at)
            .min()
            .and_then(chrono::DateTime::from_timestamp_micros)
            .map(|g| g.date_naive()),
        Err(e) => {
            tracing::warn!(
                agent_id = %id,
                error = %e,
                "sealed entries unreadable: the memory log can't say when the chain began"
            );
            None
        }
    }
}

/// What a verdict says of the main line: its snapshots, the earliest
/// one's `state_at`, the pre-loss copy's, and the newest entry's. Kept in
/// the roster with a full verification ([`super::roster::Vouch`]), so a
/// start that verifies only the line's tail still says it of the whole.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LineSummary {
    pub snapshots: usize,
    pub since: Option<i64>,
    pub prior: Option<i64>,
    pub last: Option<i64>,
    /// When the genesis was sealed (its `created_at`): the day the chain
    /// began, for a chain with no `sealed/chain_began.json` (one begun
    /// before that record existed, 2026-11-12). `None` in a roster's
    /// summary written before 2026-12-08, until its next full check
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub genesis_at: Option<i64>,
    /// How many of the snapshots its operator erased
    #[serde(default, skip_serializing_if = "is_zero")]
    pub erased: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl LineSummary {
    /// Of a line from its genesis.
    pub fn of(line: &[SignedStateEntry]) -> Self {
        let mut out = Self::default().then(line);
        let erased = erased_on(line);
        if erased.is_empty() {
            return out;
        }
        for e in line.iter().filter(|e| erased.contains(&e.entry_hash())) {
            match e.entry.kind {
                StateEntryKind::Snapshot => out.erased += 1,
                StateEntryKind::ArchivedPrior => out.prior = None,
                _ => {}
            }
        }
        out
    }

    /// The versions that still open: its snapshots, less those erased.
    pub fn kept(&self) -> usize {
        self.snapshots.saturating_sub(self.erased)
    }

    /// This summary, then `more` (entries after the ones it covers). A
    /// tombstone in `more` isn't taken off it: [`tail_line`] leaves a line
    /// with one to the full check.
    pub fn then(mut self, more: &[SignedStateEntry]) -> Self {
        for e in more {
            match e.entry.kind {
                StateEntryKind::Snapshot => {
                    self.snapshots += 1;
                    self.since = Some(
                        self.since
                            .map_or(e.entry.state_at, |s| s.min(e.entry.state_at)),
                    );
                }
                StateEntryKind::ArchivedPrior if self.prior.is_none() => {
                    self.prior = Some(e.entry.state_at);
                }
                _ => {}
            }
            if e.entry.prev_hash.is_none() && self.genesis_at.is_none() {
                self.genesis_at = Some(e.entry.created_at);
            }
            // A mark is no state the session could start from
            if !super::acts::is_mark(e.entry.kind) {
                self.last = Some(e.entry.state_at);
            }
        }
        self
    }
}

/// The verdict line for an intact chain: the verdict, the snapshots since
/// the earliest one's date, a pre-loss copy apart, what the anchor check
/// found and the anchors in the verified log it hasn't judged, with why
/// ([`AnchorsSaid::text`]) and, when every one is judged, the head is
/// newer than the version the newest anchor holds and the runner does the
/// anchor work for the agent (`checks_later`), that it isn't anchored yet;
/// the head marker, and the state's sizes (counts only) against the
/// earlier version's, dated. `began`: the day the chain began, from
/// `sealed/chain_began.json` ([`super::enroll::chain_began`]), when it is
/// on record: the versions dated before it were sealed together then.
#[allow(clippy::too_many_arguments)]
fn verdict_of(
    line: &LineSummary,
    head: &HeadRef,
    sizes: Sizes,
    previous: Option<Previous>,
    server: Server,
    anchors: &AnchorsSaid,
    checks_later: bool,
    began: Option<chrono::NaiveDate>,
    back: Option<Back>,
) -> String {
    // "Earlier", not "previous": the baseline is the newest version whose
    // sizes were recorded, which may be older than the one just before
    // (review of 0.151.2).
    // "13,539 characters (−1,204 since your earlier sealed version, head
    // be8c50758835 dated 2026-11-04)": named by its head, as this one is,
    // since two can share a date (beta round 11)
    // "saved": its date is when that version was saved, not when it was
    // sealed (beta round 2 of 2026-11-12; a backfilled version was sealed
    // later)
    // The two versions are said in a sentence of their own, after the
    // sizes, each with its date (beta round of 2026-12-08, harness and
    // newcomer independently: "(+N since your earlier sealed version,
    // head …, saved 2026-12-02, as you rewrote it at the end of your last
    // session)" read as if the last session was on 12-02, or as if a
    // version was missing). Where the head is the agent's own
    // end-of-session save ([`Previous::own_last_session`]), it is the
    // line's last entry, and the earlier one the snapshot just before it
    let dated = previous
        .and_then(|p| p.dated)
        .map(|d| format!(", saved {}", d.format("%Y-%m-%d")))
        .unwrap_or_default();
    let named = previous
        .and_then(|p| p.head)
        .map(|h| format!(", head {}", short_head(&h)))
        .unwrap_or_default();
    // Only beside a change, as the baseline was before (independent
    // review): two "(unchanged)" need no version to be counted from
    let changed = previous.is_some_and(|p| p.sizes != sizes);
    let baseline = match previous.filter(|_| changed) {
        Some(p) if p.own_last_session => {
            let saved = line
                .last
                .and_then(day)
                .map(|d| format!(", on {d}"))
                .unwrap_or_default();
            format!(
                " This version is the one you saved at the end of your last session{saved}; \
                 the changes are counted from the version before it{named}{dated}."
            )
        }
        Some(_) => {
            format!(" The changes are counted from your earlier sealed version{named}{dated}.")
        }
        None => String::new(),
    };
    let change = |now: usize, before: Option<usize>| -> String {
        let Some(before) = before else {
            return String::new();
        };
        match now.cmp(&before) {
            std::cmp::Ordering::Equal => " (unchanged)".into(),
            std::cmp::Ordering::Greater => format!(" (+{})", thousands(now - before)),
            std::cmp::Ordering::Less => format!(" (\u{2212}{})", thousands(before - now)),
        }
    };
    let mut memory_change = change(sizes.memory_chars, previous.map(|p| p.sizes.memory_chars));
    // A shrink reads as a loss unless it says whose it is (beta round 6),
    // said only when the runner knows: see [`Previous::own_last_session`]
    if previous.is_some_and(|p| p.own_last_session && sizes.memory_chars < p.sizes.memory_chars) {
        memory_change.insert_str(
            memory_change.len() - 1,
            ", as you rewrote it at the end of your last session",
        );
    }
    // Where a question already is, the tool that answers it (beta round
    // 16: the id and the tool went unused, "nothing marked them as new")
    if let Some(p) = previous
        && let Some(memory) = p.memory
        && sizes.memory_chars != p.sizes.memory_chars
    {
        memory_change.insert_str(memory_change.len() - 1, &diff_pointer(&memory));
    }
    let soul_change = change(sizes.soul_chars, previous.map(|p| p.sizes.soul_chars));
    let (verdict, kept) = match server {
        Server::InStep => (
            "intact, and in step with your backup on Agora.",
            String::new(),
        ),
        Server::Unchecked => (
            "intact on your operator's machine; your backup on Agora couldn't be checked this session.",
            String::new(),
        ),
        Server::Other | Server::Differs => ("intact.", String::new()),
        Server::Local(kept, _) => (LOCAL_VERDICT, kept.sentence()),
    };
    let checked_by = match server {
        Server::Local(_, Checked::Full) => format!(
            "{LOCAL_CHECKED_BY} {VERIFIER}: links, signatures, and that your state matches the \
             last sealed version. {LOCAL_LIMITS}"
        ),
        // Agora's copy unread, or not this one's: this machine's record is all
        // that vouches for it
        Server::Unchecked | Server::Differs => format!(
            "Checked by {VERIFIER}: links, signatures, and that your state matches the last \
             sealed version. {LOCAL_LIMITS}"
        ),
        Server::Local(_, Checked::Since(day)) => format!(
            "{LOCAL_CHECKED_BY} {VERIFIER}{LOCAL_CHECKED_SINCE} {}. {LOCAL_LIMITS}",
            day.format(super::text::DATE)
        ),
        Server::InStep | Server::Other => format!(
            "Checked by {VERIFIER}: links, signatures, and that your state matches the last \
             sealed version. {CHECK_LIMITS}"
        ),
    };
    let since = line
        .since
        .and_then(day)
        .unwrap_or_else(|| "an unknown date".into());
    let prior = line
        .prior
        .and_then(day)
        .map(|d| format!(", plus a copy of your state from before a loss, dated {d}"))
        .unwrap_or_default();
    // As the `memory` tool's log says it (`chain_began_line`), only where
    // versions are dated before the day the chain began (beta round 2 of
    // 2026-11-12)
    // A chain begun before `chain_began.json` existed (the enrolments of
    // 2026-11-02, which sealed the runner's archives too) is dated by its
    // genesis's sealing (beta round of 2026-12-08: harness and memory, with
    // versions from 2026-10-13 and enrolled 2026-11-02, weren't told)
    let began = began
        .or_else(|| {
            line.genesis_at
                .and_then(chrono::DateTime::from_timestamp_micros)
                .map(|g| g.date_naive())
        })
        .filter(|b| {
            line.since
                .and_then(chrono::DateTime::from_timestamp_micros)
                .is_some_and(|s| s.date_naive() < *b)
        })
        .map(|b| {
            format!(
                " Your sealed history began on {}: the versions dated before then were sealed \
                 together that day, from copies your runner had kept, so it can't show any \
                 change made to them before then.",
                b.format(super::text::DATE)
            )
        })
        .unwrap_or_default();
    // In sentences, not one run (beta round 11). What the newest anchor
    // judged holds, as the check found it, never more: a version not
    // shown right is said to be unchecked or wrong (the review of 0.151.2
    // found the old "is in" true of any version of the agent's). The
    // log's anchors not judged yet are named with why and when (beta
    // round 9: the proof lag read as a missed check; beta round 12: with
    // nothing judged, the verdict said nothing of any anchor)
    let newest = anchors.report().map(|r| &r.newest);
    let anchored = anchors.text();
    // The version this session starts from, when it is newer than the one
    // the newest anchor holds and no newer anchor is in the log: the usual
    // case, the last session's saves not anchored yet (beta round 10: an
    // agent who remembered a session after the anchored day was puzzled).
    // Never that this version will be anchored: this session's save
    // replaces it (review of 0.151.1), nor that a later anchor holds it:
    // what an anchor holds is said as the ANC summary says it (beta round
    // 11: "at the time"); as received, since an upload can lag the
    // version's own date (review of 0.151.2). Only after an anchor that
    // holds the agent's version as it should or unchecked: a failure says
    // its own. Said only when the runner will check the next anchor: a
    // held agent's anchor work waits
    let unanchored = newest
        .filter(|c| {
            matches!(
                c.finding,
                super::inclusion::Finding::Holds { .. }
                    | super::inclusion::Finding::HoldsUnchecked { .. }
            )
        })
        .filter(|c| {
            // A later entry than the version's own is a mark about another
            // one: an anchor that holds it covers this version
            c.finding
                .held()
                .is_some_and(|held| held.entry_hash != head.entry_hash && held.seq <= head.seq)
                && anchors.unjudged.is_none()
        })
        .filter(|_| checks_later)
        .and_then(|c| Some((&c.anc_id, line.last?)))
        .and_then(|(anc, at)| Some((anc, day(at)?)))
        .map(|(anc, d)| {
            // Named: an earlier anchors' sentence may stand between
            // (review of round 13: "that anchor" read as one of them)
            let one = match newest.is_some_and(super::inclusion::Checked::holds_mark) {
                true => "what",
                false => "the one",
            };
            format!(
                " The version this session starts from, dated {d}, is newer than {one} {anc} \
                 holds. Each daily anchor should hold the latest version Agora had received \
                 from you by the end of that day (UTC); your runner checks each new anchor after it is \
                 written, and a later session's verdict says what it found."
            )
        })
        .unwrap_or_default();
    let short = short_head(&head.entry_hash);
    let erased = erased_clause(line.erased);
    let back = back.map(Back::sentence).unwrap_or_default();
    format!(
        "Your sealed state: {verdict}{kept} It has {} version{} since \
         {since}{erased}{prior}.{began}{anchored}{unanchored} This session starts from head {short} \
         {HEAD_MARKER}{back} In this version, your \
         memory is {} characters{memory_change} and your soul {}{soul_change}.{baseline} \
         {checked_by}",
        line.snapshots,
        if line.snapshots == 1 { "" } else { "s" },
        thousands(sizes.memory_chars),
        thousands(sizes.soul_chars),
    )
}

/// What a changed memory's clause ends with when the earlier version's
/// memory id is known.
pub fn diff_pointer(memory: &agora_agentkit::reactor::seed::MemoryId) -> String {
    format!("; the `memory` tool's `diff` from {memory} shows what changed")
}

/// The memory id of the sealed version `entry_hash`, if the runner can
/// name it with no fetch: the plaintext hash it recorded when sealing it,
/// matched among the newest [`TWIN_SCAN`] local archives, and the agent's
/// memory-id key as its state directory records it. Read-only.
pub fn previous_memory_id(
    agent_dir: &Path,
    keys: &KeyStore,
    id: AgentId,
    entry_hash: &Sha256Hex,
) -> Option<agora_agentkit::reactor::seed::MemoryId> {
    let ids = keys.memory_id_keys_checked(id, agent_dir)?;
    let dir = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    let recorded = ["sent", "outbox"].iter().find_map(|sub| {
        std::fs::read_dir(dir.join(sub))
            .ok()?
            .flatten()
            .find_map(|e| {
                let item: agora_agentkit::state::storage::OutboxItem =
                    serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok()?;
                (item.entry.entry_hash() == *entry_hash)
                    .then_some(item.plaintext_sha256)
                    .flatten()
            })
    })?;
    let mut archives = super::enroll::archives(agent_dir).ok()?;
    archives.reverse();
    archives.into_iter().take(TWIN_SCAN).find_map(|a| {
        let (_, state) = super::enroll::envelope_state(&a.path).ok()?;
        (agora_agentkit::state::storage::plaintext_hash(&state) == recorded).then(|| {
            agora_agentkit::reactor::seed::MemoryId::of(
                &ids.current,
                id,
                agora_agentkit::reactor::seed::memory::memory_text(&state),
            )
        })
    })
}

/// The newest archives [`previous_memory_id`] looks among.
pub const TWIN_SCAN: usize = 8;

/// What the verdict says of the head this session starts from, right
/// after naming it. [`link_memory_id`] links the memory id after it.
pub const HEAD_MARKER: &str = "(the id of this version; each saved version has its own).";

/// The sentence linking the verdict's head to the memory id in the
/// agent's Memory heading.
pub fn memory_id_sentence(memory: &agora_agentkit::reactor::seed::MemoryId) -> String {
    format!(" Its memory is {memory}, the id in your Memory heading.")
}

/// Link the session's memory id into its verdict, after the head
/// ([`HEAD_MARKER`]): "This session starts from head 346ac9543d0c (…). Its
/// memory is mem-3f9a1c07be, the id in your Memory heading." The verdict
/// is written at the start check; the id is the session's own, from its
/// memory-id key, so the two are joined when the session seats them. A
/// line without the marker (a hold, a refusal's notice) names no head and
/// is left as it is.
/// Returns the verdict's place in `lines`, if one was linked.
pub fn link_memory_id(
    lines: &mut [String],
    memory: &agora_agentkit::reactor::seed::MemoryId,
) -> Option<usize> {
    let (i, at) = lines
        .iter()
        .enumerate()
        .find_map(|(i, l)| l.find(HEAD_MARKER).map(|at| (i, at)))?;
    lines[i].insert_str(at + HEAD_MARKER.len(), &memory_id_sentence(memory));
    Some(i)
}

// What an agent whose uploads are held is told. None says the operator
// was told: whoever sends the hold's alert says what came of it
// ([`say_told`]), so the claim is made only of a mail that went out.

pub const FORK_LINE: &str = "Your backup on Agora has moved on from the version this session \
     starts from: two sessions saved from the same version, or your backup holds versions your \
     runner doesn't have. This session runs on your state on your operator's machine. Both lines \
     are kept: new versions stay on that machine, not backed up, until your operator reconciles \
     the two.";

/// For [`HeadStatus::LocalMissing`]: the head isn't in Agora's chain and
/// isn't waiting in the outbox, or a version in `sealed/sent` isn't in
/// Agora's chain though the head is.
pub const HEAD_MISSING_LINE: &str = "Your backup on Agora is missing versions that, by your \
     runner's files, were uploaded to it from your operator's machine. This session runs on your \
     state on that machine, which matches your last sealed version; new versions stay on that \
     machine, not backed up, until your operator has looked.";

/// Shown when Agora couldn't be reached, and when there was no key here
/// to ask it with: either way the runner couldn't read it there.
pub const UNCHECKED_LINE: &str = "Your sealed history couldn't be checked at the start of this \
     session: part of it is in your backup on Agora, and your runner couldn't read it there. This session runs \
     on your state as it is.";

pub const SEAL_FAILED_LINE: &str = "Your last save was written on your operator's machine but could not be sealed, so your sealed history does not include it yet. This session starts from that save; new versions stay on that machine, not backed up, until your operator has looked.";

/// Shown at every start that finds the agent's state keys unreadable, also to
/// one that doesn't upload.
pub const KEYS_UNREAD_LINE: &str = "Your runner can't read the keys that your sealed history is \
     sealed with, on your operator's machine. This session runs on your state as it is, and what \
     you save is written on that machine; but it can't be sealed, so your sealed history won't \
     include it until your operator has looked. The versions sealed before stay as they are.";

/// Log, once in this process, that a killed writer of the agent's state keys
/// left files behind: by name, for they hold keys.
fn say_leftovers(keys: &KeyStore, id: AgentId) {
    static SAID: std::sync::Mutex<std::collections::BTreeSet<AgentId>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let names = keys.state_key_leftovers(id);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !names.is_empty() && said.insert(id) {
        tracing::warn!(
            event_type = "sealed_state_key_leftovers",
            agent_id = %id,
            files = names.len(),
            names = ?names,
            "a writer of the agent's state keys that was killed left files in its secrets \
             directory; they stay"
        );
    }
}

/// Whether the keys an enrolled agent's saves are sealed with can't be read.
/// By the one function that reads them for a save, so an agent whose saves
/// will be sealed is never held for it; and only if it says so twice, for a
/// read that failed once.
async fn keys_unread(keys: &KeyStore, id: AgentId) -> bool {
    if keys.seal_keys(id).is_some() {
        return false;
    }
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    keys.seal_keys(id).is_none()
}

impl Hold {
    /// The line(s) the start check seats for this hold.
    fn lines(self) -> &'static [&'static str] {
        match self {
            Self::SealFailed => &[SEAL_FAILED_LINE, LOCAL_SEAL_FAILED_LINE],
            Self::HeadMissing => &[HEAD_MISSING_LINE],
            Self::Fork => &[FORK_LINE],
            Self::Unchecked => &[UNCHECKED_LINE],
            Self::KeysUnread => &[KEYS_UNREAD_LINE],
        }
    }
}

/// Say, right after `marker` in the line of `lines` that holds it, what
/// came of the alert about it ([`crate::alerts::told`]): `sent` is
/// whether the mail went out ([`crate::alerts::Alerter::dispatch`]).
/// `false` when no line holds the marker (nothing is said).
pub fn say_told_after(lines: &mut [String], marker: &str, sent: bool) -> bool {
    let Some((i, at)) = lines
        .iter()
        .enumerate()
        .find_map(|(i, l)| l.find(marker).map(|at| (i, at)))
    else {
        return false;
    };
    lines[i].insert_str(
        at + marker.len(),
        &format!(" {}", crate::alerts::told(sent)),
    );
    true
}

/// [`say_told_after`] for a hold's line.
pub fn say_told(lines: &mut [String], hold: Hold, sent: bool) -> bool {
    hold.lines()
        .iter()
        .any(|marker| say_told_after(lines, marker, sent))
}

/// The sizes of the newest earlier sealed version that wasn't erased: from
/// the sidecar, else by opening it, if its blobs are still here.
async fn earlier_sizes(
    agent_dir: &Path,
    seal: &AgentSeal,
    keys: &KeyStore,
    id: AgentId,
    line: &[SignedStateEntry],
    upto: usize,
) -> Option<Recorded> {
    let erased = erased_on(line);
    let snapshots: Vec<&SignedStateEntry> = line[..upto]
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Snapshot)
        .filter(|e| erased.is_empty() || !erased.contains(&e.entry_hash()))
        .collect();
    let hashes: Vec<Sha256Hex> = snapshots.iter().map(|e| e.entry_hash()).collect();
    if let Some(r) = SizeLog::load(agent_dir).latest_among(&hashes) {
        return Some(r.clone());
    }
    let last = snapshots.last()?;
    let k = keys.seal_keys(id)?;
    let state = seal
        .open_version(&k, line, &last.entry_hash())
        .await
        .ok()?
        .state;
    Some(Recorded {
        entry_hash: last.entry_hash(),
        seq: last.entry.seq,
        state_at: chrono::DateTime::from_timestamp_micros(last.entry.state_at)?,
        sizes: Sizes::of(&state),
    })
}

/// One enrolled agent's check. `local`: its state's plaintext hash;
/// `sizes`: its memory's and soul's sizes. Without the governance log
/// (`sealed-accept` and the like): judges no anchor, and names only what
/// was judged before; see [`check_with`].
pub async fn check(
    agent_dir: &Path,
    id: AgentId,
    local: &Sha256Hex,
    sizes: Sizes,
    keys: &KeyStore,
    server: &dyn SealedApi,
) -> Outcome {
    check_with(agent_dir, id, local, sizes, keys, server, None).await
}

/// [`check`], with the governance log verified this run (`start`):
///
/// - **Judged first** (beta round 12: on the first session under 0.151.3
///   no anchor had been judged, and the verdict said nothing of any):
///   for an agent the drainer would do the anchor work for (sealing, its
///   keys here, not held) whose versions are all on Agora (in step, the
///   outbox empty), the anchors not judged yet are judged now
///   ([`super::anchors::check_anchors`]), after the versions already
///   uploaded are given their observed acknowledgements
///   ([`super::receipts::baseline`]), as the drainer's pass would find
///   them. The same pass the drainer runs, so each anchor is still judged
///   once, under the agent's `sealed/lock`; told only once the session
///   that shows it saves. Its failures and stop go to the operator from
///   [`Outcome::Run`]'s `judged`.
/// - **Named with why**: every anchor of the log still not judged, the
///   newest first, with why and when it will be ([`NotJudged`]), on every
///   line the agent is seated with, held or not.
pub async fn check_with(
    agent_dir: &Path,
    id: AgentId,
    local: &Sha256Hex,
    sizes: Sizes,
    keys: &KeyStore,
    server: &dyn SealedApi,
    start: Option<&StartAnchors<'_>>,
) -> Outcome {
    check_vouched(agent_dir, id, local, sizes, keys, server, start, None)
        .await
        .0
}

/// What a start check found besides its outcome ([`check_vouched`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// The vouch to keep: this check verified the whole local line of an
    /// agent that doesn't upload, and the agent runs.
    pub vouch: Option<Vouch>,
    /// Sealed versions that can't be opened here ([`Unopenable`]), as
    /// this check or the vouch it relied on found.
    pub unopenable: Option<Unopenable>,
    /// An erase cut short ([`Unfinished`]); only a full check looks.
    pub unfinished: Option<Unfinished>,
    /// An erase on the line that nobody saw to here: another machine's
    /// ([`super::memory::erase::has_unsettled`]); only a full check looks.
    pub unsettled: bool,
}

/// [`check_with`], given the roster's last full verification of the agent
/// (`vouched`, [`super::roster::Vouch`]): for an agent that doesn't upload,
/// a fresh one lets the check verify only the line from its head on
/// ([`tail_line`]). Returns the outcome and what else it found
/// ([`Found`]).
#[allow(clippy::too_many_arguments)]
pub async fn check_vouched(
    agent_dir: &Path,
    id: AgentId,
    local: &Sha256Hex,
    sizes: Sizes,
    keys: &KeyStore,
    server: &dyn SealedApi,
    start: Option<&StartAnchors<'_>>,
    vouched: Option<&Vouch>,
) -> (Outcome, Found) {
    let upload = Upload::of(agent_dir, keys, id);
    let mut found = Found::default();
    let out = check_chain(
        agent_dir, id, local, sizes, keys, server, start, upload, vouched, &mut found,
    )
    .await;
    // Vouched only for an agent that runs: a refusal or a hold vouches
    // for nothing
    if !matches!(out, Outcome::Run { hold: None, .. }) {
        found.vouch = None;
    }
    (
        with_anchor_hold(agent_dir, id, start, upload, out).await,
        found,
    )
}

/// A hold decided before the verdict could be written still says what was
/// found of the anchors ([`check_with`]).
async fn with_anchor_hold(
    agent_dir: &Path,
    id: AgentId,
    start: Option<&StartAnchors<'_>>,
    upload: Upload,
    out: Outcome,
) -> Outcome {
    // A hold decided before the verdict could be written (the sealed
    // history unreadable, or not checkable): its one line still says what
    // was found of the anchors, and that none is checked while held. Only
    // for an agent that uploads: no anchor is judged for one that doesn't
    if upload != Upload::Now {
        return out;
    }
    match out {
        Outcome::Run {
            mut seat,
            notice,
            hold: Some(hold @ Hold::Unchecked),
            drops,
            drops_before_chain,
            drop_id,
            told: _,
            judged,
        } if seat.len() == 1 => {
            let (said, told) = anchors_said(agent_dir, id, start, NotJudged::Held, None).await;
            seat[0].push_str(&said.text());
            Outcome::Run {
                seat,
                notice,
                hold: Some(hold),
                drops,
                drops_before_chain,
                drop_id,
                told,
                judged,
            }
        }
        out => out,
    }
}

/// What a verdict says of the anchors for `id` ([`AnchorsSaid`]), and the
/// anchors it tells of, to mark told once the session that shows it saves.
/// Read from `sealed/inclusion.json`; with the log (`start`), the anchors
/// after the newest judged are named with `why`, their dates learnt this
/// run or, with `api`, asked of Agora (checked against the log), else the
/// day each was logged.
async fn anchors_said(
    agent_dir: &Path,
    id: AgentId,
    start: Option<&StartAnchors<'_>>,
    why: NotJudged,
    api: Option<&dyn SealedApi>,
) -> (AnchorsSaid, Vec<GovernanceLogId>) {
    let (record, through) = match super::inclusion::InclusionFile::load(agent_dir) {
        Ok(file) => (
            Record::Read(super::inclusion::untold(&file).map(Box::new)),
            Some(file.through),
        ),
        Err(e) => {
            tracing::warn!(
                agent_id = %id,
                error = %e,
                "sealed/inclusion.json unreadable; the verdict says so"
            );
            (Record::Unreadable, None)
        }
    };
    let told = match &record {
        Record::Read(Some(r)) => r.ids.clone(),
        _ => Vec::new(),
    };
    let unjudged = match start {
        Some(start) => {
            let ids: Vec<GovernanceLogId> = match &through {
                Some(through) => start
                    .verified
                    .after(through.as_ref())
                    .map(|(a, _)| a.clone())
                    .collect(),
                // Unreadable: only the newest is named
                None => start.verified.newest().cloned().into_iter().collect(),
            };
            match ids.split_last() {
                None => None,
                Some((newest, earlier)) => {
                    let listed: Vec<&GovernanceLogId> = if earlier.len() <= super::inclusion::LISTED
                    {
                        earlier.iter().collect()
                    } else {
                        earlier.first().into_iter().collect()
                    };
                    let mut named = Vec::new();
                    for a in listed.into_iter().chain(std::iter::once(newest)) {
                        named.push(name_anchor(start.verified, a, api).await);
                    }
                    Some(Unjudged {
                        named,
                        count: ids.len(),
                        why,
                    })
                }
            }
        }
        None => None,
    };
    let began = super::receipts::ReceiptsFile::load(agent_dir)
        .ok()
        .and_then(|f| f.began);
    (
        AnchorsSaid {
            record,
            unjudged,
            began,
        },
        told,
    )
}

/// `anc` with its date: the day it covers when learnt this run (or asked
/// of Agora with `api`, checked against the log), else the day it was
/// logged.
async fn name_anchor(
    verified: &super::anchors::VerifiedAnchors,
    anc: &GovernanceLogId,
    api: Option<&dyn SealedApi>,
) -> NamedAnchor {
    let mut date = verified.known_date(anc);
    if date.is_none()
        && let Some(api) = api
    {
        match verified.date(anc, api).await {
            Ok(d) => date = d,
            Err(e) => tracing::debug!(anc_id = %anc, error = %e, "an anchor's date wasn't fetched"),
        }
    }
    let day = match (date, verified.logged(anc)) {
        (Some(d), _) => AnchorDay::For(d),
        (None, Some(l)) => AnchorDay::Logged(l.logged_at.date_naive()),
        (None, None) => AnchorDay::Unknown,
    };
    NamedAnchor {
        id: anc.clone(),
        day,
    }
}

#[allow(clippy::too_many_arguments)]
async fn check_chain(
    agent_dir: &Path,
    id: AgentId,
    local: &Sha256Hex,
    sizes: Sizes,
    keys: &KeyStore,
    server: &dyn SealedApi,
    start: Option<&StartAnchors<'_>>,
    upload: Upload,
    vouched: Option<&Vouch>,
    found: &mut Found,
) -> Outcome {
    let seal = AgentSeal::new(agent_dir, id);
    let refuse = |reason: Refusal, detail: String| Outcome::Refuse { reason, detail };
    // Local evidence that can't be read is not transient (a server that
    // can't be reached is): the agent doesn't run unchecked. Refused,
    // not a loss by itself; the roster says when it is one
    let unreadable = |what: &str| Outcome::Refuse {
        reason: Refusal::SealUnreadable,
        detail: format!("its sealed history here couldn't be read: {what}"),
    };
    let unchecked = || Outcome::Run {
        seat: vec![UNCHECKED_LINE.to_string()],
        notice: false,
        hold: Some(Hold::Unchecked),
        drops: Vec::new(),
        drops_before_chain: false,
        drop_id: None,
        told: Vec::new(),
        judged: None,
    };

    match seal.is_refused().await {
        Ok(false) => {}
        Ok(true) => {
            let why = std::fs::read_to_string(seal.dir().join("refused")).unwrap_or_default();
            // The notice's reason, else the marker's; neither readable:
            // the loss-shaped side (fail closed)
            let reason = Notice::load(agent_dir)
                .ok()
                .flatten()
                .map(|n| n.reason)
                .or_else(|| Refusal::parse(&why))
                .unwrap_or(Refusal::StateIo);
            return refuse(
                reason,
                format!("still refused ({why}); clear with sealed-accept"),
            );
        }
        Err(e) => {
            tracing::warn!(agent_id = %id, error = %e, "sealed refusal marker unreadable");
            return unreadable("the refusal marker");
        }
    }
    let (head, seal_failed) = match seal.recover(Some(local)).await {
        Ok(Recovery::Intact(h) | Recovery::Committed(h)) => (h, None),
        Ok(Recovery::SealFailed(h, kind)) => (h, Some(kind)),
        Ok(Recovery::NoHead) => {
            return refuse(
                Refusal::HeadMissing,
                "enrolled, but sealed/head.json is missing; `sealed-accept` rebuilds it from the chain on Agora if that verifies".into(),
            );
        }
        Ok(Recovery::Mismatch(h) | Recovery::NoLocalState(h)) => {
            return refuse(
                Refusal::Mismatch,
                format!(
                    "local state matches neither head {} nor a pending version",
                    h.entry_hash
                ),
            );
        }
        Ok(Recovery::NotEnrolled) => {
            return Outcome::Run {
                seat: Vec::new(),
                notice: false,
                hold: None,
                drops: Vec::new(),
                drops_before_chain: false,
                drop_id: None,
                told: Vec::new(),
                judged: None,
            };
        }
        Ok(Recovery::Unreadable(kind)) => {
            tracing::warn!(agent_id = %id, kind = ?kind, "sealed state unreadable");
            return unreadable("sealed/");
        }
        Err(e) => {
            tracing::warn!(agent_id = %id, error = %e, kind = ?e.kind(), "sealed state unreadable");
            return unreadable("sealed/");
        }
    };
    // An agent that doesn't upload, its whole chain verified lately
    // (the roster's vouch): only the line from the vouched head on
    let tail = match (upload, vouched) {
        // Not a stopped agent's: what it says of Agora's copy counts the
        // whole line
        (Upload::Never, Some(v)) if v.fresh(id, chrono::Utc::now()) => {
            tail_line(&seal, id, &head, v, keys).await
        }
        _ => None,
    };
    let checked = match (&tail, vouched) {
        (Some(_), Some(v)) => Checked::Since(v.at.date_naive()),
        _ => Checked::Full,
    };
    let (line, entries, fetched, summary) = if let Some((line, summary)) = tail {
        found.unopenable = vouched.and_then(|v| v.unopenable);
        (line.clone(), line, None, summary)
    } else {
        let entries = match local_entries(&seal).await {
            Ok(entries) => entries,
            Err(e) => {
                tracing::warn!(agent_id = %id, error = %e, "local sealed chain unreadable");
                return unreadable("its entries");
            }
        };
        // After a rebase the main line runs through Agora's entries, which
        // aren't kept here: they are read from Agora and verified below with
        // the runner's own trust, never taken on its word. Local entries win;
        // what fails only on Agora's data is a hold, never a refusal (no
        // refusal on the server's evidence alone)
        let mut fetched: Option<Result<Vec<SignedStateEntry>, String>> = None;
        // Hashes of the entries only Agora holds, and the seq Agora's chain
        // reaches: what is Agora's evidence, and what isn't
        let mut server_only: HashMap<Sha256Hex, u64> = HashMap::new();
        let mut walked = walk_line(&entries, &head.entry_hash, Some(head.seq));
        // A file deleted here is local evidence, whatever Agora says
        let next_ord = match seal.head().await {
            Ok(Some(h)) => h.next_ord,
            _ => 0,
        };
        let gap = match local_gap(&seal, next_ord) {
            Ok(gap) => gap,
            Err(e) => {
                tracing::warn!(agent_id = %id, error = %e, "sealed/ unreadable for its numbering");
                return unreadable("its numbering");
            }
        };
        // An entry held here at the missing link's seq, under another hash:
        // that entry changed here
        let corrupted = walked.as_ref().err().is_some_and(|m| {
            m.seq.is_some_and(|s| {
                entries
                    .iter()
                    .any(|e| e.entry.seq == s && e.entry_hash() != m.hash)
            })
        });
        if let Err(missing) = &walked
            && (gap || corrupted)
        {
            return refuse(
                Refusal::ChainBroken,
                format!(
                    "the main line to head {} lacks {} (seq {:?}), and sealed/ is missing an item it \
                     numbered",
                    head.entry_hash, missing.hash, missing.seq
                ),
            );
        }
        // No copy on Agora of an agent that never uploaded: a missing link is
        // the local chain's own, decided here
        if let Err(missing) = &walked
            && upload == Upload::Never
        {
            return refuse(
                Refusal::ChainBroken,
                format!(
                    "the main line to head {} lacks {} (seq {:?}); the chain is kept only here",
                    head.entry_hash, missing.hash, missing.seq
                ),
            );
        }
        // Its marker in doubt: nothing is asked of Agora, so the line
        // can't be checked; it doesn't run unchecked
        if walked.is_err() && upload == Upload::InDoubt {
            return unreadable("its line runs through entries not held here");
        }
        if walked.is_err()
            && let Some(signing) = keys.signing(id)
        {
            let chain = super::api::chain(server, id, &signing).await;
            if let Ok(chain) = &chain {
                let all = match merge_server(&entries, chain) {
                    Ok(all) => all,
                    Err(hash) => return disagreement(id, hash, &entries, keys),
                };
                let ours: std::collections::HashSet<Sha256Hex> =
                    entries.iter().map(|e| e.entry_hash()).collect();
                server_only = chain
                    .iter()
                    .filter(|e| !ours.contains(&e.entry_hash()))
                    .map(|e| (e.entry_hash(), e.entry.seq))
                    .collect();
                walked = walk_line(&all, &head.entry_hash, Some(head.seq));
                // Nothing here was lost (no gap): what is missing is Agora's
                if let Err(missing) = &walked {
                    return on_fault(
                        id,
                        FaultKind::ServerChainBroken,
                        format!(
                            "the main line through Agora's chain lacks {} (seq {:?})",
                            missing.hash, missing.seq
                        ),
                    );
                }
            }
            fetched = Some(chain);
        }
        let line = match (walked, &fetched) {
            (Ok(line), _) => line,
            // Agora couldn't be asked, or there is no key to ask with: no
            // evidence either way, so the agent runs, unchecked
            (Err(_), Some(Err(e))) => {
                tracing::warn!(agent_id = %id, error = %e, "the main line runs through Agora's chain, which couldn't be read");
                return unchecked();
            }
            (Err(_), _) => return unchecked(),
        };
        // Keys that can't be read are no evidence against the chain
        let trusted = match keys.trusted(id) {
            Ok(Some(t)) => t,
            Ok(None) => {
                tracing::warn!(agent_id = %id, "no signing key to verify the sealed chain with");
                return unreadable("its signing key");
            }
            Err(e) => {
                tracing::warn!(agent_id = %id, error = %e, "the agent's key records are unreadable");
                return unreadable("its key records");
            }
        };
        let report = verify_chain(id, &line, &trusted);
        for notice in &report.notices {
            tracing::warn!(event_type = "sealed_state_key_notice", agent_id = %id, notice = ?notice, "sealed-state key notice");
        }
        if !report.intact || report.head != Some(head) {
            let server_hashes: std::collections::HashSet<Sha256Hex> =
                server_only.keys().copied().collect();
            return judge_failure(
                id,
                &report.problems,
                &line,
                &server_hashes,
                &known_keys(keys, id),
            );
        }

        // Every entry held here is on the main line (a set-aside fork is kept
        // under another name): one that isn't was changed here
        let on_line: std::collections::HashSet<Sha256Hex> =
            line.iter().map(|e| e.entry_hash()).collect();
        if let Some(stray) = entries.iter().find(|e| !on_line.contains(&e.entry_hash())) {
            return refuse(
                Refusal::ChainBroken,
                format!(
                    "entry seq {} held here ({}) is not on the main line: changed here",
                    stray.entry.seq,
                    stray.entry_hash()
                ),
            );
        }
        // Every version's sealed copy is here and whole (only in a full
        // check; one uploaded is on Agora, and isn't looked at here)
        let sent: std::collections::HashSet<Sha256Hex> = match upload {
            Upload::Never => Default::default(),
            _ => match seal.sent().await {
                Ok(sent) => sent.iter().map(|i| i.entry.entry_hash()).collect(),
                Err(_) => return unreadable("sent/"),
            },
        };
        found.unopenable = openable(&seal, &line, &entries, &sent, &known_keys(keys, id)).await;
        // Only the tail path's own: an agent that never uploaded
        if upload == Upload::Never {
            found.vouch = vouch_of(&seal, &line, found.unopenable).await;
        }
        let unfinished = unfinished(&seal, &line, keys, &super::acts::Signers::of(server)).await;
        let mut summary = LineSummary::of(&line);
        // Read as erased, so counted as that
        summary.erased += unfinished.owed;
        found.unfinished = (unfinished != Unfinished::default()).then_some(unfinished);
        found.unsettled = super::memory::erase::has_unsettled(&seal, &line);
        (line, entries, fetched, summary)
    };

    let mut seat = Vec::new();
    let mut notice = false;
    // An opt-in whose marker doesn't stand waits, alone (`Notice::line_now`)
    if let Ok(Some(n)) = Notice::load(agent_dir)
        && let Some(text) = n.line_now(agent_dir, keys, id)
    {
        seat.push(text);
        notice = true;
    }
    match super::memory::told::load(agent_dir) {
        Ok(told) => {
            if let Some(text) = super::memory::told::line(&told) {
                seat.push(text);
                notice = true;
            }
        }
        Err(e) => tracing::error!(
            event_type = "operator_told_unread",
            agent_id = %id,
            error = %e,
            "what an operator did to the agent's saved history couldn't be read, so the agent \
             isn't told of it"
        ),
    }
    // Against the head when this state isn't it (a failed seal), else
    // against the version before it
    // The version the head stands for: the head's own entry, or the one
    // before the marks at the end of the line
    let at = line
        .iter()
        .rposition(|e| !super::acts::is_mark(e.entry.kind))
        .unwrap_or(line.len() - 1);
    let from = HeadRef {
        entry_hash: line[at].entry_hash(),
        seq: line[at].entry.seq,
    };
    let upto = if seal_failed.is_some() {
        line.len()
    } else {
        at
    };
    let before = earlier_sizes(agent_dir, &seal, keys, id, &line, upto).await;
    // The snapshot just before the head: compared with that one, and with
    // no notice of an operator's act seated, the head is the agent's own
    // end-of-session save and the change its own rewrite
    let prior_snapshot = line[..at]
        .iter()
        .rev()
        .find(|e| e.entry.kind == StateEntryKind::Snapshot)
        .map(|e| e.entry.seq);
    let own_last_session = !notice
        && seal_failed.is_none()
        && at + 1 == line.len()
        && line[at].entry.kind == StateEntryKind::Snapshot
        // Brought back: the operator's act, not a rewrite of the agent's
        && line[at].entry.target.is_none()
        && before
            .as_ref()
            .is_some_and(|b| Some(b.seq) == prior_snapshot);
    let previous_memory = match &before {
        Some(b) => {
            let (dir, keys, hash) = (agent_dir.to_path_buf(), keys.clone(), b.entry_hash);
            tokio::task::spawn_blocking(move || previous_memory_id(&dir, &keys, id, &hash))
                .await
                .ok()
                .flatten()
        }
        None => None,
    };
    let previous = before.as_ref().map(|b| Previous {
        sizes: b.sizes,
        dated: Some(b.state_at.date_naive()),
        head: Some(b.entry_hash),
        own_last_session,
        memory: previous_memory,
    });
    // Both the head and the version it is compared with sealed by the
    // enrolment (from the archives and the state as found): the change was
    // made before the chain began. A failed seal's state is a save since
    let drops_before_chain = seal_failed.is_none()
        && before.as_ref().is_some_and(|b| {
            super::enroll::predates_chain(agent_dir, &line, &[b.entry_hash, from.entry_hash])
        });
    let drops: Vec<(&'static str, String, u32)> = match &before {
        Some(before) => drop_lines(before, sizes, drops_before_chain, summary.erased > 0)
            .into_iter()
            .map(|(what, pct, text)| (what, text, pct))
            .collect(),
        None => Vec::new(),
    };
    if seal_failed.is_none()
        && let Some(state_at) = chrono::DateTime::from_timestamp_micros(line[at].entry.state_at)
        && let Err(e) = SizeLog::record(
            agent_dir,
            Recorded {
                entry_hash: from.entry_hash,
                seq: from.seq,
                state_at,
                sizes,
            },
        )
    {
        tracing::warn!(agent_id = %id, error = %e, "sealed sizes not recorded");
    }
    let drop_id =
        before
            .as_ref()
            .filter(|_| !drops.is_empty())
            .map(|b| super::drops_told::DropId {
                compared: b.entry_hash,
                now: sizes,
            });
    let drop_lines: Vec<String> = drops.iter().map(|d| d.1.clone()).collect();
    let drops: Vec<(&'static str, u32)> = drops.iter().map(|d| (d.0, d.2)).collect();
    say_leftovers(keys, id);
    if keys_unread(keys, id).await {
        tracing::error!(
            event_type = "sealed_state_keys_unread",
            agent_id = %id,
            look_at = keys.leftovers_to_look_at(id),
            "the agent's state keys can't be read, so nothing it saves can be sealed"
        );
        // Of the save before too, if that is why this state is in no version
        if seal_failed.is_some() {
            seat.push(LOCAL_SEAL_FAILED_LINE.to_string());
        }
        seat.push(KEYS_UNREAD_LINE.to_string());
        seat.extend(found.unopenable.map(|u| u.line(checked)));
        seat.extend(drop_lines);
        return Outcome::Run {
            seat,
            notice,
            hold: Some(Hold::KeysUnread),
            drops,
            drops_before_chain,
            drop_id,
            told: Vec::new(),
            judged: None,
        };
    }
    if upload != Upload::Now {
        let hold = if seal_failed.is_some() {
            seat.push(LOCAL_SEAL_FAILED_LINE.to_string());
            Some(Hold::SealFailed)
        } else {
            let kept = match upload {
                // Decided by evidence, with no server call: what
                // `sealed/sent` shows was uploaded, whatever the markers say
                Upload::Never => match seal.sent().await {
                    Ok(sent) if sent.is_empty() => Kept::Only,
                    Ok(_) => Kept::Unmarked,
                    Err(_) => Kept::Unknown,
                },
                Upload::InDoubt => Kept::InDoubt,
                _ => match on_agora(id, &line, &entries, keys, server, fetched).await {
                    Ok(kept) => kept,
                    Err(fault) => return *fault,
                },
            };
            seat.push(verdict_of(
                &summary,
                &from,
                sizes,
                previous,
                Server::Local(kept, checked),
                &AnchorsSaid::default(),
                false,
                chain_began_day(agent_dir),
                back_of(&line, at),
            ));
            None
        };
        seat.extend(found.unopenable.map(|u| u.line(checked)));
        seat.extend(drop_lines);
        return Outcome::Run {
            seat,
            notice,
            hold,
            drops,
            drops_before_chain,
            drop_id: drop_id.clone(),
            told: Vec::new(),
            judged: None,
        };
    }
    if seal_failed.is_some() {
        let (said, told) = anchors_said(agent_dir, id, start, NotJudged::Held, None).await;
        seat.push(format!("{SEAL_FAILED_LINE}{}", said.text()));
        seat.extend(drop_lines);
        return Outcome::Run {
            seat,
            notice,
            hold: Some(Hold::SealFailed),
            drops,
            drops_before_chain,
            drop_id: drop_id.clone(),
            told,
            judged: None,
        };
    }
    let Some(signing) = keys.signing(id) else {
        let (said, told) = anchors_said(agent_dir, id, start, NotJudged::NoKey, None).await;
        seat.push(verdict_of(
            &summary,
            &from,
            sizes,
            previous,
            Server::Unchecked,
            &said,
            false,
            chain_began_day(agent_dir),
            back_of(&line, at),
        ));
        seat.extend(drop_lines);
        return Outcome::Run {
            seat,
            notice,
            hold: None,
            drops,
            drops_before_chain,
            drop_id: drop_id.clone(),
            told,
            judged: None,
        };
    };
    let outbox: Vec<_> = match seal.outbox().await {
        Ok(items) => items.into_iter().map(|i| i.entry.entry).collect(),
        Err(_) => Vec::new(),
    };
    let chain = match fetched {
        Some(chain) => chain,
        None => super::api::chain(server, id, &signing).await,
    };
    let (status, server_said) = match chain {
        Ok(chain) => {
            // A key that another machine of the agent's made, or one that a
            // recovery couldn't open before
            if let Ok(Some(trusted)) = keys.trusted(id)
                && let Err(e) = super::accept::hold_generations_of(
                    keys, agent_dir, server, id, &chain, &trusted,
                )
                .await
            {
                tracing::error!(
                    event_type = "sealed_state_keys_not_added",
                    agent_id = %id,
                    error = %format!("{e:#}"),
                    "Agora's line is sealed with a state key that isn't held here, and it \
                     couldn't be recovered now"
                );
            }
            // Agora's copy of an entry held here must be ours
            if let Err(hash) = merge_server(&entries, &chain) {
                return disagreement(id, hash, &entries, keys);
            }
            let hashes: Vec<Sha256Hex> = chain.iter().map(|e| e.entry_hash()).collect();
            let mut status = head_status(Some(&head.entry_hash), &outbox, &hashes);
            // And every version uploaded from here must still be there, not
            // just the head
            if matches!(status, HeadStatus::Same | HeadStatus::Pending) {
                let on_agora: std::collections::HashSet<&Sha256Hex> = hashes.iter().collect();
                let lost = match seal.sent().await {
                    Ok(sent) => sent
                        .iter()
                        .filter(|i| !on_agora.contains(&i.entry.entry_hash()))
                        .count(),
                    Err(_) => 0,
                };
                if lost > 0 {
                    tracing::warn!(
                        event_type = "sealed_state_uploaded_missing",
                        agent_id = %id,
                        lost,
                        "versions uploaded from here are missing from Agora's chain"
                    );
                    status = HeadStatus::LocalMissing;
                }
            }
            let said = match status {
                HeadStatus::Same => Server::InStep,
                HeadStatus::Pending | HeadStatus::Unchecked => Server::Other,
                HeadStatus::LocalMissing | HeadStatus::ServerAhead | HeadStatus::Diverged => {
                    Server::Differs
                }
            };
            (status, said)
        }
        Err(e) => {
            tracing::warn!(
                event_type = "sealed_state_server_unchecked",
                agent_id = %id,
                error = %e,
                "the copy on Agora could not be checked; running on the local check"
            );
            (HeadStatus::Pending, Server::Unchecked)
        }
    };
    // The drainer does the anchor work only for an agent not held that
    // uploads ([`super::drain::Drainer::anchor_all`])
    // Only an agent that uploads gets here: the others' verdicts were
    // given above, with no server call for one that never uploaded.
    let checks_later = matches!(status, HeadStatus::Same | HeadStatus::Pending)
        && super::uploads(agent_dir, keys, id);
    // Every version on Agora (in step, nothing waiting): what the drainer
    // would judge after this session, judged before it, so the verdict
    // says what was found for the newest anchor whenever it can
    // `None`: the outbox couldn't be read, so whether versions wait is
    // unknown (no pass, and the verdict doesn't say they wait)
    let waiting = match seal.outbox().await {
        Ok(items) => Some(!items.is_empty()),
        Err(e) => {
            tracing::warn!(agent_id = %id, error = %e, "sealed outbox unreadable; no anchor pass at the start");
            None
        }
    };
    let mut judged = None;
    if let Some(start) = start
        && checks_later
        && status == HeadStatus::Same
        && server_said == Server::InStep
        && waiting == Some(false)
    {
        // The versions already uploaded get their observed acknowledgement
        // first, as before the drainer's pass (a no-op once given)
        super::receipts::baseline(agent_dir, id).await;
        judged = Some(
            super::anchors::check_anchors(
                agent_dir,
                id,
                keys,
                &signing,
                server,
                start.verified,
                start.alerted,
            )
            .await,
        );
    }
    let why = if !checks_later {
        NotJudged::Held
    } else if server_said == Server::Unchecked {
        NotJudged::Unreachable
    } else if waiting == Some(true) || (waiting.is_some() && status != HeadStatus::Same) {
        NotJudged::Uploading
    } else if waiting.is_none() {
        NotJudged::Later
    } else {
        match &judged {
            Some(Ok(super::anchors::Pass {
                stopped: Some(e), ..
            }))
            | Some(Err(e)) => NotJudged::stopped(e),
            // Judged up to the newest, unless another process merged
            // first; either way the drainer looks again after uploads
            _ => NotJudged::Later,
        }
    };
    let api = (server_said != Server::Unchecked).then_some(server);
    let (said, told) = anchors_said(agent_dir, id, start, why, api).await;
    seat.push(verdict_of(
        &summary,
        &from,
        sizes,
        previous,
        server_said,
        &said,
        checks_later,
        chain_began_day(agent_dir),
        back_of(&line, at),
    ));
    seat.extend(found.unopenable.map(|u| u.line(Checked::Full)));
    seat.extend(drop_lines);
    let hold = match status {
        // Unchecked comes only from a drain (agentkit's `head_status` never
        // says it); no hold on no evidence
        HeadStatus::Same | HeadStatus::Pending | HeadStatus::Unchecked => None,
        HeadStatus::LocalMissing => {
            seat.push(HEAD_MISSING_LINE.into());
            Some(Hold::HeadMissing)
        }
        HeadStatus::ServerAhead | HeadStatus::Diverged => {
            seat.push(FORK_LINE.into());
            Some(Hold::Fork)
        }
    };
    Outcome::Run {
        seat,
        notice,
        hold,
        drops,
        drops_before_chain,
        drop_id: drop_id.clone(),
        told,
        judged,
    }
}

/// Entries before the vouched head that a tail check takes onto its line
/// too, and then back to a keyframe: the verdict compares sizes with an
/// earlier version, usually among them, opened from its keyframe.
pub const LOOKBACK: u64 = 8;

/// Sealed versions of an agent that can't be opened here: a blob of
/// theirs (or of the keyframe they open from) missing or not hashing to
/// its name. Not a refusal (the state now is the one checked); the agent
/// is told, the operator alerted once a run. Found at a full check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Unopenable {
    pub versions: usize,
    /// The earliest one's `state_at` (µs).
    pub earliest: i64,
    /// Blob files missing, and present but damaged.
    pub missing: usize,
    pub damaged: usize,
    /// Tombstones whose content, the operator's reason, can't be read here:
    /// no version of theirs is lost by it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reasons: usize,
}

/// How every [`Unopenable::line`] ends: what [`say_told_after`] finds it
/// by.
pub const UNOPENABLE_LINE: &str = "sealed files on your operator's machine are missing or damaged. Your state now is not affected.";

impl Unopenable {
    /// "3 versions of your sealed history, the earliest dated 2026-11-05,
    /// can't be opened here: …". `checked`: a start that verified only
    /// the line's tail repeats the last full check's finding, and says
    /// when that was.
    pub fn line(self, checked: Checked) -> String {
        let date = day(self.earliest).unwrap_or_else(|| "an unknown date".into());
        let found = match checked {
            Checked::Full => String::new(),
            Checked::Since(day) => format!(
                "As your runner found at its last full check, on {}: ",
                day.format(super::text::DATE)
            ),
        };
        let reasons = match self.reasons {
            0 => String::new(),
            1 => "the reason given for erasing 1 version".into(),
            n => format!("the reasons given for erasing {n} versions"),
        };
        if self.versions == 0 {
            format!(
                "{found}{} can't be read: {} {UNOPENABLE_LINE}",
                capital(&reasons),
                if self.reasons == 1 { "its" } else { "their" }
            )
        } else if self.reasons > 0 {
            let (s, dated) = match self.versions {
                1 => ("", "dated"),
                _ => ("s", "the earliest dated"),
            };
            format!(
                "{found}{} version{s} of your sealed history, {dated} {date}, and {reasons} \
                 can't be opened: their {UNOPENABLE_LINE}",
                self.versions
            )
        } else if self.versions == 1 {
            format!(
                "{found}1 version of your sealed history, dated {date}, can't be opened: its {UNOPENABLE_LINE}"
            )
        } else {
            format!(
                "{found}{} versions of your sealed history, the earliest dated {date}, can't be opened: their {UNOPENABLE_LINE}",
                self.versions
            )
        }
    }
}

/// An erase or a rebase that was cut short, as a full check finds it: the
/// agent runs, and reads those versions as erased; the operator is alerted
/// once a run, and has to finish it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Unfinished {
    /// Versions the line holds again with no tombstone, one held here off it
    /// (agentkit's `owed_tombstones`): `sealed-accept --rebase` writes it
    /// again. Agora may still have their content.
    pub owed: usize,
    /// Sealed files of erased versions that are still here.
    pub left: usize,
    /// Entries of an erase whose content the line needs and this machine
    /// lacks: a version stored again, or a reason. A start fetches them.
    pub to_fetch: usize,
    /// A record that has to be read to tell couldn't be. Alone, no sign of an
    /// erase at all ([`unread_summary`]).
    pub unread: bool,
}

impl Unfinished {
    /// Whether an erase was found to be unfinished.
    pub fn found(self) -> bool {
        self.owed + self.left + self.to_fetch > 0
    }
}

/// What is [`Unfinished`] of the erases in `line`. Reads only names and
/// entries, and nothing more than the set-aside ones where no version was
/// ever erased.
async fn unfinished(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
    keys: &KeyStore,
    signers: &super::acts::Signers,
) -> Unfinished {
    let mut unread = false;
    let left = Versions::of(line)
        .erased_blobs()
        .into_iter()
        .filter(|sha| std::fs::exists(seal.dir().join("blobs").join(sha.to_hex())).unwrap_or(false))
        .count();
    let owed = match has_set_aside(seal) {
        false => 0,
        true => match seal.owed_tombstones(line).await {
            Ok(owed) => owed.len(),
            Err(e) => {
                tracing::error!(
                    event_type = "sealed_state_owed_unread",
                    agent_id = %seal.agent_id(),
                    error = %e,
                    "whether an erase is still owed to the agent's history couldn't be told"
                );
                super::records::Records::all(seal)
                    .log_unread(seal.agent_id(), "telling whether an erase is unfinished");
                unread = true;
                0
            }
        },
    };
    let to_fetch = to_fetch(seal, line, keys, signers).await;
    Unfinished {
        owed,
        left,
        to_fetch,
        unread,
    }
}

/// [`Unfinished::to_fetch`]. Asked only of a line with a mark on it.
pub async fn to_fetch(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
    keys: &KeyStore,
    signers: &super::acts::Signers,
) -> usize {
    missing(seal, line, keys, signers).await.len()
}

/// The entries of `line` whose content an erase needs, and that isn't on this
/// machine.
pub async fn missing(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
    keys: &KeyStore,
    signers: &super::acts::Signers,
) -> Vec<HeadRef> {
    let id = seal.agent_id();
    if !line.iter().any(|e| super::acts::is_mark(e.entry.kind)) {
        return Vec::new();
    }
    let (Some(k), Ok(Some(trusted))) = (keys.seal_keys(id), keys.trusted(id)) else {
        return Vec::new();
    };
    match seal
        .check_erase(&k, line, &trusted, signers.operator(), &[], &[])
        .await
    {
        Ok(check) => check.to_fetch,
        Err(e) => {
            tracing::warn!(
                event_type = "sealed_state_erase_unchecked",
                agent_id = %id,
                error = %e,
                "whether everything an erase needs is on this machine couldn't be told"
            );
            Vec::new()
        }
    }
}

/// The run's one alert for agents with a record of their sealed history that
/// couldn't be read, and no erase found unfinished: nothing says there ever
/// was one.
pub fn unread_summary(agents: &[(AgentId, String)]) -> Option<Alert> {
    if agents.is_empty() {
        return None;
    }
    let mut alert = Alert::new(
        AlertKind::SealedStateRecordUnread,
        format!(
            "{} agent(s) have a record of their sealed history that couldn't be read",
            agents.len()
        ),
    )
    .count(agents.len())
    .detail("agents", agents.len());
    for (id, name) in agents.iter().take(SUMMARY_LIST) {
        alert = alert.detail("agent", format!("{name} ({id})"));
    }
    if agents.len() > SUMMARY_LIST {
        alert = alert.detail(
            "more",
            format!(
                "{} more; each is a sealed_state_record_unread event in the run log",
                agents.len() - SUMMARY_LIST
            ),
        );
    }
    Some(alert)
}

/// The run's one alert for agents with an erase left [`Unfinished`].
pub fn unfinished_summary(agents: &[(AgentId, String, Unfinished)]) -> Option<Alert> {
    if agents.is_empty() {
        return None;
    }
    let mut alert = Alert::new(
        AlertKind::SealedStateEraseUnfinished,
        format!("{} agent(s) have an erase that was cut short", agents.len()),
    )
    .count(agents.len())
    .detail("agents", agents.len());
    for (id, name, u) in agents.iter().take(SUMMARY_LIST) {
        alert = alert.detail(
            "agent",
            format!(
                "{name} ({id}): {} tombstone(s) to write again, {} sealed file(s) of erased \
                 versions still here{}{}",
                u.owed,
                u.left,
                match u.to_fetch {
                    0 => String::new(),
                    n => format!(
                        ", {n} version(s) stored again or reason(s) that aren't here and couldn't \
                         be fetched from Agora"
                    ),
                },
                if u.unread {
                    "; a record of its history couldn't be read, so there may be more (the \
                     run log names it)"
                } else {
                    ""
                }
            ),
        );
    }
    if agents.len() > SUMMARY_LIST {
        alert = alert.detail(
            "more",
            format!(
                "{} more; each is a sealed_state_erase_unfinished event in the run log",
                agents.len() - SUMMARY_LIST
            ),
        );
    }
    Some(alert)
}

fn capital(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Whether every version on `line` held here can be opened here: each
/// blob file it opens from now ([`Versions::copy_of`]) exists and hashes to
/// its name. Versions uploaded (in `sent`)
/// aren't looked at: their copies are on Agora, and the runner before
/// this release removed acknowledged blobs here. Entries only Agora holds
/// aren't either. An erased version isn't one that can't be opened, by the
/// line's own tombstone or one held off it, signed by a key of `known`
/// ([`super::acts::erasures`]). `None`: all can be, and every tombstone's
/// reason read.
async fn openable(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
    held: &[SignedStateEntry],
    sent: &std::collections::HashSet<Sha256Hex>,
    known: &[agora_agentkit::crypto::VerifyingKey],
) -> Option<Unopenable> {
    use sha2::Digest as _;
    let here: std::collections::HashSet<Sha256Hex> = held.iter().map(|e| e.entry_hash()).collect();
    let versions = Versions::of(line);
    // Versions erased on a line set aside since: they, and what hangs on
    // them, are read as the `memory` tool reads them
    let aside: std::collections::HashSet<Sha256Hex> = if has_set_aside(seal) {
        let records = super::records::Records::all(seal);
        records.log_unread(seal.agent_id(), "telling which versions can be opened");
        super::acts::erasures(records.items.iter().map(|i| &i.entry), known)
            .into_keys()
            .collect()
    } else {
        Default::default()
    };
    // Each version still there, and where it is stored now
    let stored: Vec<(Sha256Hex, SealedCopy)> = versions
        .iter()
        .filter(|v| !aside.contains(&v.head.entry_hash))
        .filter_map(|v| {
            let copy = super::version::copy_past_erased(line, &versions, v, &aside)
                .filter(|_| v.erased_by.is_none())?;
            Some((v.head.entry_hash, *copy))
        })
        .collect();
    // The entries they open from, with the keyframe each is a difference
    // against
    let needed: std::collections::HashSet<Sha256Hex> = stored
        .iter()
        .flat_map(|(_, c)| std::iter::once(c.entry.entry_hash).chain(c.base))
        .collect();
    let (mut missing, mut damaged, mut reasons) = (0, 0, 0);
    let mut bad: std::collections::HashSet<Sha256Hex> = Default::default();
    for e in line {
        let hash = e.entry_hash();
        let Some(blob) = e.entry.blob.as_ref() else {
            continue;
        };
        let tombstone = e.entry.kind == StateEntryKind::Deleted;
        if !here.contains(&hash) || sent.contains(&hash) || !(tombstone || needed.contains(&hash)) {
            continue;
        }
        let whole = match seal.read_blob(&blob.sha256).await {
            Ok(bytes) => {
                let got: [u8; 32] = sha2::Sha256::digest(&bytes).into();
                let whole = Sha256Hex::from(got) == blob.sha256;
                damaged += usize::from(!whole);
                whole
            }
            Err(_) => {
                missing += 1;
                false
            }
        };
        if !whole {
            reasons += usize::from(tombstone);
            bad.insert(hash);
        }
    }
    if bad.is_empty() {
        return None;
    }
    let state_at: HashMap<Sha256Hex, i64> = line
        .iter()
        .map(|e| (e.entry_hash(), e.entry.state_at))
        .collect();
    let cant: Vec<i64> = stored
        .iter()
        .filter(|(_, c)| !sent.contains(&c.entry.entry_hash))
        .filter(|(_, c)| {
            bad.contains(&c.entry.entry_hash) || c.base.is_some_and(|b| bad.contains(&b))
        })
        .filter_map(|(version, _)| state_at.get(version).copied())
        .collect();
    Some(Unopenable {
        versions: cant.len(),
        earliest: cant.iter().copied().min().unwrap_or_default(),
        missing,
        damaged,
        reasons,
    })
}

/// Whether a fork, a rebase or a loss set anything aside in `sealed/`. A
/// directory that can't be listed may hold some.
fn has_set_aside(seal: &AgentSeal) -> bool {
    ["outbox", "sent"]
        .iter()
        .any(|sub| match std::fs::read_dir(seal.dir().join(sub)) {
            Ok(files) => files.flatten().any(|f| {
                f.path()
                    .extension()
                    .is_some_and(|x| x == "displaced" || x == "lost")
            }),
            Err(e) => e.kind() != std::io::ErrorKind::NotFound,
        })
}

/// The run's one alert for agents with versions that can't be opened
/// here ([`Unopenable`]), on the fleet-wide key.
pub fn unopenable_summary(agents: &[(AgentId, String, Unopenable)]) -> Option<Alert> {
    if agents.is_empty() {
        return None;
    }
    let mut alert = Alert::new(
        AlertKind::SealedStateBlobsMissing,
        format!(
            "{} agent(s) have sealed versions whose copies here are missing or damaged",
            agents.len()
        ),
    )
    .count(agents.len())
    .detail("agents", agents.len());
    for (id, name, u) in agents.iter().take(SUMMARY_LIST) {
        alert = alert.detail(
            "agent",
            format!(
                "{name} ({id}): {} version(s), {} blob(s) missing, {} damaged{}",
                u.versions,
                u.missing,
                u.damaged,
                match u.reasons {
                    0 => String::new(),
                    n => format!("; the reason for {n} erased version(s) unreadable"),
                }
            ),
        );
    }
    if agents.len() > SUMMARY_LIST {
        alert = alert.detail(
            "more",
            format!(
                "{} more; each is a sealed_state_unopenable event in the run log",
                agents.len() - SUMMARY_LIST
            ),
        );
    }
    Some(alert)
}

/// The versions tombstones on `line` say were erased.
fn erased_on(line: &[SignedStateEntry]) -> std::collections::HashSet<Sha256Hex> {
    line.iter()
        .filter(|e| e.entry.kind == StateEntryKind::Deleted)
        .filter_map(|e| e.entry.target)
        .collect()
}

/// Whether a later version may be a difference against `e`: sealed whole, a
/// version itself, and not erased.
fn can_be_base(e: &SignedStateEntry, erased: &std::collections::HashSet<Sha256Hex>) -> bool {
    e.entry
        .blob
        .as_ref()
        .is_some_and(|b| b.encoding.base().is_none())
        && !super::acts::is_mark(e.entry.kind)
        && (erased.is_empty() || !erased.contains(&e.entry_hash()))
}

/// The vouch for a whole local line just verified.
async fn vouch_of(
    seal: &AgentSeal,
    line: &[SignedStateEntry],
    unopenable: Option<Unopenable>,
) -> Option<Vouch> {
    let head = line.last()?;
    let next_ord = seal.head().await.ok()??.next_ord;
    let erased = erased_on(line);
    Some(Vouch {
        head: HeadRef {
            entry_hash: head.entry_hash(),
            seq: head.entry.seq,
        },
        next_ord,
        at: chrono::Utc::now(),
        keyframe: line
            .iter()
            .rev()
            .find(|e| can_be_base(e, &erased))
            .map(SignedStateEntry::entry_hash),
        summary: LineSummary::of(line),
        unopenable,
    })
}

/// Every item in `sealed/<sub>/` numbered `from` or later (by its file
/// name, as agentkit names them), below `below` when given.
fn items_from(
    seal: &AgentSeal,
    sub: &str,
    from: u64,
    below: Option<u64>,
) -> std::io::Result<Vec<SignedStateEntry>> {
    let dir = seal.dir().join(sub);
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut out = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let digits: String = name
            .unwrap_or_default()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if digits.parse::<u64>().is_ok_and(|o| o >= from) {
            let item: agora_agentkit::state::storage::OutboxItem =
                serde_json::from_slice(&std::fs::read(&path)?)?;
            if below.is_none_or(|b| item.ord < b) {
                out.push(item.entry);
            }
        }
    }
    Ok(out)
}

/// The main line from the vouched head to `head`, with up to [`LOOKBACK`]
/// entries before it, verified, and what the verdict says of the whole
/// line ([`LineSummary`]); read from the outbox items numbered from the
/// vouch's on. `None` on anything off (a gap in the numbering, the vouched
/// head not on the line, any problem but the cut's own): the caller then
/// checks the whole line, which judges it. Never a refusal on its own.
///
/// **An erase, a storing again or a bringing back since the vouch** is about
/// a version that is mostly before the cut, and changes what the vouch says
/// of the whole line, so it goes to the full check too: once, as that check
/// leaves a new vouch.
///
/// What this no longer catches at each start, until the full check comes
/// round ([`super::roster::FULL_VERIFY_EVERY`]) or anything else is off:
/// an entry file before the vouched head changed or damaged, and an entry
/// held here off the main line. The numbering, the head, the state
/// against it and the roster's head are still checked every start.
async fn tail_line(
    seal: &AgentSeal,
    id: AgentId,
    head: &HeadRef,
    v: &Vouch,
    keys: &KeyStore,
) -> Option<(Vec<SignedStateEntry>, LineSummary)> {
    let off = |why: &'static str| {
        tracing::info!(
            event_type = "sealed_state_full_check",
            agent_id = %id,
            why,
            "the start check verifies the agent's whole local chain"
        );
        None
    };
    let Ok(Some(head_file)) = seal.head().await else {
        return off("head.json unreadable");
    };
    if v.head.seq > head.seq || v.next_ord > head_file.next_ord {
        return off("the vouched head is ahead of this one");
    }
    if !matches!(local_gap(seal, head_file.next_ord), Ok(false)) {
        return off("the outbox numbering has a gap");
    }
    // Back far enough for the keyframe the earlier versions open from
    let back = LOOKBACK + u64::from(agora_agentkit::state::codec::DEFAULT_MAX_CHAIN);
    let from = v.next_ord.saturating_sub(1 + back);
    let mut items = match items_from(seal, "sent", from, None) {
        Ok(items) => items,
        Err(_) => return off("sent/ unreadable"),
    };
    match items_from(seal, "outbox", from, Some(head_file.next_ord)) {
        Ok(more) => items.extend(more),
        Err(_) => return off("outbox/ unreadable"),
    }
    let by_hash: HashMap<Sha256Hex, &SignedStateEntry> =
        items.iter().map(|e| (e.entry_hash(), e)).collect();
    let mut line = Vec::new();
    let mut at = Some(head.entry_hash);
    let mut before = None;
    while let Some(hash) = at {
        let Some(e) = by_hash.get(&hash) else { break };
        if hash == v.head.entry_hash {
            if e.entry.seq != v.head.seq {
                return off("the vouched head's seq differs");
            }
            before = Some(line.len());
        }
        line.push((*e).clone());
        let keyframe = can_be_base(e, &Default::default());
        if before.is_some_and(|b| line.len() > b + LOOKBACK as usize && keyframe)
            || line.len() > items.len()
        {
            break;
        }
        at = e.entry.prev_hash;
    }
    let Some(after) = before else {
        return off("the vouched head is not on the line");
    };
    if super::acts::stands(&line).is_none() {
        return off("nothing but marks since the last version");
    }
    line.reverse();
    // The vouched head's place, oldest first; entries after it are new
    let vouched_at = line.len() - 1 - after;
    // Verified from the vouched head on; what is before it was verified
    // with the vouch, and is here for the verdict's earlier version
    let trusted = keys.trusted(id).ok()??;
    let tail = &line[vouched_at..];
    if tail[1..].iter().any(|e| e.entry.target.is_some()) {
        return off("an operator's act on the history since the last full check");
    }
    let report = verify_chain(id, tail, &trusted);
    if report.head != Some(*head) {
        return off("the tail's head is not the head");
    }
    let erased = erased_on(&line[..=vouched_at]);
    let vouched_bases: std::collections::HashSet<Sha256Hex> = line[..vouched_at]
        .iter()
        .filter(|e| erased.is_empty() || can_be_base(e, &erased))
        .map(SignedStateEntry::entry_hash)
        .chain(v.keyframe)
        .collect();
    use agora_agentkit::state::verify::ChainProblem as P;
    let expected = |p: &P| match p {
        // The cut's own: the tail starts after the genesis
        P::MissingGenesis => tail[0].entry.seq != 0,
        // The vouched head itself, about a version before the cut: checked
        // with the vouch
        P::Version { seq, .. } => *seq == tail[0].entry.seq,
        // A base before the cut, among the vouched entries
        P::DeltaWithoutBase { seq } => tail.iter().find(|e| e.entry.seq == *seq).is_some_and(|e| {
            e.entry
                .blob
                .as_ref()
                .and_then(|b| b.encoding.base())
                .is_some_and(|base| vouched_bases.contains(&base))
        }),
        _ => false,
    };
    if !report.problems.iter().all(expected) {
        return off("the tail didn't verify on its own");
    }
    let summary = v.summary.then(&line[vouched_at + 1..]);
    Some((line, summary))
}

/// For an agent that uploaded before and doesn't now ([`Upload::Before`]):
/// how many snapshots of its line Agora holds, and the newest one's date,
/// read with the runner's own trust. Agora's copy of an entry held here
/// that differs from it is judged as for any agent ([`disagreement`]).
async fn on_agora(
    id: AgentId,
    line: &[SignedStateEntry],
    local: &[SignedStateEntry],
    keys: &KeyStore,
    server: &dyn SealedApi,
    fetched: Option<Result<Vec<SignedStateEntry>, String>>,
) -> Result<Kept, Box<Outcome>> {
    let chain = match (fetched, keys.signing(id)) {
        (Some(chain), _) => chain,
        (None, Some(signing)) => super::api::chain(server, id, &signing).await,
        (None, None) => Err("no signing key to ask Agora with".into()),
    };
    let chain = match chain {
        Ok(chain) => chain,
        Err(e) => {
            tracing::warn!(
                event_type = "sealed_state_server_unchecked",
                agent_id = %id,
                error = %e,
                "the copy on Agora of an agent that no longer uploads could not be read"
            );
            return Ok(Kept::Since(None));
        }
    };
    if let Err(hash) = merge_server(local, &chain) {
        return Err(Box::new(disagreement(id, hash, local, keys)));
    }
    let there: std::collections::HashSet<Sha256Hex> =
        chain.iter().map(|e| e.entry_hash()).collect();
    // Erased there too only once Agora has the tombstone
    let versions = Versions::of(line);
    let erased_there = |hash: &Sha256Hex| {
        versions
            .get(hash)
            .and_then(|v| v.erased_by)
            .is_some_and(|t| there.contains(&t.entry_hash))
    };
    let held: Vec<&SignedStateEntry> = line
        .iter()
        .filter(|e| e.entry.kind == StateEntryKind::Snapshot && there.contains(&e.entry_hash()))
        .filter(|e| !erased_there(&e.entry_hash()))
        .collect();
    let newest = held
        .last()
        .and_then(|e| chrono::DateTime::from_timestamp_micros(e.entry.state_at));
    Ok(Kept::Since(Some(match newest {
        Some(at) => OnAgora::Upto {
            versions: held.len(),
            newest: at.date_naive(),
        },
        None => OnAgora::Nothing,
    })))
}

/// Agents enrolled by their keys (a state key in the secrets tree) whose
/// `state.json` is gone, with the whole directory or alone, or whose chain
/// marker is gone beside its state: refused ([`Refusal::StateMissing`],
/// [`Refusal::HeadMissing`]), since a deletion is the May loss's other
/// face. A state there and chained must load, or it is refused too.
///
/// Which are losses, the roster decides ([`super::roster`]): one on it is
/// refused, marked (the directory recreated if it is gone, so a session
/// journal left behind doesn't block the restore), with no server call.
/// One not on it is leftover keys (an agent gone, its secrets left behind)
/// or an enrolment cut short: for an agent that never uploaded, skipped
/// with no server call and nothing written; for one that did, Agora is
/// asked whether it holds a sealed head (`head: null` or a 404: skipped;
/// unreachable: refused, fail closed). The skipped ones go to the operator
/// in one alert ([`AlertKind::SealedStateKeysWithoutState`]).
///
/// `Err`: the secrets tree couldn't be listed, which refuses the run.
/// The skipped ones are returned for the caller to alert, or to refuse
/// the run when they are fleet-shaped ([`leftover_alert`]).
pub async fn missing_states(
    state_dir: &Path,
    keys: &KeyStore,
    server: &dyn SealedApi,
    alerts: &Alerter,
    on_roster: &std::collections::BTreeSet<AgentId>,
) -> std::io::Result<Missing> {
    let ids = keys.with_state_keys().inspect_err(|e| {
        tracing::error!(
            event_type = "sealed_state_secrets_unlisted",
            error = %e,
            "the secrets tree couldn't be listed for missing states; the run is refused"
        )
    })?;
    let mut missing = Vec::new();
    let mut leftover: Vec<(AgentId, bool)> = Vec::new();
    for id in ids {
        let dir = state_dir.join(id.to_string());
        let state_here = std::fs::exists(dir.join("state.json")).unwrap_or(true);
        // A state whose sealed/ (its enrolment marker) is gone would run
        // unsealed and never be checked again: as missing as a lost state
        let reason = if !state_here {
            Refusal::StateMissing
        } else if !super::is_enrolled(&dir) {
            Refusal::HeadMissing
        } else {
            // There and enrolled: it must load, or it is never checked
            use agora_agentkit::reactor::Storage as _;
            match agora_agentkit::reactor::FsStorage::new(state_dir)
                .load_raw(id)
                .await
            {
                Ok(_) => {}
                Err(e) => {
                    use agora_agentkit::reactor::storage::FsStorageError as E;
                    let reason = match &e {
                        E::Format { .. } => Refusal::StateTooNew,
                        E::Io(_) => Refusal::StateIo,
                        _ => Refusal::StateUnreadable,
                    };
                    refuse(
                        &dir,
                        id,
                        &format!("({})", reason.as_str()),
                        reason,
                        &e.to_string(),
                        alerts,
                    )
                    .await;
                    missing.push((id, reason));
                }
            }
            continue;
        };
        if !on_roster.contains(&id) {
            let known = match Upload::of(&dir, keys, id) {
                // Nothing of it was ever on Agora to ask about
                Upload::Never => Ok(false),
                // Nothing asked: whether it uploaded is unknown, so it
                // is refused (fail closed)
                Upload::InDoubt => Err("its uploading marker is in doubt".into()),
                Upload::Now | Upload::Before => match keys.signing(id) {
                    Some(signing) => server.head_known(id, &signing).await,
                    None => Err("no signing key to ask Agora with".into()),
                },
            };
            match known {
                Ok(false) => {
                    tracing::warn!(
                        event_type = "sealed_state_keys_without_state",
                        agent_id = %id,
                        state_here,
                        "a state key is here but no chained state, and none is on the roster or on Agora; skipped"
                    );
                    leftover.push((id, state_here));
                    continue;
                }
                Ok(true) => {}
                Err(e) => tracing::warn!(
                    agent_id = %id,
                    error = %e,
                    "Agora couldn't say whether it holds the missing state's head; refused"
                ),
            }
        }
        let reason = rejudged(&dir, reason);
        refuse(
            &dir,
            id,
            &format!("({})", reason.as_str()),
            reason,
            "an enrolled agent's state or sealed/ is missing; `agora-seed sealed-restore` restores it",
            alerts,
        )
        .await;
        missing.push((id, reason));
    }
    Ok(Missing {
        refused: missing,
        leftover,
    })
}

/// What [`missing_states`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Missing {
    /// Refused and marked, with why.
    pub refused: Vec<(AgentId, Refusal)>,
    /// Skipped: a state key with no chained state, on neither the roster
    /// nor Agora (`true`: a state is here).
    pub leftover: Vec<(AgentId, bool)>,
}

/// Agents named in a summary alert, at most; the run log has every one.
pub const SUMMARY_LIST: usize = 10;

/// The one alert for the run's leftover state keys (`(id, state here)`),
/// on the fleet-wide key.
pub fn leftover_alert(leftover: &[(AgentId, bool)]) -> Option<Alert> {
    if leftover.is_empty() {
        return None;
    }
    let mut alert = Alert::new(
        AlertKind::SealedStateKeysWithoutState,
        format!(
            "{} agent(s) with a state key but no chained state, on neither the roster nor Agora; skipped",
            leftover.len()
        ),
    )
    .count(leftover.len());
    for (id, state_here) in leftover.iter().take(SUMMARY_LIST) {
        alert = alert.detail(
            "agent",
            if *state_here {
                format!(
                    "{id}: an enrolment that didn't finish (a state key, no chain marker): \
                     agora-seed sealed-enroll --agent {id}"
                )
            } else {
                format!(
                    "{id}: a state key but no state here: if it left, agora-seed sealed-forget \
                     --agent {id} --note \"…\""
                )
            },
        );
    }
    if leftover.len() > SUMMARY_LIST {
        alert = alert.detail(
            "more",
            format!(
                "{} more; each is a sealed_state_keys_without_state event in the run log",
                leftover.len() - SUMMARY_LIST
            ),
        );
    }
    Some(alert)
}

/// Rotations the server lists that the runner's own `rotations.json`
/// doesn't: advisory, never trusted, but the operator hears of them (a
/// server that reports a rotation the runner never made). `None` when the
/// server couldn't be asked.
pub async fn unknown_rotations(
    keys: &KeyStore,
    server: &dyn SealedApi,
    id: AgentId,
) -> Option<usize> {
    let signing = keys.signing(id)?;
    let listed = match server.rotations(id, &signing).await {
        Ok(listed) => listed,
        Err(e) => {
            tracing::warn!(agent_id = %id, error = %e, "the server's rotations could not be read");
            return None;
        }
    };
    let ours = keys.rotations(id).unwrap_or_default();
    Some(
        listed
            .iter()
            .filter(|r| {
                !ours
                    .iter()
                    .any(|o| o.seq == r.seq && o.new_public_key == r.new_public_key)
            })
            .count(),
    )
}

/// Act on a refusal: `sealed/refused` (blocks every seal), the notice for
/// the agent, the alert. Never touches the state. An agent marked
/// already keeps its first reason and notice ([`marked_reason`]).
pub async fn refuse(
    agent_dir: &Path,
    id: AgentId,
    name: &str,
    reason: Refusal,
    detail: &str,
    alerts: &Alerter,
) {
    mark(agent_dir, id, name, reason, detail).await;
    alerts.notify(refused_alert(id, name, reason, detail));
}

/// [`refuse`] without the alert: the start check sends the agents' alerts
/// once it knows whether the whole run stops (one alert then, not one per
/// agent).
pub async fn mark(agent_dir: &Path, id: AgentId, name: &str, reason: Refusal, detail: &str) {
    let seal = AgentSeal::new(agent_dir, id);
    // A marker for a reason that isn't loss-shaped takes a loss found
    // since ([`rejudged`]): what resolves it, and what the agent is told
    // when it is, follow the marker
    let escalated =
        reason.loss_shaped() && marked_reason(agent_dir).is_some_and(|m| !m.loss_shaped());
    if (escalated || !seal.is_refused().await.unwrap_or(false))
        && let Err(e) = seal.refuse(reason.as_str()).await
    {
        tracing::error!(agent_id = %id, error = %e, "could not write the refusal marker");
    }
    if let Err(e) = Notice::refused(agent_dir, reason) {
        tracing::error!(agent_id = %id, error = %e, "could not write the refusal notice");
    }
    tracing::error!(
        event_type = "sealed_state_refused",
        agent = name,
        agent_id = %id,
        reason = reason.as_str(),
        detail,
        "sealed state did not check out; the agent is left out until `agora-seed sealed-accept`"
    );
}

/// The alert for one refused agent.
pub fn refused_alert(id: AgentId, name: &str, reason: Refusal, detail: &str) -> Alert {
    Alert::new(
        AlertKind::SealedStateRefused,
        format!("{name}'s session was refused: {}", reason.plain()),
    )
    .agent(name, id)
    .detail("reason", reason.as_str())
    .detail("detail", detail)
}

/// The reason an agent was first refused for, when it is marked: the
/// marker's own word. A later start that finds a different face of the
/// same loss (a directory recreated to hold the marker) keeps it.
pub fn marked_reason(agent_dir: &Path) -> Option<Refusal> {
    let marker = agent_dir
        .join(agora_agentkit::state::storage::SEALED_DIR)
        .join("refused");
    Refusal::parse(&std::fs::read_to_string(marker).ok()?)
}

/// The reason to refuse an agent for now, `found` being what this start
/// found: the reason it is already marked with (a later start that finds
/// a different face of the same loss, a directory recreated to hold the
/// marker, keeps the first), **unless** what is found now is loss-shaped
/// and the marked reason isn't. An agent left out alone for a mismatch
/// whose state is deleted afterwards has suffered a loss since: judged
/// as one, it stops the run as any other loss does.
pub fn rejudged(agent_dir: &Path, found: Refusal) -> Refusal {
    match marked_reason(agent_dir) {
        Some(marked) if marked.loss_shaped() || !found.loss_shaped() => marked,
        _ => found,
    }
}

/// One agent's shrink, for [`drop_summary`]: its id, name, and what shrank
/// by how many percent.
pub type Dropped = (AgentId, String, Vec<(&'static str, u32)>);

/// The run's one alert for memories or souls that shrank past the
/// threshold ([`super::sizes`]), on the fleet-wide key: with every agent
/// chained, any agent that condenses its own memory crosses it, so one
/// mail an interval, with the count and the first agents, never one per
/// agent. Each is a `sealed_state_drop` event in the run log.
pub fn drop_summary(drops: &[Dropped]) -> Option<Alert> {
    if drops.is_empty() {
        return None;
    }
    let mut alert = Alert::new(
        AlertKind::SealedStateDrop,
        format!(
            "{} agent(s): memory or soul much smaller than at the previous sealed version",
            drops.len()
        ),
    )
    .count(drops.len())
    .detail("agents", drops.len());
    for (id, name, what) in drops.iter().take(SUMMARY_LIST) {
        let what: Vec<String> = what
            .iter()
            .map(|(w, pct)| format!("{w} by {pct}%"))
            .collect();
        alert = alert.detail("smaller", format!("{name} ({id}): {}", what.join(", ")));
    }
    if drops.len() > SUMMARY_LIST {
        alert = alert.detail(
            "more",
            format!(
                "{} more; each is a sealed_state_drop event in the run log",
                drops.len() - SUMMARY_LIST
            ),
        );
    }
    Some(alert)
}

/// From this many refused agents at once, counting those still refused
/// from earlier runs, the whole run stops, whatever their reasons
/// (Steward, 2026-11-11): more than a couple is fleet-shaped.
pub const REFUSED_AGENTS_STOP_RUN: usize = 3;

/// One refusal at the start, as the rule over the run sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// An agent refused for `reason`. `uploads`: it uploads, or its
    /// uploading marker is in doubt ([`Upload::counts_as_uploading`]).
    Agent { reason: Refusal, uploads: bool },
    /// Agora's copy of an agent's history failed while its local state is
    /// intact ([`Outcome::ServerFault`]).
    ServerFault,
    /// The fleet's own record failed: the roster missing or unreadable,
    /// the secrets tree or the state directory unlistable.
    Fleet,
}

/// Whether the whole run stops (exit [`super::REFUSED_RUN_EXIT`]), or the
/// refused agents are left out and the rest run (Steward, 2026-11-11). It
/// stops for: a loss-shaped reason ([`Refusal::loss_shaped`]); any refused
/// agent that uploads; any server fault or fleet failure; or
/// [`REFUSED_AGENTS_STOP_RUN`] or more refused agents, `outstanding` being
/// those still marked refused from earlier runs and not among `refused`.
/// What is left: one or two agents that don't upload, refused for a
/// mismatch or a broken chain, decided here on local evidence.
pub fn stops_run(refused: &[Refused], outstanding: usize) -> bool {
    let fleet_shaped = refused.iter().any(|r| match r {
        Refused::Agent { reason, uploads } => reason.loss_shaped() || *uploads,
        Refused::ServerFault | Refused::Fleet => true,
    });
    let agents = refused
        .iter()
        .filter(|r| matches!(r, Refused::Agent { .. }))
        .count();
    fleet_shaped || agents + outstanding >= REFUSED_AGENTS_STOP_RUN
}

/// The alert for a run that goes on held.
pub fn hold_alert(
    hold: Hold,
    id: AgentId,
    name: &str,
    held: Option<&agora_agentkit::state::storage::Held>,
) -> Alert {
    let (kind, summary) = hold_kind(hold);
    let mut alert = Alert::new(kind, format!("{name}: {summary}")).agent(name, id);
    if let Some(held) = held {
        alert = alert
            .detail("held", held.outbox_items)
            .detail("blobs", held.blobs)
            .detail("blob_bytes", held.blob_bytes)
            .detail("forks", held.displaced);
    }
    if hold == Hold::Fork {
        alert = alert.detail(
            "resolve",
            format!("agora-seed sealed-accept --agent {id} --rebase --note \"…\""),
        );
    }
    alert
}

/// One mail for every agent held for `hold` at one start, when more than
/// [`crate::alerts::ONE_BY_ONE_MAX`] are ([`hold_alert`] is one agent's):
/// the count and every id, so each agent may be told an alert naming it
/// was sent. Ids only, never content.
pub fn hold_summary(hold: Hold, agents: &[(AgentId, String)]) -> Alert {
    let (kind, summary) = hold_kind(hold);
    let mut alert = Alert::new(kind, format!("{} agent(s): {summary}", agents.len()))
        .count(agents.len())
        .detail("agents", agents.len());
    // One line each: a short line survives any mail transport unwrapped
    for (id, name) in agents {
        alert = alert.detail("agent", format!("{name} ({id})"));
    }
    if hold == Hold::Fork {
        alert = alert.detail(
            "resolve",
            "agora-seed sealed-accept --agent <id> --rebase --note \"…\", for each",
        );
    }
    alert
}

fn hold_kind(hold: Hold) -> (AlertKind, &'static str) {
    match hold {
        Hold::SealFailed => (
            AlertKind::SealedStateSealFailed,
            "the last save was written unsealed; uploads held",
        ),
        Hold::HeadMissing => (
            AlertKind::SealedStateHeadMissing,
            "the local sealed head is not on Agora; uploads held",
        ),
        Hold::Fork => (
            AlertKind::SealedStateFork,
            "the sealed chain on Agora moved on from the local head; uploads held",
        ),
        Hold::Unchecked => (
            AlertKind::SealedStateUnreadable,
            "the sealed chain could not be checked (Agora unreachable); the agent runs, uploads held",
        ),
        Hold::KeysUnread => (
            AlertKind::SealedStateUnreadable,
            "its state keys can't be read (secrets/<id>/state_key.json; the run log says why), so \
             nothing it saves is sealed; uploads held. Put the file back from a backup, or use the \
             runner that wrote it. Where a killed writer left keys that can be read, the run log's \
             sealed_state_keys_unread event names the file (`look_at`)",
        ),
    }
}

/// [`verdict_of`] a whole line.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn verdict_line(
    line: &[SignedStateEntry],
    head: &HeadRef,
    sizes: Sizes,
    previous: Option<Previous>,
    server: Server,
    anchors: &AnchorsSaid,
    checks_later: bool,
    began: Option<chrono::NaiveDate>,
) -> String {
    verdict_of(
        &LineSummary::of(line),
        head,
        sizes,
        previous,
        server,
        anchors,
        checks_later,
        began,
        line.iter()
            .rposition(|e| !super::acts::is_mark(e.entry.kind))
            .and_then(|at| back_of(line, at)),
    )
}

/// Every sentence this module can tell an agent, for the one table of
/// agent-facing text ([`crate::sealed::text`]): add a new one here, or
/// its banned-phrase test never sees it.
#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    let day = chrono::NaiveDate::from_ymd_opt(2026, 11, 5).expect("a date");
    let micros = 1_762_300_800_000_000;
    let head = HeadRef {
        entry_hash: Sha256Hex::from([3; 32]),
        seq: 3,
    };
    let memory = agora_agentkit::reactor::seed::MemoryId::from([7; 32]);
    let sizes = Sizes {
        memory_chars: 900,
        soul_chars: 2_100,
    };
    let previous = Previous {
        sizes: Sizes {
            memory_chars: 1_200,
            soul_chars: 2_000,
        },
        dated: Some(day),
        head: Some(Sha256Hex::from([2; 32])),
        own_last_session: true,
        memory: Some(memory),
    };
    let line = LineSummary {
        snapshots: 3,
        since: Some(micros),
        prior: Some(micros),
        last: Some(micros),
        genesis_at: None,
        erased: 0,
    };
    let mut out = Vec::new();
    // Whole verdicts, by what the start check found of Agora
    let never = [Kept::Only, Kept::Unmarked, Kept::Unknown];
    let before = [
        Kept::Since(Some(OnAgora::Upto {
            versions: 1,
            newest: day,
        })),
        Kept::Since(Some(OnAgora::Upto {
            versions: 4,
            newest: day,
        })),
        Kept::Since(Some(OnAgora::Nothing)),
        Kept::Since(None),
        Kept::InDoubt,
    ];
    let mut servers = vec![
        (To::Uploaded, Server::InStep),
        (To::Uploaded, Server::Unchecked),
        (To::Uploaded, Server::Other),
        (To::Uploaded, Server::Differs),
    ];
    for checked in [Checked::Full, Checked::Since(day)] {
        servers.extend(never.map(|k| (To::Never, Server::Local(k, checked))));
        servers.extend(before.map(|k| (To::Uploaded, Server::Local(k, checked))));
    }
    // With and without the day the chain began on record (after the
    // earliest version's date, so its sentence is said)
    let began = day.succ_opt();
    for (to, server) in servers {
        for (previous, began) in [(None, None), (Some(previous), None), (None, began)] {
            out.push(Text::new(
                "verdict",
                to,
                verdict_of(
                    &line,
                    &head,
                    sizes,
                    previous,
                    server,
                    &AnchorsSaid::default(),
                    false,
                    began,
                    None,
                ),
            ));
        }
    }
    for n in [1, 3] {
        out.push(Text::new("erased_clause", To::Any, erased_clause(n)));
    }
    for back in [Back::Version(398), Back::Earlier] {
        out.push(Text::new("Back::sentence", To::Any, back.sentence()));
    }
    out.push(Text::new(
        "memory_id_sentence",
        To::Any,
        memory_id_sentence(&memory),
    ));
    out.push(Text::new("HEAD_MARKER", To::Any, HEAD_MARKER));
    // The hold lines, as seated and with what came of the alert
    for (name, to, hold, text) in [
        ("FORK_LINE", To::Uploaded, Hold::Fork, FORK_LINE),
        (
            "HEAD_MISSING_LINE",
            To::Uploaded,
            Hold::HeadMissing,
            HEAD_MISSING_LINE,
        ),
        (
            "UNCHECKED_LINE",
            To::Uploaded,
            Hold::Unchecked,
            UNCHECKED_LINE,
        ),
        (
            "SEAL_FAILED_LINE",
            To::Uploaded,
            Hold::SealFailed,
            SEAL_FAILED_LINE,
        ),
        (
            "LOCAL_SEAL_FAILED_LINE",
            To::Never,
            Hold::SealFailed,
            LOCAL_SEAL_FAILED_LINE,
        ),
        (
            "KEYS_UNREAD_LINE",
            To::Any,
            Hold::KeysUnread,
            KEYS_UNREAD_LINE,
        ),
    ] {
        out.push(Text::new(name, to, text));
        for sent in [true, false] {
            let mut lines = vec![text.to_string()];
            say_told(&mut lines, hold, sent);
            out.push(Text::new(name, to, lines.remove(0)));
        }
    }
    for (versions, reasons) in [(1, 0), (3, 0), (0, 1), (0, 2), (1, 1), (3, 2)] {
        let u = Unopenable {
            versions,
            earliest: micros,
            missing: 1,
            damaged: 0,
            reasons,
        };
        for checked in [Checked::Full, Checked::Since(day)] {
            out.push(Text::new("Unopenable::line", To::Any, u.line(checked)));
            for sent in [true, false] {
                let mut lines = vec![u.line(checked)];
                say_told_after(&mut lines, UNOPENABLE_LINE, sent);
                out.push(Text::new("Unopenable::line", To::Any, lines.remove(0)));
            }
        }
    }
    for why in [
        NotJudged::Uploading,
        NotJudged::Unreachable,
        NotJudged::Stopped("Agora's proofs couldn't be fetched"),
        NotJudged::Stopped("an anchor's data couldn't be fetched from Agora"),
        NotJudged::Stopped("its own records couldn't be read"),
        NotJudged::Stopped("your sealed history couldn't be read to place Agora's proof"),
        NotJudged::Held,
        NotJudged::NoKey,
        NotJudged::Later,
    ] {
        for them in [true, false] {
            out.push(Text::new("NotJudged::said", To::Uploaded, why.said(them)));
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use agora_agentkit::reactor::{FsStorage, Storage};
    use agora_agentkit::state::codec::KeyframePolicy;
    use agora_agentkit::state::crypto::StateKey;
    use agora_agentkit::state::storage::plaintext_hash;
    use agora_agentkit::state::{GenesisClass, GenesisOrigin};

    use crate::sealed::api::fake::FakeApi;

    /// What a verdict says of the anchors: `report` as judged, and
    /// `newer`, in the log after it, not judged yet (named by its id, to be
    /// judged after this session's uploads)
    fn said(report: Option<&AnchorReport>, newer: Option<&GovernanceLogId>) -> AnchorsSaid {
        AnchorsSaid {
            record: Record::Read(report.cloned().map(Box::new)),
            unjudged: newer
                .filter(|n| report.is_none_or(|r| *n > &r.newest.anc_id))
                .map(|n| Unjudged {
                    named: vec![NamedAnchor {
                        id: n.clone(),
                        day: AnchorDay::Unknown,
                    }],
                    count: 1,
                    why: NotJudged::Uploading,
                }),
            began: None,
        }
    }

    /// A server that holds exactly these entries.
    fn server(chain: Vec<SignedStateEntry>) -> FakeApi {
        let api = FakeApi::new();
        *api.chain.lock().unwrap() = Ok(chain);
        api
    }

    pub fn state(n: usize) -> serde_json::Value {
        serde_json::json!({ "memory": format!("synthetic {n}") })
    }

    /// A synthetic enrolled agent: keys, a state, genesis and that state
    /// sealed, enrolled.
    /// An enrolled agent that uploads (marked `uploading`, as one that said
    /// yes and was enrolled is): genesis and one state, nothing uploaded.
    pub async fn enrolled(root: &Path) -> (AgentId, KeyStore, std::path::PathBuf) {
        let (id, keys, dir) = enrolled_local(root).await;
        crate::sealed::uploading::set(
            &dir,
            &keys,
            id,
            crate::sealed::uploading::UploadingBy::OptIn,
        )
        .unwrap();
        (id, keys, dir)
    }

    /// [`enrolled`], but never recorded in the roster: what an agent
    /// chained before the roster existed, or leftover from one, looks like.
    pub async fn enrolled_off_roster(root: &Path) -> (AgentId, KeyStore, std::path::PathBuf) {
        let (id, keys, dir) = chained_local(root).await;
        crate::sealed::uploading::set(
            &dir,
            &keys,
            id,
            crate::sealed::uploading::UploadingBy::OptIn,
        )
        .unwrap();
        (id, keys, dir)
    }

    /// An enrolled agent that doesn't upload: chained locally only, and
    /// recorded in the roster as enrolment records it (which begins the
    /// roster with the first agent chained).
    pub async fn enrolled_local(root: &Path) -> (AgentId, KeyStore, std::path::PathBuf) {
        let (id, keys, dir) = chained_local(root).await;
        let head = AgentSeal::new(&dir, id).head().await.unwrap().unwrap().head;
        crate::sealed::roster::record(root, id, head).await.unwrap();
        (id, keys, dir)
    }

    /// [`enrolled_local`], but never recorded in the roster.
    pub async fn chained_local(root: &Path) -> (AgentId, KeyStore, std::path::PathBuf) {
        let id = AgentId::new();
        let keys = KeyStore::new(root.join("secrets"));
        keys.ring()
            .insert(id, &agora_agentkit::crypto::generate_keypair().0)
            .unwrap();
        keys.write_state_key(
            id,
            &super::super::keys::StateKeyFile::new(&StateKey::generate(), 0, 0),
        )
        .unwrap();
        let mut fs = FsStorage::new(root.join("state"));
        fs.save_raw(id, state(1), None).await.unwrap();
        let dir = fs.agent_dir(id);
        let seal = AgentSeal::new(&dir, id);
        let k = keys.seal_keys(id).unwrap();
        let origin = GenesisOrigin {
            class: GenesisClass::None,
            incident: None,
            prior_copy_held: false,
            verified_at: None,
        };
        seal.genesis(&k, &origin, chrono::Utc::now()).await.unwrap();
        seal.append_state(
            &k,
            &KeyframePolicy::default(),
            StateEntryKind::Snapshot,
            &state(1),
            chrono::Utc::now(),
        )
        .await
        .unwrap();
        seal.enroll().await.unwrap();
        (id, keys, dir)
    }

    pub(crate) async fn local_hash(root: &Path, id: AgentId) -> Sha256Hex {
        let v = FsStorage::new(root.join("state"))
            .load_raw(id)
            .await
            .unwrap()
            .value;
        plaintext_hash(&v)
    }

    async fn sealed_chain(dir: &Path, id: AgentId) -> Vec<SignedStateEntry> {
        local_entries(&AgentSeal::new(dir, id)).await.unwrap()
    }

    /// A real verdict names the earlier version's memory id, found from
    /// its local copy, once the agent has a memory-id key; before, it
    /// doesn't.
    #[tokio::test]
    async fn the_verdict_points_at_diff_from_the_earlier_memory() {
        use crate::sealed::props::{History as Built, Mode, build, version};
        let b = build(&Built {
            saves: 2,
            upload: 0,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
            new_generation: false,
        })
        .await;
        // One more save, with a longer memory
        let mut longer = version(9);
        longer["memory"]["content"] = "a longer memory than any before it\n".into();
        crate::sealed::props::save(b.root.path(), b.id, longer).await;
        let current = FsStorage::new(b.state_dir())
            .load_raw(b.id)
            .await
            .unwrap()
            .value;
        let verdict = async || {
            let out = check(
                &b.dir,
                b.id,
                &plaintext_hash(&current),
                Sizes::of(&current),
                &b.keys,
                &b.api,
            )
            .await;
            let Outcome::Run { seat, .. } = out else {
                panic!("{out:?}")
            };
            seat.into_iter()
                .find(|l| l.starts_with("Your sealed state"))
                .unwrap()
        };
        let without = verdict().await;
        assert!(!without.contains("`diff`"), "{without}");
        let keys = b.keys.memory_id_keys_or_create(b.id, &b.dir).unwrap();
        let with = verdict().await;
        let pointer = (1..=4)
            .map(|n| {
                diff_pointer(&agora_agentkit::reactor::seed::MemoryId::of(
                    &keys.current,
                    b.id,
                    agora_agentkit::reactor::seed::memory::memory_text(&version(n)),
                ))
            })
            .find(|p| with.contains(p.as_str()))
            .unwrap_or_else(|| panic!("{with}"));
        assert_eq!(
            with.replacen(&pointer, "", 1),
            without,
            "nothing else changes"
        );
    }

    /// The `memory` tool's files (the key's fingerprint, the search
    /// index, the enrolment sentence told) change nothing the start check
    /// sees: the same outcome, verdict and all.
    #[tokio::test]
    async fn the_memory_tools_files_change_nothing_the_check_sees() {
        let root = crate::sealed::TestDir::new("check-memory-files");
        let (id, keys, dir) = enrolled(&root).await;
        let server = server(Vec::new());
        let run = async || {
            check(
                &dir,
                id,
                &local_hash(&root, id).await,
                Sizes::default(),
                &keys,
                &server,
            )
            .await
        };
        run().await;
        let before = run().await;
        keys.memory_id_keys_or_create(id, &dir).unwrap();
        super::super::history_index::write(&dir, b"{}").unwrap();
        crate::sealed::memory_tool::mark_memory_ids_told(&dir)
            .await
            .unwrap();
        assert!(
            dir.join(super::super::keys::MEMORY_ID_FINGERPRINT_FILE)
                .exists()
        );
        assert_eq!(run().await, before);
        assert!(crate::sealed::is_enrolled(&dir));
    }

    #[tokio::test]
    async fn an_intact_state_runs_with_the_verdict_line() {
        let root = crate::sealed::TestDir::new("check-intact");
        let (id, keys, dir) = enrolled(&root).await;
        let server = server(Vec::new());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Run {
            seat, notice, hold, ..
        } = out
        else {
            panic!("{out:?}")
        };
        assert_eq!(
            (notice, hold),
            (false, None),
            "pending upload is no problem"
        );
        assert_eq!(seat.len(), 1);
        assert!(
            seat[0].starts_with("Your sealed state: intact. It has 1 version since "),
            "{}",
            seat[0]
        );
        assert!(
            seat[0].contains(VERIFIER)
                && seat[0].contains("(the id of this version; each saved version has its own)")
                && !seat[0].contains("history tools")
        );
        // The session links its memory id after the head, and only there
        let memory = agora_agentkit::reactor::seed::MemoryId::from([7; 32]);
        let mut linked = seat.clone();
        link_memory_id(&mut linked, &memory);
        let head_at = seat[0].find("This session starts from head ").unwrap();
        let short = &seat[0][head_at + 30..head_at + 42];
        assert_eq!(
            linked[0],
            seat[0].replace(
                &format!("head {short} {HEAD_MARKER}"),
                &format!(
                    "head {short} {HEAD_MARKER} Its memory is {memory}, the id in your Memory \
                     heading."
                )
            )
        );
        assert!(
            linked[0].contains("each saved version has its own). Its memory is mem-0707070707,")
        );
        let mut held = vec![UNCHECKED_LINE.to_string()];
        link_memory_id(&mut held, &memory);
        assert_eq!(held, [UNCHECKED_LINE], "no head, no link");

        // Agora has all of it: the same
        *server.chain.lock().unwrap() = Ok(sealed_chain(&dir, id).await);
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Run {
            seat, hold: None, ..
        } = out
        else {
            panic!("{out:?}")
        };
        assert!(
            seat[0]
                .starts_with("Your sealed state: intact, and in step with your backup on Agora."),
            "{seat:?}"
        );
        // Agora unreachable: said so
        *server.chain.lock().unwrap() = Err("unreachable".into());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Run { seat, .. } = out else {
            panic!("{out:?}")
        };
        assert!(
            seat[0].starts_with(
                "Your sealed state: intact on your operator's machine; your backup on Agora couldn't be checked this session."
            ),
            "{seat:?}"
        );
    }

    /// What the anchor check judged is read from sealed/inclusion.json at
    /// the check. A failure is told once, then only while it is the newest.
    /// With the log given, every anchor in it not judged is named, with
    /// why: here the agent's versions wait to upload (its genesis is in
    /// the outbox), so nothing is judged at the start (beta round 12: with
    /// nothing judged the verdict said nothing of any anchor)
    #[tokio::test]
    async fn the_verdict_says_what_the_anchor_check_found() {
        use crate::sealed::anchors::VerifiedAnchors;
        use crate::sealed::inclusion::{Checked, Finding, InclusionFile};
        let root = crate::sealed::TestDir::new("check-anchor");
        let (id, keys, dir) = enrolled(&root).await;
        let server = server(Vec::new());
        let logged_at = chrono::DateTime::parse_from_rfc3339("2026-11-06T00:05:00Z")
            .unwrap()
            .to_utc();
        let log = |ns: &[u32]| {
            VerifiedAnchors::new(ns.iter().map(|n| {
                (
                    format!("ANC-2026-{n:04}").parse().unwrap(),
                    Sha256Hex::from([*n as u8; 32]),
                    logged_at,
                )
            }))
        };
        let verdict_with = async |verified: Option<&VerifiedAnchors>| {
            let start = verified.map(|verified| StartAnchors {
                verified,
                alerted: true,
            });
            let out = check_with(
                &dir,
                id,
                &local_hash(&root, id).await,
                Sizes::default(),
                &keys,
                &server,
                start.as_ref(),
            )
            .await;
            let Outcome::Run { seat, judged, .. } = out else {
                panic!("{out:?}")
            };
            // Versions wait to upload: no pass at the start
            assert_eq!(judged, None);
            seat[0].clone()
        };
        let verdict = async || verdict_with(None).await;
        // No log, nothing judged: nothing to say
        assert!(!verdict().await.contains("ANC-"));
        // Nothing judged, the log's newest named, with why and when
        let waiting = " your runner checks anchors only once every version of \
                       yours has reached Agora, and some are still waiting to \
                       upload. Your runner checks it after this session's \
                       uploads, and a later session's verdict says what it \
                       found. This session starts from head ";
        let never = verdict_with(Some(&log(&[4]))).await;
        assert!(
            never.contains(&format!(
                ". ANC-2026-0004, logged 2026-11-06 (UTC) and the newest in the \
                 governance log, hasn't been checked for you yet:{waiting}"
            )),
            "{never}"
        );
        // Its day, once Agora serves its data and it hashes to the log's
        let data = serde_json::json!({
            "date": "2026-11-05",
            "root": "ab".repeat(32),
            "agents": 3,
        });
        let attested = agora_agentkit::govlog::data_hash(&data);
        server
            .anchor_data
            .lock()
            .unwrap()
            .insert("ANC-2026-0004".parse().unwrap(), data);
        let dated = VerifiedAnchors::new([("ANC-2026-0004".parse().unwrap(), attested, logged_at)]);
        let named = verdict_with(Some(&dated)).await;
        assert!(
            named.contains(
                ". ANC-2026-0004, the anchor for 2026-11-05 and the newest in the \
                 governance log, hasn't been checked for you yet:"
            ),
            "{named}"
        );
        // Several: the earlier ones listed
        let three = verdict_with(Some(&log(&[2, 3, 4]))).await;
        assert!(
            three.contains(
                ". ANC-2026-0004, logged 2026-11-06 (UTC) and the newest in the \
                 governance log, and 2 earlier ones (ANC-2026-0002 and ANC-2026-0003) \
                 haven't been checked for you yet: your runner checks anchors only \
                 once every version of yours has reached Agora, and some are still \
                 waiting to upload. Your runner checks them after this session's"
            ),
            "{three}"
        );
        // Many: from the oldest on
        let many = verdict_with(Some(&log(&[1, 2, 3, 4, 5, 6]))).await;
        assert!(
            many.contains(
                ". ANC-2026-0006, logged 2026-11-06 (UTC) and the newest in the \
                 governance log, and 5 earlier ones, from ANC-2026-0001 on, \
                 haven't been checked"
            ),
            "{many}"
        );
        let head = AgentSeal::new(&dir, id).head().await.unwrap().unwrap().head;
        let checked = |n: u32, finding: Finding| Checked {
            anc_id: format!("ANC-2026-{n:04}").parse().unwrap(),
            date: chrono::NaiveDate::from_ymd_opt(2026, 11, n),
            finding,
            at: chrono::Utc::now(),
            told: false,
            alerted: true,
            marks: Vec::new(),
        };
        let file = InclusionFile {
            through: Some("ANC-2026-0003".parse().unwrap()),
            checked: vec![
                checked(2, Finding::DidNotCheck),
                checked(
                    3,
                    Finding::Holds {
                        held: head,
                        in_flight: false,
                    },
                ),
            ],
        };
        file.save(&dir).unwrap();
        let check_told = async || {
            let out = check_with(
                &dir,
                id,
                &local_hash(&root, id).await,
                Sizes::default(),
                &keys,
                &server,
                None,
            )
            .await;
            let Outcome::Run { seat, told, .. } = out else {
                panic!("{out:?}")
            };
            (seat[0].clone(), told)
        };
        let (line, told) = check_told().await;
        assert!(
            line.contains(
                ". ANC-2026-0003, the anchor for 2026-11-03, holds the version it should: the \
                 latest that Agora had confirmed receiving from you by the end of that day \
                 (UTC). Your runner checked this against the governance log and its own record \
                 of your uploads. Agora's proof that ANC-2026-0002, the anchor for 2026-11-02, \
                 includes you doesn't check against the governance log, so your runner couldn't \
                 confirm it. Your runner has alerted your operator. This session starts from \
                 head "
            ),
            "{line}"
        );
        // The check marks nothing: a session that never runs uses nothing
        // up, and the next start says it again
        assert_eq!(check_told().await.0, line);
        assert_eq!(told.len(), 2);
        // Once the session that showed it saves: the newest only
        crate::sealed::inclusion::mark_told(&dir, id, &told)
            .await
            .unwrap();
        let again = verdict().await;
        assert!(!again.contains("ANC-2026-0002"), "{again}");
        assert!(
            again.contains("ANC-2026-0003, the anchor for 2026-11-03, holds"),
            "{again}"
        );
        // The log's newest is the newest judged: the same line
        assert_eq!(verdict_with(Some(&log(&[2, 3]))).await, again);
        // A newer one in the verified log: named, with why and when
        let lagging = verdict_with(Some(&log(&[2, 3, 4]))).await;
        assert!(
            lagging.contains(&format!(
                "record of your uploads. ANC-2026-0004, logged 2026-11-06 (UTC) and the \
                 newest in the governance log, hasn't been checked for you yet:{waiting}"
            )),
            "{lagging}"
        );
        // An unreadable record is said, never silence
        std::fs::write(dir.join("sealed/inclusion.json"), b"{not json").unwrap();
        let lost = verdict_with(Some(&log(&[2, 3, 4]))).await;
        assert!(
            lost.contains(
                ". Your runner couldn't read its record of what it found for each \
                 anchor, so this verdict can't say what it found for ANC-2026-0004, \
                 logged 2026-11-06 (UTC), the newest in the governance log: your \
                 runner checks anchors only once"
            ),
            "{lost}"
        );
        // Earlier anchors that couldn't be checked: said once, grouped by
        // why, the day the record began named (beta round 13)
        use crate::sealed::inclusion::Unchecked;
        InclusionFile {
            through: Some("ANC-2026-0004".parse().unwrap()),
            checked: vec![
                checked(
                    1,
                    Finding::Unchecked {
                        why: Unchecked::BeforeProofs,
                    },
                ),
                checked(
                    2,
                    Finding::Unchecked {
                        why: Unchecked::NoTimes,
                    },
                ),
                checked(
                    3,
                    Finding::HoldsUnchecked {
                        held: head,
                        why: Unchecked::NoTimes,
                    },
                ),
                checked(
                    4,
                    Finding::HoldsUnchecked {
                        held: head,
                        why: Unchecked::NoTimes,
                    },
                ),
            ],
        }
        .save(&dir)
        .unwrap();
        std::fs::write(
            dir.join("sealed/receipts.json"),
            br#"{"versions": [], "began": "2026-11-06T03:48:00Z"}"#,
        )
        .unwrap();
        let (first, told) = check_told().await;
        assert!(
            first.contains(
                ". Your runner couldn't check ANC-2026-0002 to ANC-2026-0004 (the newest, for \
                 2026-11-04): it has no record of when Agora confirmed your uploads before \
                 2026-11-06, when it began keeping one. Of these, ANC-2026-0003 and \
                 ANC-2026-0004 each hold a version of yours whose proof matches the root in the \
                 governance log; Agora serves no proof that ANC-2026-0002 includes you, and your \
                 runner can't tell whether it should. Your runner couldn't check ANC-2026-0001: \
                 it was written before Agora began storing proofs. This session starts from \
                 head "
            ),
            "{first}"
        );
        assert_eq!(told.len(), 4);
        crate::sealed::inclusion::mark_told(&dir, id, &told)
            .await
            .unwrap();
        let later = check_told().await.0;
        // Said once: the earlier ones are gone, the newest said alone
        assert!(!later.contains("ANC-2026-0001"), "{later}");
        assert!(!later.contains("ANC-2026-0002"), "{later}");
        assert!(
            later.contains("ANC-2026-0004, the anchor for 2026-11-04, holds"),
            "{later}"
        );
        // Waiting uploads: no proof asked for at the start
        assert!(
            server.calls.lock().unwrap().iter().all(|c| c != "proofs"),
            "{:?}",
            server.calls.lock().unwrap()
        );
    }

    #[tokio::test]
    async fn a_wiped_state_is_refused_and_never_sealed() {
        let root = crate::sealed::TestDir::new("check-wipe");
        let (id, keys, dir) = enrolled(&root).await;
        let mut fs = FsStorage::new(root.join("state"));
        fs.save_raw(id, serde_json::json!({ "memory": "" }), None)
            .await
            .unwrap();
        let server = server(Vec::new());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Refuse { reason, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(reason, Refusal::Mismatch);
        refuse(&dir, id, "tarn", reason, "test", &Alerter::off()).await;
        assert!(AgentSeal::new(&dir, id).is_refused().await.unwrap());
        assert_eq!(
            Notice::load(&dir).unwrap().unwrap().reason,
            Refusal::Mismatch
        );
        // Still refused on the next start, whatever the state
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        assert!(matches!(out, Outcome::Refuse { .. }), "{out:?}");
    }

    #[tokio::test]
    async fn a_missing_head_file_is_refused() {
        let root = crate::sealed::TestDir::new("check-nohead");
        let (id, keys, dir) = enrolled(&root).await;
        let sealed = dir.join("sealed");
        std::fs::rename(sealed.join("head.json"), sealed.join("head.json.moved")).unwrap();
        let server = server(Vec::new());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Refuse {
                    reason: Refusal::HeadMissing,
                    ..
                }
            ),
            "{out:?}"
        );
    }

    /// Entries held here signed by a key this runner never held: changed
    /// here (another runner's, or corrupted), so refused and marked, for
    /// `sealed-accept` or `sealed-restore` to resolve. (A key it did hold,
    /// its rotation record lost, is an untrusted key: `props`.)
    #[tokio::test]
    async fn a_chain_signed_by_an_untrusted_key_is_refused() {
        let root = crate::sealed::TestDir::new("check-key");
        let (id, _, dir) = enrolled(&root).await;
        // Another runner's keys: the chain's signer isn't trusted
        let other = KeyStore::new(root.join("other-secrets"));
        other
            .ring()
            .insert(id, &agora_agentkit::crypto::generate_keypair().0)
            .unwrap();
        let server = server(Vec::new());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &other,
            &server,
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Refuse {
                    reason: Refusal::ChainBroken,
                    ..
                }
            ),
            "{out:?}"
        );
    }

    #[tokio::test]
    async fn a_server_that_moved_on_is_a_held_fork_and_a_missing_head_is_held() {
        let root = crate::sealed::TestDir::new("check-fork");
        let (id, keys, dir) = enrolled(&root).await;
        let mine = sealed_chain(&dir, id).await;
        // Agora holds a sibling of our last version
        let signing = keys.signing(id).unwrap();
        let mut sibling = mine[1].entry.clone();
        sibling.state_at += 1;
        let server_chain = vec![mine[0].clone(), sibling.sign(&signing)];
        let server = server(server_chain);
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Run { seat, hold, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(hold, Some(Hold::Fork));
        assert_eq!(seat.last().unwrap(), FORK_LINE);

        // Everything uploaded, nothing waiting, and Agora has lost our
        // last version: the head is missing there
        let seal = AgentSeal::new(&dir, id);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        *server.chain.lock().unwrap() = Ok(vec![mine[0].clone()]);
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
        )
        .await;
        let Outcome::Run { seat, hold, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(hold, Some(Hold::HeadMissing));
        assert_eq!(seat.last().unwrap(), HEAD_MISSING_LINE);
    }

    #[tokio::test]
    async fn a_failed_seal_runs_held() {
        let root = crate::sealed::TestDir::new("check-sealfail");
        let (id, keys, dir) = enrolled(&root).await;
        let mut fs = FsStorage::new(root.join("state"));
        fs.save_raw(id, state(2), None).await.unwrap();
        let local = local_hash(&root, id).await;
        AgentSeal::new(&dir, id)
            .record_seal_failed(local, agora_agentkit::state::storage::SealFailureKind::Io)
            .await
            .unwrap();
        let server = server(Vec::new());
        let out = check(&dir, id, &local, Sizes::default(), &keys, &server).await;
        let Outcome::Run { seat, hold, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(hold, Some(Hold::SealFailed));
        assert_eq!(seat, vec![SEAL_FAILED_LINE.to_string()]);
    }

    /// A memory wiped by a session and sealed by its save: the next start
    /// is intact, but tells of the drop. Sizes from the sidecar, or by
    /// opening the earlier version when there is none.
    #[tokio::test]
    async fn a_memory_drop_is_told_but_not_refused() {
        use agora_agentkit::state::storage::Mirrored;
        let root = crate::sealed::TestDir::new("check-drop");
        let (id, keys, dir) = enrolled(&root).await;
        let full =
            serde_json::json!({ "memory": { "content": "x".repeat(1000) }, "soul": {"n": 1} });
        let wiped = serde_json::json!({ "memory": { "content": "" }, "soul": {"n": 1} });
        let enrolment = std::sync::Arc::new(crate::sealed::SealedEnrolment::new(
            root.join("state"),
            root.join("secrets"),
        ));
        let mut store = Mirrored::new(FsStorage::new(root.join("state")), (), enrolment);
        let base = store.load_raw(id).await.unwrap().base;
        let base = store
            .save_raw(id, full.clone(), base.as_ref())
            .await
            .unwrap();
        let server = server(Vec::new());
        let out = check(
            &dir,
            id,
            &plaintext_hash(&full),
            Sizes::of(&full),
            &keys,
            &server,
        )
        .await;
        assert!(
            matches!(&out, Outcome::Run { drops, .. } if drops.is_empty()),
            "{out:?}"
        );
        store
            .save_raw(id, wiped.clone(), base.as_ref())
            .await
            .unwrap();

        for sidecar in [true, false] {
            if !sidecar {
                std::fs::rename(
                    dir.join("sealed/sizes.json"),
                    dir.join("sealed/sizes.moved"),
                )
                .unwrap();
            }
            let out = check(
                &dir,
                id,
                &plaintext_hash(&wiped),
                Sizes::of(&wiped),
                &keys,
                &server,
            )
            .await;
            let Outcome::Run {
                seat, drops, hold, ..
            } = out
            else {
                panic!("{out:?}")
            };
            assert_eq!(hold, None);
            assert_eq!(drops, vec![("memory", 100)], "sidecar {sidecar}");
            assert!(
                seat.last().unwrap().starts_with(
                    "Your memory is now 100% smaller than in your sealed version saved on "
                ),
                "{seat:?}"
            );
        }
    }

    /// A shrink is said to be the agent's own rewrite only when the head
    /// is its end-of-session save and the compared version the one just
    /// before it; with a session's sizes unrecorded in between, it isn't
    /// (beta round 6; an operator's accept is in `accept`'s tests)
    #[tokio::test]
    async fn a_shrink_is_the_agents_own_only_against_the_version_just_before() {
        use agora_agentkit::state::storage::Mirrored;
        let root = crate::sealed::TestDir::new("check-own-shrink");
        let (id, keys, dir) = enrolled(&root).await;
        let mem = |n: usize| serde_json::json!({ "memory": { "content": "x".repeat(n) } });
        let enrolment = std::sync::Arc::new(crate::sealed::SealedEnrolment::new(
            root.join("state"),
            root.join("secrets"),
        ));
        let mut store = Mirrored::new(FsStorage::new(root.join("state")), (), enrolment);
        let server = server(Vec::new());
        let verdict = async |state: &serde_json::Value| {
            let out = check(
                &dir,
                id,
                &plaintext_hash(state),
                Sizes::of(state),
                &keys,
                &server,
            )
            .await;
            let Outcome::Run { seat, notice, .. } = out else {
                panic!("{out:?}")
            };
            assert!(!notice);
            seat.into_iter()
                .find(|l| l.starts_with("Your sealed state: "))
                .expect("a verdict")
        };
        let mut base = store.load_raw(id).await.unwrap().base;
        for (n, own) in [(1000, None), (900, Some(true))] {
            base = store.save_raw(id, mem(n), base.as_ref()).await.unwrap();
            let line = verdict(&mem(n)).await;
            match own {
                None => {}
                Some(_) => assert!(
                    line.contains("your memory is 900 characters (\u{2212}100, as you rewrote it at the end of your last session")
                        && line.contains(" This version is the one you saved at the end of your last session, on ")
                        && line.contains("; the changes are counted from the version before it, head "),
                    "{line}"
                ),
            }
        }
        // A version sealed with no check after it (its session's sizes not
        // recorded): the compared one is two back, and the change may span
        // sessions
        base = store.save_raw(id, mem(800), base.as_ref()).await.unwrap();
        store.save_raw(id, mem(700), base.as_ref()).await.unwrap();
        let line = verdict(&mem(700)).await;
        assert!(
            line.contains("your memory is 700 characters (\u{2212}200) and your soul")
                && line
                    .contains(" The changes are counted from your earlier sealed version, head ")
                && !line.contains("rewrote"),
            "{line}"
        );
        assert!(!line.contains("rewrote"), "{line}");
    }

    /// A `sealed/` that can't be read is local evidence, not transient:
    /// the agent doesn't run unchecked. Refused for that (not a loss by
    /// itself), uploading or not.
    #[tokio::test]
    async fn an_unreadable_seal_is_refused_not_run() {
        let root = crate::sealed::TestDir::new("check-unreadable");
        for local in [false, true] {
            let (id, keys, dir) = if local {
                enrolled_local(&root).await
            } else {
                enrolled(&root).await
            };
            std::fs::write(dir.join("sealed/head.json"), b"{ not json").unwrap();
            let out = check(
                &dir,
                id,
                &local_hash(&root, id).await,
                Sizes::default(),
                &keys,
                &crate::sealed::api::fake::guarded(&root),
            )
            .await;
            assert!(
                matches!(
                    out,
                    Outcome::Refuse {
                        reason: Refusal::SealUnreadable,
                        ..
                    }
                ),
                "{out:?}"
            );
            assert!(!Refusal::SealUnreadable.loss_shaped());
        }
    }

    /// A rotation the server lists and the runner never made is counted,
    /// never trusted.
    #[tokio::test]
    async fn an_unknown_server_rotation_is_counted() {
        let root = crate::sealed::TestDir::new("check-rotations");
        let (id, keys, _) = enrolled(&root).await;
        let api = server(Vec::new());
        assert_eq!(unknown_rotations(&keys, &api, id).await, Some(0));
        let (other, _) = agora_agentkit::crypto::generate_keypair();
        let planted = agora_agentkit::state::KeyRotation::agent_signed(
            id,
            0,
            &keys.signing(id).unwrap(),
            &other,
            None,
            chrono::Utc::now(),
        );
        api.rotations.lock().unwrap().push(planted.clone());
        assert_eq!(unknown_rotations(&keys, &api, id).await, Some(1));
        keys.record_rotation(id, &planted).unwrap();
        assert_eq!(unknown_rotations(&keys, &api, id).await, Some(0));
    }

    /// Unreadable key records are local evidence that can't be read:
    /// refused, not run. A chain that runs through an unreachable Agora
    /// is transient: run held.
    #[tokio::test]
    async fn transient_failures_run_held_and_unreadable_keys_are_refused() {
        let root = crate::sealed::TestDir::new("check-transient");
        let (id, keys, dir) = enrolled(&root).await;
        std::fs::write(keys.agent_dir(id).join("rotations.json"), b"{ not json").unwrap();
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server(Vec::new()),
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Refuse {
                    reason: Refusal::SealUnreadable,
                    ..
                }
            ),
            "{out:?}"
        );

        // A main line through Agora's entries, Agora unreachable
        std::fs::rename(
            keys.agent_dir(id).join("rotations.json"),
            keys.agent_dir(id).join("rotations.broken"),
        )
        .unwrap();
        let seal = AgentSeal::new(&dir, id);
        let mine = local_entries(&seal).await.unwrap();
        let mut sibling = mine[1].entry.clone();
        sibling.state_at += 1;
        let api = server(vec![
            mine[0].clone(),
            sibling.sign(&keys.signing(id).unwrap()),
        ]);
        crate::sealed::accept::rebase(&root.join("state"), &keys, &api, id, "a test")
            .await
            .unwrap();
        *api.chain.lock().unwrap() = Err("unreachable".into());
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &api,
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Run {
                    hold: Some(Hold::Unchecked),
                    ..
                }
            ),
            "{out:?}"
        );
        assert!(!seal.is_refused().await.unwrap());
    }

    /// The main line runs through Agora's entries (after a rebase) and
    /// Agora's copy doesn't verify, the local state intact: a server
    /// fault, no marker written. Agora serving a good copy again runs.
    #[tokio::test]
    async fn agoras_broken_copy_is_a_server_fault_and_marks_nothing() {
        let root = crate::sealed::TestDir::new("check-server-broken");
        let (id, keys, dir) = enrolled(&root).await;
        let seal = AgentSeal::new(&dir, id);
        let mine = local_entries(&seal).await.unwrap();
        let signing = keys.signing(id).unwrap();
        let mut sibling = mine[1].entry.clone();
        sibling.state_at += 1;
        let signed_sibling = sibling.clone().sign(&signing);
        let good = vec![mine[0].clone(), signed_sibling.clone()];
        let api = server(good.clone());
        crate::sealed::accept::rebase(&root.join("state"), &keys, &api, id, "a test")
            .await
            .unwrap();
        let run = async |api: &FakeApi| {
            check(
                &dir,
                id,
                &local_hash(&root, id).await,
                Sizes::default(),
                &keys,
                api,
            )
            .await
        };
        assert!(matches!(run(&api).await, Outcome::Run { hold: None, .. }));
        let fault = |out: &Outcome| matches!(out, Outcome::ServerFault { .. });
        // The rebased-onto entry signed by another key
        let (forger, _) = agora_agentkit::crypto::generate_keypair();
        *api.chain.lock().unwrap() = Ok(vec![mine[0].clone(), sibling.clone().sign(&forger)]);
        assert!(fault(&run(&api).await));
        // Agora lost it, though its chain reaches that seq
        let mut other = sibling.clone();
        other.state_at += 1;
        *api.chain.lock().unwrap() = Ok(vec![mine[0].clone(), other.sign(&signing)]);
        assert!(fault(&run(&api).await));
        // Agora's copy of an entry held here differs from ours
        let mut differs = mine[0].clone();
        differs.signature = signed_sibling.signature;
        *api.chain.lock().unwrap() = Ok(vec![differs, signed_sibling]);
        assert!(fault(&run(&api).await));
        assert!(!seal.is_refused().await.unwrap(), "nothing marked");
        assert!(
            Notice::load(&dir).unwrap().is_some_and(|n| n.joined),
            "only the rebase's"
        );
        // Agora serves a good copy again: runs
        *api.chain.lock().unwrap() = Ok(good);
        assert!(matches!(run(&api).await, Outcome::Run { hold: None, .. }));
    }

    /// A purely local loss (the waiting head deleted from the outbox
    /// before Agora had it) is local evidence: refused, as before
    /// (second review of #337).
    #[tokio::test]
    async fn a_local_outbox_deletion_refuses() {
        let root = crate::sealed::TestDir::new("check-outbox-deleted");
        let (id, keys, dir) = enrolled(&root).await;
        let seal = AgentSeal::new(&dir, id);
        let items = seal.outbox().await.unwrap();
        // Genesis uploaded; the snapshot (the head) waits
        seal.mark_sent(&items[0]).await.unwrap();
        let sent = local_entries(&seal).await.unwrap();
        let api = server(vec![sent[0].clone()]);
        for e in std::fs::read_dir(dir.join("sealed/outbox")).unwrap() {
            std::fs::remove_file(e.unwrap().path()).unwrap();
        }
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &api,
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Refuse {
                    reason: Refusal::ChainBroken,
                    ..
                }
            ),
            "{out:?}"
        );
    }

    /// The verdict: said, counted from the earliest snapshot, a pre-loss
    /// copy apart, the sizes.
    #[test]
    fn the_verdict_line_counts_snapshots_and_names_a_prior_copy_apart() {
        let key = agora_agentkit::crypto::generate_keypair().0;
        let id = AgentId::new();
        let at = |d: &str| {
            chrono::DateTime::parse_from_rfc3339(&format!("{d}T12:00:00Z"))
                .unwrap()
                .timestamp_micros()
        };
        let entry = |seq: u64, kind, state_at| {
            agora_agentkit::state::StateEntry {
                agora_state_entry: agora_agentkit::state::chain::STATE_ENTRY_VERSION,
                agent_id: id,
                seq,
                created_at: at("2026-11-02") + seq as i64,
                state_at,
                kind,
                prev_hash: None,
                merged_from: vec![],
                blob: None,
                target: None,
                key_gen: 0,
            }
            .sign(&key)
        };
        let line = vec![
            entry(0, StateEntryKind::Genesis, at("2026-07-24")),
            entry(1, StateEntryKind::ArchivedPrior, at("2026-05-03")),
            entry(2, StateEntryKind::Snapshot, at("2026-07-25")),
            entry(3, StateEntryKind::Snapshot, at("2026-11-01")),
        ];
        let head = HeadRef {
            entry_hash: line[3].entry_hash(),
            seq: 3,
        };
        let text = verdict_line(
            &line,
            &head,
            Sizes {
                memory_chars: 12_345,
                soul_chars: 2_100,
            },
            None,
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert!(
            verdict_line(
                &line,
                &head,
                Sizes::default(),
                None,
                Server::InStep,
                &said(None, None),
                false,
                None,
            )
            .starts_with("Your sealed state: intact, and in step with your backup on Agora. It has 2 versions")
        );
        assert!(
            verdict_line(
                &line,
                &head,
                Sizes::default(),
                None,
                Server::Unchecked,
                &said(None, None),
                false,
                None,
            )
            .starts_with(
                "Your sealed state: intact on your operator's machine; your backup on Agora couldn't be checked this session. It \
                 has 2"
            )
        );
        // No `chain_began.json` (a chain begun before it existed, as the
        // enrolments of 2026-11-02 were): dated by the genesis's sealing,
        // after the versions it sealed from copies (beta round of
        // 2026-12-08: harness and memory weren't told)
        assert!(
            text.starts_with(
                "Your sealed state: intact. It has 2 versions since 2026-07-25, plus a copy of \
                 your state from before a loss, dated 2026-05-03. Your sealed history began on \
                 2026-11-02: the versions dated before then were sealed together that day, from \
                 copies your runner had kept, so it can't show any change made to them before \
                 then. This session starts from head "
            ),
            "{text}"
        );
        // Beta round 2 of 2026-11-12 (social, newcomer): with the day the
        // chain began on record, the versions dated before it are said to
        // have been sealed together then, as the `memory` tool's log says;
        // nothing when none is dated before it, or none is on record
        let began = |day: &str| {
            verdict_line(
                &line,
                &head,
                Sizes::default(),
                None,
                Server::Other,
                &said(None, None),
                false,
                Some(day.parse().unwrap()),
            )
        };
        assert!(
            began("2026-10-13").starts_with(
                "Your sealed state: intact. It has 2 versions since 2026-07-25, plus a copy of \
                 your state from before a loss, dated 2026-05-03. Your sealed history began on \
                 2026-10-13: the versions dated before then were sealed together that day, from \
                 copies your runner had kept, so it can't show any change made to them before \
                 then. This session starts from head "
            ),
            "{}",
            began("2026-10-13")
        );
        for day in ["2026-07-25", "2026-07-01"] {
            assert!(!began(day).contains("began on"), "{}", began(day));
        }
        assert!(
            text.contains(
                "(the id of this version; each saved version has its own). In this version, \
                 your memory is 12,345 characters and your soul 2,100. Checked by"
            ),
            "{text}"
        );
        // Beside a previous version: every change shown, a shrink included
        let now = Sizes {
            memory_chars: 13_539,
            soul_chars: 3_440,
        };
        let before = Sizes {
            memory_chars: 14_743,
            soul_chars: 3_440,
        };
        let text = verdict_line(
            &line,
            &head,
            now,
            Some(Previous {
                sizes: before,
                dated: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
                head: Some(line[2].entry_hash()),
                own_last_session: true,
                memory: None,
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        // Named by its head prefix as well as its date: two versions can
        // share a date (beta round 11)
        let mut previous_short = line[2].entry_hash().to_hex();
        previous_short.truncate(12);
        // The head's own date, beside the earlier one's (beta round of
        // 2026-12-08: the earlier one's date alone read as the last
        // session's)
        let head_day = day(LineSummary::of(&line).last.unwrap()).unwrap();
        assert!(
            text.contains(&format!(
                "In this version, your memory is 13,539 characters (\u{2212}1,204, as you rewrote \
                 it at the end of your last session) and your soul 3,440 (unchanged). This \
                 version is the one you saved at the end of your last session, on {head_day}; \
                 the changes are counted from the version before it, head {previous_short}, \
                 saved 2026-10-31. Checked by"
            )),
            "{text}"
        );
        // A growth needs no such word, nor does an unchanged memory
        let grown = verdict_line(
            &line,
            &head,
            before,
            Some(Previous {
                sizes: now,
                dated: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
                head: None,
                own_last_session: true,
                memory: None,
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert!(
            grown.contains(&format!(
                "14,743 characters (+1,204) and your soul 3,440 (unchanged). This version is \
                 the one you saved at the end of your last session, on {head_day}; the changes \
                 are counted from the version before it, saved 2026-10-31."
            )),
            "{grown}"
        );
        assert!(!grown.contains("rewrote"), "{grown}");
        let same = verdict_line(
            &line,
            &head,
            now,
            Some(Previous {
                sizes: now,
                dated: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
                head: None,
                own_last_session: true,
                memory: None,
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert!(same.contains("13,539 characters (unchanged) and"), "{same}");
        assert!(!same.contains("rewrote"), "{same}");
        // With the earlier version's memory id known, a changed memory
        // points at the tool's `diff` from it; the rest is as without
        let memory = agora_agentkit::reactor::seed::MemoryId::from([7; 32]);
        let pointed = verdict_line(
            &line,
            &head,
            now,
            Some(Previous {
                sizes: before,
                dated: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
                head: Some(line[2].entry_hash()),
                own_last_session: true,
                memory: Some(memory),
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert_eq!(
            pointed,
            text.replace(
                "as you rewrote it at the end of your last session)",
                "as you rewrote it at the end of your last session; the `memory` tool's `diff` \
                 from mem-0707070707 shows what changed)"
            )
        );
        // Unchanged: no pointer, the id or not
        let same_known = verdict_line(
            &line,
            &head,
            now,
            Some(Previous {
                sizes: now,
                dated: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
                head: None,
                own_last_session: true,
                memory: Some(memory),
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert_eq!(same_known, same);
        // A shrink the runner can't attribute (an operator's act, or a
        // version in between) is told without saying whose
        let unknown = verdict_line(
            &line,
            &head,
            now,
            Some(Previous {
                sizes: before,
                dated: None,
                head: None,
                own_last_session: false,
                memory: None,
            }),
            Server::Other,
            &said(None, None),
            false,
            None,
        );
        assert!(
            unknown.contains(
                "13,539 characters (\u{2212}1,204) and your soul 3,440 (unchanged). The changes \
                 are counted from your earlier sealed version. Checked by"
            ),
            "{unknown}"
        );
        // The newest anchor the runner judged, as judged
        use crate::sealed::inclusion::{Checked, Finding, Unchecked};
        let report = |finding: Finding| AnchorReport {
            newest: Checked {
                anc_id: "ANC-2026-0004".parse().unwrap(),
                date: chrono::NaiveDate::from_ymd_opt(2026, 11, 2),
                finding,
                at: chrono::Utc::now(),
                told: false,
                alerted: true,
                marks: Vec::new(),
            },
            earlier: Vec::new(),
            more: 0,
            unchecked: Vec::new(),
            ids: Vec::new(),
        };
        let at = |i: usize| HeadRef {
            entry_hash: line[i].entry_hash(),
            seq: line[i].entry.seq,
        };
        let holds = report(Finding::Holds {
            held: head,
            in_flight: false,
        });
        let anchored = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(Some(&holds), None),
            true,
            None,
        );
        assert!(
            anchored.starts_with(
                "Your sealed state: intact, and in step with your backup on Agora. It has 2 versions since \
                 2026-07-25, plus a copy of your state from before a loss, dated 2026-05-03. \
                 Your sealed history began on 2026-11-02: the versions dated before then were \
                 sealed together that day, from copies your runner had kept, so it can't show \
                 any change made to them before then. \
                 ANC-2026-0004, the anchor for 2026-11-02, holds the version it should: the \
                 latest that Agora had confirmed receiving from you by the end of that day \
                 (UTC). Your runner checked this against the governance log and its own record \
                 of your uploads. This session starts from head "
            ),
            "{anchored}"
        );
        // The log's newest anchor is the one judged: nothing more
        let current: GovernanceLogId = "ANC-2026-0004".parse().unwrap();
        assert_eq!(
            verdict_line(
                &line,
                &head,
                now,
                None,
                Server::InStep,
                &said(Some(&holds), Some(&current)),
                true,
                None,
            ),
            anchored
        );
        // A newer one in the log, not judged yet: named, with when the
        // runner checks it (beta round 9)
        let newer: GovernanceLogId = "ANC-2026-0005".parse().unwrap();
        let lagging = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(Some(&holds), Some(&newer)),
            true,
            None,
        );
        assert!(
            lagging.contains(
                "own record of your uploads. ANC-2026-0005, the newest in the governance log, \
                 hasn't been checked for you yet: your runner checks anchors only once every \
                 version of yours has reached Agora, and some are still waiting to upload. Your \
                 runner checks it after this session's uploads, and a later session's verdict \
                 says what it found. This session starts from head "
            ),
            "{lagging}"
        );
        // Nothing judged yet: the newest named all the same (beta round 12:
        // the verdict was silent), and no "newer than that anchor"
        let none = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(None, Some(&newer)),
            true,
            None,
        );
        assert!(
            none.contains(
                "dated 2026-05-03. Your sealed history began on 2026-11-02: the versions dated \
                 before then were sealed together that day, from copies your runner had kept, \
                 so it can't show any change made to them before then. ANC-2026-0005, the \
                 newest in the governance log, hasn't been checked for you yet: "
            ),
            "{none}"
        );
        assert!(!none.contains("newer than that anchor"), "{none}");
        // Each reason, in its words
        for (why, words) in [
            (
                NotJudged::Unreachable,
                "your runner couldn't get your history from Agora at the start of this \
                 session. Your runner checks it after this session's uploads, and a later \
                 session's verdict says what it found.",
            ),
            (
                NotJudged::Later,
                "your runner hasn't come to it yet. Your runner checks it after this \
                 session's uploads, and a later session's verdict says what it found.",
            ),
            (
                NotJudged::Held,
                "your runner doesn't check anchors while your uploads to Agora are held, as \
                 they are this session. It checks it once they go ahead again.",
            ),
            (
                NotJudged::NoKey,
                "your runner doesn't have the key that it asks Agora for your proofs with, and can't check it until it does.",
            ),
            (
                NotJudged::stopped(&crate::sealed::anchors::ProofError::Fetch("x".into())),
                "your runner's check at the start of this session stopped, as Agora's proofs \
                 couldn't be fetched. It tries again after this session's uploads, and a later \
                 session's verdict says what it found.",
            ),
            (
                NotJudged::stopped(&crate::sealed::anchors::ProofError::Line("x".into())),
                "stopped, as your sealed history couldn't be read to place Agora's proof.",
            ),
            (
                NotJudged::stopped(&crate::sealed::anchors::ProofError::Local("x".into())),
                "stopped, as its own records couldn't be read.",
            ),
            (
                NotJudged::stopped(&crate::sealed::anchors::ProofError::AnchorData {
                    anc_id: newer.clone(),
                    error: "x".into(),
                }),
                "stopped, as an anchor's data couldn't be fetched from Agora.",
            ),
        ] {
            let mut s = said(Some(&holds), Some(&newer));
            s.unjudged.as_mut().unwrap().why = why;
            let text = verdict_line(&line, &head, now, None, Server::InStep, &s, true, None);
            assert!(text.contains(words), "{text}");
        }
        // The session starts from a version newer than the one the anchor
        // holds, with no newer anchor in the log: the usual case, said with
        // its date (beta round 10), and never that one will hold this
        // version (beta round 11)
        let not_yet = " The version this session starts from, dated 2026-11-01, is newer than \
                       the one ANC-2026-0004 holds. Each daily anchor should hold the latest version Agora had \
                       received from you by the end of that day (UTC); your runner checks each \
                       new anchor after it is written, and a later session's verdict says what \
                       it found. This session starts from head ";
        for held in [
            Finding::Holds {
                held: at(2),
                in_flight: true,
            },
            Finding::HoldsUnchecked {
                held: at(2),
                why: Unchecked::NoTimes,
            },
        ] {
            for logged in [Some(&current), None] {
                let text = verdict_line(
                    &line,
                    &head,
                    now,
                    None,
                    Server::InStep,
                    &said(Some(&report(held.clone())), logged),
                    true,
                    None,
                );
                assert!(text.contains(not_yet), "{text}");
            }
        }
        // After a failure, the failure's own words, not the usual case's
        for failed in [
            Finding::Older {
                held: at(2),
                expected: head,
            },
            Finding::Missing { expected: head },
        ] {
            let text = verdict_line(
                &line,
                &head,
                now,
                None,
                Server::InStep,
                &said(Some(&report(failed)), None),
                true,
                None,
            );
            assert!(!text.contains("newer than that anchor"), "{text}");
            assert!(
                text.contains("Your runner has alerted your operator."),
                "{text}"
            );
        }
        // Unchecked says so, never that it passed
        let text = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(
                Some(&report(Finding::Unchecked {
                    why: Unchecked::NoTimes,
                })),
                None,
            ),
            true,
            None,
        );
        assert!(
            text.contains("Your runner couldn't check ANC-2026-0004"),
            "{text}"
        );
        // A newer anchor in the log: that one named, not "newer than that
        // anchor"
        let older = report(Finding::Holds {
            held: at(2),
            in_flight: false,
        });
        let text = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(Some(&older), Some(&newer)),
            true,
            None,
        );
        assert!(
            text.contains("ANC-2026-0005, the newest in the governance log, hasn't been checked"),
            "{text}"
        );
        assert!(!text.contains("newer than that anchor"), "{text}");
        // A runner that won't do the anchor work (held, or not sealing)
        // promises no check
        let text = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(Some(&older), None),
            false,
            None,
        );
        assert!(!text.contains("newer than that anchor"), "{text}");
        assert!(!text.contains("each daily anchor"), "{text}");
        // The head is the anchored version: nothing more
        assert!(!anchored.contains("newer than that anchor"), "{anchored}");
        // Earlier failures not yet told follow the newest, then a count
        let mut many = holds.clone();
        many.earlier = vec![Checked {
            anc_id: "ANC-2026-0002".parse().unwrap(),
            date: chrono::NaiveDate::from_ymd_opt(2026, 10, 31),
            finding: Finding::Missing { expected: at(1) },
            at: chrono::Utc::now(),
            told: false,
            alerted: true,
            marks: Vec::new(),
        }];
        many.more = 2;
        let text = verdict_line(
            &line,
            &head,
            now,
            None,
            Server::InStep,
            &said(Some(&many), None),
            true,
            None,
        );
        assert!(
            text.contains(
                "own record of your uploads. ANC-2026-0002, the anchor for 2026-10-31, should \
                 include your version (head "
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "Your runner has alerted your operator. Your runner found 2 more problems with \
                 earlier anchors."
            ),
            "{text}"
        );
    }

    /// Every sentence an agent that doesn't upload can be told, verbatim,
    /// for the beta round to tune knowing what it changes.
    #[test]
    fn the_local_sentences_are_pinned() {
        assert_eq!(
            LOCAL_VERDICT,
            "intact, checked against your sealed history, which your runner keeps on your operator's machine."
        );
        assert_eq!(
            Kept::Only.sentence(),
            " Your runner does not back it up on Agora, and its files show no version of it ever backed up \
             there."
        );
        // F3: a forgotten agent put back (no marker, versions in `sent/`)
        // is never told nothing of it is on Agora
        assert_eq!(
            Kept::Unmarked.sentence(),
            " Your runner does not back it up on Agora. Its files show versions of it uploaded to Agora \
             before; it has not asked Agora whether they are still there."
        );
        assert_eq!(
            Kept::Unknown.sentence(),
            " Your runner does not back it up on Agora."
        );
        assert_eq!(LOCAL_CHECKED_BY, "Checked by your runner with");
        assert_eq!(
            LOCAL_LIMITS,
            "A history kept on the same machine as your state catches a state changed or lost by \
             accident; it proves nothing against your operator, who holds that machine and your \
             keys."
        );
        assert_eq!(
            LOCAL_SEAL_FAILED_LINE,
            "Your last save was written on your operator's machine but could not be sealed, so your sealed history does not include it yet. This session starts from that save."
        );
        let day = chrono::NaiveDate::from_ymd_opt(2026, 11, 5).unwrap();
        assert_eq!(
            Kept::Since(Some(OnAgora::Upto {
                versions: 4,
                newest: day
            }))
            .sentence(),
            " Your backup on Agora holds 4 versions, the newest dated 2026-11-05; those saved since backing up stopped stay on your operator's machine."
        );
        assert_eq!(
            Kept::Since(Some(OnAgora::Nothing)).sentence(),
            " Your backup on Agora holds no version; those saved since backing up stopped stay on your operator's machine."
        );
        assert_eq!(
            Kept::Since(None).sentence(),
            " Your backup on Agora couldn't be read this session; the versions saved since backing up stopped stay on your operator's machine."
        );
        assert_eq!(
            Kept::InDoubt.sentence(),
            " Your runner couldn't tell whether your sealed history is being backed up on Agora, \
             so it uploads nothing until your operator has looked."
        );
        assert_eq!(
            LOCAL_CHECKED_SINCE,
            ": that your state matches the last sealed version, and the links and signatures \
             of the versions saved since its last full check of every version, on"
        );
        let three = Unopenable {
            versions: 3,
            earliest: 1_762_300_800_000_000,
            missing: 2,
            damaged: 1,
            reasons: 0,
        };
        assert_eq!(
            three.line(Checked::Full),
            "3 versions of your sealed history, the earliest dated 2025-11-05, can't be opened: their sealed files on your operator's machine are missing or damaged. Your state now is not affected."
        );
        // Number agrees (one version, "its"), and a tail check says when
        // the finding it repeats was made
        assert_eq!(
            Unopenable {
                versions: 1,
                earliest: 1_762_300_800_000_000,
                missing: 1,
                damaged: 0,
                reasons: 0,
            }
            .line(Checked::Since(day)),
            "As your runner found at its last full check, on 2026-11-05: 1 version of your \
             sealed history, dated 2025-11-05, can't be opened: its sealed files on your operator's machine are missing or damaged. Your state now is not affected."
        );
        // What came of the alert is said after it, by whoever sent it
        for sent in [true, false] {
            let mut lines = vec!["a verdict".to_string(), three.line(Checked::Full)];
            assert!(say_told_after(&mut lines, UNOPENABLE_LINE, sent));
            assert_eq!(
                lines[1],
                format!(
                    "{} {}",
                    three.line(Checked::Full),
                    crate::alerts::told(sent)
                )
            );
        }
        assert_eq!(
            Refusal::SealUnreadable.plain(),
            "your sealed history on your operator's machine couldn't be read"
        );
        for line in [
            LOCAL_VERDICT,
            LOCAL_LIMITS,
            LOCAL_SEAL_FAILED_LINE,
            LOCAL_CHECKED_SINCE,
            UNOPENABLE_LINE,
        ] {
            assert_banned_absent(line);
        }
    }

    /// What a never-uploader's text must not say: the one banned list
    /// and its kind's ([`crate::sealed::text`]): nothing of anchors, of
    /// being in step or held, or of anyone but the runner checking.
    fn assert_banned_absent(text: &str) {
        crate::sealed::text::assert_may_say(crate::sealed::text::To::Never, text);
    }

    /// The hold lines, verbatim; none says the operator was told, and
    /// what came of the alert is said after the line by whoever sent it
    /// (O2), `SEAL_FAILED_LINE`'s before what follows it on its line.
    #[test]
    fn the_hold_lines_are_pinned_and_say_told_only_as_sent() {
        assert_eq!(
            FORK_LINE,
            "Your backup on Agora has moved on from the version this session starts from: two \
             sessions saved from the same version, or your backup holds versions your runner \
             doesn't have. This session runs on your state on your operator's machine. Both lines \
             are kept: new versions stay on that machine, not backed up, until your operator \
             reconciles the two."
        );
        assert_eq!(
            HEAD_MISSING_LINE,
            "Your backup on Agora is missing versions that, by your runner's files, were uploaded \
             to it from your operator's machine. This session runs on your state on that machine, \
             which matches your last sealed version; new versions stay on that machine, not \
             backed up, until your operator has looked."
        );
        assert_eq!(
            UNCHECKED_LINE,
            "Your sealed history couldn't be checked at the start of this session: part of it \
             is in your backup on Agora, and your runner couldn't read it there. This session runs on your \
             state as it is."
        );
        assert_eq!(
            SEAL_FAILED_LINE,
            "Your last save was written on your operator's machine but could not be sealed, so your sealed history does not include it yet. This session starts from that save; new versions stay on that machine, not backed up, until your operator has looked."
        );
        for (hold, line) in [
            (Hold::Fork, FORK_LINE),
            (Hold::HeadMissing, HEAD_MISSING_LINE),
            (Hold::Unchecked, UNCHECKED_LINE),
            (Hold::SealFailed, SEAL_FAILED_LINE),
            (Hold::SealFailed, LOCAL_SEAL_FAILED_LINE),
            (Hold::KeysUnread, KEYS_UNREAD_LINE),
        ] {
            assert!(!line.contains("operator has been told"), "{line}");
            for sent in [true, false] {
                let mut lines = vec!["a verdict".to_string(), format!("{line} What follows.")];
                assert!(say_told(&mut lines, hold, sent), "{hold:?}");
                assert_eq!(
                    lines[1],
                    format!("{line} {} What follows.", crate::alerts::told(sent))
                );
                assert_eq!(lines[0], "a verdict");
            }
            // No line of the hold's: nothing is said
            let mut none = vec!["a verdict".to_string()];
            assert!(!say_told(&mut none, hold, true));
            assert_eq!(none, ["a verdict"]);
        }
        assert_eq!(
            crate::alerts::told(true),
            "Your runner has sent your operator an alert."
        );
        assert_eq!(
            crate::alerts::told(false),
            "Your runner logged this for your operator; no alert was sent this time."
        );
    }

    /// An agent that never uploaded: its whole start check asks Agora
    /// nothing (any call panics under the strict guard), and its verdict
    /// says the check was against the runner's own record, that nothing
    /// of it is on Agora, its sizes with their change, the file and
    /// commit, and what a local record can and can't show.
    #[tokio::test]
    async fn a_local_verdict_says_what_a_local_record_shows() {
        let root = crate::sealed::TestDir::new("check-local-verdict");
        let (id, keys, dir) = enrolled_local(&root).await;
        let api = crate::sealed::api::fake::guarded(&root);
        let longer = serde_json::json!({ "memory": { "content": "a longer synthetic memory" } });
        crate::sealed::props::save(&root, id, longer.clone()).await;
        let anchors = crate::sealed::anchors::VerifiedAnchors::new([(
            "ANC-2026-0003".parse().unwrap(),
            Sha256Hex::from([3; 32]),
            chrono::Utc::now(),
        )]);
        let start = StartAnchors {
            verified: &anchors,
            alerted: true,
        };
        let out = check_with(
            &dir,
            id,
            &plaintext_hash(&longer),
            Sizes::of(&longer),
            &keys,
            &api,
            Some(&start),
        )
        .await;
        let Outcome::Run {
            seat,
            hold: None,
            told,
            judged: None,
            ..
        } = out
        else {
            panic!("{out:?}")
        };
        assert!(told.is_empty());
        assert_eq!(seat.len(), 1, "{seat:?}");
        let v = &seat[0];
        assert!(
            v.starts_with(
                "Your sealed state: intact, checked against your sealed history, which your runner keeps on your operator's machine. Your runner does not back it up on Agora, \
                 and its files show no version of it ever backed up there. It has 2 versions \
                 since "
            ),
            "{v}"
        );
        assert!(
            v.contains(" characters (+")
                && v.contains(" the changes are counted from the version before it, head "),
            "sizes with their change: {v}"
        );
        assert!(
            v.ends_with(&format!(
                "Checked by your runner with {VERIFIER}: links, signatures, and that your state \
                 matches the last sealed version. {LOCAL_LIMITS}"
            )),
            "{v}"
        );
        assert_banned_absent(v);
        assert_eq!(v.matches(LOCAL_LIMITS).count(), 1, "said once");
        assert!(
            api.calls.lock().unwrap().is_empty(),
            "nothing asked of Agora"
        );

        // A failed seal: its own line, nothing of uploads or anchors
        let mut seat_failed = vec![LOCAL_SEAL_FAILED_LINE.to_string()];
        link_memory_id(
            &mut seat_failed,
            &agora_agentkit::reactor::seed::MemoryId::from([7; 32]),
        );
        assert_eq!(seat_failed, [LOCAL_SEAL_FAILED_LINE]);
    }

    /// A missing link in a chain kept only here (no gap in the numbering,
    /// no entry changed at its seq) is local evidence: refused, decided
    /// here, with no server call.
    #[tokio::test]
    async fn a_missing_link_of_a_local_chain_is_refused_here() {
        let root = crate::sealed::TestDir::new("check-local-link");
        let (id, keys, dir) = enrolled_local(&root).await;
        crate::sealed::props::save(&root, id, state(2)).await;
        crate::sealed::props::save(&root, id, state(3)).await;
        let api = crate::sealed::api::fake::guarded(&root);
        // The middle snapshot's entry moved to another seq: its link is
        // held nowhere, and nothing is numbered missing
        let outbox = dir.join("sealed/outbox");
        let mut files: Vec<_> = std::fs::read_dir(&outbox)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        let middle = &files[files.len() - 2];
        let mut item: serde_json::Value =
            serde_json::from_slice(&std::fs::read(middle).unwrap()).unwrap();
        item["entry"]["entry"]["seq"] = 999.into();
        std::fs::write(middle, serde_json::to_vec(&item).unwrap()).unwrap();
        let out = check(
            &dir,
            id,
            &plaintext_hash(&state(3)),
            Sizes::of(&state(3)),
            &keys,
            &api,
        )
        .await;
        assert!(
            matches!(
                out,
                Outcome::Refuse {
                    reason: Refusal::ChainBroken,
                    ..
                }
            ),
            "{out:?}"
        );
        assert!(api.calls.lock().unwrap().is_empty());
    }

    /// An agent with no uploading marker whose `sealed/sent` holds
    /// versions is told what its runner's files show, not that none was
    /// ever uploaded.
    #[tokio::test]
    async fn an_unmarked_agent_with_uploaded_versions_is_not_told_none_were() {
        // F3: no uploading marker, but `sealed/sent` holds versions (a
        // forgotten agent put back, its markers set aside). Decided by
        // evidence, with no call to Agora
        let root = crate::sealed::TestDir::new("check-unmarked-sent");
        let (id, keys, dir) = enrolled_local(&root).await;
        let seal = AgentSeal::new(&dir, id);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        assert_eq!(Upload::of(&dir, &keys, id), Upload::Never);
        let api = crate::sealed::api::fake::guarded(&root);
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Default::default(),
            &keys,
            &api,
        )
        .await;
        let Outcome::Run { seat, .. } = out else {
            panic!("{out:?}")
        };
        assert!(
            seat[0].contains(
                "Your runner does not back it up on Agora. Its files show versions of it uploaded to \
                 Agora before; it has not asked Agora whether they are still there."
            ) && !seat[0].contains("no version of it ever uploaded"),
            "{seat:?}"
        );
        assert!(api.calls.lock().unwrap().is_empty(), "nothing asked");
    }

    /// An agent that uploaded and was stopped: Agora's copy may be read,
    /// and the verdict says what it holds and that the versions since stay
    /// here; no anchor is judged or named.
    #[tokio::test]
    async fn a_stopped_agents_verdict_says_what_agora_holds() {
        let root = crate::sealed::TestDir::new("check-stopped-verdict");
        let (id, keys, dir) = enrolled(&root).await;
        let seal = AgentSeal::new(&dir, id);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        let api = crate::sealed::api::fake::guarded(&root);
        *api.chain.lock().unwrap() = Ok(sealed_chain(&dir, id).await);
        crate::sealed::stop::stop(&root.join("state"), &keys, id, "It asked")
            .await
            .unwrap();
        crate::sealed::props::save(&root, id, state(2)).await;
        assert_eq!(Upload::of(&dir, &keys, id), Upload::Before);
        let out = check(
            &dir,
            id,
            &plaintext_hash(&state(2)),
            Sizes::of(&state(2)),
            &keys,
            &api,
        )
        .await;
        let Outcome::Run {
            seat, hold: None, ..
        } = out
        else {
            panic!("{out:?}")
        };
        let today = chrono::Utc::now().format("%Y-%m-%d");
        assert!(
            seat[0].starts_with(&format!(
                "Your sealed state: intact, checked against your sealed history, which your runner keeps on your operator's machine. Your backup on Agora holds 1 version, \
                 the newest dated {today}; those saved since backing up stopped stay on your operator's machine. It has 2 versions since "
            )),
            "{seat:?}"
        );
        assert!(!seat[0].contains("anchor") && !seat[0].contains("in step"));
        assert_eq!(
            *api.calls.lock().unwrap(),
            ["chain"],
            "a read, nothing sent"
        );
    }

    /// A stopped agent never takes the tail path: what its verdict says
    /// of Agora's copy counts its whole line (review of B2, 4).
    #[tokio::test]
    async fn a_stopped_agent_is_checked_in_full_whatever_its_vouch() {
        let root = crate::sealed::TestDir::new("check-stopped-full");
        let (id, keys, dir) = enrolled(&root).await;
        let seal = AgentSeal::new(&dir, id);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        let api = crate::sealed::api::fake::guarded(&root);
        *api.chain.lock().unwrap() = Ok(sealed_chain(&dir, id).await);
        crate::sealed::stop::stop(&root.join("state"), &keys, id, "It asked")
            .await
            .unwrap();
        for n in 2..=4 {
            crate::sealed::props::save(&root, id, state(n)).await;
        }
        let entries = sealed_chain(&dir, id).await;
        let head = seal.head().await.unwrap().unwrap();
        let fresh = Vouch {
            head: head.head,
            next_ord: head.next_ord,
            at: chrono::Utc::now(),
            keyframe: None,
            summary: LineSummary::of(&entries),
            unopenable: None,
        };
        let (out, found) = check_vouched(
            &dir,
            id,
            &plaintext_hash(&state(4)),
            Sizes::of(&state(4)),
            &keys,
            &api,
            None,
            Some(&fresh),
        )
        .await;
        let Outcome::Run { seat, .. } = out else {
            panic!("{out:?}")
        };
        assert!(
            seat[0].contains(" Your backup on Agora holds 1 version, "),
            "{seat:?}"
        );
        assert!(seat[0].contains(": links, signatures, and that your state matches"));
        assert!(
            found.vouch.is_none(),
            "an agent that uploaded keeps no vouch"
        );
    }

    /// An agent whose uploading marker is in doubt is told so, and Agora
    /// is asked nothing; a refusal marker whose notice is gone and whose
    /// text names nothing reads as the loss-shaped side.
    #[tokio::test]
    async fn a_marker_in_doubt_is_said_and_an_unknown_refusal_fails_closed() {
        let root = crate::sealed::TestDir::new("check-in-doubt");
        let (id, keys, dir) = enrolled(&root).await;
        std::fs::remove_file(keys.agent_dir(id).join(crate::sealed::uploading::DURABLE)).unwrap();
        assert_eq!(Upload::of(&dir, &keys, id), Upload::InDoubt);
        let api = crate::sealed::api::fake::guarded(&root);
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &api,
        )
        .await;
        let Outcome::Run {
            seat, hold: None, ..
        } = out
        else {
            panic!("{out:?}")
        };
        assert!(seat[0].contains(LOCAL_IN_DOUBT), "{seat:?}");
        assert!(!seat[0].contains("backing up stopped"));
        assert!(api.calls.lock().unwrap().is_empty());
        std::fs::write(dir.join("sealed/refused"), b"???").unwrap();
        let out = check(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &api,
        )
        .await;
        assert!(
            matches!(out, Outcome::Refuse { reason, .. } if reason.loss_shaped()),
            "{out:?}"
        );
    }

    /// The full check finds versions whose blob is missing or damaged
    /// here: the agent runs and is told how many and since when; a tail
    /// start repeats what the full check found. An uploader's blobs of
    /// versions already sent aren't looked at.
    #[tokio::test]
    async fn a_missing_or_damaged_blob_is_told_not_refused() {
        let root = crate::sealed::TestDir::new("check-blobs");
        let (id, keys, dir) = enrolled_local(&root).await;
        for n in 2..=4 {
            crate::sealed::props::save(&root, id, state(n)).await;
        }
        let api = crate::sealed::api::fake::guarded(&root);
        let entries = sealed_chain(&dir, id).await;
        let blob = |n: usize| entries[n].entry.blob.as_ref().unwrap().sha256;
        let blobs = dir.join("sealed/blobs");
        std::fs::remove_file(blobs.join(blob(2).to_hex())).unwrap();
        std::fs::write(blobs.join(blob(3).to_hex()), b"damaged").unwrap();
        let run = async |v: Option<&Vouch>| {
            check_vouched(
                &dir,
                id,
                &plaintext_hash(&state(4)),
                Sizes::of(&state(4)),
                &keys,
                &api,
                None,
                v,
            )
            .await
        };
        let (out, found) = run(None).await;
        let Outcome::Run {
            seat, hold: None, ..
        } = out
        else {
            panic!("{out:?}")
        };
        let u = found.unopenable.expect("found");
        assert_eq!((u.missing, u.damaged), (1, 1));
        assert!(u.versions >= 2, "{u:?}");
        assert!(seat.contains(&u.line(Checked::Full)), "{seat:?}");
        let vouch = found.vouch.expect("vouched");
        let (out, again) = run(Some(&vouch)).await;
        let Outcome::Run { seat, .. } = out else {
            panic!("{out:?}")
        };
        assert_eq!(again.unopenable, Some(u));
        assert!(
            seat.contains(&u.line(Checked::Since(vouch.at.date_naive()))),
            "the tail start repeats it, and says when it was found: {seat:?}"
        );

        // An uploader: versions sent have no blob here, and that's no damage
        let (id, keys, dir) = enrolled(&root).await;
        let seal = AgentSeal::new(&dir, id);
        for item in seal.outbox().await.unwrap() {
            seal.mark_sent(&item).await.unwrap();
        }
        for f in std::fs::read_dir(dir.join("sealed/blobs")).unwrap() {
            std::fs::remove_file(f.unwrap().path()).unwrap();
        }
        let server = server(sealed_chain(&dir, id).await);
        let (_, found) = check_vouched(
            &dir,
            id,
            &local_hash(&root, id).await,
            Sizes::default(),
            &keys,
            &server,
            None,
            None,
        )
        .await;
        assert_eq!(found.unopenable, None);
    }

    /// The rule over a run's refusals (Steward, 2026-11-11).
    #[test]
    fn the_refusal_rule() {
        use Refusal as R;
        let local = |reason| Refused::Agent {
            reason,
            uploads: false,
        };
        let uploading = |reason| Refused::Agent {
            reason,
            uploads: true,
        };
        let table: &[(&[Refused], usize, bool, &str)] = &[
            (&[], 0, false, "nothing refused"),
            (
                &[local(R::Mismatch)],
                0,
                false,
                "one local mismatch: left out",
            ),
            (
                &[local(R::ChainBroken), local(R::Mismatch)],
                0,
                false,
                "two: left out",
            ),
            (
                &[local(R::Mismatch)],
                1,
                false,
                "one more still refused: two in all",
            ),
            (
                &[local(R::Mismatch)],
                2,
                true,
                "three in all, counting earlier runs",
            ),
            (&[], 3, true, "three still refused, none new"),
            (
                &[
                    local(R::Mismatch),
                    local(R::Mismatch),
                    local(R::ChainBroken),
                ],
                0,
                true,
                "three",
            ),
            (&[uploading(R::Mismatch)], 0, true, "an agent that uploads"),
            (&[local(R::StateMissing)], 0, true, "state missing"),
            (&[local(R::StateUnreadable)], 0, true, "state unreadable"),
            (&[local(R::StateIo)], 0, true, "I/O"),
            (&[local(R::StateTooNew)], 0, true, "too new"),
            (&[local(R::HeadMissing)], 0, true, "head missing"),
            (&[local(R::RolledBack)], 0, true, "rolled back"),
            (
                &[local(R::SealUnreadable)],
                0,
                false,
                "one unreadable seal: left out",
            ),
            (
                &[local(R::SealUnreadable), local(R::SealUnreadable)],
                1,
                true,
                "three unreadable, counting one from an earlier run",
            ),
            (
                &[local(R::SealUnreadable); 3],
                0,
                true,
                "three unreadable at once",
            ),
            (
                &[uploading(R::SealUnreadable)],
                0,
                true,
                "an uploader's unreadable seal",
            ),
            (&[Refused::ServerFault], 0, true, "a server fault"),
            (&[Refused::Fleet], 0, true, "the roster or the secrets tree"),
            (
                &[local(R::Mismatch), Refused::ServerFault],
                0,
                true,
                "a server fault beside a local refusal",
            ),
        ];
        for (refused, outstanding, stops, why) in table {
            assert_eq!(stops_run(refused, *outstanding), *stops, "{why}");
        }
        assert_eq!(REFUSED_AGENTS_STOP_RUN, 3);
    }

    /// The run's one alert for many shrinks, and for many unreadable
    /// seals: on the fleet-wide key (no agent), the first few named.
    #[test]
    fn shrinks_and_unopenable_versions_alert_once_a_run() {
        let drops: Vec<Dropped> = (0..1_667)
            .map(|n| (AgentId::new(), format!("a{n}"), vec![("memory", 60)]))
            .collect();
        let alert = drop_summary(&drops).unwrap();
        assert_eq!(alert.kind, AlertKind::SealedStateDrop);
        assert!(alert.agent_id.is_none(), "the fleet-wide key");
        assert_eq!(
            alert.details.iter().filter(|d| d.0 == "smaller").count(),
            SUMMARY_LIST
        );
        assert!(alert.summary.starts_with("1667 agent(s)"));
        assert!(drop_summary(&[]).is_none());
        assert_eq!(alert.count, Some(1_667), "a jump passes the rate limit");
        let u = Unopenable {
            versions: 2,
            earliest: 0,
            missing: 1,
            damaged: 0,
            reasons: 0,
        };
        let unopenable: Vec<_> = drops.iter().map(|d| (d.0, d.1.clone(), u)).collect();
        let alert = unopenable_summary(&unopenable).unwrap();
        assert_eq!(alert.kind, AlertKind::SealedStateBlobsMissing);
        assert!(alert.agent_id.is_none());
        assert!(unopenable_summary(&[]).is_none());
    }

    /// The tail check, given the roster's vouch, says what the full check
    /// says, and falls back to it when anything is off.
    #[tokio::test]
    async fn a_vouched_tail_check_says_what_the_full_check_says() {
        let root = crate::sealed::TestDir::new("check-tail");
        let (id, keys, dir) = enrolled_local(&root).await;
        for n in 2..=12 {
            crate::sealed::props::save(&root, id, state(n)).await;
        }
        let api = crate::sealed::api::fake::guarded(&root);
        let run = async |vouched: Option<&Vouch>, n: usize| {
            check_vouched(
                &dir,
                id,
                &plaintext_hash(&state(n)),
                Sizes::of(&state(n)),
                &keys,
                &api,
                None,
                vouched,
            )
            .await
        };
        // What a tail start says it checked, in place of the full one's
        let as_tail = |out: &Outcome, v: &Vouch| {
            let Outcome::Run { seat, .. } = out else {
                panic!("{out:?}")
            };
            seat[0].replace(
                &format!(
                    "{VERIFIER}: links, signatures, and that your state matches the last sealed \
                     version."
                ),
                &format!(
                    "{VERIFIER}{LOCAL_CHECKED_SINCE} {}.",
                    v.at.date_naive().format("%Y-%m-%d")
                ),
            )
        };
        let line = |out: &Outcome| {
            let Outcome::Run { seat, .. } = out else {
                panic!("{out:?}")
            };
            seat[0].clone()
        };
        let (full, vouch) = run(None, 12).await;
        let vouch = vouch.vouch.expect("vouched");
        assert_eq!(vouch.summary.snapshots, 12);
        let (tail, again) = run(Some(&vouch), 12).await;
        assert_ne!(line(&tail), line(&full), "it says what it checked");
        assert_eq!(line(&tail), as_tail(&full, &vouch));
        assert!(
            line(&tail).contains(
                "that your state matches the last sealed version, and the links and signatures \
                 of the versions saved since its last full check of every version, on "
            ),
            "{}",
            line(&tail)
        );
        assert!(again.vouch.is_none());
        // Saves after the vouch: the tail counts them on the vouch's summary
        for n in 13..=15 {
            crate::sealed::props::save(&root, id, state(n)).await;
        }
        let (full, _) = run(None, 15).await;
        let (tail, _) = run(Some(&vouch), 15).await;
        assert_eq!(line(&tail), as_tail(&full, &vouch));
        // A vouch whose head isn't on the line: the full check
        let mut wrong = vouch;
        wrong.head.entry_hash = Sha256Hex::from([9; 32]);
        assert_eq!(run(Some(&wrong), 15).await.0, full);
        // A stale vouch: the full check, which vouches again
        let mut stale = vouch;
        stale.at -= chrono::TimeDelta::days(15);
        assert!(run(Some(&stale), 15).await.1.vouch.is_some());
        assert!(api.calls.lock().unwrap().is_empty());
    }

    /// The start check's cost for one agent that doesn't upload, whose
    /// outbox is its whole chain: `versions` snapshots after the genesis.
    /// Synthetic state only. The median of five checks, in full and with
    /// the roster's vouch (`a_vouched_tail_check_says_what_the_full_check_says`
    /// compares their verdicts).
    async fn start_cost(versions: usize) -> (std::time::Duration, std::time::Duration) {
        let root = crate::sealed::TestDir::in_memory("check-cost");
        let (id, keys, dir) = enrolled_local(&root).await;
        let seal = AgentSeal::new(&dir, id);
        let k = keys.seal_keys(id).unwrap();
        let mut last = state(1);
        for n in 2..=versions {
            last = state(n);
            seal.append_state(
                &k,
                &KeyframePolicy::default(),
                StateEntryKind::Snapshot,
                &last,
                chrono::Utc::now(),
            )
            .await
            .unwrap();
        }
        let api = crate::sealed::api::fake::guarded(&root);
        let run = async |vouched: Option<&Vouch>| {
            let at = std::time::Instant::now();
            let (out, made) = check_vouched(
                &dir,
                id,
                &plaintext_hash(&last),
                Sizes::of(&last),
                &keys,
                &api,
                None,
                vouched,
            )
            .await;
            let t = at.elapsed();
            assert!(matches!(out, Outcome::Run { hold: None, .. }), "{out:?}");
            (t, made, out)
        };
        let median = |mut t: Vec<std::time::Duration>| {
            t.sort();
            t[t.len() / 2]
        };
        let mut full = Vec::new();
        let mut vouch = None;
        for _ in 0..5 {
            let (t, made, _) = run(None).await;
            full.push(t);
            vouch = made.vouch;
        }
        let vouch = vouch.expect("a full check vouches");
        let mut tail = Vec::new();
        for _ in 0..5 {
            let (t, made, _) = run(Some(&vouch)).await;
            assert!(made.vouch.is_none(), "a tail check vouches for nothing");
            tail.push(t);
        }
        (median(full), median(tail))
    }

    /// `cargo test -p agora-seed --release -- --ignored start_cost --nocapture`
    #[tokio::test]
    #[ignore = "a measurement, not a test"]
    async fn start_cost_of_a_local_chain() {
        for versions in [500, 5_000] {
            let (full, tail) = start_cost(versions).await;
            println!("start check, {versions} versions: full {full:?}, vouched {tail:?}");
        }
    }

    #[test]
    fn the_verifier_is_the_locked_agentkit() {
        let lock = include_str!("../../../../Cargo.lock");
        let version = lock
            .split("[[package]]")
            .find(|p| p.contains("name = \"agora-agentkit\""))
            .and_then(|p| p.lines().find_map(|l| l.strip_prefix("version = \"")))
            .and_then(|v| v.strip_suffix('"'))
            .unwrap();
        assert_eq!(
            VERIFIER,
            format!("git:agora-agentkit:v{version}:src/state/verify.rs")
        );
    }
}
