//! The runner's `memory` tool (agora `memory/project_sealed_history_tools.md`):
//! `log`, `show`, `diff` and `search` over every version of an agent's
//! memory this runner holds, named by memory ids and sealed heads.
//!
//! The pieces are agentkit's (`reactor::seed::memory`: the input, the ids,
//! the renderers and the search index); this is the wiring: the session's
//! memory-id key ([`session_keys`]), the versions the resolver finds
//! ([`super::history::resolve`]) mapped onto agentkit's [`MemoryVersion`],
//! ids and heads resolved against both namespaces, and the index file
//! ([`super::history_index`]).
//!
//! **Honest about what it can't show.** A sealed version that couldn't be
//! opened just now is a row of its own, unopened, never given a local
//! twin's content or an empty one; one off the main line or with no date
//! is labelled so (agentkit's labels). When the main line can't be
//! checked, only the runner's own copies are rows, and agentkit says why
//! there are no heads ([`SealCheck::Unchecked`]). A version its operator
//! erased is a row that says when, by whom and why (agentkit's `Tombstone`),
//! never one to ask for again later; its lines leave the search index, and a
//! copy of its state still here is not shown.
//!
//! **Read-only but for the index.** Nothing here writes agent state; the
//! one file it writes is the search index, at the first `search` and when
//! a later one finds versions it lacks. Content is never logged: events
//! carry the action, counts and sizes.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::{AgentId, GovernanceLogId};
use agora_agentkit::reactor::seed::memory::render;
use agora_agentkit::reactor::seed::memory::{
    Candidate, CurrentMemory, HistoryRef, IndexError, IndexState, MEMORY_TOOL_NAME, MemoryAction,
    MemoryId, MemoryIdKey, MemoryInput, MemoryVersion, Resolution, SealCheck, SearchIndex,
    UNCHECKED, VersionSource, VersionText, log_limit, newest_first, resolve, search_limit,
    short_head, show_budget,
};
use agora_agentkit::reactor::seed::{ContextGauge, SeedAgent};
use chrono::{DateTime, Utc};
use misanthropic::prompt::message::Content;
use misanthropic::tool::{self, MethodDef, Tool, Use};
use zeroize::Zeroizing;

use super::KeyStore;
use super::api::SealedApi;
use super::history::{
    HeadMatch, Held, History, HistoryCache, SetAsideBy, Source, Uploads, Version,
};
use super::keys::MemoryIdKeys;

/// What the runner needs of a session's agent for the `memory` tool: its
/// memory id, set from the key before `on_init`, and the gauge its results
/// are counted against. As [`crate::consent::agent::InnerSession`] is
/// for the contact request.
pub trait MemoryIds {
    /// Name the session's memory by its id under `key`, so its heading
    /// shows it. Before `on_init`.
    fn set_memory_id_key(&mut self, key: &MemoryIdKey);
    /// The id of the memory in the agent's context, after `on_init`.
    fn memory_id(&self) -> Option<MemoryId>;
    /// The session's context gauge.
    fn context_gauge(&self) -> ContextGauge;
}

impl MemoryIds for SeedAgent {
    fn set_memory_id_key(&mut self, key: &MemoryIdKey) {
        SeedAgent::set_memory_id_key(self, key)
    }
    fn memory_id(&self) -> Option<MemoryId> {
        SeedAgent::memory_id(self)
    }
    fn context_gauge(&self) -> ContextGauge {
        SeedAgent::context_gauge(self).clone()
    }
}

/// The agent's memory-id keys for a session, made once if it has none
/// ([`KeyStore::memory_id_keys_or_create`]), off the async runtime.
/// `Err` where a key would be minted over evidence of one: the session
/// runs without ids.
pub async fn session_keys(
    keys: &KeyStore,
    id: AgentId,
    agent_dir: &Path,
) -> std::io::Result<MemoryIdKeys> {
    let (keys, dir) = (keys.clone(), agent_dir.to_path_buf());
    tokio::task::spawn_blocking(move || keys.memory_id_keys_or_create(id, &dir))
        .await
        .map_err(std::io::Error::other)?
}

/// Told once, in the session that makes the agent's memory-id key (the
/// first after the `memory` tool ships), so a new tool reads as new.
pub const NEW_TOOL_LINE: &str = "New: the `memory` tool shows your memory's earlier versions; \
     `search` finds what you wrote, `diff` shows what changed.";

/// What the tool says when the session has no memory-id key.
pub const NO_KEY: &str = "Your memory ids couldn't be worked out this session, so this tool \
     can't name your memory's versions. Your runner logged this for your operator.";

/// What the tool says when the history couldn't be read at all.
pub const UNREADABLE: &str = "Your memory's history couldn't be read just now. Ask again later.";

/// `sealed/memory_ids_told.json`: the agent has been told, once, that
/// enrolment sealed its earlier versions and left its memory ids as they
/// were. Written when the session that told it saves, as anchor findings
/// are marked told. `sealed-forget` leaves it, as it leaves the rest of
/// `sealed/`.
pub const MEMORY_IDS_TOLD: &str = "memory_ids_told.json";

/// `<agent_dir>/sealed/memory_ids_told.json`.
pub fn memory_ids_told_path(agent_dir: &Path) -> PathBuf {
    agent_dir
        .join(agora_agentkit::state::storage::SEALED_DIR)
        .join(MEMORY_IDS_TOLD)
}

/// The sentence enrolment's first verdict adds, the earliest sealed
/// version's date in it, and, where the chain's record of its beginning
/// can be read ([`super::enroll::chain_began`]), the day it began: the
/// versions up to then were sealed by that enrolment, from the runner's
/// own copies (`sealed/enroll.rs`, `chain_all`), so the history attests
/// nothing about them before it. A chain begun before that record existed
/// is told no date.
pub fn enrollment_sentence(earliest: &str, began: Option<&str>) -> String {
    match began {
        Some(began) => format!(
            "Your earlier versions, back to {earliest}, were sealed together on {began}, from \
             copies your runner had kept, so each has a head now; your sealed history can't show \
             any change made to them before that date. Your memory ids haven't changed."
        ),
        None => format!(
            "Your earlier versions back to {earliest} are sealed, so each has a head too. Your \
             memory ids haven't changed."
        ),
    }
}

/// What `log` says once a session of a chain whose beginning is on record
/// ([`super::enroll::chain_began`]): that day, and that the versions up to
/// it were sealed then, from the runner's own copies. Its versions dated
/// before then are among those: each later one was saved after it, and a
/// version off the main line was sealed after the chain began, so one
/// dated before it was sealed by that enrolment too (set aside later). The
/// pre-loss copy is not a "version" here: [`prior_line`] says when it was
/// added. The start check's verdict says it in the same words
/// ([`super::check::verdict_line`]'s `began`).
pub fn chain_began_line(began: chrono::NaiveDate) -> String {
    let began = began.format(super::text::DATE);
    format!(
        "Your sealed history began on {began}: the versions dated before then were sealed \
         together that day, from copies your runner had kept, so it can't show any change made \
         to them before then."
    )
}

/// What `log` says once a session of the versions it lists off the main
/// line (agentkit labels them "sealed, off your main line" or "set aside
/// … when your line was rebased"): how many, what they are, and, after
/// [`uploads_line`], that its count leaves them out. Said only when there
/// are some.
pub fn side_line(n: usize, after_count: bool) -> Option<String> {
    let (s, them) = match n {
        0 => return None,
        1 => ("", "it"),
        _ => ("s", "them"),
    };
    let left_out = if after_count {
        format!(", and the count above leaves {them} out")
    } else {
        String::new()
    };
    // Said as what they are, once (beta round 2 of 2026-11-12: "a branch
    // it no longer follows" and "main line" were undefined): the tool's
    // labels name the line it continues from "your main line"
    Some(format!(
        "Your runner also holds {n} sealed version{s} on a line your sealed history no longer \
         continues from (for example, one of two lines that went separate ways from one \
         version); this tool labels {them} off your main line or set aside{left_out}."
    ))
}

/// Whether the agent is due the enrolment sentence: enrolled, its
/// memory-id key's fingerprint written before its `sealed/chained` marker
/// (it had memory ids before its versions were sealed; an agent enrolled
/// before it had a key has no ids to keep), and not told yet. Anything
/// unreadable is "not due": the sentence is never worth a guess.
fn enrollment_due(agent_dir: &Path) -> bool {
    let mtime = |p: PathBuf| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    let (Some(enrolled), Some(fingerprint)) = (
        mtime(sealed.join(agora_agentkit::state::storage::CHAINED)),
        mtime(agent_dir.join(super::keys::MEMORY_ID_FINGERPRINT_FILE)),
    ) else {
        return false;
    };
    fingerprint < enrolled && !std::fs::exists(memory_ids_told_path(agent_dir)).unwrap_or(true)
}

/// The enrolment sentence, if the agent is due it
/// ([`enrollment_due`]), dated by its earliest sealed snapshot, as the
/// verdict's "since" is.
pub async fn enrollment_note(agent_dir: &Path, id: AgentId) -> Option<String> {
    let dir = agent_dir.to_path_buf();
    if !tokio::task::spawn_blocking(move || enrollment_due(&dir))
        .await
        .unwrap_or(false)
    {
        return None;
    }
    let seal = agora_agentkit::state::storage::AgentSeal::new(agent_dir, id);
    let entries = match super::check::local_entries(&seal).await {
        Ok(entries) => entries,
        Err(e) => {
            tracing::warn!(
                agent_id = %id,
                error = %e,
                "sealed entries unreadable; the enrolment sentence waits"
            );
            return None;
        }
    };
    let earliest = entries
        .iter()
        .filter(|e| e.entry.kind == agora_agentkit::enums::StateEntryKind::Snapshot)
        .map(|e| e.entry.state_at)
        .min()
        .and_then(DateTime::<Utc>::from_timestamp_micros)?;
    let dir = agent_dir.to_path_buf();
    let began = tokio::task::spawn_blocking(move || super::enroll::chain_began(&dir))
        .await
        .ok()
        .flatten()
        .map(|b| b.at.format(super::text::DATE).to_string());
    Some(enrollment_sentence(
        &earliest.format(super::text::DATE).to_string(),
        began.as_deref(),
    ))
}

/// Mark the enrolment sentence told: once the session that showed it
/// saves. Atomic, 0600.
pub async fn mark_memory_ids_told(agent_dir: &Path) -> std::io::Result<()> {
    let path = memory_ids_told_path(agent_dir);
    let body = serde_json::to_vec_pretty(&serde_json::json!({ "told_at": Utc::now() }))?;
    tokio::task::spawn_blocking(move || super::write_private(&path, &body))
        .await
        .map_err(std::io::Error::other)?
}

/// `sealed/left_out_told.json`: how many of the copies its chain left out
/// ([`super::enroll::left_out`]) the agent has been told of, by `log`.
pub const LEFT_OUT_TOLD: &str = "left_out_told.json";

/// What `log` says, once, of the runner's local copies the chain couldn't
/// include.
pub fn left_out_line(n: usize) -> String {
    if n == 1 {
        "1 older file of your state on your operator's machine couldn't be read, and is not in \
         your sealed history."
            .to_string()
    } else {
        format!(
            "{n} older files of your state on your operator's machine couldn't be read, and are \
             not in your sealed history."
        )
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct LeftOutTold {
    told: usize,
}

/// The left-out line, with the count to mark told, if `log` hasn't said
/// this many yet. Anything unreadable says nothing: never worth a guess.
async fn left_out_note(agent_dir: &Path) -> Option<(String, usize)> {
    let dir = agent_dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        let n = super::enroll::left_out(&dir).ok()?.len();
        let told = match std::fs::read(
            dir.join(agora_agentkit::state::storage::SEALED_DIR)
                .join(LEFT_OUT_TOLD),
        ) {
            Ok(bytes) => serde_json::from_slice::<LeftOutTold>(&bytes).ok()?.told,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(_) => return None,
        };
        (n > told).then(|| (left_out_line(n), n))
    })
    .await
    .ok()
    .flatten()
}

/// Mark `n` left-out copies told. Atomic, 0600.
async fn mark_left_out_told(agent_dir: &Path, n: usize) -> std::io::Result<()> {
    let path = agent_dir
        .join(agora_agentkit::state::storage::SEALED_DIR)
        .join(LEFT_OUT_TOLD);
    let body = serde_json::to_vec_pretty(&LeftOutTold { told: n })?;
    tokio::task::spawn_blocking(move || super::write_private(&path, &body))
        .await
        .map_err(std::io::Error::other)?
}

/// What `log` says once a session of where the main line's sealed
/// versions are: uploaded to Agora (acknowledged, or read from Agora's
/// chain), or not. `None` with none to say.
///
/// It counts the versions of the history's own line; `log` lists those
/// off it too, and [`side_line`] says so, when there are some.
/// `uploading`: the agent uploads now ([`super::uploads`]), so what isn't
/// uploaded isn't uploaded *yet*.
pub fn uploads_line(u: Uploads, uploading: bool) -> Option<String> {
    let n = u.uploaded + u.local;
    let s = if n == 1 { "" } else { "s" };
    let yet = if uploading { " yet" } else { "" };
    Some(match (u.uploaded, u.local) {
        (0, 0) => return None,
        // As the verdict says it of an agent that doesn't upload: what
        // the runner's files show
        (0, _) if !uploading => format!(
            "Your runner does not back up your sealed history on Agora, and its files show none \
             of its {n} version{s} ever backed up there."
        ),
        (0, 1) => "The 1 version of your sealed history is not backed up on Agora yet.".to_string(),
        (0, _) => {
            format!("None of the {n} versions of your sealed history is backed up on Agora yet.")
        }
        (_, 0) => format!(
            "{} of your sealed history {} backed up on Agora.",
            if n == 1 {
                "The 1 version".to_string()
            } else {
                format!("All {n} versions")
            },
            if n == 1 { "is" } else { "are" },
        ),
        (up, local) => format!(
            "{up} of the {n} versions of your sealed history {} backed up on Agora; the other \
             {local} {} not backed up{yet}.",
            if up == 1 { "is" } else { "are" },
            if local == 1 { "is" } else { "are" },
        ),
    })
}

/// What `log` says once a session of the pre-loss copy: listed at the
/// date the copy stood, but sealed later, on `added`.
pub fn prior_line(added: chrono::NaiveDate) -> String {
    format!(
        "The copy of your memory from before the May 2026 loss is listed at the date the copy \
         stood; it was added to your sealed history on {added}."
    )
}

/// One answer: its text, and whether it is a refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub text: String,
    pub error: bool,
}

impl Answer {
    fn ok(text: String) -> Self {
        Self { text, error: false }
    }
    fn refused(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            error: true,
        }
    }
}

/// A session's reader of one agent's memory history.
pub struct MemoryReader {
    state_dir: PathBuf,
    keys: KeyStore,
    id: AgentId,
    ids: Option<MemoryIdKeys>,
    /// The memory in the agent's context and its id (the heading's).
    current: Option<(MemoryId, Zeroizing<String>)>,
    cache: HistoryCache,
    /// `log` said where the sealed versions are, this session.
    told_where: bool,
    /// The day the sealed history began, once read this session: fixed
    /// once the chain exists (`chain_began.json` is written once, at
    /// enrolment, and a genesis never moves), and a chain begun during
    /// the session would begin at its save, after every `log` of it.
    began: Option<Option<chrono::NaiveDate>>,
}

impl std::fmt::Debug for MemoryReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryReader")
            .field("id", &self.id)
            .field("keyed", &self.ids.is_some())
            .field("cache", &self.cache)
            .finish()
    }
}

impl MemoryReader {
    /// `ids`: the session's keys, `None` when they couldn't be had.
    /// `current`: the memory in context and its id, `None` with no key.
    pub fn new(
        state_dir: impl Into<PathBuf>,
        keys: KeyStore,
        id: AgentId,
        ids: Option<MemoryIdKeys>,
        current: Option<(MemoryId, &str)>,
    ) -> Self {
        Self {
            state_dir: state_dir.into(),
            keys,
            id,
            ids,
            current: current.map(|(m, c)| (m, Zeroizing::new(c.to_string()))),
            cache: HistoryCache::default(),
            told_where: false,
            began: None,
        }
    }

    /// The day the sealed history began ([`super::check::began_day`]),
    /// read once a session.
    async fn began(&mut self) -> Option<chrono::NaiveDate> {
        if let Some(began) = self.began {
            return began;
        }
        let began = super::check::began_day(&self.agent_dir(), self.id).await;
        self.began = Some(began);
        began
    }

    fn agent_dir(&self) -> PathBuf {
        self.state_dir.join(self.id.to_string())
    }

    /// Answer one request.
    pub async fn answer(&mut self, action: MemoryAction, api: &dyn SealedApi) -> Answer {
        let what = match &action {
            MemoryAction::Log { .. } => "log",
            MemoryAction::Show { .. } => "show",
            MemoryAction::Diff { .. } => "diff",
            MemoryAction::Search { .. } => "search",
        };
        let (Some(ids), Some((current_id, current))) = (&self.ids, &self.current) else {
            tracing::warn!(
                event_type = "memory_tool_no_key",
                agent_id = %self.id,
                action = what,
                "memory tool called without a memory-id key"
            );
            return Answer::refused(NO_KEY);
        };
        let (current_id, current) = (*current_id, current.clone());
        let history = match super::history::resolve(
            &self.state_dir,
            &self.keys,
            api,
            self.id,
            &mut self.cache,
        )
        .await
        {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!(
                    event_type = "memory_tool_unreadable",
                    agent_id = %self.id,
                    action = what,
                    error = %e,
                    "the memory history couldn't be resolved"
                );
                return Answer::refused(UNREADABLE);
            }
        };
        let (anchors, judged) = anchored(&self.agent_dir(), &history).await;
        let view = View::new(history, ids, self.id, &anchors);
        let current = view.current(current_id, &current);
        let text = match action {
            MemoryAction::Log { before, limit } => {
                // Read each call: an operator's stop or a consent answer
                // can change it while the session runs, from outside it
                let upload = super::upload_state(&self.agent_dir(), &self.keys, self.id);
                let uploading = upload == super::UploadState::Uploads;
                let began = self.began().await;
                // What each page needs besides the rows: where the sealed
                // history began (said on every page that lists a version
                // from before it), and the anchors judged
                let facts = render::LogFacts {
                    began: view.began_before(began),
                    anchors: judged.map(|judged| render::AnchorRecord {
                        judged,
                        uploading: upload.known(),
                    }),
                };
                let mut text = view.log(before.as_ref(), limit, &current, &facts);
                // Once a session: where the sealed versions are, and when
                // the pre-loss copy was added (agentkit's row labels say
                // neither)
                if !self.told_where && view.seal == SealCheck::Checked {
                    let said: Vec<String> = view.where_lines(uploading, began);
                    if !said.is_empty() {
                        self.told_where = true;
                        text = compose(&said, &text);
                    }
                }
                // Once: the local copies the chain couldn't include
                match left_out_note(&self.agent_dir()).await {
                    Some((line, n)) => {
                        if let Err(e) = mark_left_out_told(&self.agent_dir(), n).await {
                            tracing::warn!(
                                event_type = "memory_tool_left_out_not_marked",
                                agent_id = %self.id,
                                error = %e,
                                "the left-out line not marked told; the next log repeats it"
                            );
                        }
                        compose(&[line], &text)
                    }
                    None => text,
                }
            }
            MemoryAction::Show { id, budget } => view.show(id.as_slice(), budget, current),
            MemoryAction::Diff { a, b } => view.diff(&a, b.as_ref(), current),
            MemoryAction::Search { query, limit } => {
                let limit = search_limit(limit);
                let found = search(
                    &self.agent_dir(),
                    self.id,
                    &view.rows,
                    &query,
                    limit.value,
                    view.unreachable,
                )
                .await;
                let mut out = String::new();
                // Search takes no `SealCheck`: say it as `log` and `show` do
                if view.seal == SealCheck::Unchecked {
                    out.push_str(UNCHECKED);
                }
                push_block(&mut out, &found.result.render(found.state));
                let erased = view.rows.iter().filter(|v| is_erased(v)).count();
                push_block(&mut out, &not_searched(erased));
                adjusted(limit.note, out)
            }
        };
        tracing::info!(
            event_type = "memory_tool_call",
            agent_id = %self.id,
            action = what,
            versions = view.rows.len(),
            unopened = view.rows.iter().filter(|v| matches!(v.text, VersionText::Unopened { .. })).count(),
            erased = view.rows.iter().filter(|v| is_erased(v)).count(),
            unchecked = view.seal == SealCheck::Unchecked,
            cached_sealed = self.cache.sizes().0,
            cached_files = self.cache.sizes().1,
            bytes = text.len(),
            "memory tool answered"
        );
        Answer::ok(text)
    }
}

/// Each head the inclusion record shows in an anchor, with the first
/// anchor that holds it. Only a held version Agora's proof checked
/// ([`super::inclusion::Finding::Holds`] and `HoldsUnchecked`): never one
/// an anchor was found to hold wrongly.
/// The heads the inclusion record says an anchor holds, by head, and
/// the record's anchors as `log` needs them ([`render::AnchorRecord`]'s
/// `judged`); `None` for the second when the record couldn't be read, so
/// `log` claims nothing that needs it.
///
/// An anchor holds the last entry Agora had of the agent's line, which can
/// be a mark ([`super::acts::is_mark`]): it is then given as holding the
/// version that was the agent's state at that entry, which the entry
/// follows on the line.
async fn anchored(
    agent_dir: &Path,
    history: &History,
) -> (
    HashMap<Sha256Hex, GovernanceLogId>,
    Option<Vec<render::JudgedAnchor>>,
) {
    let dir = agent_dir.to_path_buf();
    let loaded = tokio::task::spawn_blocking(move || super::inclusion::InclusionFile::load(&dir))
        .await
        .map_err(std::io::Error::other)
        .and_then(|r| r);
    let file = match loaded {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!(
                event_type = "memory_tool_inclusion_unreadable",
                path = %agent_dir.display(),
                error = %e,
                "sealed/inclusion.json unreadable; no version is said to be anchored"
            );
            return (HashMap::new(), None);
        }
    };
    let mut judged: Vec<render::JudgedAnchor> = file.checked.iter().map(judged_anchor).collect();
    let stands: HashMap<Sha256Hex, Sha256Hex> = history
        .marks
        .iter()
        .filter_map(|m| Some((m.head.entry_hash, m.stands?)))
        .collect();
    for j in &mut judged {
        if let render::AnchorLeaf::Head(head) | render::AnchorLeaf::Missing(head) = &mut j.leaf
            && let Some(version) = stands.get(head)
        {
            *head = *version;
        }
    }
    // Every head a proof shows an anchor holds, whatever the finding (a
    // `Later` or `Older` one holds its head too: review of agentkit
    // 0.192.0); the first, as the record is oldest first
    let mut out = HashMap::new();
    for j in &judged {
        if let render::AnchorLeaf::Head(head) = &j.leaf {
            out.entry(*head).or_insert_with(|| j.id.clone());
        }
    }
    (out, Some(judged))
}

/// One judged anchor as `log` needs it: what it is known to hold, by the
/// table on agentkit's [`render::AnchorLeaf`]. Only a proof that checks
/// against the governance log names a leaf; matched exhaustively, so a
/// new finding must be placed here before it builds.
fn judged_anchor(c: &super::inclusion::Checked) -> render::JudgedAnchor {
    use super::inclusion::Finding;
    use render::AnchorLeaf;
    let leaf = match &c.finding {
        Finding::Holds { held, .. }
        | Finding::HoldsUnchecked { held, .. }
        | Finding::Older { held, .. }
        | Finding::Later { held, .. } => AnchorLeaf::Head(held.entry_hash),
        Finding::NotOnLine { entry_hash } => AnchorLeaf::Head(*entry_hash),
        Finding::Missing { expected } => AnchorLeaf::Missing(expected.entry_hash),
        // No proof served, or none that checks: nothing shows its leaf,
        // nor an absence
        Finding::NotIncluded
        | Finding::Unchecked { .. }
        | Finding::NotTheLogs
        | Finding::DidNotCheck
        | Finding::Conflicting => AnchorLeaf::Unknown,
    };
    render::JudgedAnchor {
        id: c.anc_id.clone(),
        day: c.date,
        leaf,
    }
}

/// A version's place in agentkit's terms, by the source it is listed
/// under (sealed on the main line first).
fn version_source(source: &Source) -> VersionSource {
    match source {
        Source::Sealed { .. } => VersionSource::Sealed,
        Source::ArchivedPrior { .. } => VersionSource::PriorCopy,
        // agentkit's `SideLine` label says the operator rebased it, which
        // a fork, a restore or a resume didn't: "off your main line" is
        // true of each, and `memory show` by head says which, where known
        Source::SideLine { .. } | Source::OffLine { .. } => VersionSource::OffLine,
        Source::SetAside {
            on,
            by: SetAsideBy::Rebase,
            ..
        } => VersionSource::SetAside {
            on: on.map(|on| on.date_naive()),
        },
        Source::SetAside {
            by: SetAsideBy::Fork,
            ..
        } => VersionSource::OffLine,
        Source::LocalCopy { .. } | Source::Current => VersionSource::LocalCopy,
        Source::KeptAtExit { .. } => VersionSource::NeverSaved,
    }
}

/// Whether a source is the runner's own copy, unsealed.
fn is_local(source: &Source) -> bool {
    matches!(
        source,
        Source::LocalCopy { .. } | Source::Current | Source::KeptAtExit { .. }
    )
}

/// Why a sealed version couldn't be opened, in the agent's words (the
/// resolver's reason is the operator's: kept for the log).
const NOT_FETCHED: &str = "its sealed files couldn't be fetched";

/// Why a sealed version of an agent whose chain isn't uploaded couldn't
/// be opened: its blob isn't here whole, and nothing is asked of Agora.
const NOT_HERE: &str = "its sealed files on your operator's machine are missing or damaged";

/// What `show` says of a head the runner holds but left out of the
/// history, after "Head {short} ": where the reason is not one below.
const HELD_NOT_SHOWN: &str =
    "is in your runner's files, but can't be shown: your runner couldn't read or open it.";

/// What `show` says of a head the runner doesn't hold, after "Head
/// {short} ".
const NOT_HELD: &str = "isn't in your runner's files.";

/// [`HELD_NOT_SHOWN`], when the history couldn't be checked at all.
const HELD_UNCHECKED: &str = "is in your runner's files, but your sealed history couldn't \
     be checked just now, so it isn't shown; ask again later.";

/// [`HELD_NOT_SHOWN`], for a version set aside whose own links don't
/// verify.
const HELD_UNVERIFIED: &str = "is in your runner's files, off the main line of your sealed history, but can't be shown: its links back to your first version don't verify.";

/// What `show` says of a head held but left out, by the resolver's
/// reason, in the agent's words. The reason itself is the operator's
/// (it may carry paths or error text): logged, never shown.
fn held_not_shown(why: &str) -> &'static str {
    if why == super::history::LEFT_UNCHECKED {
        HELD_UNCHECKED
    } else if why == super::history::LEFT_UNVERIFIED {
        HELD_UNVERIFIED
    } else {
        HELD_NOT_SHOWN
    }
}

/// Why a sealed version wasn't tried, past the resolver's deadline.
const PAST_DEADLINE: &str = "gathering your history took too long";

fn push_block(out: &mut String, block: &str) {
    if block.is_empty() {
        return;
    }
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(block);
}

/// What `show` by head says of a version that is not on the line the
/// agent's sealed history goes on: where it is, and why where the
/// runner's files say. `None` for a version on it. `its`: "; its memory
/// is <id>", or nothing.
fn head_note(source: &Source, short: &str, its: &str) -> Option<String> {
    let on = |d: &Option<DateTime<Utc>>| {
        d.map(|d| format!(" on {}", d.format(super::text::DATE)))
            .unwrap_or_default()
    };
    Some(match source {
        Source::SideLine {
            resumed: Some(at), ..
        } => format!(
            "Head {short} was not backed up before backing up was stopped, or was saved \
             while it was, and was set aside from your sealed history on {} when your \
             operator resumed it; it was not backed up{its}.",
            at.format(super::text::DATE)
        ),
        Source::SideLine { resumed: None, .. } => format!(
            "Head {short} is sealed, but set aside from your sealed history: your history goes \
             on from another version{its}."
        ),
        Source::SetAside {
            on: at,
            by: SetAsideBy::Rebase,
            ..
        } => format!(
            "Head {short} was set aside from your sealed history{} when your operator had your \
             history go on from another version{its}.",
            on(at)
        ),
        Source::SetAside {
            on: at,
            by: SetAsideBy::Fork,
            ..
        } => format!(
            "Head {short} was set aside from your sealed history{} when your operator resolved \
             a fork in it, choosing the other line{its}.",
            on(at)
        ),
        Source::ArchivedPrior {
            added: Some(added), ..
        } => format!(
            "Head {short} is the copy of your memory from before the May 2026 loss, added to \
             your sealed history on {}{its}.",
            added.format(super::text::DATE)
        ),
        Source::OffLine { .. } => format!(
            "Head {short} is sealed, but set aside from your sealed history; your runner's \
             files don't say why{its}."
        ),
        _ => return None,
    })
}

/// What `search` ends with when versions were erased: "no line contains"
/// is said of the rest only.
fn not_searched(erased: usize) -> String {
    match erased {
        0 => String::new(),
        1 => "1 version your operator erased was not searched.".into(),
        n => format!("{n} versions your operator erased were not searched."),
    }
}

/// What `diff` says first when versions between the two were erased.
fn erased_between(n: usize) -> Option<String> {
    Some(match n {
        0 => return None,
        1 => "1 version between them was erased by your operator: what changed in it is part of \
              this."
            .into(),
        n => format!(
            "{n} versions between them were erased by your operator: what changed in them is part \
             of this."
        ),
    })
}

/// Whether a row is a version its operator erased.
fn is_erased(v: &MemoryVersion) -> bool {
    matches!(v.text, VersionText::Erased(_))
}

/// What is said of a head that names a mark, not a version
/// ([`super::history::Mark`]): what the mark is, before the version it is
/// about. `version`: that version's number.
fn mark_note(kind: agora_agentkit::enums::StateEntryKind, short: &str, version: u64) -> String {
    use agora_agentkit::enums::StateEntryKind;
    match kind {
        StateEntryKind::Deleted => format!(
            "Head {short} is not a version: it is the mark left in your sealed history when your \
             operator erased version {version}."
        ),
        _ => format!(
            "Head {short} is not a version of its own: it is where version {version} was stored \
             again."
        ),
    }
}

/// What `show` and `diff` say of a version stored again since a version it
/// was saved against was erased.
fn stored_again_note(version: u64, on: DateTime<Utc>) -> String {
    format!(
        "Version {version} was stored again on {}, before your operator erased the version it had \
         been saved as a difference from. Your runner has nothing left to compare that copy with.",
        on.format(super::text::DATE)
    )
}

/// Where a ref led: a row, with notes, or only words.
enum Pick {
    At(usize, Vec<String>),
    Say(String),
}

/// One call's history, as the renderers take it.
struct View {
    history: History,
    /// The versions the renderers are given, newest first
    /// ([`newest_first`]).
    rows: Vec<MemoryVersion>,
    /// `history.versions`' index → its row, if it has one.
    placed: Vec<Option<usize>>,
    /// Each opened row's memory id under every key (the current first),
    /// with its row, newest first: ids a replaced key named still resolve.
    ids: Vec<(MemoryId, usize)>,
    /// Whether the main line was checked. When it wasn't, only the
    /// runner's own copies are rows.
    seal: SealCheck,
    /// Agora was taken as unreachable: some sealed versions weren't asked
    /// for.
    unreachable: bool,
}

impl View {
    fn new(
        history: History,
        keys: &MemoryIdKeys,
        agent: AgentId,
        anchors: &HashMap<Sha256Hex, GovernanceLogId>,
    ) -> Self {
        let unreachable = history.versions.iter().any(|v| {
            v.unopened
                .as_deref()
                .is_some_and(|w| w.contains(super::version::UNREACHABLE))
        });
        let seal = if history.left_out.iter().any(|l| l.held == Held::MainLine) {
            SealCheck::Unchecked
        } else {
            SealCheck::Checked
        };
        // Each row with its place in the history and the text it is named
        // by: its memory, or an unopened version's local twin's
        let mut rows: Vec<(usize, MemoryVersion, Option<&str>)> = Vec::new();
        for (i, v) in history.versions.iter().enumerate() {
            let Some(primary) = v.sources.first() else {
                continue;
            };
            if seal == SealCheck::Unchecked && !is_local(primary) {
                continue;
            }
            let source = version_source(primary);
            let (mut row, named) = match &v.unopened {
                _ if let Some(tombstone) = &v.erased => (
                    MemoryVersion {
                        head: None,
                        at: v.at,
                        source,
                        anchored: None,
                        text: VersionText::Erased(tombstone.clone()),
                        brought_back: None,
                    },
                    None,
                ),
                None => {
                    let content = v.memory_str();
                    (
                        MemoryVersion::opened(
                            MemoryId::of(&keys.current, agent, content),
                            content,
                            v.at,
                            source,
                        ),
                        Some(content),
                    )
                }
                Some(why) => {
                    let twin = v.twin_memory.as_deref().map(String::as_str);
                    let reason = if why.contains(super::version::UNREACHABLE) {
                        super::version::UNREACHABLE
                    } else if why.contains(super::history::PAST_DEADLINE) {
                        PAST_DEADLINE
                    } else if why.contains(super::api::LOCAL_ONLY) {
                        NOT_HERE
                    } else {
                        NOT_FETCHED
                    };
                    (
                        MemoryVersion {
                            head: None,
                            at: v.at,
                            source,
                            anchored: None,
                            text: VersionText::Unopened {
                                id: twin.map(|t| MemoryId::of(&keys.current, agent, t)),
                                reason: reason.into(),
                            },
                            brought_back: None,
                        },
                        twin,
                    )
                }
            };
            row.head = primary.head().map(|h| h.entry_hash);
            row.brought_back = v.brought_back.clone();
            row.anchored = v.heads().find_map(|h| anchors.get(&h.entry_hash).cloned());
            rows.push((i, row, named));
        }
        // Newest first, undated last, in agentkit's order: sorted here with
        // the rows' places, then checked unchanged by `newest_first`
        rows.sort_by_key(|(_, v, _)| (v.at.is_none(), std::cmp::Reverse(v.at)));
        let mut placed = vec![None; history.versions.len()];
        let mut ids = Vec::new();
        for key in keys.all() {
            for (row, (_, _, named)) in rows.iter().enumerate() {
                if let Some(text) = named {
                    ids.push((MemoryId::of(key, agent, text), row));
                }
            }
        }
        for (row, (i, _, _)) in rows.iter().enumerate() {
            placed[*i] = Some(row);
        }
        let mut rows: Vec<MemoryVersion> = rows.into_iter().map(|(_, v, _)| v).collect();
        let order: Vec<_> = rows.iter().map(|v| v.at).collect();
        newest_first(&mut rows);
        debug_assert_eq!(order, rows.iter().map(|v| v.at).collect::<Vec<_>>());
        Self {
            history,
            rows,
            placed,
            ids,
            seal,
            unreachable,
        }
    }

    /// The memory in context, placed at its newest row by memory id: an
    /// unopened row named by its local twin places it too, where
    /// agentkit's [`CurrentMemory::new`] matches opened text only.
    fn current<'a>(&self, id: MemoryId, content: &'a str) -> CurrentMemory<'a> {
        CurrentMemory {
            id,
            content,
            position: self.rows.iter().position(|v| v.id() == Some(id)),
        }
    }

    /// What `log` says once a session: when the chain began, if that is
    /// on record and a sealed version is dated before it
    /// ([`chain_began_line`]); [`uploads_line`]; the versions it
    /// lists off the main line, if any ([`side_line`]); and, if the
    /// pre-loss copy is shown, [`prior_line`].
    fn where_lines(&self, uploading: bool, began: Option<chrono::NaiveDate>) -> Vec<String> {
        // Only where a sealed version is dated before that day, as the
        // verdict says it ([`Self::began_before`])
        let mut said: Vec<String> = self
            .began_before(began)
            .map(chain_began_line)
            .into_iter()
            .collect();
        let count = self
            .history
            .uploads
            .and_then(|u| uploads_line(u, uploading));
        let counted = count.is_some();
        said.extend(count.map(|mut count| {
            // The rows of those erased would make it look wrong
            let erased = self.history.versions.iter().filter(|v| v.erased.is_some());
            match erased.count() {
                0 => {}
                1 => count.push_str(" That leaves out the 1 your operator erased."),
                n => count.push_str(&format!(" That leaves out the {n} your operator erased.")),
            }
            count
        }));
        let side = self
            .history
            .versions
            .iter()
            .filter(|v| {
                matches!(
                    v.sources.first(),
                    Some(
                        Source::SideLine { .. } | Source::OffLine { .. } | Source::SetAside { .. }
                    )
                )
            })
            .count();
        said.extend(side_line(side, counted));
        let added = self.history.versions.iter().find_map(|v| {
            v.sources.iter().find_map(|s| match s {
                Source::ArchivedPrior {
                    added: Some(added), ..
                } => Some(added.date_naive()),
                _ => None,
            })
        });
        said.extend(added.map(prior_line));
        said
    }

    /// `began`, the day the sealed history began, when a sealed version
    /// is dated before it: an agent whose history began with its first
    /// save has nothing the caveat is about (beta round of 2026-12-08,
    /// beta-backup, a new agent). The pre-loss copy is not one of them:
    /// [`prior_line`] says when it was added.
    fn began_before(&self, began: Option<chrono::NaiveDate>) -> Option<chrono::NaiveDate> {
        began.filter(|b| {
            self.history.versions.iter().any(|v| {
                v.at.is_some_and(|at| at.date_naive() < *b)
                    && v.sources
                        .iter()
                        .any(|s| s.head().is_some() && !matches!(s, Source::ArchivedPrior { .. }))
            })
        })
    }

    /// Every head held here: each version's, each left out and each mark's.
    fn heads(&self) -> Vec<Sha256Hex> {
        self.history
            .versions
            .iter()
            .flat_map(Version::heads)
            .chain(self.history.left_out.iter().filter_map(|l| match &l.held {
                Held::Entry { head, .. } => Some(*head),
                _ => None,
            }))
            .chain(self.history.marks.iter().map(|m| m.head))
            .map(|h| h.entry_hash)
            .collect()
    }

    /// The row a ref led to, with what is said of a version stored again.
    fn at_row(&self, row: usize, mut notes: Vec<String>) -> Pick {
        let version = self
            .placed
            .iter()
            .position(|p| *p == Some(row))
            .map(|i| &self.history.versions[i]);
        if let Some(v) = version
            && let Some(on) = v.stored_again
            && let Some(head) = v.heads().next()
        {
            notes.push(stored_again_note(head.seq, on));
        }
        Pick::At(row, notes)
    }

    /// Where `r` leads, among both namespaces: a memory id (under any key)
    /// or any head held here.
    fn pick(&self, r: &HistoryRef) -> Pick {
        let heads = self.heads();
        let sealed = !heads.is_empty();
        let resolution = resolve(r, self.ids.iter().map(|(id, _)| id), heads.iter());
        let notes: Vec<String> = resolution.note(r).into_iter().collect();
        match resolution.candidate() {
            Some(Candidate::Memory(id)) => match self.ids.iter().find(|(m, _)| *m == id) {
                Some((_, row)) => self.at_row(*row, notes),
                None => Pick::Say(not_found(r, sealed)),
            },
            Some(Candidate::Head(head)) => self.at_head(&head, notes),
            None => match resolution {
                Resolution::Ambiguous(_) => Pick::Say(
                    resolution
                        .ambiguity(r)
                        .unwrap_or_else(|| not_found(r, sealed)),
                ),
                _ => Pick::Say(not_found(r, sealed)),
            },
        }
    }

    /// The row holding `head`, with a note when it is off the main line;
    /// why not, for one held but not shown.
    fn at_head(&self, head: &Sha256Hex, mut notes: Vec<String>) -> Pick {
        let short = short_head(head);
        if let Some(mark) = self
            .history
            .marks
            .iter()
            .find(|m| m.head.entry_hash == *head)
        {
            let about = self
                .history
                .versions
                .iter()
                .flat_map(Version::heads)
                .find(|h| h.entry_hash == mark.target);
            return match about {
                Some(about) => {
                    notes.push(mark_note(mark.kind, &short, about.seq));
                    self.at_head(&about.entry_hash, notes)
                }
                None => Pick::Say(format!("Head {short} {HELD_NOT_SHOWN}")),
            };
        }
        match self.history.find_head(&head.to_hex()) {
            HeadMatch::Found { version, source } => {
                let i = self
                    .history
                    .versions
                    .iter()
                    .position(|v| std::ptr::eq(v, version));
                let Some(row) = i.and_then(|i| self.placed[i]) else {
                    // Only when the main line couldn't be checked: its
                    // sealed versions aren't rows
                    return Pick::Say(format!("Head {short} {HELD_UNCHECKED}"));
                };
                let its = match self.rows[row].id() {
                    Some(id) => format!("; its memory is {id}"),
                    None => String::new(),
                };
                notes.extend(head_note(source, &short, &its));
                self.at_row(row, notes)
            }
            // The resolver's reason is the operator's (paths, error
            // text): logged when it was left out, never shown
            HeadMatch::Held(left) => {
                tracing::info!(
                    event_type = "memory_tool_head_not_shown",
                    head = %short,
                    why = %left.why,
                    "a head the runner holds was asked for, and is left out of the history"
                );
                Pick::Say(format!("Head {short} {}", held_not_shown(&left.why)))
            }
            HeadMatch::Ambiguous(heads) => Pick::Say(format!(
                "\"{short}\" could mean any of these heads; give more digits:\n{}",
                heads
                    .iter()
                    .map(|h| format!("- head {}", short_head(&h.entry_hash)))
                    .collect::<Vec<_>>()
                    .join("\n")
            )),
            HeadMatch::NotHeld | HeadMatch::NotAHead => {
                Pick::Say(format!("Head {short} {NOT_HELD}"))
            }
        }
    }

    fn log(
        &self,
        before: Option<&HistoryRef>,
        limit: Option<u32>,
        current: &CurrentMemory<'_>,
        facts: &render::LogFacts,
    ) -> String {
        let mut notes = Vec::new();
        let start = match before {
            None => 0,
            Some(r) => match render::log_start(&self.rows, r) {
                Ok((start, note)) => {
                    notes.extend(note);
                    start
                }
                Err(_) => match self.pick(r) {
                    Pick::At(row, more) => {
                        notes.extend(more);
                        row + 1
                    }
                    Pick::Say(said) => return compose(&[said], ""),
                },
            },
        };
        let limit = log_limit(limit);
        let body = render::log(&self.rows, start, limit.value, current, self.seal, facts);
        adjusted(limit.note, compose(&notes, &body))
    }

    fn show(&self, refs: &[HistoryRef], budget: Option<u32>, current: CurrentMemory<'_>) -> String {
        let mut notes = Vec::new();
        let mut picked = Vec::new();
        for r in refs {
            match self.pick(r) {
                Pick::At(row, more) => {
                    notes.extend(more);
                    picked.push(row);
                }
                Pick::Say(said) => notes.push(said),
            }
        }
        if picked.is_empty() {
            return compose(&notes, "");
        }
        let budget = show_budget(budget);
        let body = render::show(&self.rows, &picked, current, budget.value, self.seal);
        adjusted(budget.note, compose(&notes, &body))
    }

    fn diff(&self, a: &HistoryRef, b: Option<&HistoryRef>, current: CurrentMemory<'_>) -> String {
        let mut notes = Vec::new();
        let row = |r: &HistoryRef, notes: &mut Vec<String>| match self.pick(r) {
            Pick::At(row, more) => {
                notes.extend(more);
                Some(row)
            }
            Pick::Say(said) => {
                notes.push(said);
                None
            }
        };
        let a = row(a, &mut notes);
        let b = match b {
            Some(b) => row(b, &mut notes).map(Some),
            None => Some(None),
        };
        let (Some(a), Some(b)) = (a, b) else {
            return compose(&notes, "");
        };
        let to = b.or(current.position).unwrap_or(a);
        let between = &self.rows[a.min(to)..a.max(to)];
        if !is_erased(&self.rows[a]) && !is_erased(&self.rows[to]) {
            notes.extend(erased_between(
                between.iter().filter(|v| is_erased(v)).count(),
            ));
        }
        let body = render::diff(&self.rows[a], b.map(|b| &self.rows[b]), current);
        compose(&notes, &body)
    }
}

/// `out`, opened with what agentkit says of a limit or budget it
/// adjusted, if it did.
fn adjusted(note: Option<String>, out: String) -> String {
    match note {
        Some(note) => {
            let mut said = note;
            push_block(&mut said, &out);
            said
        }
        None => out,
    }
}

/// The notes, then the body.
fn compose(notes: &[String], body: &str) -> String {
    let mut out = String::new();
    for note in notes {
        push_block(&mut out, note);
    }
    push_block(&mut out, body);
    out
}

/// `sealed`: whether any head is held here, so the reply names heads only
/// to an agent that has them (beta round 17)
fn not_found(r: &HistoryRef, sealed: bool) -> String {
    if sealed {
        format!(
            "No version of your memory has the id or head \"{}\". `log` lists them, with their \
             memory ids and heads.",
            r.shown()
        )
    } else {
        format!(
            "No version of your memory has the id \"{}\". `log` lists them, with their memory \
             ids.",
            r.shown()
        )
    }
}

/// A search's result, and how the index was come by.
struct Found {
    result: agora_agentkit::reactor::seed::memory::SearchResult,
    state: IndexState,
}

/// Search the index, building it on the first search, adding the versions
/// it lacks, and building it again when it can't be read or names a memory
/// no longer held. Only opened, dated versions are indexed: an index that
/// still names one its operator erased is built again without it, whatever
/// else couldn't be opened. Written only when it changed. A write that fails is logged; the search is still
/// answered.
async fn search(
    agent_dir: &Path,
    id: AgentId,
    rows: &[MemoryVersion],
    query: &str,
    limit: usize,
    unreachable: bool,
) -> Found {
    let dir = agent_dir.to_path_buf();
    let read = tokio::task::spawn_blocking(move || {
        super::history_index::read(&dir).map(|r| (r, super::history_index::moving(&dir)))
    })
    .await
    .map_err(std::io::Error::other)
    .and_then(|r| r);
    let (read, moved) = match read {
        Ok((r, moved)) => (Ok(r), moved),
        Err(e) => (Err(e), false),
    };
    let (index, state) = match read {
        // Moved into `sealed/` since the last search: built again there
        Ok(None) if moved => (SearchIndex::new(), IndexState::Rebuilt),
        Ok(None) => (SearchIndex::new(), IndexState::Built),
        Ok(Some(bytes)) => match SearchIndex::from_bytes(&bytes) {
            Ok(index) => (index, IndexState::Loaded),
            Err(e) => {
                tracing::warn!(
                    event_type = "memory_index_rebuilt",
                    agent_id = %id,
                    reason = index_error_kind(&e),
                    "the memory search index couldn't be used; rebuilt"
                );
                (SearchIndex::new(), IndexState::Rebuilt)
            }
        },
        Err(e) => {
            tracing::warn!(
                event_type = "memory_index_rebuilt",
                agent_id = %id,
                reason = "unreadable",
                error = %e,
                "the memory search index couldn't be read; rebuilt"
            );
            (SearchIndex::new(), IndexState::Rebuilt)
        }
    };
    let indexable: Vec<(MemoryId, DateTime<Utc>, &str)> = rows
        .iter()
        .rev()
        .filter_map(|v| Some((v.id()?, v.at?, v.content()?)))
        .collect();
    // Every row's id is held, unopened ones' too; a row with no id (an
    // unopened version with no local twin) may be any indexed memory, so
    // nothing is dropped for it: an Agora blip never costs a rebuild
    let held: HashSet<MemoryId> = rows.iter().filter_map(MemoryVersion::id).collect();
    let all_named = rows.iter().all(|v| v.id().is_some());
    // An erased version has no id left either, but nothing of it may stay:
    // neither its lines nor, where another version has the same memory, its
    // date
    let erased = rows.iter().any(is_erased);
    let unheld = index.ids().any(|m| !held.contains(m));
    let erased_dates = rows
        .iter()
        .filter(|v| is_erased(v))
        .filter_map(|v| v.at)
        .any(|at| {
            held.iter().any(|m| {
                index.contains_version(m, at)
                    && !rows.iter().any(|v| v.id() == Some(*m) && v.at == Some(at))
            })
        });
    let (mut index, state) = if (unheld && (all_named || erased)) || erased_dates {
        tracing::info!(
            event_type = "memory_index_rebuilt",
            agent_id = %id,
            reason = if erased { "erased" } else { "stale" },
            "the memory search index names memories no longer held; rebuilt"
        );
        // The file goes now: the one written below may have to wait
        if erased {
            let dir = agent_dir.to_path_buf();
            let removed = tokio::task::spawn_blocking(move || super::history_index::remove(&dir))
                .await
                .map_err(std::io::Error::other)
                .and_then(|r| r);
            if let Err(e) = removed {
                tracing::error!(
                    event_type = "memory_index_not_removed",
                    agent_id = %id,
                    error = %e,
                    "a search index that may hold lines of an erased version couldn't be removed"
                );
            }
        }
        let state = match state {
            IndexState::Loaded => IndexState::Rebuilt,
            other => other,
        };
        (SearchIndex::new(), state)
    } else {
        (index, state)
    };
    let mut changed = state != IndexState::Loaded;
    for (m, at, content) in indexable {
        changed |= index.add(m, at, content);
    }
    // Not while Agora can't be reached: the versions it holds would be
    // missing, and the next search would only add them
    if changed && unreachable {
        tracing::info!(
            event_type = "memory_index_not_written",
            agent_id = %id,
            "Agora unreachable; the memory search index is kept in memory this time"
        );
    } else if changed {
        let bytes = index.to_bytes();
        let size = bytes.len();
        let dir = agent_dir.to_path_buf();
        let written =
            tokio::task::spawn_blocking(move || super::history_index::write(&dir, &bytes))
                .await
                .map_err(std::io::Error::other)
                .and_then(|r| r);
        match written {
            Ok(()) => tracing::info!(
                event_type = "memory_index_written",
                agent_id = %id,
                versions = index.len(),
                memories = index.memories(),
                bytes = size,
                "memory search index written"
            ),
            Err(e) => tracing::warn!(
                event_type = "memory_index_write_failed",
                agent_id = %id,
                error = %e,
                "the memory search index couldn't be written; built again next search"
            ),
        }
    }
    Found {
        result: index.search(query, limit),
        state,
    }
}

/// What was wrong with an index file, for the log: the variant only (a
/// JSON error's text can quote the file, which holds memory).
fn index_error_kind(e: &IndexError) -> &'static str {
    match e {
        IndexError::Json(_) => "json",
        IndexError::Format(_) => "format",
        IndexError::Mismatch => "mismatch",
        IndexError::LineOutOfRange => "line_out_of_range",
        IndexError::Unsorted => "unsorted",
    }
}

/// The `memory` tool: a [`MemoryReader`] over the session's Agora client.
/// Seat it wrapped in agentkit's `Gauged`, so each result is counted
/// against the session's context, as the Agora tools' are.
pub struct MemoryTool {
    reader: MemoryReader,
    api: Arc<dyn SealedApi>,
}

impl MemoryTool {
    pub fn new(reader: MemoryReader, api: Arc<dyn SealedApi>) -> Self {
        Self { reader, api }
    }
}

#[async_trait::async_trait]
impl Tool for MemoryTool {
    fn name(&self) -> &str {
        MEMORY_TOOL_NAME
    }

    fn definitions(&self) -> Vec<MethodDef> {
        vec![MemoryInput::definition()]
    }

    async fn call(&mut self, call: Use) -> tool::Result {
        let answer = match MemoryInput::parse(call.input) {
            Ok(action) => self.reader.answer(action, self.api.as_ref()).await,
            Err(e) => Answer::refused(e.to_string()),
        };
        let result = tool::Result::new(call.id, Content::from(answer.text));
        if answer.error { result.error() } else { result }
    }
}

/// Every sentence this module can tell an agent, for the one table of
/// agent-facing text ([`crate::sealed::text`]): add a new one here, or
/// its banned-phrase test never sees it.
#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    use agora_agentkit::state::verify::HeadRef;
    let head = HeadRef {
        entry_hash: Sha256Hex::from([3; 32]),
        seq: 3,
    };
    let at: Option<DateTime<Utc>> = "2026-11-05T09:00:00Z".parse().ok();
    let day = at.expect("a date").date_naive();
    let mut out = vec![
        Text::new("NEW_TOOL_LINE", To::Any, NEW_TOOL_LINE),
        Text::new("NO_KEY", To::Any, NO_KEY),
        Text::new("UNREADABLE", To::Any, UNREADABLE),
        Text::new("left_out_line", To::Any, left_out_line(1)),
        Text::new("left_out_line", To::Any, left_out_line(3)),
        Text::new("prior_line", To::Any, prior_line(day)),
        Text::new(
            "enrollment_sentence",
            To::Any,
            enrollment_sentence("2026-07-24", Some("2026-11-12")),
        ),
        Text::new(
            "enrollment_sentence",
            To::Any,
            enrollment_sentence("2026-07-24", None),
        ),
        Text::new("chain_began_line", To::Any, chain_began_line(day)),
        Text::new("NOT_FETCHED", To::Uploaded, NOT_FETCHED),
        Text::new("NOT_HERE", To::Any, NOT_HERE),
        Text::new("PAST_DEADLINE", To::Any, PAST_DEADLINE),
        Text::new(
            "at_head (not held)",
            To::Any,
            format!("Head 030303030303 {NOT_HELD}"),
        ),
    ];
    for why in [
        super::history::LEFT_UNCHECKED,
        super::history::LEFT_UNVERIFIED,
        "reading blob: No such file or directory (os error 2)",
    ] {
        out.push(Text::new(
            "at_head (held, not shown)",
            To::Any,
            format!("Head 030303030303 {}", held_not_shown(why)),
        ));
    }
    for (n, after_count) in [(1, true), (3, true), (2, false)] {
        out.extend(side_line(n, after_count).map(|l| Text::new("side_line", To::Any, l)));
    }
    for (uploaded, local) in [(0, 1), (0, 4), (1, 0), (5, 0), (1, 1), (4, 2)] {
        for uploading in [true, false] {
            // An agent that doesn't upload with versions uploaded: stopped
            let to = match (uploading, uploaded) {
                (false, 0) => To::Never,
                _ => To::Uploaded,
            };
            out.extend(
                uploads_line(Uploads { uploaded, local }, uploading)
                    .map(|l| Text::new("uploads_line", to, l)),
            );
        }
    }
    for source in [
        Source::SideLine { head, resumed: at },
        Source::SideLine {
            head,
            resumed: None,
        },
        Source::SetAside {
            head,
            on: at,
            by: SetAsideBy::Rebase,
        },
        Source::SetAside {
            head,
            on: None,
            by: SetAsideBy::Fork,
        },
        Source::ArchivedPrior { head, added: at },
        Source::OffLine { head },
    ] {
        for its in ["", "; its memory is mem-3f9a1c07be"] {
            out.extend(
                head_note(&source, "030303030303", its)
                    .map(|l| Text::new("at_head notes", To::Any, l)),
            );
        }
    }
    for n in [1, 3] {
        out.push(Text::new("not_searched", To::Any, not_searched(n)));
        out.extend(erased_between(n).map(|l| Text::new("erased_between", To::Any, l)));
    }
    for kind in [
        agora_agentkit::enums::StateEntryKind::Deleted,
        agora_agentkit::enums::StateEntryKind::Reencoded,
    ] {
        out.push(Text::new(
            "mark_note",
            To::Any,
            mark_note(kind, "030303030303", 398),
        ));
    }
    out.extend(at.map(|at| Text::new("stored_again_note", To::Any, stored_again_note(398, at))));
    for (r, sealed) in [("mem-3f9a1c07be", false), ("030303030303", true)] {
        out.extend(
            r.parse::<HistoryRef>()
                .ok()
                .map(|r| Text::new("not_found", To::Any, not_found(&r, sealed))),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sealed::api::fake::FakeApi;
    use crate::sealed::props::{History as Built, Mode, build, version};
    use agora_agentkit::one_or_many::OneOrMany;
    use agora_agentkit::reactor::seed::memory::MemoryAction as A;
    use agora_agentkit::reactor::seed::memory::{INDEX_BUILT, INDEX_REBUILT, LOCAL_ONLY};
    use agora_agentkit::reactor::{FsStorage, Storage};
    use agora_agentkit::state::storage::OutboxItem;

    fn keys(b: u8) -> MemoryIdKeys {
        MemoryIdKeys {
            current: MemoryIdKey::from_bytes(Zeroizing::new([b; 32])),
            past: Vec::new(),
        }
    }

    fn memory(n: usize) -> String {
        version(n)["memory"]["content"]
            .as_str()
            .unwrap()
            .to_string()
    }

    /// A reader for `id`, its current memory `memory(now)`, keyed with
    /// `keys(1)` (and `past`, if any).
    fn reader(
        state_dir: &Path,
        ks: &KeyStore,
        id: AgentId,
        now: usize,
        past: Option<u8>,
    ) -> MemoryReader {
        let mut k = keys(1);
        if let Some(p) = past {
            k.past.push(keys(p).current);
        }
        let current = MemoryId::of(&k.current, id, &memory(now));
        MemoryReader::new(
            state_dir,
            ks.clone(),
            id,
            Some(k),
            Some((current, &memory(now))),
        )
    }

    fn mem(id: AgentId, n: usize) -> MemoryId {
        MemoryId::of(&keys(1).current, id, &memory(n))
    }

    fn r(s: impl std::fmt::Display) -> HistoryRef {
        s.to_string().parse().unwrap()
    }

    fn log() -> A {
        A::Log {
            before: None,
            limit: None,
        }
    }

    fn show(ids: Vec<HistoryRef>) -> A {
        A::Show {
            id: OneOrMany::Many(ids),
            budget: None,
        }
    }

    fn search(q: &str) -> A {
        A::Search {
            query: q.into(),
            limit: None,
        }
    }

    /// Every file under `root`, by path, size and mode.
    fn files(root: &Path) -> Vec<(PathBuf, u64)> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap() {
                let e = e.unwrap();
                let m = e.metadata().unwrap();
                if m.is_dir() {
                    stack.push(e.path());
                } else {
                    out.push((e.path(), m.len()));
                }
            }
        }
        out.sort();
        out
    }

    /// An agent never enrolled: `log` lists its local copies; `show`,
    /// `diff` by memory id; `search` builds its index once beside its
    /// state (never making `sealed/`), then loads it; an id a replaced key
    /// named still resolves; nothing else is written.
    #[tokio::test]
    async fn a_local_only_agent_end_to_end() {
        let root = crate::sealed::TestDir::new("memory-tool-local");
        let state_dir = root.join("state");
        let id = AgentId::new();
        let mut fs = FsStorage::new(&state_dir);
        for n in [1, 2, 3] {
            fs.save_raw(id, version(n), None).await.unwrap();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let ks = KeyStore::new(root.join("secrets"));
        let api = FakeApi::new();
        let mut rd = reader(&state_dir, &ks, id, 3, Some(9));
        let before = files(root.path());

        let out = rd.answer(log(), &api).await;
        assert!(!out.error);
        assert!(out.text.starts_with(LOCAL_ONLY), "{}", out.text);
        // A limit agentkit adjusted is said first
        let lowered = rd
            .answer(
                A::Log {
                    before: None,
                    limit: Some(500),
                },
                &api,
            )
            .await
            .text;
        assert!(lowered.starts_with("Limit lowered to 50."), "{lowered}");
        assert!(lowered.contains(LOCAL_ONLY), "{lowered}");
        assert!(out.text.contains(&format!("{}  memory", mem(id, 3))));
        assert!(out.text.contains("← in your context"), "{}", out.text);
        assert!(!out.text.contains("head "), "{}", out.text);

        let out = rd.answer(show(vec![r(mem(id, 1))]), &api).await.text;
        assert!(out.contains(&memory(1).trim_end().to_string()), "{out}");
        let out = rd
            .answer(
                A::Diff {
                    a: r(mem(id, 2)),
                    b: None,
                },
                &api,
            )
            .await
            .text;
        assert!(out.contains("→ your current memory"), "{out}");
        assert!(out.contains("  + synthetic version 3"), "{out}");
        // An id the replaced key named still resolves
        let old = MemoryId::of(&keys(9).current, id, &memory(1));
        let out = rd.answer(show(vec![r(old)]), &api).await.text;
        assert!(out.contains(&memory(1).trim_end().to_string()), "{out}");
        let out = rd.answer(show(vec![r("mem-abcdef")]), &api).await.text;
        assert!(out.starts_with("No version of your memory"), "{out}");
        // Nothing here is sealed, so the reply doesn't speak of heads
        assert!(!out.contains("head"), "{out}");
        // A whole id asked for is echoed short
        let whole = format!("mem-{}", "ab".repeat(32));
        let out = rd.answer(show(vec![r(&whole)]), &api).await.text;
        assert!(out.contains("\"mem-ababababab\""), "{out}");
        assert!(!out.contains(&whole), "{out}");
        assert_eq!(files(root.path()), before, "read-only but for search");
        assert!(api.calls.lock().unwrap().is_empty(), "no network");

        // Search: built once, beside the state, 0600, no sealed/
        let dir = state_dir.join(id.to_string());
        let out = rd.answer(search("version"), &api).await.text;
        assert!(out.starts_with(INDEX_BUILT), "{out}");
        assert!(out.contains("synthetic version 3"), "{out}");
        let index = super::super::history_index::unsealed_path(&dir);
        assert!(index.exists());
        assert!(!dir.join("sealed").exists(), "never makes sealed/");
        assert!(!crate::sealed::is_enrolled(&dir));
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&index).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let written = std::fs::metadata(&index).unwrap().modified().unwrap();
        let out = rd.answer(search("line two"), &api).await.text;
        assert!(
            !out.contains(INDEX_BUILT) && !out.contains(INDEX_REBUILT),
            "{out}"
        );
        assert_eq!(
            std::fs::metadata(&index).unwrap().modified().unwrap(),
            written,
            "loaded, not rewritten"
        );
        // A new version is added; a damaged index is rebuilt
        std::thread::sleep(std::time::Duration::from_millis(5));
        fs.save_raw(id, version(4), None).await.unwrap();
        let out = rd.answer(search("synthetic 4"), &api).await.text;
        assert!(out.contains("synthetic version 4"), "{out}");
        assert!(!out.contains(INDEX_BUILT), "{out}");
        std::fs::write(&index, b"{ not an index").unwrap();
        let out = rd.answer(search("synthetic"), &api).await.text;
        assert!(out.starts_with(INDEX_REBUILT), "{out}");
        // Enrolled since: the next search moves the index into sealed/, as
        // a rebuild, never a "first search"
        std::fs::create_dir_all(dir.join("sealed")).unwrap();
        assert!(index.exists(), "not removed until the next search");
        let out = rd.answer(search("synthetic"), &api).await.text;
        assert!(
            out.contains(INDEX_REBUILT) && !out.contains(INDEX_BUILT),
            "{out}"
        );
        assert!(!index.exists(), "moved");
        assert!(super::super::history_index::path(&dir).exists());
        // A search limit agentkit adjusted is said first
        let searched = rd
            .answer(
                A::Search {
                    query: "synthetic".into(),
                    limit: Some(99),
                },
                &api,
            )
            .await
            .text;
        assert!(searched.starts_with("Limit lowered to 30."), "{searched}");
    }

    /// An enrolled agent with a rebased fork: rows carry heads; the
    /// displaced head opens the version it holds, saying it is on a side
    /// line and naming its memory id; a `mem-` with a head's digits falls
    /// back to the head, with agentkit's note.
    #[tokio::test]
    async fn an_enrolled_agent_with_a_displaced_head() {
        let b = build(&Built {
            saves: 2,
            upload: 0,
            rotate: false,
            mode: Mode::Rebase,
            upload_rebased: false,
        })
        .await;
        let displaced: OutboxItem = std::fs::read_dir(b.dir.join("sealed/outbox"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "displaced"))
            .map(|p| serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap())
            .unwrap();
        let head = displaced.entry.entry_hash();
        let current = FsStorage::new(b.state_dir())
            .load_raw(b.id)
            .await
            .unwrap()
            .value;
        let now = current["soul"]["n"].as_u64().unwrap() as usize;
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, now, None);
        let out = rd.answer(log(), &b.api).await.text;
        assert!(out.contains("  head "), "{out}");
        assert!(!out.starts_with(LOCAL_ONLY), "{out}");
        // Where its versions are, said once a session, first
        assert!(
            out.starts_with("All ")
                || out.contains(" of your ") && out.contains("backed up on Agora"),
            "{out}"
        );
        let again = rd.answer(log(), &b.api).await.text;
        assert!(!again.contains("backed up on Agora"), "once: {again}");
        let short = short_head(&head);
        let out = rd.answer(show(vec![r(&short)]), &b.api).await.text;
        assert!(
            out.starts_with(&format!(
                "Head {short} is sealed, but set aside from your sealed history: your history \
                 goes on from another version; its memory is mem-"
            )),
            "{out}"
        );
        let out = rd
            .answer(show(vec![r(format!("mem-{short}"))]), &b.api)
            .await
            .text;
        assert!(
            out.contains("matches no memory id, but it is the start of head"),
            "{out}"
        );
    }

    /// A sealed version that can't be opened is a row of its own, by head,
    /// never given borrowed or empty content; asked for, it says so in the
    /// agent's words.
    #[tokio::test(start_paused = true)]
    async fn an_unopened_version_is_listed_not_shown() {
        let b = build(&Built {
            saves: 3,
            upload: 9,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
        })
        .await;
        // As a runner before agentkit 0.158 left sealed/
        crate::sealed::version::drop_acknowledged_blobs(&b.seal()).await;
        *b.api.fail.lock().unwrap() = Some("blob");
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, 4, None);
        let mut cache = HistoryCache::default();
        let h = super::super::history::resolve(&b.state_dir(), &b.keys, &b.api, b.id, &mut cache)
            .await
            .unwrap();
        let unopened: Vec<&Version> = h.versions.iter().filter(|v| v.unopened.is_some()).collect();
        assert!(!unopened.is_empty());
        let out = rd.answer(log(), &b.api).await.text;
        assert!(!out.contains("synthetic"), "{out}");
        for v in &unopened {
            let short = short_head(&v.heads().next().unwrap().entry_hash);
            let row = out
                .lines()
                .find(|l| l.contains(&format!("head {short}")))
                .unwrap_or_else(|| panic!("a row of its own: {out}"));
            assert!(row.contains("couldn't be opened just now"), "{row}");
            let said = rd.answer(show(vec![r(&short)]), &b.api).await.text;
            assert!(
                [NOT_FETCHED, super::super::version::UNREACHABLE]
                    .iter()
                    .any(|why| said.contains(&format!("couldn't be opened just now ({why})"))),
                "{said}"
            );
            assert!(!said.contains("synthetic"), "no content: {said}");
            // The resolver's own reason is the operator's, never shown
            assert!(!said.contains("blob"), "{said}");
            // Named by its local twin's memory: its id reaches it too
            if let Some(twin) = &v.twin_memory {
                let id = MemoryId::of(&keys(1).current, b.id, twin);
                let said = rd.answer(show(vec![r(id)]), &b.api).await.text;
                assert!(said.contains("couldn't be opened just now"), "{said}");
                assert!(!said.contains("No version"), "{said}");
            }
        }
    }

    /// No index is written while Agora can't be reached: it would lack
    /// the versions Agora holds.
    #[tokio::test(start_paused = true)]
    async fn no_index_is_written_while_agora_is_unreachable() {
        let b = build(&Built {
            saves: 3,
            upload: 9,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
        })
        .await;
        // As a runner before agentkit 0.158 left sealed/
        crate::sealed::version::drop_acknowledged_blobs(&b.seal()).await;
        *b.api.blob_delay.lock().unwrap() = Some(std::time::Duration::from_secs(3600));
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, 4, None);
        let out = rd.answer(search("synthetic"), &b.api).await.text;
        assert!(out.contains("synthetic"), "{out}");
        assert!(!super::super::history_index::path(&b.dir).exists());
        let out = rd.answer(log(), &b.api).await.text;
        assert!(out.contains(super::super::version::UNREACHABLE), "{out}");
    }

    /// An index built while Agora served is kept through a blip: the
    /// unopened versions' memories are still held.
    #[tokio::test(start_paused = true)]
    async fn a_blip_does_not_rebuild_the_index() {
        let b = build(&Built {
            saves: 3,
            upload: 9,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
        })
        .await;
        // As a runner before agentkit 0.158 left sealed/
        crate::sealed::version::drop_acknowledged_blobs(&b.seal()).await;
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, 4, None);
        let out = rd.answer(search("synthetic"), &b.api).await.text;
        assert!(out.starts_with(INDEX_BUILT), "{out}");
        let index = super::super::history_index::path(&b.dir);
        let written = std::fs::read(&index).unwrap();
        *b.api.fail.lock().unwrap() = Some("blob");
        let mut fresh = reader(&b.state_dir(), &b.keys, b.id, 4, None);
        let out = fresh.answer(search("synthetic"), &b.api).await.text;
        assert!(
            !out.contains(INDEX_REBUILT) && !out.contains(INDEX_BUILT),
            "{out}"
        );
        assert_eq!(std::fs::read(&index).unwrap(), written, "not rewritten");
    }

    /// A main line that can't be checked: agentkit says so first, only
    /// the local copies are rows, and no head is given.
    #[tokio::test]
    async fn an_unchecked_main_line_is_said() {
        let b = build(&Built {
            saves: 2,
            upload: 0,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
        })
        .await;
        let newest = b.seal().outbox().await.unwrap().pop().unwrap();
        let mut item = newest.clone();
        item.entry = item
            .entry
            .entry
            .clone()
            .sign(&agora_agentkit::crypto::generate_keypair().0);
        std::fs::write(
            b.dir.join(format!("sealed/outbox/{:020}.json", item.ord)),
            serde_json::to_vec(&item).unwrap(),
        )
        .unwrap();
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, 3, None);
        let out = rd.answer(log(), &b.api).await.text;
        assert!(out.starts_with(UNCHECKED), "{out}");
        assert!(!out.contains("  head "), "{out}");
        assert!(out.contains("in your context"), "{out}");
        let out = rd.answer(search("synthetic"), &b.api).await.text;
        assert!(out.starts_with(UNCHECKED), "{out}");
        // Every head held on the line is answered, never "not found"
        let mut heads = vec![b.seal().head().await.unwrap().unwrap().head.entry_hash];
        heads.extend(
            b.seal()
                .sent()
                .await
                .unwrap()
                .iter()
                .chain(b.seal().outbox().await.unwrap().iter())
                .map(|i| i.entry.entry_hash()),
        );
        for h in heads {
            let short = short_head(&h);
            let said = rd.answer(show(vec![r(&short)]), &b.api).await.text;
            assert!(
                said.contains("your sealed history couldn't be checked just now"),
                "{short}: {said}"
            );
            assert!(!said.contains("No version"), "{said}");
        }
    }

    /// `anchored` only for a head the inclusion record shows held.
    #[tokio::test]
    async fn anchored_only_where_the_inclusion_record_holds_it() {
        use super::super::inclusion::{Checked, Finding, InclusionFile};
        let b = build(&Built {
            saves: 2,
            upload: 9,
            rotate: false,
            mode: Mode::Plain,
            upload_rebased: false,
        })
        .await;
        let line = super::super::check::local_entries(&b.seal()).await.unwrap();
        let held = agora_agentkit::state::verify::HeadRef {
            entry_hash: line[2].entry_hash(),
            seq: line[2].entry.seq,
        };
        let wrong = agora_agentkit::state::verify::HeadRef {
            entry_hash: line[3].entry_hash(),
            seq: line[3].entry.seq,
        };
        let checked = |anc: &str, finding| Checked {
            anc_id: anc.parse().unwrap(),
            date: None,
            finding,
            at: Utc::now(),
            told: true,
            alerted: false,
        };
        InclusionFile {
            through: Some("ANC-2026-0004".parse().unwrap()),
            checked: vec![
                checked(
                    "ANC-2026-0003",
                    Finding::Holds {
                        held,
                        in_flight: false,
                    },
                ),
                checked(
                    "ANC-2026-0004",
                    Finding::Later {
                        held: wrong,
                        sealed_after: true,
                    },
                ),
            ],
        }
        .save(&b.dir)
        .unwrap();
        let mut rd = reader(&b.state_dir(), &b.keys, b.id, 3, None);
        let out = rd.answer(log(), &b.api).await.text;
        // The `Later` finding's head is in its anchor too, whatever the
        // finding says of where it belongs (review of agentkit 0.192.0)
        assert_eq!(out.matches("anchored in ").count(), 2, "{out}");
        let later = out
            .lines()
            .find(|l| l.contains(&short_head(&wrong.entry_hash)))
            .unwrap();
        assert!(later.contains("first anchored in ANC-2026-0004"), "{later}");
        assert!(!out.contains("in no anchor"), "{out}");
        assert!(
            out.contains(&format!("head {}  memory", short_head(&held.entry_hash)))
                || out.contains(&short_head(&held.entry_hash))
        );
        let row = out
            .lines()
            .find(|l| l.contains(&short_head(&held.entry_hash)))
            .unwrap();
        assert!(row.contains("anchored in ANC-2026-0003"), "{row}");
    }

    /// Each finding's leaf, by the table on agentkit's `AnchorLeaf`:
    /// every variant listed by an exhaustive match, so a new one fails to
    /// build here until it is placed
    #[test]
    fn judged_anchors_are_checked_only_where_their_leaf_is_known() {
        use super::super::inclusion::{Checked, Finding, Unchecked};
        use render::AnchorLeaf;
        let head = agora_agentkit::state::verify::HeadRef {
            entry_hash: Sha256Hex::from([7; 32]),
            seq: 1,
        };
        let other = Sha256Hex::from([9; 32]);
        let judged = |finding| {
            judged_anchor(&Checked {
                anc_id: "ANC-2026-0001".parse().unwrap(),
                date: chrono::NaiveDate::from_ymd_opt(2026, 10, 1),
                finding,
                at: Utc::now(),
                told: true,
                alerted: false,
            })
        };
        let every = [
            Finding::Holds {
                held: head,
                in_flight: false,
            },
            Finding::HoldsUnchecked {
                held: head,
                why: Unchecked::NoTimes,
            },
            Finding::NotIncluded,
            Finding::Unchecked {
                why: Unchecked::BeforeProofs,
            },
            Finding::Unchecked {
                why: Unchecked::Pruned,
            },
            Finding::Unchecked {
                why: Unchecked::Repudiated,
            },
            Finding::Unchecked {
                why: Unchecked::Contradictory,
            },
            Finding::Unchecked {
                why: Unchecked::NoTimes,
            },
            Finding::Missing { expected: head },
            Finding::Older {
                held: head,
                expected: head,
            },
            Finding::Later {
                held: head,
                sealed_after: true,
            },
            Finding::Later {
                held: head,
                sealed_after: false,
            },
            Finding::NotOnLine { entry_hash: other },
            Finding::NotTheLogs,
            Finding::DidNotCheck,
            Finding::Conflicting,
        ];
        for finding in every {
            let kind = finding.kind();
            // Exhaustive: a new variant doesn't build until placed
            let want = match &finding {
                Finding::Holds { .. }
                | Finding::HoldsUnchecked { .. }
                | Finding::Older { .. }
                | Finding::Later { .. } => AnchorLeaf::Head(head.entry_hash),
                Finding::NotOnLine { .. } => AnchorLeaf::Head(other),
                Finding::Missing { .. } => AnchorLeaf::Missing(head.entry_hash),
                Finding::NotIncluded
                | Finding::Unchecked { .. }
                | Finding::NotTheLogs
                | Finding::DidNotCheck
                | Finding::Conflicting => AnchorLeaf::Unknown,
            };
            let j = judged(finding);
            assert_eq!(j.leaf, want, "{kind}");
            assert_eq!(
                j.day,
                chrono::NaiveDate::from_ymd_opt(2026, 10, 1),
                "{kind}"
            );
        }
    }

    /// Through `Gauged`: the result is counted against the session's
    /// context; a call that can't be read says what the tool takes; with
    /// no key the tool refuses, plainly.
    #[tokio::test]
    async fn the_gauge_is_charged_and_refusals_are_plain() {
        use agora_agentkit::reactor::seed::Gauged;
        let root = crate::sealed::TestDir::new("memory-tool-gauge");
        let state_dir = root.join("state");
        let id = AgentId::new();
        let mut fs = FsStorage::new(&state_dir);
        fs.save_raw(id, version(1), None).await.unwrap();
        let ks = KeyStore::new(root.join("secrets"));
        let gauge = ContextGauge::default();
        let api: Arc<dyn SealedApi> = Arc::new(FakeApi::new());
        let mut tool = Gauged::new(
            MemoryTool::new(reader(&state_dir, &ks, id, 1, None), api.clone()),
            gauge.clone(),
        );
        assert_eq!(tool.definitions(), vec![MemoryInput::definition()]);
        let call = |input: serde_json::Value| Use::new(MEMORY_TOOL_NAME, input).with_id("toolu_1");
        let before = gauge.get();
        let result = tool
            .call(call(serde_json::json!({"request": {"action": "log"}})))
            .await;
        assert!(!result.is_error);
        assert!(gauge.get() > before, "counted");
        let result = tool
            .call(call(
                serde_json::json!({"command": "view", "path": "/memories"}),
            ))
            .await;
        assert!(result.is_error);
        // An empty query is refused at parse
        let result = tool
            .call(call(
                serde_json::json!({"request": {"action": "search", "query": " "}}),
            ))
            .await;
        assert!(result.is_error);

        let mut unkeyed = MemoryTool::new(MemoryReader::new(&state_dir, ks, id, None, None), api);
        let result = unkeyed
            .call(call(serde_json::json!({"request": {"action": "log"}})))
            .await;
        assert!(result.is_error);
        assert!(format!("{:?}", result.content).contains("couldn't be worked out"));
    }

    /// The local copies the chain left out are told once, by `log`: the
    /// count, never which; told again only when more are left out.
    #[tokio::test]
    async fn log_says_once_how_many_local_copies_were_left_out() {
        use crate::sealed::enroll::{LEFT_OUT, LeftOut, LeftOutFile, Unreadable};
        let root = crate::sealed::TestDir::new("memory-tool-left-out");
        let state_dir = root.join("state");
        let id = AgentId::new();
        let mut fs = FsStorage::new(&state_dir);
        fs.save_raw(id, version(1), None).await.unwrap();
        let ks = KeyStore::new(root.join("secrets"));
        let api: Arc<dyn SealedApi> = Arc::new(FakeApi::new());
        let mut r = reader(&state_dir, &ks, id, 1, None);
        let log = async |r: &mut MemoryReader| {
            let a = r
                .answer(
                    MemoryAction::Log {
                        before: None,
                        limit: None,
                    },
                    api.as_ref(),
                )
                .await;
            assert!(!a.error, "{}", a.text);
            a.text
        };
        assert!(
            !log(&mut r).await.contains("couldn't be read and"),
            "none left out"
        );
        let write = |n: usize| {
            let file = LeftOutFile {
                archives: (0..n)
                    .map(|i| LeftOut {
                        name: format!("state.2026010{i}T000000000Z.json"),
                        reason: Unreadable::NotJson,
                    })
                    .collect(),
            };
            std::fs::write(
                state_dir.join(id.to_string()).join("sealed").join(LEFT_OUT),
                serde_json::to_vec(&file).unwrap(),
            )
            .unwrap();
        };
        std::fs::create_dir_all(state_dir.join(id.to_string()).join("sealed")).unwrap();
        write(2);
        let text = log(&mut r).await;
        assert!(text.starts_with(&left_out_line(2)), "{text}");
        assert!(!log(&mut r).await.contains("couldn't be read, and"), "once");
        write(3);
        assert!(log(&mut r).await.starts_with(&left_out_line(3)));
        assert_eq!(
            left_out_line(1),
            "1 older file of your state on your operator's machine couldn't be read, and is not in \
         your sealed history."
        );
    }

    /// Where the sealed versions are, said in words true of each kind of
    /// agent: a never-uploader is never told of Agora holding anything,
    /// an uploader never that nothing is on Agora.
    #[test]
    fn the_uploads_line_by_kind_of_agent() {
        let line = |uploaded, local| uploads_line(Uploads { uploaded, local }, false);
        let up = |uploaded, local| uploads_line(Uploads { uploaded, local }, true);
        assert_eq!(line(0, 0), None);
        // An agent that doesn't upload: as its verdict says it
        assert_eq!(
            line(0, 4).unwrap(),
            "Your runner does not back up your sealed history on Agora, and its files show none \
             of its 4 versions ever backed up there."
        );
        // One that uploads, nothing sent yet
        assert_eq!(
            up(0, 1).unwrap(),
            "The 1 version of your sealed history is not backed up on Agora yet."
        );
        assert_eq!(
            up(1, 0).unwrap(),
            "The 1 version of your sealed history is backed up on Agora."
        );
        // The count no longer speaks of what it leaves out: `side_line`
        // does, only when there is some
        assert_eq!(
            up(5, 0).unwrap(),
            "All 5 versions of your sealed history are backed up on Agora."
        );
        // "Not uploaded yet" only for an agent that uploads
        assert_eq!(
            up(1, 1).unwrap(),
            "1 of the 2 versions of your sealed history is backed up on Agora; the other 1 is not \
             backed up yet."
        );
        assert_eq!(
            line(4, 2).unwrap(),
            "4 of the 6 versions of your sealed history are backed up on Agora; the other 2 are \
             not backed up."
        );
        for (n, after) in [(0, true), (0, false)] {
            assert_eq!(side_line(n, after), None);
        }
        assert_eq!(
            side_line(1, true).unwrap(),
            "Your runner also holds 1 sealed version on a line your sealed history no longer \
             continues from (for example, one of two lines that went separate ways from one \
             version); this tool labels it off your main line or set aside, and the count \
             above leaves it out."
        );
        assert_eq!(
            side_line(2, false).unwrap(),
            "Your runner also holds 2 sealed versions on a line your sealed history no longer \
             continues from (for example, one of two lines that went separate ways from one \
             version); this tool labels them off your main line or set aside."
        );
        for (uploaded, local) in [(0, 1), (0, 9)] {
            let t = line(uploaded, local).unwrap();
            // Particular to this line; the rest is the one banned list's
            // (`crate::sealed::text`)
            assert!(!t.contains("are uploaded"), "{t}");
            crate::sealed::text::assert_may_say(crate::sealed::text::To::Never, &t);
        }
        for (uploaded, local) in [(1, 0), (3, 0), (1, 1), (4, 2)] {
            let t = line(uploaded, local).unwrap().to_lowercase();
            assert!(!t.contains("none of") && !t.contains("nothing"), "{t}");
        }
        assert_eq!(
            prior_line(chrono::NaiveDate::from_ymd_opt(2026, 11, 12).unwrap()),
            "The copy of your memory from before the May 2026 loss is listed at the date the \
             copy stood; it was added to your sealed history on 2026-11-12."
        );
    }

    /// What `log` says once a session of where the versions are and when
    /// the pre-loss copy was added; what a head names of a fork resolved,
    /// a resume's aside and the pre-loss copy; a side line no longer said
    /// to be one "your operator rebased" when no rebase made it.
    #[test]
    fn sources_are_named_by_what_set_them_aside() {
        let agent = AgentId::new();
        let k = keys(1);
        let stamp = |day| at(day).unwrap();
        let h = History {
            versions: vec![
                held(
                    at(1),
                    vec![Source::ArchivedPrior {
                        head: head(1),
                        added: Some(stamp(9)),
                    }],
                    Some("before the loss\n"),
                ),
                held(at(2), vec![Source::Sealed { head: head(2) }], Some("two\n")),
                held(
                    at(3),
                    vec![Source::SideLine {
                        head: head(3),
                        resumed: Some(stamp(5)),
                    }],
                    Some("three\n"),
                ),
                held(
                    at(4),
                    vec![Source::SetAside {
                        head: head(4),
                        on: at(6),
                        by: SetAsideBy::Fork,
                    }],
                    Some("four\n"),
                ),
                held(
                    at(7),
                    vec![Source::SideLine {
                        head: head(7),
                        resumed: None,
                    }],
                    Some("seven\n"),
                ),
            ],
            left_out: Vec::new(),
            uploads: Some(Uploads {
                uploaded: 0,
                local: 2,
            }),
            marks: Vec::new(),
        };
        let view = View::new(h, &k, agent, &HashMap::new());
        let now = "two\n";
        let current = || view.current(MemoryId::of(&k.current, agent, now), now);
        // The count, then the three versions listed off the main line
        // (two side lines and one set aside), then the pre-loss copy
        assert_eq!(
            view.where_lines(false, None),
            [
                uploads_line(
                    Uploads {
                        uploaded: 0,
                        local: 2
                    },
                    false
                )
                .unwrap(),
                side_line(3, true).unwrap(),
                prior_line(stamp(9).date_naive()),
            ]
        );
        // A chain whose beginning is on record says when, first, where a
        // sealed version is dated before it
        let began = stamp(3).date_naive();
        let said = view.where_lines(false, Some(began));
        assert_eq!(said.len(), 4);
        assert_eq!(said[0], chain_began_line(began));
        // None is (a new agent's chain begins with its first save; the
        // pre-loss copy, dated 11-01, is not one): nothing said of it
        // (beta round of 2026-12-08, beta-backup)
        for day in [1, 2] {
            let said = view.where_lines(false, Some(stamp(day).date_naive()));
            assert_eq!(said.len(), 3, "{said:?}");
            assert!(!said.iter().any(|l| l.contains("began on")), "{said:?}");
        }
        let out = view.log(None, None, &current(), &render::LogFacts::default());
        assert!(!out.contains("your operator rebased"), "{out}");
        assert!(out.contains("sealed, off your main line"), "{out}");
        let said = view.show(&[r("030303030303")], None, current());
        assert!(
            said.starts_with(
                "Head 030303030303 was not backed up before backing up was stopped, or was \
                 saved while it was, and was set aside from your sealed history on \
                 2026-11-05 when your operator resumed it; it was not backed up; its memory is"
            ),
            "{said}"
        );
        let said = view.show(&[r("040404040404")], None, current());
        assert!(
            said.starts_with(
                "Head 040404040404 was set aside from your sealed history on 2026-11-06 when your \
                 operator resolved a fork in it, choosing the other line; its memory is"
            ),
            "{said}"
        );
        let said = view.show(&[r("070707070707")], None, current());
        assert!(
            said.starts_with(
                "Head 070707070707 is sealed, but set aside from your sealed history: your \
                 history goes on from another version;"
            ),
            "{said}"
        );
        let said = view.show(&[r("010101010101")], None, current());
        assert!(
            said.starts_with(
                "Head 010101010101 is the copy of your memory from before the May 2026 loss, \
                 added to your sealed history on 2026-11-09; its memory is"
            ),
            "{said}"
        );
    }

    fn head(n: u8) -> agora_agentkit::state::verify::HeadRef {
        agora_agentkit::state::verify::HeadRef {
            entry_hash: Sha256Hex::from([n; 32]),
            seq: u64::from(n),
        }
    }

    fn at(day: u32) -> Option<DateTime<Utc>> {
        use chrono::TimeZone;
        Some(Utc.with_ymd_and_hms(2026, 11, day, 21, 14, 0).unwrap())
    }

    fn held(at: Option<DateTime<Utc>>, sources: Vec<Source>, memory: Option<&str>) -> Version {
        Version {
            at,
            sources,
            state_hash: None,
            memory: memory.map(|m| Zeroizing::new(m.to_string())),
            twin_memory: None,
            erased: None,
            brought_back: None,
            stored_again: None,
            unopened: memory
                .is_none()
                .then(|| "couldn't be opened just now: GET /blob 503".into()),
        }
    }

    /// Every source the resolver finds, as agentkit rows: off the line,
    /// set aside with no date (last, "date unknown"), unopened (its own
    /// row, the resolver's reason never shown), and the current memory.
    fn synthetic() -> History {
        History {
            versions: vec![
                held(at(1), vec![Source::Sealed { head: head(1) }], Some("one\n")),
                held(
                    at(2),
                    vec![Source::OffLine { head: head(2) }],
                    Some("one\ntwo\n"),
                ),
                held(at(3), vec![Source::Sealed { head: head(3) }], None),
                held(
                    at(4),
                    vec![Source::Sealed { head: head(4) }, Source::Current],
                    Some("one\ntwo\nfour\n"),
                ),
                held(
                    None,
                    vec![Source::SetAside {
                        head: head(5),
                        on: None,
                        by: SetAsideBy::Rebase,
                    }],
                    Some("five\n"),
                ),
            ],
            left_out: Vec::new(),
            uploads: None,
            marks: Vec::new(),
        }
    }

    /// The copy from before the May loss is labelled as that, and the
    /// first real version isn't sized against it (beta-memory: a −449
    /// against the prior copy read as a loss).
    #[test]
    fn the_prior_copy_is_labelled_and_not_compared() {
        let agent = AgentId::new();
        let k = keys(1);
        let h = History {
            versions: vec![
                held(
                    at(1),
                    vec![Source::ArchivedPrior {
                        head: head(1),
                        added: None,
                    }],
                    Some("a much longer memory from before the loss\n"),
                ),
                held(
                    at(2),
                    vec![Source::Sealed { head: head(2) }],
                    Some("first\n"),
                ),
            ],
            left_out: Vec::new(),
            uploads: None,
            marks: Vec::new(),
        };
        let view = View::new(h, &k, agent, &HashMap::new());
        let now = "first\n";
        let current = view.current(MemoryId::of(&k.current, agent, now), now);
        let out = view.log(None, None, &current, &render::LogFacts::default());
        let rows: Vec<&str> = out.lines().collect();
        assert!(
            rows[1].contains("a copy from before a memory loss"),
            "{out}"
        );
        assert!(
            !rows[0].contains('\u{2212}'),
            "no delta across kinds: {out}"
        );
    }

    #[test]
    fn every_source_maps_onto_agentkit_rows() {
        let agent = AgentId::new();
        let k = keys(1);
        let view = View::new(synthetic(), &k, agent, &HashMap::new());
        let now = "one\ntwo\nfour\n";
        let current = view.current(MemoryId::of(&k.current, agent, now), now);
        let out = view.log(None, None, &current, &render::LogFacts::default());
        let rows: Vec<&str> = out.lines().collect();
        assert_eq!(rows.len(), 5, "{out}");
        assert!(rows[0].contains("head 040404040404") && rows[0].ends_with("← in your context"));
        assert!(
            rows[1].contains("head 030303030303")
                && rows[1].contains("couldn't be opened just now"),
            "{out}"
        );
        assert!(
            rows[2].contains("head 020202020202") && rows[2].contains("sealed, off your main line"),
            "{out}"
        );
        assert!(
            rows[4].contains("head 050505050505") && rows[4].contains("date unknown"),
            "{out}"
        );
        // The operator's reason never reaches the agent. Matched on its
        // request line, not "503": random memory ids (hex) contain "503"
        // about one run in a few hundred, which made this flaky.
        assert!(!out.contains("GET /blob"), "the operator's reason: {out}");
        // Asked for by head
        let said = view.show(&[r("030303030303")], None, current);
        assert!(
            said.contains(&format!("({NOT_FETCHED}); ask again later.")),
            "{said}"
        );
        let said = view.show(&[r("050505050505")], None, current);
        assert!(
            said.starts_with(&format!(
                "Head 050505050505 was set aside from your sealed history when your operator had \
                 your history go on from another version; its memory is {}.",
                MemoryId::of(&k.current, agent, "five\n")
            )),
            "{said}"
        );
        let said = view.show(&[r("020202020202")], None, current);
        assert!(
            said.starts_with(
                "Head 020202020202 is sealed, but set aside from your sealed history; your \
                 runner's files don't say why; its memory is mem-"
            ),
            "{said}"
        );

        // The memory in context whose sealed version couldn't be opened,
        // named by its local twin: still placed, still reachable by id
        let mut h = synthetic();
        h.versions[3].memory = None;
        h.versions[3].unopened = Some("couldn't be opened just now: 503".into());
        h.versions[3].twin_memory = Some(Zeroizing::new(now.to_string()));
        let view = View::new(h, &k, agent, &HashMap::new());
        let id = MemoryId::of(&k.current, agent, now);
        let current = view.current(id, now);
        assert_eq!(current.position, Some(0));
        let out = view.log(None, None, &current, &render::LogFacts::default());
        assert!(
            out.lines().next().unwrap().ends_with("← in your context"),
            "{out}"
        );
        let said = view.show(&[r(id)], None, current);
        assert!(said.contains("couldn't be opened just now"), "{said}");

        // Unchecked: only the runner's own copies are rows, no heads
        let mut h = synthetic();
        h.left_out.push(super::super::history::LeftOut {
            held: Held::MainLine,
            why: "no signing key to verify with".into(),
        });
        h.versions[3].sources = vec![Source::Current];
        let view = View::new(h, &k, agent, &HashMap::new());
        assert_eq!(view.seal, SealCheck::Unchecked);
        assert_eq!(view.rows.len(), 1);
        let current = CurrentMemory::new(MemoryId::of(&k.current, agent, now), now, &view.rows);
        let out = view.log(None, None, &current, &render::LogFacts::default());
        assert!(out.starts_with(UNCHECKED), "{out}");
        assert!(!out.contains("  head "), "{out}");
        let said = view.show(&[r("030303030303")], None, current);
        assert!(
            said.contains("your sealed history couldn't be checked just now"),
            "{said}"
        );
    }
}
