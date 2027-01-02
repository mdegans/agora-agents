//! What an operator may do with an agent's saved history (agora
//! `docs/design-memory-tombstones.md`): look for given words ([`look`]), ask
//! the agent ([`ask`]), erase whole versions ([`erase`]), and bring an
//! earlier one back ([`bring_back`]). Each with a reason the agent reads
//! ([`told`]), one agent at a time, under its session lock, and typed out by
//! a person at a terminal: no flag says yes.
//!
//! **We don't read our agents' memory** (`CLAUDE.md`). Other operators may
//! have to, so `memory-find` can show lines, and then the agent is told.
//!
//! **Nothing here logs, stores or prints words that were looked for**, and
//! only `memory-find --lines` prints any of a memory's text.

pub mod ask;
pub mod bring_back;
pub mod cli;
pub mod erase;
pub mod look;
pub mod plain;
pub mod prompt_logs;
pub mod recovered;
pub mod told;
pub mod words;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::str::FromStr;

use agora_agent_lib::act_to_sign::ActToSign;
use agora_agentkit::crypto::SigningKey;
use agora_agentkit::enums::StateEntryKind;
use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::{AgentId, OperatorId};
use agora_agentkit::operator_security::challenge::BindingSalt;
use agora_agentkit::reactor::seed::memory::short_head;
use agora_agentkit::reactor::{FsStorage, Storage as _};
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{
    ACT_VERSION, ActProof, ActReason, Deed, SealedStateAct, SignedStateAct, StateAct,
};
use agora_agentkit::state::outbox::{AgoraOutbox, Drained};
use agora_agentkit::state::storage::{
    AgentSeal, EraseApi, EraseError, Recovery, SealKeys, SealLock, plaintext_hash,
};
use agora_agentkit::state::verify::{HeadRef, TrustedKeys};
use anyhow::Context as _;

use super::api::SealedApi;
use super::version::Reach;
use super::{KeyStore, SealedEnrolment};

/// Refused before anything is done: the reason says the thing itself.
const WORDS_IN_REASON: &str = "the reason holds the words themselves. The agent reads \
     it, and it is kept for good, so say what it was without repeating it. Nothing was changed";

const ERASE: &str = "memory-erase";
const RESTORE: &str = "memory-restore";

/// The command that finishes what is written in `sealed/erasing.json`, if
/// anything is. While it is, nothing of the agent is sealed.
pub async fn under_way(seal: &AgentSeal) -> std::io::Result<Option<&'static str>> {
    if !seal.is_erasing().await? {
        return Ok(None);
    }
    Ok(Some(if erase::is_pending(seal)? {
        ERASE
    } else if bring_back::is_pending(seal)? {
        RESTORE
    } else {
        // Its own erases, written again on a line that changed
        "sealed-accept --rebase"
    }))
}

/// Whether an operator's command left something here that a start has to look
/// at before the agent runs.
pub async fn left_something(seal: &AgentSeal) -> bool {
    // Unreadable counts as there
    seal.is_erasing().await.unwrap_or(true)
        || erase::is_pending(seal).unwrap_or(true)
        || bring_back::is_pending(seal).unwrap_or(true)
        || told::is_damaged(seal.dir().parent().unwrap_or(seal.dir()))
}

/// Keep `path`, which doesn't parse, under another name, so that nothing stops
/// at it: its name now.
fn set_aside(path: &Path) -> anyhow::Result<String> {
    let at = chrono::Utc::now().format(crate::sealed::STAMP_FORMAT);
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let name = format!("{stem}.damaged.{at}.json");
    std::fs::rename(path, path.with_file_name(&name))
        .with_context(|| format!("setting {} aside", path.display()))?;
    Ok(name)
}

/// An agent's history as the last steps of a command read it.
pub struct Here<'a> {
    pub id: AgentId,
    pub state_dir: &'a Path,
    pub agent_dir: &'a Path,
    pub seal: &'a AgentSeal,
    pub k: &'a SealKeys,
    pub trusted: &'a TrustedKeys,
    pub keys: &'a KeyStore,
    pub api: &'a dyn SealedApi,
}

impl Here<'_> {
    /// The main line to the head, verified, with what another machine wrote.
    async fn line(&self) -> anyhow::Result<Vec<SignedStateEntry>> {
        let head = self
            .seal
            .head()
            .await?
            .context("sealed/head.json is missing")?;
        super::version::verified_line(self.seal, self.keys, self.api, self.id, &head).await
    }
}

/// `finish_erase` stopped, and what was begun is still there.
fn unfinished(e: EraseError, command: &str) -> anyhow::Error {
    let more = match e.passes() {
        true => "",
        false => {
            ". Should it say the same again: the runner's next start keeps what Agora took, and \
             drops the rest"
        }
    };
    anyhow::Error::new(e).context(format!(
        "it is begun and not finished. The agent has no session until it is: run `{command}` for \
         it again{more}"
    ))
}

/// Said once an erase made elsewhere was settled here by a command.
const SEEN_TO: &str = "An erase made elsewhere was found in its history, and is seen to here now. \
     Where it says below that nothing was changed, that is apart from this.";

/// The state would be lost if another took its place.
const NOT_SAVED: &str = "the agent's state now is in no version of its history: it was written \
     unsealed. Let the runner load the agent first, whose next session saves it, and then run this \
     again. Nothing was changed";

/// What a command works with.
pub struct Env<'a> {
    pub state_dir: &'a Path,
    pub keys: &'a KeyStore,
    pub api: &'a dyn SealedApi,
    pub outbox: &'a AgoraOutbox<SealedEnrolment>,
    /// Where the memories recovered from May 2026 are, if the configuration
    /// given says so ([`recovered`]).
    pub recovered: Option<&'a crate::consent::memory_restore::RestoreOffer>,
    /// Where the runner's logs are, for what an erase asks of them.
    pub logs: Option<&'a prompt_logs::Dirs>,
}

/// Something the operator has to know, said once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Note {
    /// What it is about, where it would be found again at the next start: kept
    /// once it was said ([`mark_said`]). `None`: it can't come again.
    pub key: Option<String>,
    pub text: String,
}

impl std::fmt::Display for Note {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl From<String> for Note {
    fn from(text: String) -> Self {
        Self { key: None, text }
    }
}

impl Note {
    fn about(what: &str, hash: &Sha256Hex, text: String) -> Self {
        Self {
            key: Some(format!("{what}:{}", hash.to_hex())),
            text,
        }
    }
}

/// `sealed/erase/said.json`: the keys of [`Note`]s the operator was told.
const SAID: &str = "said.json";

fn said(agent_dir: &Path) -> std::collections::BTreeSet<String> {
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    // Unreadable: said once more, which is the harmless side
    std::fs::read(sealed.join(erase::DIR).join(SAID))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// Whether the operator was told of it before.
fn was_said(agent_dir: &Path, note: &Note) -> bool {
    note.key
        .as_ref()
        .is_some_and(|key| said(agent_dir).contains(key))
}

/// The operator was told: a mail went out, or it was printed for them.
pub fn mark_said(agent_dir: &Path, note: &Note) -> anyhow::Result<()> {
    let Some(key) = &note.key else {
        return Ok(());
    };
    let mut all = said(agent_dir);
    if !all.insert(key.clone()) {
        return Ok(());
    }
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    crate::sealed::write_private(
        &sealed.join(erase::DIR).join(SAID),
        &serde_json::to_vec_pretty(&all)?,
    )
    .context("writing down what the operator was told")
}

/// `sealed/erase/at_work.json`, while a command holds the agent: left behind
/// by one that was killed, and taken away by whoever has the agent next.
const AT_WORK: &str = "at_work.json";

#[derive(serde::Serialize, serde::Deserialize)]
struct AtWork {
    since: chrono::DateTime<chrono::Utc>,
    /// The runner's starts that found the agent held by it, each by a number
    /// of its own.
    #[serde(default)]
    starts: std::collections::BTreeSet<i64>,
}

fn at_work_path(agent_dir: &Path) -> PathBuf {
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    sealed.join(erase::DIR).join(AT_WORK)
}

fn begin_work(agent_dir: &Path) -> anyhow::Result<()> {
    let at_work = AtWork {
        since: chrono::Utc::now(),
        starts: Default::default(),
    };
    crate::sealed::write_private(&at_work_path(agent_dir), &serde_json::to_vec(&at_work)?)
        .context("writing down that a command holds the agent")
}

/// Whoever holds the agent's session lock now is no command: what a killed one
/// left behind goes.
pub fn end_work(agent_dir: &Path) {
    match std::fs::remove_file(at_work_path(agent_dir)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => tracing::warn!(
            agent_dir = %agent_dir.display(),
            error = %e,
            "what says that a command holds the agent couldn't be removed"
        ),
        _ => {}
    }
}

/// A runner's `start` found the agent held by another process. `Some`, once,
/// at the second start that finds the same command there: a command left at
/// its prompt keeps the agent out of every run, and nothing else would say so.
/// `None` where a session holds it.
pub fn kept_out(agent_dir: &Path, start: i64) -> Option<String> {
    let path = at_work_path(agent_dir);
    let mut at_work: AtWork = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
    if !at_work.starts.insert(start) {
        return None;
    }
    if let Err(e) = serde_json::to_vec(&at_work)
        .map_err(anyhow::Error::from)
        .and_then(|b| Ok(crate::sealed::write_private(&path, &b)?))
    {
        tracing::warn!(error = %format!("{e:#}"), "counting the starts a command keeps an agent out of");
    }
    (at_work.starts.len() == 2).then(|| {
        format!(
            "An operator's command (`memory-find`, `memory-erase` or `memory-restore`) has held \
             this agent since {}, so it has no session until that ends. If it waits at its \
             prompt, answer it or stop it: stopped there, nothing was changed",
            at_work.since.format("%Y-%m-%d %H:%M UTC")
        )
    })
}

/// The person at the terminal.
pub trait Hand: Send + Sync {
    fn say(&self, text: &str);
    /// Whether they typed exactly `phrase`.
    fn types(&self, phrase: &str) -> anyhow::Result<bool>;
}

/// Whoever signs for the operator. The runner holds no operator's key.
// async_trait marks each boxed future `#[must_use]`, which it already is
#[allow(clippy::double_must_use)]
#[async_trait::async_trait]
pub trait Signs: Send + Sync {
    /// The proof of `asked`'s act. Checked by whoever asked.
    async fn sign(&self, asked: &ActToSign) -> anyhow::Result<ActProof>;
}

/// The operator, as an act names and signs it.
pub struct Operator<'a> {
    pub id: OperatorId,
    pub signs: &'a dyn Signs,
}

impl Operator<'_> {
    /// Have `deed` signed. A hardware key may wait for its touch here.
    async fn sign(
        &self,
        agent: AgentId,
        deed: Deed,
        reason: &ActReason,
        signers: &super::acts::Signers,
    ) -> anyhow::Result<SealedStateAct> {
        let salt = BindingSalt::random();
        let act = StateAct {
            agora_state_act: ACT_VERSION,
            agent_id: agent,
            operator_id: self.id,
            signed_at: chrono::Utc::now().timestamp(),
            deed,
            reason_sha256: reason.hash(&salt),
        };
        let asked = ActToSign {
            act,
            reason: reason.clone(),
            salt,
        };
        asked.check()?;
        let proof = self
            .signs
            .sign(&asked)
            .await
            .context("the act wasn't signed, and nothing was changed")?;
        let signed = SignedStateAct {
            act: asked.act,
            proof,
        };
        signers.check(&signed)?;
        Ok(SealedStateAct::new(signed, asked.reason, asked.salt)?)
    }
}

/// A version as an operator names it: its number, or the start of its head
/// where two lines have one of that number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionName {
    Seq(u64),
    Head(String),
}

impl FromStr for VersionName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim().to_ascii_lowercase();
        if s.len() < 10
            && let Ok(seq) = s.parse()
        {
            return Ok(Self::Seq(seq));
        }
        match (8..=64).contains(&s.len()) && s.chars().all(|c| c.is_ascii_hexdigit()) {
            true => Ok(Self::Head(s)),
            false => Err("a version's number, or 8 or more of its head's hex digits".into()),
        }
    }
}

impl std::fmt::Display for VersionName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Seq(n) => write!(f, "{n}"),
            Self::Head(h) => f.write_str(h),
        }
    }
}

impl VersionName {
    /// The one of `all` it names.
    fn among(&self, all: &[HeadRef]) -> anyhow::Result<HeadRef> {
        let named: Vec<&HeadRef> = all
            .iter()
            .filter(|h| match self {
                Self::Seq(n) => h.seq == *n,
                Self::Head(p) => h.entry_hash.to_hex().starts_with(p.as_str()),
            })
            .collect();
        match named[..] {
            [one] => Ok(*one),
            [] => anyhow::bail!("there is no version {self} here. Nothing was changed"),
            _ => anyhow::bail!(
                "{self} names {} versions, on lines that went separate ways: name one by its \
                 head: {}. Nothing was changed",
                named.len(),
                listed(&named.into_iter().copied().collect::<Vec<_>>())
            ),
        }
    }
}

/// `5 (head 0123…), 7 (head …)`.
fn listed(heads: &[HeadRef]) -> String {
    let all: Vec<String> = heads
        .iter()
        .map(|h| format!("{} (head {})", h.seq, short_head(&h.entry_hash)))
        .collect();
    all.join(", ")
}

/// An agent, held for one command: no session of it runs, and none starts.
struct Agent {
    id: AgentId,
    dir: PathBuf,
    seal: AgentSeal,
    keys: SealKeys,
    signing: SigningKey,
    trusted: TrustedKeys,
    reach: Reach,
    _session: super::session::SessionLock,
}

impl Drop for Agent {
    /// Before the session lock goes, which is a field.
    fn drop(&mut self) {
        end_work(&self.dir);
    }
}

impl Agent {
    /// Refused for whatever isn't a chained agent's directory with its keys.
    async fn take(env: &Env<'_>, id: AgentId) -> anyhow::Result<Self> {
        let dir = env.state_dir.join(id.to_string());
        let seal = AgentSeal::new(&dir, id);
        let known = super::known_chained(&dir)
            && std::fs::exists(dir.join("state.json"))?
            && !seal.has_legacy_marker().await?;
        anyhow::ensure!(
            known,
            "{} isn't the directory of an agent whose saves this runner seals (a `state.json`, \
             and `sealed/chained`): nothing was read or changed",
            dir.display()
        );
        super::session::no_session(env.state_dir, id, true)?;
        let session = super::session::agent_lock(env.state_dir, id)?;
        super::session::no_session(env.state_dir, id, true)?;
        let this = Self {
            keys: env
                .keys
                .seal_keys(id)
                .context("no sealing keys for the agent: nothing was changed")?,
            signing: env
                .keys
                .signing(id)
                .context("no signing key for the agent: nothing was changed")?,
            trusted: env
                .keys
                .trusted(id)?
                .context("no signing key to verify the agent's history with")?,
            reach: super::version::reach(&dir, env.keys, id),
            id,
            dir,
            seal,
            _session: session,
        };
        // Last: from here on its end takes the file away
        begin_work(&this.dir)?;
        Ok(this)
    }

    fn here<'a>(&'a self, env: &Env<'a>) -> Here<'a> {
        Here {
            id: self.id,
            state_dir: env.state_dir,
            agent_dir: &self.dir,
            seal: &self.seal,
            k: &self.keys,
            trusted: &self.trusted,
            keys: env.keys,
            api: env.api,
        }
    }

    /// Set aside what an earlier command left damaged, and go on from the
    /// history: before anything else a command does.
    async fn mended(&self, env: &Env<'_>, hand: &dyn Hand) -> anyhow::Result<()> {
        super::version::mend_elsewhere(&self.seal, env.keys, env.api, self.id).await;
        let h = self.here(env);
        let mut notes = Vec::new();
        let mended = erase::mend(&h, &mut notes).await;
        self.tell(&notes, hand)?;
        mended?;
        // Nothing of it is asked of anybody
        if let Some(cleared) = erase::settle_cleared(&h).await? {
            self.tell(&[cleared], hand)?;
        }
        Ok(())
    }

    /// Print what the operator has to know, each once.
    fn tell(&self, notes: &[Note], hand: &dyn Hand) -> anyhow::Result<()> {
        for note in notes.iter().filter(|n| !was_said(&self.dir, n)) {
            hand.say(&note.text);
            mark_said(&self.dir, note)?;
        }
        Ok(())
    }

    /// The main line to the head, verified.
    async fn line(&self, env: &Env<'_>) -> anyhow::Result<Vec<SignedStateEntry>> {
        let head = self
            .seal
            .head()
            .await?
            .context("the agent's sealed/head.json is missing: `sealed-restore` comes first")?;
        super::version::verified_line(&self.seal, env.keys, env.api, self.id, &head).await
    }

    async fn state(&self, env: &Env<'_>) -> anyhow::Result<serde_json::Value> {
        Ok(FsStorage::new(env.state_dir)
            .load_raw(self.id)
            .await
            .context("the agent's state won't load")?
            .value)
    }

    /// Refuse while anything of the agent's waits for its operator, or for
    /// another command to finish: what would be written could go on the wrong
    /// line, or never be sent.
    async fn settled(&self, env: &Env<'_>) -> anyhow::Result<()> {
        let id = self.id;
        let wait = |what: &str, then: &str| {
            anyhow::anyhow!("agent {id} {what}: {then} first. Nothing was changed")
        };
        if self.seal.is_refused().await? {
            return Err(wait(
                "is refused",
                "settle that (`sealed-accept` or `sealed-restore`)",
            ));
        }
        let head = self.seal.head().await?;
        if head.is_some_and(|h| !h.displaced.is_empty()) {
            return Err(wait(
                "has a fork in its history",
                "`sealed-accept --keep` or `--rebase` comes",
            ));
        }
        if super::lost::pending(&self.seal)?.is_some() {
            return Err(wait(
                "has a `sealed-accept` that was cut short",
                "run that again",
            ));
        }
        if let Some(command) = under_way(&self.seal).await? {
            return Err(wait(
                "has an erase or a restore that isn't finished",
                &format!("finish it (`{command}`)"),
            ));
        }
        // Finished, and the agent not told yet
        for (command, waits) in [
            (ERASE, erase::is_pending(&self.seal)?),
            (RESTORE, bring_back::is_pending(&self.seal)?),
        ] {
            if waits {
                return Err(wait(
                    "has an erase or a restore whose last steps aren't done",
                    &format!("run `{command}` again, or start the runner,"),
                ));
            }
        }
        if super::enroll::is_resuming(&self.dir)? {
            return Err(wait(
                "has a `sealed-enroll --resume` that was cut short",
                "run that again",
            ));
        }
        if env.keys.pending_rotation(id)?.is_some() {
            return Err(wait("has a key rotation under way", "finish `rotate-keys`"));
        }
        if let m @ (super::uploading::Marker::Contradictory(_)
        | super::uploading::Marker::Unreadable(_)) =
            super::uploading::state(&self.dir, env.keys, id)
        {
            tracing::warn!(agent_id = %id, marker = ?m, "an operator's command stopped at it");
            return Err(wait(
                "has an uploading marker in doubt",
                "`sealed-stop` or `sealed-enroll --opt-in` settles that",
            ));
        }
        let data_dir = env.state_dir.parent().unwrap_or(env.state_dir);
        super::roster::ready(data_dir, env.state_dir)
            .await
            .map_err(|e| anyhow::anyhow!("the sealed roster: {e}. Way out: {}", e.way_out()))?;
        Ok(())
    }

    /// The state here must be the last sealed one, a save cut short finished
    /// first, as the runner's start does.
    async fn saved(&self, env: &Env<'_>, lock: &SealLock) -> anyhow::Result<()> {
        let now = plaintext_hash(&self.state(env).await?);
        match self.seal.recover_locked(lock, Some(&now)).await? {
            Recovery::Intact(_) | Recovery::Committed(_) => Ok(()),
            Recovery::SealFailed(..) => anyhow::bail!("agent {}: {NOT_SAVED}", self.id),
            other => {
                tracing::warn!(agent_id = %self.id, found = ?other, "not its last sealed state");
                anyhow::bail!(
                    "agent {}'s state now is in no version of its history. Start the runner first: \
                     as it loads the agent it says why, and what to do. Then run this again. \
                     Nothing was changed",
                    self.id
                )
            }
        }
    }

    /// Whether `version` is erased by the operator's order
    /// ([`super::acts::erasure_of`]).
    async fn erasure(
        &self,
        signers: &super::acts::Signers,
        line: &[SignedStateEntry],
        aside: &agora_agentkit::state::storage::SetAside,
        version: &HeadRef,
    ) -> super::acts::Erasure {
        super::acts::erasure_of(
            &self.seal,
            &self.keys,
            signers,
            line,
            aside,
            &version.entry_hash,
        )
        .await
    }

    /// Refuse with `off` unless Agora says that it takes an operator's acts
    /// (`what`) now, before anybody types or touches anything. For every
    /// agent, also one whose saves stay here (not `uploads`): they are
    /// switched on for all or for none.
    async fn acts_are_on(
        &self,
        env: &Env<'_>,
        uploads: bool,
        what: &str,
        off: &'static str,
        hand: &dyn Hand,
    ) -> anyhow::Result<()> {
        if !uploads {
            hand.say(&format!(
                "Asking Agora whether {what} are switched on. That names the agent, whose history \
                 is kept only here; nothing of the history is sent."
            ));
        }
        let takes = env.api.takes_acts(self.id, &self.signing).await;
        let takes = takes.map_err(|e| {
            anyhow::anyhow!(
                "Agora couldn't be asked whether it takes {what}, so nothing is begun and nothing \
                 was changed: {e}"
            )
        })?;
        anyhow::ensure!(takes, off);
        Ok(())
    }

    /// Agora, for an agent that uploads.
    fn erases<'a>(
        &'a self,
        env: &Env<'a>,
    ) -> anyhow::Result<Option<Box<dyn EraseApi + Send + 'a>>> {
        match self.reach {
            Reach::Uploads => env
                .api
                .erases(self.id, &self.signing)
                .map(Some)
                .map_err(anyhow::Error::msg),
            _ => Ok(None),
        }
    }

    /// Finish a save that was cut, whatever else the state is found to be: to
    /// go on with something begun, which may be about to replace it.
    async fn recovered(&self, env: &Env<'_>) -> anyhow::Result<()> {
        let now = plaintext_hash(&self.state(env).await?);
        self.seal.recover(Some(&now)).await?;
        Ok(())
    }

    /// With something of a command's still written down and nothing under way:
    /// have Agora say what it took of it, which is recorded here, so that the
    /// last steps go by that. It may have been given up at a start when Agora
    /// refused to answer.
    async fn agora_says(&self, env: &Env<'_>, agora: Option<&dyn EraseApi>) -> anyhow::Result<()> {
        if !erase::is_pending(&self.seal)? && !bring_back::is_pending(&self.seal)? {
            return Ok(());
        }
        self.recovered(env).await?;
        let signers = super::acts::Signers::of(env.api);
        self.seal
            .finish_erase(
                &self.keys,
                agora,
                &self.trusted,
                signers.operator(),
                &mut FsStorage::new(env.state_dir),
                false,
            )
            .await
            .context(
                "an erase or a restore was begun before, and what became of it has to be known \
                 first. Nothing was changed",
            )?;
        self.rostered(env).await
    }

    /// `AgentSeal::erase_ready`, and first what a start does where the line
    /// has an erase nobody saw to here (another machine's, after a rebase):
    /// its content is fetched, or nothing could be worked out from the line.
    async fn ready(
        &self,
        env: &Env<'_>,
        agora: Option<&dyn EraseApi>,
        hand: &dyn Hand,
    ) -> anyhow::Result<agora_agentkit::state::storage::EraseReady> {
        let ready = async || {
            let ready = self.seal.erase_ready(agora, &self.trusted).await;
            ready.context("nothing was changed")
        };
        let now = ready().await?;
        if !erase::has_unsettled(&self.seal, &now.line) {
            return Ok(now);
        }
        let mut notes = Vec::new();
        let (dir, keys) = (env.state_dir, env.keys);
        let done = erase::at_start(dir, keys, env.api, self.id, true, true, &mut notes).await;
        // It took the sign of this command for a killed one's
        begin_work(&self.dir)?;
        let settled = matches!(done, erase::AtStart::Settled(_));
        match done {
            erase::AtStart::Settled(more) | erase::AtStart::HeldUp { notes: more, .. } => {
                notes.extend(more)
            }
            erase::AtStart::Nothing | erase::AtStart::Busy => {}
            erase::AtStart::Dropped(why)
            | erase::AtStart::NotOrdered(why)
            | erase::AtStart::Unfinished(why) => {
                self.tell(&notes, hand)?;
                anyhow::bail!(
                    "its history has an erase made elsewhere, which has to be finished here \
                     first, and wasn't: {why}"
                );
            }
        }
        self.tell(&notes, hand)?;
        let now = ready().await?;
        let signers = super::acts::Signers::of(env.api);
        let missing = super::check::missing(&self.seal, &now.line, keys, &signers).await;
        if !missing.is_empty() {
            let files: Vec<String> = now
                .line
                .iter()
                .filter(|e| missing.iter().any(|m| m.entry_hash == e.entry_hash()))
                .filter_map(|e| {
                    let what = match e.entry.kind {
                        StateEntryKind::Deleted => "the reason of an erase",
                        StateEntryKind::Reencoded => "a version stored again for an erase",
                        _ => "a version",
                    };
                    let blob = e.entry.blob.as_ref()?.sha256.to_hex();
                    Some(format!("  {blob}: {what}, entry {}", e.entry.seq))
                })
                .collect();
            anyhow::bail!(
                "its history has an erase made elsewhere, and {} of the sealed files that it needs \
                 aren't on this machine, and Agora didn't give them now:\n{}\nIf Agora can't be \
                 reached, or has a fault, try again later. If it has lost them, that won't help: \
                 put them back, under these names, into {} from a backup of the agent's directory \
                 on the machine where the erase was made, or of Agora's store. Then run this \
                 again. Nothing was begun",
                missing.len(),
                files.join("\n"),
                self.seal.dir().join("blobs").display()
            );
        }
        if settled {
            hand.say(SEEN_TO);
        }
        Ok(now)
    }

    /// Send what waits; refuse if any of it still does.
    async fn all_sent(&self, env: &Env<'_>) -> anyhow::Result<()> {
        if self.seal.outbox().await?.is_empty() {
            return Ok(());
        }
        match self.send(env).await {
            Ok(Drained::Ran(r)) if r.waiting == 0 => Ok(()),
            Ok(other) => anyhow::bail!(
                "what the agent saved last has to be on Agora first, and wasn't taken: {other:?}. \
                 Nothing was changed"
            ),
            Err(e) => anyhow::bail!(
                "what the agent saved last has to be on Agora first: {e}. Nothing was changed"
            ),
        }
    }

    /// Record the head for the start check.
    async fn rostered(&self, env: &Env<'_>) -> anyhow::Result<()> {
        let head = self.seal.head().await?.map(|h| h.head);
        super::roster::replace_for(env.state_dir, self.id, head).await
    }

    /// Send what waits, if the agent uploads. Not under its `sealed/lock`:
    /// the upload takes that.
    async fn send(&self, env: &Env<'_>) -> Result<Drained, String> {
        let mut baseline = super::receipts::baseline(&self.dir, self.id).await;
        super::receipts::drain(env.outbox, &self.dir, self.id, &mut baseline)
            .await
            .map_err(|e| e.to_string())
    }
}

/// The versions among `heads` with these hashes.
fn heads_of(heads: &[HeadRef], hashes: &[Sha256Hex]) -> Vec<HeadRef> {
    heads
        .iter()
        .filter(|h| hashes.contains(&h.entry_hash))
        .copied()
        .collect()
}

/// `text` for a terminal: a memory may hold what moves the cursor or hides
/// a line.
fn for_terminal(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\t' => ' ',
            c if c.is_control() => '\u{fffd}',
            '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {
                '\u{fffd}'
            }
            c => c,
        })
        .collect()
}
