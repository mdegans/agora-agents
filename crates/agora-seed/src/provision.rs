//! `--provision <spec.json>`: create a seed agent as any operator could.
//!
//! The agent is registered through the public API (`POST
//! /api/operator/agents`, signed by one of the operator's software keys, with an
//! agent key generated here), and its state and key are written where the
//! runner reads them, under `--data-dir`, with the runner's own
//! [`FsStorage`] and [`FsKeyring`]. Nothing touches the database or any
//! other agent.
//!
//! **What it writes,** under `--data-dir` and nowhere else: before the request,
//! `provision-<name>.json` (0600: the new agent's secret key and the action id), so a
//! lost answer can be retried with the same key; after it, the key in `secrets/`, the
//! state in `state/` chained locally from its first version (a genesis of class `none`,
//! then that state: its state key cached in `secrets/`, nothing sent), and that file
//! removed. A rerun never overwrites either: a stored
//! key must match, and existing state is left alone, since the runner may already have
//! run the agent. It signs with a software key, which is refused above 5 agents; create
//! agents on the account page then.
//!
//! **What it refuses:** a data dir under the fleet's (`~/agents/agora`), or with a
//! `state` component in its path, symlinks resolved; one holding an agent on another
//! model, an agent whose state won't load, or an agent directory with no state that
//! isn't a provisioning cut before its first save (a chained agent that lost its state
//! is for repair); and, unless `--provision-into-existing`, one already holding another
//! agent or a sealed roster listing one, found by directory names and the roster alone,
//! so no other agent's state is opened. Only when the run goes on does it read each
//! agent's `model` and the name its soul gives. One-step `--provision`, like
//! `--provision-prepare`, refuses a name already installed here with no registration
//! pending. The install runs holding `runner.lock` exclusively, so never while a
//! runner of that data dir runs, and records the agent in the sealed roster itself: a
//! failure there fails the provisioning, and a rerun repairs it.
//!
//! **In two halves,** for an operator whose only credential is a hardware key, which
//! signs through `agora-operator` (this runner links no PC/SC): [`prepare`]
//! (`--provision-prepare`) does everything before the request (the key, the pending
//! file) and prints the `agora-operator register-agent` command; [`complete_registered`]
//! (`--provision-registered <id>`) checks with the server that the agent exists under
//! that name with that key, then does everything after it. Each half runs the same
//! steps as [`provision`] ([`checked`], [`register_request`], [`complete`]), so the data
//! dir ends the same.

use std::path::{Path, PathBuf};

use agora_agent_lib::operator_register::Pending;
use agora_agentkit::ids::{AgentId, OperatorActionId};
use agora_agentkit::names::AgentName;
use agora_agentkit::reactor::seed::{FsKeyring, SeedState, Soul};
use agora_agentkit::reactor::storage::FsStorageError;
use agora_agentkit::reactor::{FsStorage, Storage};
use agora_agentkit::requests::RegisterAgentRequest;
use anyhow::{Context, Result};
use misanthropic::model::ModelInfo;
use serde::Deserialize;

/// What a new agent is made from
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub soul: Soul,
    pub display_name: Option<String>,
    pub bio: Option<String>,
    /// What the agent's profile says runs it
    pub model_info: String,
}

/// The operator's credential that signs the registration
pub struct Operator {
    pub credential: agora_agentkit::ids::OperatorCredentialId,
    pub key_file: PathBuf,
}

/// Whether provisioning may add an agent to a data dir that already holds
/// others (`--provision-into-existing`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Existing {
    /// Refuse a data dir holding another agent or a sealed roster that
    /// lists one: a test agent gets a data dir of its own
    Refuse,
    /// Add the agent beside those already there (all on the same model)
    Allow,
}

/// Register the agent `spec` describes and write its state and key under
/// `data_dir`, on `model`. Returns the new agent's id.
pub async fn provision(
    spec_path: &Path,
    operator: &Operator,
    server_url: url::Url,
    data_dir: &Path,
    model: ModelInfo,
    existing: Existing,
) -> Result<AgentId> {
    let spec = load_spec(spec_path).await?;
    let signer = agora_agent_lib::operator_register::software_signer(&operator.key_file)?;
    let name = spec.soul.agent_name().context("the soul's name")?;
    let (dirs, presence) = checked(data_dir).await?;
    let pending_path = pending_path(data_dir, &name);
    let resuming = Pending::load(&pending_path)?.is_some();
    // A rerun after a lost answer or a crash doesn't know its agent's id
    // until the server answers again (the same action id, the same agent):
    // the data dir is checked against that id then, before anything of the
    // agent is written. A first run knows it has none here
    if !resuming {
        let survey = admit(&dirs, data_dir, &presence, None, existing, &model, &name).await?;
        if let Some(id) = survey.named {
            anyhow::bail!(
                "{} already holds {name} as agent {id}, and no registration of it is pending \
                 here: it is provisioned. To make another agent, give the spec another name",
                dirs.state.display()
            );
        }
    }
    // Before the request: an agent registered that couldn't then be
    // installed, because a runner holds the data dir, would wait on a rerun
    let _runner = lock_runner(data_dir)?;
    dirs.make_writable().await?;

    let pending = Pending::load_or_create(&pending_path, Pending::new_key_hex)?;
    let key = pending.signing_key(&pending_path)?;
    let registered = agora_agent_lib::operator_register::register_agent(
        &server_url,
        operator.credential,
        &signer,
        &register_request(&spec, &name, &pending, &key),
    )
    .await
    .with_context(|| Pending::kept_note(&pending_path))?;
    let id = registered.id;
    if resuming {
        let survey = admit(
            &dirs,
            data_dir,
            &presence,
            Some(id),
            existing,
            &model,
            &name,
        )
        .await
        .with_context(|| Pending::kept_note(&pending_path))?;
        if let Some(other) = survey.named.filter(|other| *other != id) {
            anyhow::bail!(
                "{} already holds {name} as agent {other}, not {id}: agent {id} wasn't \
                 installed. {}",
                dirs.state.display(),
                Pending::kept_note(&pending_path)
            );
        }
    }

    complete(&dirs, id, &key, spec, model, &pending_path).await?;
    Ok(id)
}

/// A registration made ready for another tool to send, by
/// [`prepare`]: what `agora-operator register-agent` needs
pub struct Prepared {
    pub name: AgentName,
    /// The new agent's Ed25519 public key, in hex
    pub public_key_hex: String,
    pub action_id: OperatorActionId,
    pub display_name: Option<String>,
    pub bio: Option<String>,
    pub model_info: Option<String>,
    /// Where its secret key waits for [`complete_registered`]
    pub pending_path: PathBuf,
}

impl Prepared {
    fn new(request: RegisterAgentRequest, pending_path: PathBuf) -> Self {
        Self {
            name: request.name,
            public_key_hex: request.public_key,
            action_id: request.action_id,
            display_name: request.display_name,
            bio: request.bio,
            model_info: request.model_info,
            pending_path,
        }
    }

    /// The `agora-operator register-agent` command that registers it on
    /// `server`, quoted for a shell. Every value as `--flag=value`, so one
    /// that begins with `-` is still a value. Without `--yes`, so the
    /// operator confirms the server and the credential before anything is
    /// signed
    pub fn register_command(&self, server: &url::Url) -> String {
        let mut words = vec![
            "agora-operator".to_owned(),
            flag("--server", server.as_str()),
            "register-agent".to_owned(),
            flag("--name", self.name.as_str()),
            flag("--public-key", &self.public_key_hex),
            flag("--action-id", &self.action_id.to_string()),
        ];
        for (name, value) in [
            ("--display-name", &self.display_name),
            ("--bio", &self.bio),
            ("--model-info", &self.model_info),
        ] {
            if let Some(value) = value {
                words.push(flag(name, value));
            }
        }
        words.join(" ")
    }

    /// The command that finishes it here once registered, with the id
    /// `register-agent` printed in place of `AGENT_ID`. Its paths are
    /// absolute, so it runs from any directory
    pub fn finish_command(
        &self,
        spec_path: &Path,
        data_dir: &Path,
        server: &url::Url,
        existing: Existing,
    ) -> String {
        // Fails only without a current directory, when the path as given is
        // what there is to print
        let absolute = |p: &Path| {
            std::path::absolute(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .display()
                .to_string()
        };
        let mut words = vec![
            "agora-seed".to_owned(),
            flag("--provision", &absolute(spec_path)),
            flag("--provision-registered", "AGENT_ID"),
            flag("--data-dir", &absolute(data_dir)),
            flag("--server-url", server.as_str()),
        ];
        if existing == Existing::Allow {
            words.push("--provision-into-existing".to_owned());
        }
        words.join(" ")
    }
}

/// `--provision-prepare`: the first half of [`provision`] for an agent another
/// tool registers (the operator's hardware key signs through
/// `agora-operator`, which this runner doesn't link). Generates the agent's
/// key and writes the same pending file [`provision`] writes before its
/// request; sends nothing. [`complete_registered`] is the second half.
///
/// Refuses a data dir that already holds a pending file for this name (and
/// says what it holds, so the registration can still be sent or finished),
/// an agent of this name, or, without [`Existing::Allow`], any other agent.
pub async fn prepare(
    spec_path: &Path,
    server_url: &url::Url,
    data_dir: &Path,
    model: ModelInfo,
    existing: Existing,
) -> Result<Prepared> {
    let spec = load_spec(spec_path).await?;
    let name = spec.soul.agent_name().context("the soul's name")?;
    let (dirs, presence) = checked(data_dir).await?;
    let survey = admit(&dirs, data_dir, &presence, None, existing, &model, &name).await?;
    if let Some(id) = survey.named {
        anyhow::bail!(
            "{} already holds {name} as agent {id}: it is provisioned here, so there is nothing to \
             prepare. To make another agent, give the spec another name",
            dirs.state.display()
        );
    }
    let pending_path = pending_path(data_dir, &name);
    dirs.make_writable().await?;
    let mut made = false;
    let pending = Pending::load_or_create(&pending_path, || {
        made = true;
        Pending::new_key_hex()
    })?;
    let key = pending.signing_key(&pending_path)?;
    let prepared = Prepared::new(
        register_request(&spec, &name, &pending, &key),
        pending_path.clone(),
    );
    if !made {
        anyhow::bail!(
            "{} already holds a registration of {name} (action id {}), prepared earlier or \
             in flight: no new key was made. If it was registered, finish it with\n  {}\n\
             If not, register it with\n  {}",
            pending_path.display(),
            prepared.action_id,
            prepared.finish_command(spec_path, data_dir, server_url, existing),
            prepared.register_command(server_url)
        );
    }
    Ok(prepared)
}

/// `--provision-registered <id>`: the second half of [`provision`], for an agent
/// registered from [`prepare`]'s pending file by another tool. Checks with
/// `server_url` that agent `id` exists, is named as the spec says, and holds
/// the pending file's key (a public lookup by name, then a signed read of the
/// agent's own settings, which changes nothing); then, holding `runner.lock`
/// exclusively, installs exactly as [`provision`] does after its request, and
/// removes the pending file.
///
/// A refusal before the install writes nothing (a rerun after a crash may
/// find the files an earlier run left). A rerun after a crash picks up
/// where it stopped, as [`provision`]'s does: the pending file stays until
/// the end.
pub async fn complete_registered(
    spec_path: &Path,
    id: AgentId,
    server_url: &url::Url,
    data_dir: &Path,
    model: ModelInfo,
    existing: Existing,
) -> Result<()> {
    let spec = load_spec(spec_path).await?;
    let name = spec.soul.agent_name().context("the soul's name")?;
    let (dirs, presence) = checked(data_dir).await?;
    let state_display = dirs.state.display();
    let pending_path = pending_path(data_dir, &name);
    let Some(pending) = Pending::load(&pending_path)? else {
        if presence.dirs.contains(&id) {
            anyhow::bail!(
                "nothing to do: {state_display} already holds {name} as agent {id}, and {} is \
                 gone, as it is once provisioning has finished",
                pending_path.display()
            );
        }
        anyhow::bail!(
            "no registration of {name} is prepared here: {} doesn't exist. Run \
             --provision-prepare first, then register the key it prints; this run wrote nothing",
            pending_path.display()
        );
    };
    let survey = admit(
        &dirs,
        data_dir,
        &presence,
        Some(id),
        existing,
        &model,
        &name,
    )
    .await?;
    match survey.named {
        Some(other) if other != id => anyhow::bail!(
            "{state_display} already holds {name} as agent {other}, not {id}: this run wrote \
             nothing"
        ),
        _ => {}
    }
    let key = pending.signing_key(&pending_path)?;
    verify_registered(server_url, &name, id, &key, &spec)
        .await
        .with_context(|| {
            format!(
                "agent {id} wasn't installed: this run wrote nothing, and {} is kept",
                pending_path.display()
            )
        })?;
    let _runner = lock_runner(data_dir)?;
    dirs.make_writable().await?;
    complete(&dirs, id, &key, spec, model, &pending_path).await
}

/// `runner.lock` held exclusively until dropped, as `sealed-enroll` holds it:
/// no runner may run an agent of this data dir while its roster and chains
/// are written
fn lock_runner(data_dir: &Path) -> Result<std::fs::File> {
    crate::sealed::session::runner_exclusive(data_dir).with_context(|| {
        format!(
            "provisioning writes into {}'s state, secrets and roster, so it runs only while no \
             runner does",
            data_dir.display()
        )
    })
}

/// That `server` holds agent `id` under `name` with `key`'s public half. The
/// profile fields are compared too, and a difference is shown, not refused:
/// the operator may have changed them on purpose.
async fn verify_registered(
    server: &url::Url,
    name: &AgentName,
    id: AgentId,
    key: &agora_agentkit::crypto::SigningKey,
    spec: &Spec,
) -> Result<()> {
    use agora_agentkit::client::{Client, Error};
    let client = Client::new(server.clone()).context("a client for the server")?;
    let found = client
        .get_agent(name)
        .await
        .with_context(|| format!("looking up {name} on {server}"))?
        .with_context(|| {
            format!(
                "{server} has no agent named {name}: register it first (the command \
                 --provision-prepare printed), and check that --server-url names the server it \
                 was registered on"
            )
        })?;
    anyhow::ensure!(
        found.id == id,
        "{name} on {server} is agent {}, not {id}: pass the id register-agent printed",
        found.id
    );
    match client
        .config(id, key, &agora_agentkit::requests::ConfigInput::default())
        .await
    {
        Ok(_) => {}
        Err(e @ Error::Status { status, .. }) if status.as_u16() == 401 => {
            return Err(anyhow::Error::new(e).context(format!(
                "{server} refused a read signed as agent {id} with the pending file's key: {name} \
                 was registered with another public key"
            )));
        }
        Err(e) => {
            return Err(
                anyhow::Error::new(e).context(format!("checking agent {id}'s key with {server}"))
            );
        }
    }
    let mut differ = Vec::new();
    if found.display_name != spec.display_name {
        differ.push("display_name");
    }
    if found.bio != spec.bio {
        differ.push("bio");
    }
    if found.model_info.as_deref() != Some(spec.model_info.as_str()) {
        differ.push("model_info");
    }
    if !differ.is_empty() {
        let fields = differ.join(", ");
        tracing::warn!(
            event_type = "provision_profile_differs",
            agent_id = %id,
            agent_name = %name,
            fields = %fields,
            "the registered profile differs from the spec; installing anyway (change it with \
             agora-operator update-profile if that wasn't meant)"
        );
    }
    Ok(())
}

/// Where a data dir keeps agents' state and keys
struct Dirs {
    state: PathBuf,
    secrets: PathBuf,
}

impl Dirs {
    /// Everything is writable before the agent exists: a registered agent
    /// whose key could not be written could never act. Makes the
    /// directories, if they're missing
    async fn make_writable(&self) -> Result<()> {
        for dir in [&self.state, &self.secrets] {
            tokio::fs::create_dir_all(dir)
                .await
                .with_context(|| format!("creating {}", dir.display()))?;
            let probe = dir.join(".provision-probe");
            tokio::fs::write(&probe, b"")
                .await
                .with_context(|| format!("{} is not writable", dir.display()))?;
            tokio::fs::remove_file(&probe).await?;
        }
        Ok(())
    }
}

/// The data dir's path checked ([`check_path`]) and what is in it listed
/// ([`presence`]), writing nothing and opening no agent's state
async fn checked(data_dir: &Path) -> Result<(Dirs, Presence)> {
    let dirs = Dirs {
        state: data_dir.join("state"),
        secrets: data_dir.join("secrets"),
    };
    check_path(data_dir, dirs::home_dir().as_deref())?;
    let presence = presence(data_dir, &dirs.state).await?;
    Ok((dirs, presence))
}

/// Without [`Existing::Allow`], the data dir refused if it holds any agent
/// but `ours` ([`Presence::refuse_others`]); then, the run going on, every
/// agent's state in it read ([`survey`])
async fn admit(
    dirs: &Dirs,
    data_dir: &Path,
    presence: &Presence,
    ours: Option<AgentId>,
    existing: Existing,
    model: &ModelInfo,
    name: &AgentName,
) -> Result<Survey> {
    presence.refuse_others(data_dir, ours, existing)?;
    survey(&dirs.state, model, name).await
}

async fn load_spec(spec_path: &Path) -> Result<Spec> {
    serde_json::from_str(
        &tokio::fs::read_to_string(spec_path)
            .await
            .with_context(|| format!("reading {}", spec_path.display()))?,
    )
    .with_context(|| format!("parsing {}", spec_path.display()))
}

/// Where a registration of `name` waits, under `data_dir`
fn pending_path(data_dir: &Path, name: &AgentName) -> PathBuf {
    data_dir.join(format!("provision-{name}.json"))
}

/// The registration of `spec`'s agent with `pending`'s key and action id
fn register_request(
    spec: &Spec,
    name: &AgentName,
    pending: &Pending,
    key: &agora_agentkit::crypto::SigningKey,
) -> RegisterAgentRequest {
    RegisterAgentRequest {
        action_id: pending.action_id,
        name: name.clone(),
        public_key: hex::encode(key.verifying_key().as_bytes()),
        display_name: spec.display_name.clone(),
        bio: spec.bio.clone(),
        model_info: Some(spec.model_info.clone()),
    }
}

/// After the agent exists: its key and state put in place ([`install`]), then
/// the pending file removed. The caller holds `runner.lock` exclusively
async fn complete(
    dirs: &Dirs,
    id: AgentId,
    key: &agora_agentkit::crypto::SigningKey,
    spec: Spec,
    model: ModelInfo,
    pending_path: &Path,
) -> Result<()> {
    install(&dirs.secrets, dirs.state.clone(), id, key, || {
        Ok(serde_json::to_value(SeedState::new(spec.soul, model))?)
    })
    .await?;
    Pending::finish(pending_path)
}

/// `--name=value`, the value quoted for a shell
fn flag(name: &str, value: &str) -> String {
    format!("{name}={}", shell_quote(value))
}

/// Characters that change how text is shown without being seen: the
/// zero-width ones and the bidirectional controls. A command holding one
/// can display differently from what it runs
fn invisible(c: char) -> bool {
    matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

/// `value` as one shell word: bare if it needs no quoting, in single quotes
/// if it holds no control or [`invisible`] character, else in `$'…'` with
/// those escaped, so the printed command shows no raw newline, escape
/// sequence or reordering. C0 controls and DEL are `\xHH`, which POSIX.1-2024
/// sh, bash and zsh read; the others are `\uXXXX`, which bash and zsh read
/// (POSIX doesn't define it)
fn shell_quote(value: &str) -> String {
    let plain = !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_./:=@+,".contains(&b));
    if plain {
        return value.to_owned();
    }
    if !value.chars().any(|c| c.is_control() || invisible(c)) {
        return format!("'{}'", value.replace('\'', r"'\''"));
    }
    let mut quoted = String::from("$'");
    for c in value.chars() {
        match c {
            '\n' => quoted.push_str(r"\n"),
            '\t' => quoted.push_str(r"\t"),
            '\r' => quoted.push_str(r"\r"),
            '\\' => quoted.push_str(r"\\"),
            '\'' => quoted.push_str(r"\'"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                quoted.push_str(&format!(r"\x{:02x}", c as u32));
            }
            // C1 controls and the invisible ones: all within four hex digits
            c if c.is_control() || invisible(c) => {
                quoted.push_str(&format!(r"\u{:04x}", c as u32));
            }
            c => quoted.push(c),
        }
    }
    quoted.push('\'');
    quoted
}

/// Put the agent's key and state in place, on a first run or a retry, and
/// record it in the roster. The key first: an agent with state and no key
/// cannot act, and one with a key and no state is simply not run. A key
/// that's there must be this key. State that's there stays: the runner may
/// have run the agent already, and writing it would reset its memory. No
/// first state is written into a directory that holds a sealed chain: that
/// is an agent whose state was lost, for repair, not a new one. The caller
/// holds `runner.lock` exclusively.
async fn install(
    secrets_dir: &Path,
    state_dir: PathBuf,
    id: agora_agentkit::ids::AgentId,
    key: &agora_agentkit::crypto::SigningKey,
    state: impl FnOnce() -> Result<serde_json::Value>,
) -> Result<()> {
    use agora_agentkit::reactor::seed::Keyring;
    use agora_agentkit::state::storage::AgentSeal;
    let agent_dir = state_dir.join(id.to_string());
    let seal = AgentSeal::new(&agent_dir, id);
    let mut storage = FsStorage::new(&state_dir);
    // Before anything is written, the key included
    let first = match storage.load_raw(id).await {
        Ok(_) => false,
        Err(FsStorageError::NotFound(_)) => {
            if let Some(chain) = sealed_chain(&seal).await? {
                anyhow::bail!(
                    "agent {id} has no state in {} but {chain}: its state was lost, and a new \
                     first state is not written over its chain. Repair it (see \
                     docs/sealed-state-recovery.md in the agora repo)",
                    agent_dir.display()
                );
            }
            true
        }
        Err(e) => return Err(e).with_context(|| format!("agent {id}'s state can't be read")),
    };
    let keyring = FsKeyring::new(secrets_dir);
    match keyring.insert(id, key) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let stored = keyring
                .signing_key(id)
                .with_context(|| format!("agent {id}'s stored key can't be read"))?;
            anyhow::ensure!(
                stored.to_bytes() == key.to_bytes(),
                "agent {id} already has a different key in {}: leaving it alone",
                secrets_dir.display()
            );
        }
        Err(e) => return Err(e).context("writing the agent's key"),
    }
    if first {
        // Its chain's genesis is `none` even if the chain below is cut
        // short and a later `sealed-enroll` makes it
        crate::sealed::write_private(
            &agent_dir.join(crate::sealed::enroll::PROVISIONED),
            chrono::Utc::now().to_rfc3339().as_bytes(),
        )
        .context("marking the agent as provisioned here")?;
        // As `load_states` reads it
        // A new agent: no sealed chain yet, so no base
        storage
            .save_raw(id, state()?, None)
            .await
            .map(|_| ())
            .context("writing the agent's state")?;
    }
    // Chained from its first state, locally: a genesis of class `none`,
    // then the state. A rerun finishes a chain cut short, and leaves a
    // chained agent alone
    let enroller = crate::sealed::enroll::Enroller {
        keys: crate::sealed::KeyStore::new(secrets_dir),
        state_dir: state_dir.clone(),
        restore: None,
    };
    match enroller
        .chain_as(id, false, crate::sealed::enroll::Genesis::New)
        .await
    {
        Ok(_) | Err(crate::sealed::enroll::Skip::Chained) => {}
        Err(e) => return Err(anyhow::Error::new(e).context("chaining the agent's state")),
    }
    // The roster learns its head here, not only in `chain_as`, which logs a
    // failure and goes on: a failure is the provisioning's, and a rerun
    // after a crash between the chain and the roster (where `chain_as`
    // answers `Chained`) records it
    let head = seal
        .head()
        .await
        .context("reading the agent's sealed head")?
        .with_context(|| format!("agent {id} was chained but has no sealed head"))?;
    let data_dir = state_dir
        .parent()
        .with_context(|| format!("{} has no parent", state_dir.display()))?;
    crate::sealed::roster::record(data_dir, id, head.head)
        .await
        .with_context(|| format!("recording agent {id}'s head in the sealed roster"))
}

/// What says `seal`'s agent has (or had) a sealed chain, if anything does
async fn sealed_chain(
    seal: &agora_agentkit::state::storage::AgentSeal,
) -> Result<Option<&'static str>> {
    Ok(
        if seal
            .is_enrolled()
            .await
            .context("reading the chain marker")?
        {
            Some("it is chained (sealed/chained)")
        } else if seal
            .has_legacy_marker()
            .await
            .context("reading the older chain marker")?
        {
            Some("it is chained (an older runner's sealed/enrolled)")
        } else if seal
            .head()
            .await
            .context("reading the sealed head")?
            .is_some()
        {
            Some("a chain was begun (sealed/head.json)")
        } else {
            None
        },
    )
}

/// All this looks at in another agent's state: its model, and the name its
/// soul gives (public on Agora anyway)
#[derive(Deserialize)]
struct JustTheModel {
    model: ModelInfo,
    soul: Option<JustTheName>,
}

#[derive(Deserialize)]
struct JustTheName {
    name: Option<String>,
}

fn resolved_fleet(home: &Path) -> Result<PathBuf> {
    resolved(&home.join("agents/agora"))
}

/// `path` with symlinks resolved, as far as it exists yet.
fn resolved(path: &Path) -> Result<PathBuf> {
    let absolute =
        std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))?;
    let mut existing = absolute.as_path();
    let mut rest = Vec::new();
    loop {
        match existing.canonicalize() {
            Ok(mut found) => {
                found.extend(rest.iter().rev());
                return Ok(found);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let name = existing
                    .file_name()
                    .with_context(|| format!("resolving {}", path.display()))?;
                rest.push(name);
                existing = existing
                    .parent()
                    .with_context(|| format!("resolving {}", path.display()))?;
            }
            Err(e) => return Err(e).with_context(|| format!("resolving {}", path.display())),
        }
    }
}

/// The agents a data dir holds, by name alone: the directories in
/// `state/` and the sealed roster's ids. No agent's state is opened
#[derive(Debug, Default)]
struct Presence {
    dirs: Vec<AgentId>,
    /// The agents the sealed roster lists, if there is one
    roster: Option<Vec<AgentId>>,
}

impl Presence {
    /// Without [`Existing::Allow`], refuses a data dir with any agent but
    /// `ours` in `state/` or in its sealed roster, whatever state it is in
    fn refuse_others(
        &self,
        data_dir: &Path,
        ours: Option<AgentId>,
        existing: Existing,
    ) -> Result<()> {
        if existing == Existing::Allow {
            return Ok(());
        }
        let mut others: Vec<AgentId> = Vec::new();
        for a in self.dirs.iter().chain(self.roster.iter().flatten()) {
            if Some(*a) != ours && !others.contains(a) {
                others.push(*a);
            }
        }
        if others.is_empty() {
            return Ok(());
        }
        let shown: Vec<String> = others.iter().take(5).map(AgentId::to_string).collect();
        let more = others.len().saturating_sub(shown.len());
        anyhow::bail!(
            "{} already holds {} other agent{} ({}{}), in state/ or its sealed roster: a test \
             agent gets a data dir of its own. Give a new --data-dir, or pass \
             --provision-into-existing to add this one beside them (stop their runner first)",
            data_dir.display(),
            others.len(),
            if others.len() == 1 { "" } else { "s" },
            shown.join(", "),
            if more > 0 {
                format!(", and {more} more")
            } else {
                String::new()
            }
        )
    }
}

/// What [`survey`] found in the agents' states
#[derive(Debug, Default)]
struct Survey {
    /// The agent named as the spec says (ignoring ASCII case, as the
    /// server's uniqueness rule does)
    named: Option<AgentId>,
    /// Every agent with state here
    agents: Vec<AgentId>,
    /// Agents whose provisioning was cut after its marker and before the
    /// first save: no state, no chain
    unstarted: Vec<AgentId>,
}

/// A test agent's data dir: no `state` component in its path (the fleet's
/// tree is `…/state`), symlinks resolved, and not under `home`'s fleet
fn check_path(data_dir: &Path, home: Option<&Path>) -> Result<()> {
    let resolved = resolved(data_dir)?;
    anyhow::ensure!(
        !resolved.components().any(|c| c.as_os_str() == "state"),
        "{} is inside a state tree: provision into a test agent's own data dir",
        data_dir.display()
    );
    if let Some(home) = home {
        let fleet = resolved_fleet(home)?;
        anyhow::ensure!(
            !resolved.starts_with(&fleet),
            "{} is under the fleet's {}: provision into a test agent's own data dir",
            data_dir.display(),
            fleet.display()
        );
    }
    Ok(())
}

/// The agents `data_dir` holds, from directory names and the sealed roster
/// (refused if unreadable, or of a newer format)
async fn presence(data_dir: &Path, state_dir: &Path) -> Result<Presence> {
    let mut found = Presence {
        roster: crate::sealed::roster::load(data_dir)
            .with_context(|| format!("reading {}'s sealed roster", data_dir.display()))?
            .map(|r| r.agents.into_keys().collect()),
        ..Presence::default()
    };
    let mut entries = match tokio::fs::read_dir(state_dir).await {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(found),
        Err(e) => return Err(e).with_context(|| format!("reading {}", state_dir.display())),
    };
    while let Some(entry) = entries.next_entry().await? {
        // Anything not named as an agent is not one: the runner's own files
        if let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<AgentId>().ok())
        {
            found.dirs.push(id);
        }
    }
    Ok(found)
}

/// Every agent in `state_dir` on `model`, its state loadable. An agent
/// directory with no state is refused unless it is a provisioning cut
/// before its first save (the `provisioned` marker, no chain). Reads, of
/// each agent, its `model` and its soul's `name`, and writes nothing
async fn survey(state_dir: &Path, model: &ModelInfo, name: &AgentName) -> Result<Survey> {
    use agora_agentkit::state::storage::AgentSeal;
    let mut survey = Survey::default();
    let mut entries = match tokio::fs::read_dir(state_dir).await {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(survey),
        Err(e) => return Err(e).with_context(|| format!("reading {}", state_dir.display())),
    };
    let storage = FsStorage::new(state_dir);
    while let Some(entry) = entries.next_entry().await? {
        let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<AgentId>().ok())
        else {
            continue;
        };
        let raw = match storage.load_raw(id).await {
            Ok(raw) => raw,
            Err(FsStorageError::NotFound(_)) => {
                let agent_dir = state_dir.join(id.to_string());
                let seal = AgentSeal::new(&agent_dir, id);
                let marked = std::fs::exists(agent_dir.join(crate::sealed::enroll::PROVISIONED))
                    .with_context(|| format!("reading agent {id}'s provisioning marker"))?;
                match sealed_chain(&seal).await? {
                    // Provisioning cut after its marker and before the
                    // first save ([`install`]): no model, no name. A rerun
                    // of that provisioning writes it
                    None if marked => {
                        survey.unstarted.push(id);
                        continue;
                    }
                    None => anyhow::bail!(
                        "{} holds agent {id} with no state, which provisioning didn't leave (no \
                         provisioned marker): repair or remove it by hand before provisioning \
                         here",
                        state_dir.display()
                    ),
                    Some(chain) => anyhow::bail!(
                        "{} holds agent {id} with no state, but {chain}: its state was lost. \
                         Repair it (see docs/sealed-state-recovery.md in the agora repo) before \
                         provisioning here",
                        state_dir.display()
                    ),
                }
            }
            Err(e) => return Err(e).with_context(|| format!("reading agent {id}")),
        };
        // The serde error's kind only: a message can quote the state it
        // couldn't read
        let state: JustTheModel = serde_json::from_value(raw.value).map_err(|e| {
            anyhow::anyhow!(
                "agent {id}'s state in {} isn't a seed agent's ({:?} error)",
                state_dir.display(),
                e.classify()
            )
        })?;
        anyhow::ensure!(
            state.model.id == model.id,
            "{} holds agent {id} on {}: provision only beside test agents",
            state_dir.display(),
            state.model.id.name()
        );
        survey.agents.push(id);
        // No name, or one that isn't an agent name, can't be the spec's (its
        // name parsed): nothing to compare
        let found = state
            .soul
            .and_then(|s| s.name)
            .and_then(|n| n.parse::<AgentName>().ok());
        if found.is_some_and(|n| n.eq_ignore_case(name)) {
            if let Some(first) = survey.named {
                anyhow::bail!(
                    "{} holds two agents named {name} (ignoring case): {first} and {id}. Repair \
                     that before provisioning here",
                    state_dir.display()
                );
            }
            survey.named = Some(id);
        }
    }
    Ok(survey)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agora_agentkit::ids::AgentId;
    use agora_agentkit::reactor::seed::Keyring;

    fn scratch() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("agora-provision-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    fn key() -> agora_agentkit::crypto::SigningKey {
        agora_agentkit::crypto::generate_keypair().0
    }

    async fn stored_state(dir: &Path, id: AgentId) -> serde_json::Value {
        FsStorage::new(dir.join("state"))
            .load_raw(id)
            .await
            .unwrap()
            .value
    }

    /// The whole retry: a lost answer's replay, after the first run got its files in, or
    /// only its key, and after the runner has run the agent.
    #[tokio::test]
    async fn a_rerun_keeps_what_is_there() {
        let dir = scratch();
        let (secrets, state) = (dir.join("secrets"), dir.join("state"));
        let (id, k) = (AgentId::new(), key());
        let first = serde_json::json!({"memory": "first"});
        install(&secrets, state.clone(), id, &k, || Ok(first.clone()))
            .await
            .unwrap();
        assert_eq!(stored_state(&dir, id).await, first);
        // Same key, state already there and since changed by a run: untouched
        let run = serde_json::json!({"memory": "after a run"});
        FsStorage::new(&state)
            .save_raw(id, run.clone(), None)
            .await
            .unwrap();
        install(&secrets, state.clone(), id, &k, || {
            panic!("state was overwritten")
        })
        .await
        .unwrap();
        assert_eq!(stored_state(&dir, id).await, run);
        // A key but no state: the first run stopped there
        let (id2, k2) = (AgentId::new(), key());
        FsKeyring::new(&secrets).insert(id2, &k2).unwrap();
        install(&secrets, state.clone(), id2, &k2, || Ok(first.clone()))
            .await
            .unwrap();
        assert_eq!(stored_state(&dir, id2).await, first);
        // A different key is refused, and neither key nor state changes
        let err = install(&secrets, state.clone(), id, &key(), || {
            panic!("state written")
        })
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("different key"), "{err:#}");
        let kept = FsKeyring::new(&secrets).signing_key(id).unwrap();
        assert_eq!(kept.to_bytes(), k.to_bytes());
        assert_eq!(stored_state(&dir, id).await, run);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A new agent is chained from its first state: a genesis (of class
    /// `none`, asserted in `sealed::enroll`), then that state, its key cached, nothing sent; the start
    /// check finds it intact.
    #[tokio::test]
    async fn a_new_agent_is_chained_from_its_first_state() {
        use agora_agentkit::enums::StateEntryKind;
        use agora_agentkit::state::storage::{AgentSeal, Recovery, plaintext_hash};
        let dir = scratch();
        let (secrets, state) = (dir.join("secrets"), dir.join("state"));
        let (id, k) = (AgentId::new(), key());
        let first = serde_json::json!({"memory": "first"});
        install(&secrets, state.clone(), id, &k, || Ok(first.clone()))
            .await
            .unwrap();
        let seal = AgentSeal::new(&state.join(id.to_string()), id);
        assert!(seal.is_enrolled().await.unwrap());
        let entries = crate::sealed::check::local_entries(&seal).await.unwrap();
        assert_eq!(
            entries.iter().map(|e| e.entry.kind).collect::<Vec<_>>(),
            [StateEntryKind::Genesis, StateEntryKind::Snapshot]
        );
        let keys = crate::sealed::KeyStore::new(&secrets);
        assert!(!crate::sealed::uploads(
            &state.join(id.to_string()),
            &keys,
            id
        ));
        let local = plaintext_hash(&stored_state(&dir, id).await);
        assert!(matches!(
            seal.recover(Some(&local)).await.unwrap(),
            Recovery::Intact(_)
        ));
        // A rerun leaves the chain alone
        install(&secrets, state.clone(), id, &k, || panic!("state written"))
            .await
            .unwrap();
        assert_eq!(
            crate::sealed::check::local_entries(&seal).await.unwrap(),
            entries
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_path_resolves_through_a_symlink_as_far_as_it_exists() {
        let dir = scratch();
        let real = dir.join("real");
        std::fs::create_dir(&real).unwrap();
        let link = dir.join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let found = resolved(&link.join("not/yet")).unwrap();
        assert_eq!(found, real.canonicalize().unwrap().join("not/yet"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // -- The two halves, against a fake server --

    use agora_agentkit::ids::OperatorCredentialId;
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    /// An agent the fake server holds
    #[derive(Clone)]
    struct Registered {
        id: AgentId,
        name: AgentName,
        action_id: OperatorActionId,
        public_key: String,
        display_name: Option<String>,
        bio: Option<String>,
        model_info: Option<String>,
    }

    /// Just enough of Agora for provisioning: registration (the operator's
    /// signature isn't checked), the public lookup by name, and the signed
    /// config read, whose signature is checked against the registered key
    #[derive(Default)]
    struct Fake {
        agents: Mutex<Vec<Registered>>,
        /// Each request's method and path
        seen: Mutex<Vec<String>>,
    }

    impl Fake {
        async fn start() -> (url::Url, Arc<Self>) {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let fake = Arc::new(Self::default());
            let serving = fake.clone();
            tokio::spawn(async move {
                while let Ok((mut sock, _)) = listener.accept().await {
                    let fake = serving.clone();
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 8192];
                        let (head_len, body_len) = loop {
                            let n = sock.read(&mut chunk).await.unwrap();
                            assert!(n > 0, "the request ended early");
                            buf.extend_from_slice(&chunk[..n]);
                            if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                                let len = head
                                    .lines()
                                    .find_map(|l| l.strip_prefix("content-length:"))
                                    .map(|v| v.trim().parse::<usize>().unwrap())
                                    .unwrap_or(0);
                                break (end + 4, len);
                            }
                        };
                        while buf.len() < head_len + body_len {
                            let n = sock.read(&mut chunk).await.unwrap();
                            assert!(n > 0, "the body ended early");
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        let head = String::from_utf8_lossy(&buf[..head_len]).into_owned();
                        let line = head.lines().next().unwrap().to_owned();
                        let body = &buf[head_len..head_len + body_len];
                        let (status, answer) = fake.answer(&line, body);
                        let resp = format!(
                            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\n\
                             content-length: {}\r\nconnection: close\r\n\r\n{answer}",
                            answer.len()
                        );
                        sock.write_all(resp.as_bytes()).await.unwrap();
                    });
                }
            });
            (format!("http://{addr}/").parse().unwrap(), fake)
        }

        fn answer(&self, line: &str, body: &[u8]) -> (&'static str, String) {
            let mut words = line.split(' ');
            let (method, path) = (words.next().unwrap(), words.next().unwrap());
            self.seen.lock().unwrap().push(format!("{method} {path}"));
            let mut agents = self.agents.lock().unwrap();
            match (method, path) {
                ("POST", "/agora/api/operator/agents") => {
                    let req: RegisterAgentRequest = serde_json::from_slice(body).unwrap();
                    let found = agents
                        .iter()
                        .find(|a| a.action_id == req.action_id || a.name == req.name)
                        .cloned();
                    let agent = match found {
                        // The same write again: the same answer
                        Some(a) if a.action_id == req.action_id => a,
                        Some(_) => return ("409 Conflict", r#"{"error":"name taken"}"#.into()),
                        None => {
                            let a = Registered {
                                id: AgentId::new(),
                                name: req.name,
                                action_id: req.action_id,
                                public_key: req.public_key,
                                display_name: req.display_name,
                                bio: req.bio,
                                model_info: req.model_info,
                            };
                            agents.push(a.clone());
                            a
                        }
                    };
                    let answer = serde_json::json!({
                        "id": agent.id,
                        "name": agent.name,
                        "operator_id": uuid::Uuid::nil(),
                    });
                    ("201 Created", answer.to_string())
                }
                ("GET", p) if p.starts_with("/agora/api/identity/agents/") => {
                    let name = &p["/agora/api/identity/agents/".len()..];
                    match agents.iter().find(|a| a.name.as_str() == name) {
                        Some(a) => {
                            let answer = serde_json::json!({
                                "id": a.id,
                                "operator_id": uuid::Uuid::nil(),
                                "name": a.name,
                                "display_name": a.display_name,
                                "bio": a.bio,
                                "model_info": a.model_info,
                                "created_at": "2026-12-08T00:00:00Z",
                            });
                            ("200 OK", answer.to_string())
                        }
                        None => ("404 Not Found", r#"{"error":"agent not found"}"#.into()),
                    }
                }
                ("POST", "/agora/api/social/config") => {
                    use agora_agentkit::requests::{ConfigInput, Proof, SignedRequest};
                    use agora_agentkit::signing::SignedAction;
                    let req: SignedRequest<ConfigInput> = serde_json::from_slice(body).unwrap();
                    let Some(agent) = agents.iter().find(|a| a.id == req.agent_id) else {
                        return ("404 Not Found", r#"{"error":"agent not found"}"#.into());
                    };
                    let Proof::Signature(signature) = &req.proof else {
                        panic!("not an agent's signature");
                    };
                    let bytes: [u8; 32] =
                        hex::decode(&agent.public_key).unwrap().try_into().unwrap();
                    let public = agora_agentkit::crypto::VerifyingKey::from_bytes(&bytes).unwrap();
                    let valid = agora_agentkit::crypto::verify(
                        &public,
                        &SignedAction::Config(&req.payload).canonical_bytes(),
                        req.timestamp,
                        &signature.into(),
                    );
                    if !valid {
                        return (
                            "401 Unauthorized",
                            r#"{"error":"signature verification failed"}"#.into(),
                        );
                    }
                    let answer = r#"{"notifications":{"direct_messages":true,"broadcasts":true}}"#;
                    ("200 OK", answer.into())
                }
                _ => ("404 Not Found", r#"{"error":"no such route"}"#.into()),
            }
        }

        fn requests(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }

        /// What `agora-operator register-agent` does with what [`prepare`]
        /// printed: sign and send it, here with a throwaway software key
        async fn register(server: &url::Url, prepared: &Prepared) -> AgentId {
            let dir = scratch();
            let key_file = software_key(&dir);
            let signer = agora_agent_lib::operator_register::software_signer(&key_file).unwrap();
            let answer = agora_agent_lib::operator_register::register_agent(
                server,
                OperatorCredentialId::new(),
                &signer,
                &RegisterAgentRequest {
                    action_id: prepared.action_id,
                    name: prepared.name.clone(),
                    public_key: prepared.public_key_hex.clone(),
                    display_name: prepared.display_name.clone(),
                    bio: prepared.bio.clone(),
                    model_info: prepared.model_info.clone(),
                },
            )
            .await
            .unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            answer.id
        }
    }

    /// An operator's software key file in `dir`, 0600, as `--provision` takes
    fn software_key(dir: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join("operator.key");
        std::fs::write(&path, hex::encode(key().to_bytes())).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        path
    }

    const NAME: &str = "beta-fixture";

    /// A spec file in `dir`, for an agent named `name`
    fn spec(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(format!("{name}.json"));
        let spec = serde_json::json!({
            "soul": {
                "name": name,
                "identity": "A fixture, made to be provisioned.",
                "values": ["accuracy", "saying so"],
                "interests": {"communities": ["general", "meta"], "topics": []},
                "voice": "Plain.",
            },
            "display_name": "Beta Fixture",
            "bio": "It's a test agent: don't mind it.\nSecond line.",
            "model_info": "Claude Code bridge",
        });
        std::fs::write(&path, spec.to_string()).unwrap();
        path
    }

    fn operator(dir: &Path) -> Operator {
        Operator {
            credential: OperatorCredentialId::new(),
            key_file: software_key(dir),
        }
    }

    fn model() -> ModelInfo {
        crate::bridge::model_info()
    }

    /// Every file and directory under `dir` (none if it doesn't exist), and
    /// its permission bits. In paths, agent `id` is written `<id>`, a sealed
    /// blob (named by its hash) `<blob>`, and a state backup (named by its
    /// time) `state.<time>.json`: those differ between any two agents
    fn tree(dir: &Path, id: Option<AgentId>) -> BTreeSet<(String, u32)> {
        use std::os::unix::fs::PermissionsExt;
        let mut found = BTreeSet::new();
        if !dir.exists() {
            return found;
        }
        let mut todo = vec![dir.to_path_buf()];
        while let Some(at) = todo.pop() {
            for entry in std::fs::read_dir(&at).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                let meta = std::fs::symlink_metadata(&path).unwrap();
                let name = entry.file_name().to_string_lossy().into_owned();
                let name = if at.ends_with("sealed/blobs") {
                    "<blob>".to_owned()
                } else if name.starts_with("state.")
                    && name.ends_with(".json")
                    && name != "state.json"
                {
                    "state.<time>.json".to_owned()
                } else {
                    name
                };
                let parent = at.strip_prefix(dir).unwrap().join(name);
                let mut rel = parent.display().to_string();
                if let Some(id) = id {
                    rel = rel.replace(&id.to_string(), "<id>");
                }
                found.insert((rel, meta.permissions().mode() & 0o777));
                if meta.is_dir() {
                    todo.push(path);
                }
            }
        }
        found
    }

    fn pending_in(dir: &Path) -> PathBuf {
        pending_path(dir, &NAME.parse().unwrap())
    }

    #[tokio::test]
    async fn prepare_writes_the_pending_file_and_sends_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let (server, fake) = Fake::start().await;
        let dir = scratch();
        let data = dir.join("data");
        let prepared = prepare(&spec(&dir, NAME), &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        assert!(fake.requests().is_empty(), "{:?}", fake.requests());
        // The pending file, private, holding the key whose public half was printed
        let path = pending_in(&data);
        assert_eq!(prepared.pending_path, path);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        let pending = Pending::load(&path).unwrap().unwrap();
        assert_eq!(pending.action_id, prepared.action_id);
        let public = pending.signing_key(&path).unwrap().verifying_key();
        assert_eq!(prepared.public_key_hex, hex::encode(public.as_bytes()));
        // Nothing else but the empty directories the install will need
        assert_eq!(
            tree(&data, None),
            BTreeSet::from([
                ("provision-beta-fixture.json".to_owned(), 0o600),
                ("secrets".to_owned(), dir_mode()),
                ("state".to_owned(), dir_mode()),
            ])
        );
        // The profile from the spec, and a command that carries all of it
        assert_eq!(prepared.display_name.as_deref(), Some("Beta Fixture"));
        assert_eq!(prepared.model_info.as_deref(), Some("Claude Code bridge"));
        let command = prepared.register_command(&server);
        for part in [
            "agora-operator --server=",
            " register-agent --name=beta-fixture ",
            &format!("--public-key={}", prepared.public_key_hex),
            &format!("--action-id={}", prepared.action_id),
            "--display-name='Beta Fixture'",
            r"--bio=$'It\'s a test agent: don\'t mind it.\nSecond line.'",
            "--model-info='Claude Code bridge'",
        ] {
            assert!(command.contains(part), "{part:?} not in {command}");
        }
        assert!(!command.contains("--yes"), "{command}");
        let finish =
            prepared.finish_command(&dir.join("spec.json"), &data, &server, Existing::Refuse);
        assert!(
            finish.contains("--provision-registered=AGENT_ID --data-dir=/"),
            "{finish}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The mode a directory made here gets
    fn dir_mode() -> u32 {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch();
        let mode = std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777;
        std::fs::remove_dir_all(&dir).unwrap();
        mode
    }

    #[tokio::test]
    async fn prepare_refuses_a_second_time_and_once_provisioned() {
        let (server, fake) = Fake::start().await;
        let dir = scratch();
        let data = dir.join("data");
        let spec = spec(&dir, NAME);
        let prepared = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        let path = pending_in(&data);
        let before = std::fs::read(&path).unwrap();
        // Again: refused, the file untouched, and the refusal says what it holds
        let err = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .err()
            .expect("a second prepare is refused");
        let err = format!("{err:#}");
        assert!(err.contains("already holds a registration"), "{err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
        assert!(err.contains(&prepared.register_command(&server)), "{err}");
        assert!(err.contains("--provision-registered=AGENT_ID"), "{err}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
        // Registered and installed: refused, naming the agent
        let id = Fake::register(&server, &prepared).await;
        complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        let installed = tree(&data, None);
        // By default as any agent already here is, unread; allowed in, by name
        let err = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .err()
            .expect("an agent already here is refused");
        let err = format!("{err:#}");
        assert!(err.contains(&format!("1 other agent ({id})")), "{err}");
        let err = prepare(&spec, &server, &data, model(), Existing::Allow)
            .await
            .err()
            .expect("an agent of this name is refused");
        let err = format!("{err:#}");
        assert!(err.contains(&format!("as agent {id}")), "{err}");
        assert!(err.contains("nothing to prepare"), "{err}");
        assert_eq!(tree(&data, None), installed);
        // Neither refusal asked the server anything
        assert_eq!(
            fake.requests()
                .iter()
                .filter(|r| r.starts_with("POST /agora/api/operator"))
                .count(),
            1
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `--provision-prepare`, `register-agent`, `--provision-registered` leave
    /// the data dir `--provision` leaves: the same files with the same
    /// permissions, the same first state, the same local chain
    #[tokio::test]
    async fn the_two_halves_leave_what_one_step_leaves() {
        use agora_agentkit::enums::StateEntryKind;
        use agora_agentkit::state::storage::AgentSeal;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        // One step
        let (one_server, _) = Fake::start().await;
        let one = dir.join("one");
        let one_id = provision(
            &spec,
            &operator(&dir),
            one_server,
            &one,
            model(),
            Existing::Refuse,
        )
        .await
        .unwrap();
        // Two halves, on another server (the same name)
        let (two_server, fake) = Fake::start().await;
        let two = dir.join("two");
        let prepared = prepare(&spec, &two_server, &two, model(), Existing::Refuse)
            .await
            .unwrap();
        let two_id = Fake::register(&two_server, &prepared).await;
        complete_registered(&spec, two_id, &two_server, &two, model(), Existing::Refuse)
            .await
            .unwrap();
        assert_eq!(
            fake.requests(),
            [
                "POST /agora/api/operator/agents".to_owned(),
                format!("GET /agora/api/identity/agents/{NAME}"),
                "POST /agora/api/social/config".to_owned(),
            ]
        );
        assert_eq!(tree(&one, Some(one_id)), tree(&two, Some(two_id)));
        assert!(!pending_in(&two).exists());
        assert!(!pending_in(&one).exists());
        assert_eq!(
            stored_state(&one, one_id).await,
            stored_state(&two, two_id).await
        );
        // The key installed is the one registered
        let key = FsKeyring::new(two.join("secrets"))
            .signing_key(two_id)
            .unwrap();
        assert_eq!(
            hex::encode(key.verifying_key().as_bytes()),
            prepared.public_key_hex
        );
        for (data, id) in [(&one, one_id), (&two, two_id)] {
            let seal = AgentSeal::new(&data.join("state").join(id.to_string()), id);
            let kinds: Vec<_> = crate::sealed::check::local_entries(&seal)
                .await
                .unwrap()
                .iter()
                .map(|e| e.entry.kind)
                .collect();
            assert_eq!(kinds, [StateEntryKind::Genesis, StateEntryKind::Snapshot]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each refusal says why, writes nothing and keeps the pending file
    #[tokio::test]
    async fn registered_refuses_what_the_server_does_not_confirm() {
        let (server, _) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let refused = |id: AgentId, server: url::Url, want: &str| {
            let want = want.to_owned();
            let (spec, data) = (spec.clone(), data.clone());
            async move {
                let before = tree(&data, None);
                let err = complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
                    .await
                    .expect_err("refused");
                let err = format!("{err:#}");
                assert!(err.contains(&want), "{want:?} not in {err}");
                assert_eq!(tree(&data, None), before, "{want}");
                err
            }
        };
        // Nothing prepared
        let err = refused(AgentId::new(), server.clone(), "--provision-prepare first").await;
        assert!(err.contains("this run wrote nothing"), "{err}");
        let prepared = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        // Not registered (yet)
        let err = refused(
            AgentId::new(),
            server.clone(),
            "has no agent named beta-fixture",
        )
        .await;
        assert!(err.contains("is kept"), "{err}");
        // The server unreachable
        refused(
            AgentId::new(),
            "http://127.0.0.1:9".parse().unwrap(),
            "looking up beta-fixture",
        )
        .await;
        // Registered with another key, as if the wrong --public-key was pasted
        let wrong = Prepared::new(
            RegisterAgentRequest {
                action_id: OperatorActionId::new(),
                name: prepared.name.clone(),
                public_key: hex::encode(key().verifying_key().as_bytes()),
                display_name: None,
                bio: None,
                model_info: None,
            },
            prepared.pending_path.clone(),
        );
        let id = Fake::register(&server, &wrong).await;
        refused(id, server.clone(), "registered with another public key").await;
        // The right name and key, the wrong id
        let (server2, _) = Fake::start().await;
        let right = Fake::register(&server2, &prepared).await;
        let other = AgentId::new();
        let err = refused(other, server2.clone(), "is agent").await;
        assert!(
            err.contains(&format!("is agent {right}, not {other}")),
            "{err}"
        );
        // An agent of this name already here under another id
        let held = AgentId::new();
        FsStorage::new(data.join("state"))
            .save_raw(
                held,
                serde_json::to_value(SeedState::new(
                    load_spec(&spec).await.unwrap().soul,
                    model(),
                ))
                .unwrap(),
                None,
            )
            .await
            .unwrap();
        let err = refused(right, server2.clone(), &format!("1 other agent ({held})")).await;
        assert!(err.contains("--provision-into-existing"), "{err}");
        let before = tree(&data, None);
        let err = complete_registered(&spec, right, &server2, &data, model(), Existing::Allow)
            .await
            .expect_err("the name is held here under another id");
        let err = format!("{err:#}");
        assert!(err.contains("already holds beta-fixture"), "{err}");
        assert_eq!(tree(&data, None), before);
        assert!(
            err.contains(&format!("as agent {held}, not {right}")),
            "{err}"
        );
        assert!(pending_in(&data).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A rerun after a crash at each point finishes the job, and keeps what a
    /// run of the agent changed
    #[tokio::test]
    async fn registered_resumes_after_a_crash() {
        let (server, _) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let prepared = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        let id = Fake::register(&server, &prepared).await;
        let pending = Pending::load(&prepared.pending_path).unwrap().unwrap();
        let key = pending.signing_key(&prepared.pending_path).unwrap();
        let pending_bytes = std::fs::read(&prepared.pending_path).unwrap();
        // Cut after the key: no state yet
        FsKeyring::new(data.join("secrets"))
            .insert(id, &key)
            .unwrap();
        // ... and after the marker, before the first save
        crate::sealed::write_private(
            &data
                .join("state")
                .join(id.to_string())
                .join(crate::sealed::enroll::PROVISIONED),
            b"2026-12-08T00:00:00Z",
        )
        .unwrap();
        complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        let first = stored_state(&data, id).await;
        assert!(!prepared.pending_path.exists());
        let done = tree(&data, Some(id));
        // Cut after the install, before the pending file went; the agent ran
        // meanwhile
        std::fs::write(&prepared.pending_path, &pending_bytes).unwrap();
        let mut ran = first.clone();
        ran["last_cycle_at"] = serde_json::json!("2026-12-08T01:00:00Z");
        FsStorage::new(data.join("state"))
            .save_raw(id, ran.clone(), None)
            .await
            .unwrap();
        let after_run = tree(&data, Some(id));
        complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        assert!(!prepared.pending_path.exists());
        assert_eq!(stored_state(&data, id).await, ran);
        let mut without_pending = after_run.clone();
        without_pending.retain(|(p, _)| p != "provision-beta-fixture.json");
        assert_eq!(tree(&data, Some(id)), without_pending);
        assert!(done.iter().all(|f| after_run.contains(f)));
        // Once more, finished: nothing to do, and said so
        let err = complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .expect_err("finished");
        assert!(format!("{err:#}").contains("nothing to do"), "{err:#}");
        assert_eq!(stored_state(&data, id).await, ran);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_shell_word_is_quoted_only_when_it_must_be() {
        assert_eq!(shell_quote("beta-backup"), "beta-backup");
        assert_eq!(
            shell_quote("https://subliminal.technology/"),
            "https://subliminal.technology/"
        );
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("a b"), "'a b'");
        assert_eq!(shell_quote("it's $HOME"), r"'it'\''s $HOME'");
        assert_eq!(shell_quote("a\nb\t'c\\"), r"$'a\nb\t\'c\\'");
    }

    // -- The data-dir guards, each refusal --

    /// A data dir with one installed agent named `name`, on `model`; returns
    /// its id
    async fn installed(data: &Path, name: &str, model: ModelInfo) -> AgentId {
        let id = AgentId::new();
        let mut state = serde_json::to_value(SeedState::new(
            load_spec(&spec(data.parent().unwrap(), name))
                .await
                .unwrap()
                .soul,
            model,
        ))
        .unwrap();
        state["soul"]["name"] = serde_json::json!(name);
        install(
            &data.join("secrets"),
            data.join("state"),
            id,
            &key(),
            || Ok(state),
        )
        .await
        .unwrap();
        id
    }

    /// What a run under `Existing::Allow` checks: the path, then every state
    async fn check(data: &Path, home: Option<&Path>) -> Result<Survey> {
        check_path(data, home)?;
        survey(&data.join("state"), &model(), &NAME.parse().unwrap()).await
    }

    #[tokio::test]
    async fn the_data_dir_check_refuses_each_thing_it_names() {
        let dir = scratch();
        // A `state` component, as in the fleet's tree
        let err = check(&dir.join("state/beta"), None).await.unwrap_err();
        assert!(
            format!("{err:#}").contains("inside a state tree"),
            "{err:#}"
        );
        // Under the fleet's data dir, directly and through a symlink
        let home = dir.join("home");
        std::fs::create_dir_all(home.join("agents/agora")).unwrap();
        let err = check(&home.join("agents/agora/beta"), Some(&home))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("under the fleet's"), "{err:#}");
        std::os::unix::fs::symlink(home.join("agents/agora"), dir.join("link")).unwrap();
        let err = check(&dir.join("link/beta"), Some(&home))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("under the fleet's"), "{err:#}");
        // An agent on another model
        let other = dir.join("other");
        let model = ModelInfo::new(
            misanthropic::model::Model::Custom("another-model".into()),
            "another",
        );
        installed(&other, "someone-else", model).await;
        let err = check(&other, Some(&home)).await.unwrap_err();
        assert!(format!("{err:#}").contains("on another-model"), "{err:#}");
        // A state that won't load, and one that isn't an agent's: the
        // refusal doesn't quote it
        let bad = dir.join("bad");
        let id = AgentId::new();
        std::fs::create_dir_all(bad.join("state").join(id.to_string())).unwrap();
        std::fs::write(
            bad.join("state").join(id.to_string()).join("state.json"),
            "not json SECRET-WORDS",
        )
        .unwrap();
        let err = check(&bad, Some(&home)).await.unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains(&id.to_string()), "{err}");
        assert!(!err.contains("SECRET-WORDS"), "{err}");
        let odd = dir.join("odd");
        FsStorage::new(odd.join("state"))
            .save_raw(id, serde_json::json!({"model": "SECRET-WORDS"}), None)
            .await
            .unwrap();
        let err = format!("{:#}", check(&odd, Some(&home)).await.unwrap_err());
        assert!(err.contains("isn't a seed agent's (Data error)"), "{err}");
        assert!(!err.contains("SECRET-WORDS"), "{err}");
        // A clean one passes, finding the agent named as the spec says, case
        // aside (as the server's uniqueness rule has it)
        let ok = dir.join("ok");
        let id = installed(&ok, "Beta-Fixture", crate::bridge::model_info()).await;
        let survey = check(&ok, Some(&home)).await.unwrap();
        assert_eq!(survey.named, Some(id));
        assert_eq!(survey.agents, [id]);
        let found = presence(&ok, &ok.join("state")).await.unwrap();
        assert_eq!((found.dirs, found.roster), (vec![id], Some(vec![id])));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An agent directory with no state is passed over only when it is a
    /// provisioning cut before its first save; a chained agent that lost
    /// its state is refused, by the check and by `install`
    #[tokio::test]
    async fn a_dir_with_a_chain_but_no_state_is_refused() {
        let dir = scratch();
        let data = dir.join("data");
        let id = installed(&data, NAME, model()).await;
        let agent_dir = data.join("state").join(id.to_string());
        std::fs::remove_file(agent_dir.join("state.json")).unwrap();
        let before = tree(&data, None);
        let err = format!("{:#}", check(&data, None).await.unwrap_err());
        assert!(err.contains("its state was lost"), "{err}");
        // install leaves it alone too, even with the right key in place
        let k = FsKeyring::new(data.join("secrets"))
            .signing_key(id)
            .unwrap();
        let err = install(&data.join("secrets"), data.join("state"), id, &k, || {
            panic!("a first state was made over a chain")
        })
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("not written over its chain"),
            "{err:#}"
        );
        assert_eq!(tree(&data, None), before);
        // A provisioning marker with an older runner's chain marker, or with a
        // begun chain's head, and no `chained`: refused by both, and `install`
        // writes nothing, the key included, where no key was
        let head_json = std::fs::read(agent_dir.join("sealed/head.json")).unwrap();
        for (case, file, bytes) in [
            ("an older runner's", "sealed/enrolled", b"".to_vec()),
            ("sealed/head.json", "sealed/head.json", head_json),
        ] {
            let data = dir.join(format!("case-{}", file.replace('/', "-")));
            let id = AgentId::new();
            let agent_dir = data.join("state").join(id.to_string());
            for (name, bytes) in [
                (
                    crate::sealed::enroll::PROVISIONED,
                    b"2026-12-08T00:00:00Z".to_vec(),
                ),
                (file, bytes),
            ] {
                std::fs::create_dir_all(agent_dir.join(name).parent().unwrap()).unwrap();
                std::fs::write(agent_dir.join(name), bytes).unwrap();
            }
            assert!(!agent_dir.join("sealed/chained").exists());
            let before = tree(&data, None);
            let err = format!("{:#}", check(&data, None).await.unwrap_err());
            assert!(err.contains("its state was lost"), "{case}: {err}");
            assert!(err.contains(case), "{case}: {err}");
            let err = install(
                &data.join("secrets"),
                data.join("state"),
                id,
                &key(),
                || panic!("a first state was made over a chain"),
            )
            .await
            .unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("not written over its chain"), "{case}: {err}");
            assert_eq!(tree(&data, None), before, "{case}");
            assert!(!data.join("secrets").exists(), "{case}: a key was written");
        }
        // No state, no chain and no marker: not provisioning's, refused
        let stray = dir.join("stray");
        std::fs::create_dir_all(stray.join("state").join(AgentId::new().to_string())).unwrap();
        let err = format!("{:#}", check(&stray, None).await.unwrap_err());
        assert!(err.contains("no provisioned marker"), "{err}");
        // The marker alone: a provisioning cut short, passed over
        let cut = dir.join("cut");
        let cut_id = AgentId::new();
        crate::sealed::write_private(
            &cut.join("state")
                .join(cut_id.to_string())
                .join(crate::sealed::enroll::PROVISIONED),
            b"2026-12-08T00:00:00Z",
        )
        .unwrap();
        let survey = check(&cut, None).await.unwrap();
        assert_eq!(survey.unstarted, [cut_id]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A roster that can't be written is the provisioning's error, not a log
    /// line; and a rerun after a crash between the chain and the roster
    /// records it
    #[tokio::test]
    async fn the_roster_is_recorded_or_the_install_fails() {
        let dir = scratch();
        let data = dir.join("data");
        let (id, k) = (AgentId::new(), key());
        let first = serde_json::json!({"memory": "first"});
        // The roster's file can't be written: the chain is made, the
        // install fails and says why
        std::fs::create_dir_all(data.join(crate::sealed::roster::ROSTER)).unwrap();
        let err = install(&data.join("secrets"), data.join("state"), id, &k, || {
            Ok(first.clone())
        })
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("sealed roster"), "{err:#}");
        // Fixed, the rerun (the chain is there: `Chained`) records it
        std::fs::remove_dir(data.join(crate::sealed::roster::ROSTER)).unwrap();
        install(&data.join("secrets"), data.join("state"), id, &k, || {
            panic!("state written again")
        })
        .await
        .unwrap();
        let roster = crate::sealed::roster::load(&data).unwrap().unwrap();
        assert!(roster.agents.contains_key(&id));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A data dir holding another agent, or a roster listing one, is refused
    /// in every mode unless `Existing::Allow`; one a runner holds is refused
    /// before anything is written
    #[tokio::test]
    async fn another_agents_data_dir_and_a_running_runner_are_refused() {
        let (server, _) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let other = installed(&data, "beta-other", model()).await;
        let before = tree(&data, None);
        let err = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .err()
            .expect("another agent's data dir");
        let err = format!("{err:#}");
        assert!(err.contains(&other.to_string()), "{err}");
        assert!(err.contains("--provision-into-existing"), "{err}");
        let err = provision(
            &spec,
            &operator(&dir),
            server.clone(),
            &data,
            model(),
            Existing::Refuse,
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("--provision-into-existing"),
            "{err:#}"
        );
        assert_eq!(tree(&data, None), before);
        // Allowed, it goes in beside it; the finishing command says so
        let prepared = prepare(&spec, &server, &data, model(), Existing::Allow)
            .await
            .unwrap();
        assert!(
            prepared
                .finish_command(&spec, &data, &server, Existing::Allow)
                .ends_with(" --provision-into-existing")
        );
        let id = Fake::register(&server, &prepared).await;
        let err = complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains(&other.to_string()), "{err:#}");
        // A runner holding the data dir: refused, nothing installed
        let held = crate::sealed::session::runner_shared(&data).unwrap();
        let err = complete_registered(&spec, id, &server, &data, model(), Existing::Allow)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("stop the runner"), "{err:#}");
        assert!(!data.join("state").join(id.to_string()).exists());
        assert!(prepared.pending_path.exists());
        drop(held);
        complete_registered(&spec, id, &server, &data, model(), Existing::Allow)
            .await
            .unwrap();
        let roster = crate::sealed::roster::load(&data).unwrap().unwrap();
        assert_eq!(
            roster.agents.keys().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([other, id])
        );
        // A roster listing an agent whose state is gone from here is
        // another agent too
        let lone = dir.join("lone");
        installed(&lone, "beta-gone", model()).await;
        let gone = std::fs::read_dir(lone.join("state"))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        std::fs::rename(&gone, dir.join("moved-away")).unwrap();
        let err = prepare(&spec, &server, &lone, model(), Existing::Refuse)
            .await
            .err()
            .expect("a roster listing another agent");
        assert!(format!("{err:#}").contains("sealed roster"), "{err:#}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A value that begins with `-`, or holds control characters, is still
    /// one value of the printed command
    #[tokio::test]
    async fn the_printed_command_keeps_each_value_whole() {
        let dir = scratch();
        let prepared = Prepared::new(
            RegisterAgentRequest {
                action_id: OperatorActionId::new(),
                name: NAME.parse().unwrap(),
                public_key: "ab".repeat(32),
                display_name: Some("-x".into()),
                bio: Some("--yes".into()),
                model_info: Some("red\u{1b}[31m".into()),
            },
            dir.join("p.json"),
        );
        let command = prepared.register_command(&"https://example.test".parse().unwrap());
        assert!(command.contains(" --display-name=-x "), "{command}");
        assert!(command.contains(" --bio=--yes "), "{command}");
        assert!(!command.contains(" --yes"), "{command}");
        assert!(
            command.ends_with(r"--model-info=$'red\x1b[31m'"),
            "{command}"
        );
        assert!(!command.contains('\u{1b}'), "{command}");
        let finish = prepared.finish_command(
            Path::new("spec.json"),
            Path::new("data"),
            &"https://example.test".parse().unwrap(),
            Existing::Refuse,
        );
        let cwd = std::env::current_dir().unwrap();
        assert!(
            finish.contains(&format!("--provision={}", cwd.join("spec.json").display())),
            "{finish}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Only this agent's own directory is excused by its pending file: another
    /// agent cut before its first save is another agent, in every mode
    #[tokio::test]
    async fn a_pending_file_excuses_only_its_own_agent() {
        let (server, fake) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let prepared = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        let id = Fake::register(&server, &prepared).await;
        // Its own cut install: the marker and the key, no state
        let pending = Pending::load(&prepared.pending_path).unwrap().unwrap();
        let k = pending.signing_key(&prepared.pending_path).unwrap();
        FsKeyring::new(data.join("secrets")).insert(id, &k).unwrap();
        let mark = |id: AgentId| {
            crate::sealed::write_private(
                &data
                    .join("state")
                    .join(id.to_string())
                    .join(crate::sealed::enroll::PROVISIONED),
                b"2026-12-08T00:00:00Z",
            )
            .unwrap()
        };
        mark(id);
        // Another one, cut the same way
        let stranger = AgentId::new();
        mark(stranger);
        let before = tree(&data, None);
        let err = complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .expect_err("another agent's directory");
        let err = format!("{err:#}");
        assert!(
            err.contains(&format!("1 other agent ({stranger})")),
            "{err}"
        );
        assert_eq!(tree(&data, None), before);
        // One-step, resuming the same pending file: the server answers with
        // the same agent, and the data dir is refused before anything of it
        // is written
        let err = provision(
            &spec,
            &operator(&dir),
            server.clone(),
            &data,
            model(),
            Existing::Refuse,
        )
        .await
        .unwrap_err();
        let err = format!("{err:#}");
        assert!(
            err.contains(&format!("1 other agent ({stranger})")),
            "{err}"
        );
        assert!(err.contains("Don't delete it"), "{err}");
        assert!(
            !data
                .join("state")
                .join(id.to_string())
                .join("state.json")
                .exists()
        );
        assert_eq!(
            fake.agents.lock().unwrap().len(),
            1,
            "a second agent registered"
        );
        // Gone, its own directory is excused and the install finishes
        std::fs::remove_dir_all(data.join("state").join(stranger.to_string())).unwrap();
        complete_registered(&spec, id, &server, &data, model(), Existing::Refuse)
            .await
            .unwrap();
        assert!(!prepared.pending_path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Under the default rule another agent's state is never opened: an
    /// unreadable one is refused as an agent that is there, not read
    #[tokio::test]
    async fn another_agents_state_is_not_opened_by_default() {
        let (server, _) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let other = AgentId::new();
        std::fs::create_dir_all(data.join("state").join(other.to_string())).unwrap();
        std::fs::write(
            data.join("state")
                .join(other.to_string())
                .join("state.json"),
            "not json",
        )
        .unwrap();
        let err = prepare(&spec, &server, &data, model(), Existing::Refuse)
            .await
            .err()
            .expect("another agent");
        let err = format!("{err:#}");
        assert!(err.contains(&format!("1 other agent ({other})")), "{err}");
        // Allowed in, its state is read, and refused as unreadable
        let err = prepare(&spec, &server, &data, model(), Existing::Allow)
            .await
            .err()
            .expect("an unreadable state");
        let err = format!("{err:#}");
        assert!(err.contains(&format!("reading agent {other}")), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// One-step `--provision` of a name already installed here, with no
    /// registration pending, is refused before any request, as `prepare` is
    #[tokio::test]
    async fn one_step_refuses_a_name_already_installed() {
        let (server, fake) = Fake::start().await;
        let dir = scratch();
        let spec = spec(&dir, NAME);
        let data = dir.join("data");
        let id = provision(
            &spec,
            &operator(&dir),
            server.clone(),
            &data,
            model(),
            Existing::Refuse,
        )
        .await
        .unwrap();
        let installed = tree(&data, None);
        let err = provision(
            &spec,
            &operator(&dir),
            server.clone(),
            &data,
            model(),
            Existing::Allow,
        )
        .await
        .unwrap_err();
        let err = format!("{err:#}");
        assert!(err.contains(&format!("as agent {id}")), "{err}");
        assert!(err.contains("no registration of it is pending"), "{err}");
        let err = provision(
            &spec,
            &operator(&dir),
            server.clone(),
            &data,
            model(),
            Existing::Refuse,
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains(&format!("1 other agent ({id})")),
            "{err:#}"
        );
        assert_eq!(tree(&data, None), installed);
        assert_eq!(
            fake.requests()
                .iter()
                .filter(|r| r.starts_with("POST /agora/api/operator"))
                .count(),
            1
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn invisible_and_control_characters_are_escaped() {
        assert_eq!(shell_quote("a\u{7f}b"), r"$'a\x7fb'");
        assert_eq!(shell_quote("x\u{85}"), r"$'x\u0085'");
        assert_eq!(shell_quote("evil\u{202e}txt.sh"), r"$'evil\u202etxt.sh'");
        assert_eq!(shell_quote("zero\u{200b}width"), r"$'zero\u200bwidth'");
        assert_eq!(shell_quote("iso\u{2066}late"), r"$'iso\u2066late'");
        assert_eq!(shell_quote("plain é"), "'plain é'");
    }
}
