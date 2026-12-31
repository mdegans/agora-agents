//! The command line of the operator's commands. What must not be in a
//! command line (the shell keeps it, and every user of the machine can read
//! it while the program runs) comes from a file or is asked for.

use std::io::{IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};

use agora_agent_lib::act_to_sign::{ActToSign, COMMAND, PROGRAM};
use agora_agent_lib::secret_input::{SecretSource, read_secret};
use agora_agentkit::ids::{AgentId, OperatorId};
use agora_agentkit::state::acts::{ActProof, ActReason};
use anyhow::Context as _;
use zeroize::Zeroizing;

use super::words::Words;
use super::{Env, Hand, Operator, Signs, VersionName, ask, bring_back, erase, look};

#[derive(Debug, clap::Args)]
pub struct WordsArgs {
    /// The words to look for, from this file: one phrase a line, in lower or
    /// upper case, each looked for as a whole. Give every way it may be
    /// written (a phone number with and without spaces). Without this you are
    /// asked for one phrase, and what you type isn't shown. The words are
    /// never logged or kept; the file is yours to delete.
    #[arg(long)]
    words_file: Option<PathBuf>,
}

impl WordsArgs {
    fn read(&self) -> anyhow::Result<Words> {
        let text = match &self.words_file {
            Some(path) => Zeroizing::new(
                std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?,
            ),
            None => read_secret("The words to look for (not shown)", SecretSource::Prompt)?,
        };
        Words::read(&text)
    }
}

#[derive(Debug, clap::Args)]
pub struct ReasonArgs {
    /// Why, from this file (1 to 2,000 characters). Without this you are
    /// asked for it. The agent reads it, and what an erase or a restore says
    /// is kept for good: say what it was about, never the thing itself.
    #[arg(long)]
    reason_file: Option<PathBuf>,
}

impl ReasonArgs {
    fn read(&self) -> anyhow::Result<ActReason> {
        let text = text_from(
            self.reason_file.as_deref(),
            "Why? The agent reads this (one line)",
        )?;
        Ok(ActReason::new(text.trim())?)
    }
}

/// From a file, or one line typed at the terminal.
fn text_from(file: Option<&Path>, question: &str) -> anyhow::Result<String> {
    if let Some(path) = file {
        return std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()));
    }
    anyhow::ensure!(
        std::io::stdin().is_terminal(),
        "{question}: there is no terminal to ask on, so give it in a file"
    );
    print!("{question}: ");
    std::io::stdout().flush()?;
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(line)
}

/// `agora-operator`, which signs and sends for the operator: this program
/// holds no operator's key.
#[derive(Debug, clap::Args)]
pub struct SignerArgs {
    /// The config file that `agora-operator` uses, which names your key.
    /// Default: its own (`~/.config/agora/operator/config.toml`).
    #[arg(long)]
    operator_config: Option<PathBuf>,
    /// Sign with the `[sudo]` key of that config: a security key that has to
    /// be touched for each signature.
    #[arg(long)]
    sudo: bool,
}

/// [`SignerArgs`]' program: started without a shell, and nothing private in
/// its arguments.
pub struct OperatorProgram {
    program: PathBuf,
    config: Option<PathBuf>,
    sudo: bool,
}

impl From<SignerArgs> for OperatorProgram {
    fn from(args: SignerArgs) -> Self {
        Self {
            program: PROGRAM.into(),
            config: args.operator_config,
            sudo: args.sudo,
        }
    }
}

impl OperatorProgram {
    #[cfg(test)]
    pub fn at(program: PathBuf) -> Self {
        Self {
            program,
            config: None,
            sudo: true,
        }
    }

    /// Run it with `input` on its standard input. What it says to the operator
    /// goes to the terminal; its answer is returned.
    async fn run(&self, args: &[&str], input: &[u8]) -> anyhow::Result<Vec<u8>> {
        use tokio::io::AsyncWriteExt as _;
        let mut command = tokio::process::Command::new(&self.program);
        if let Some(config) = &self.config {
            command.arg("--config").arg(config);
        }
        if self.sudo {
            command.arg("--sudo");
        }
        command
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = command.spawn().with_context(|| {
            format!(
                "starting `{}`, which has your key and has to be installed (agora-agents, \
                 crates/agora-operator)",
                self.program.display()
            )
        })?;
        let mut stdin = child.stdin.take().context("it has no standard input")?;
        // One that ends early says why itself
        let given = stdin.write_all(input).await;
        drop(stdin);
        let done = child.wait_with_output().await?;
        anyhow::ensure!(
            done.status.success(),
            "`{}` didn't do it ({}): it says why above",
            self.program.display(),
            done.status
        );
        given.context("handing it over")?;
        Ok(done.stdout)
    }
}

#[async_trait::async_trait]
impl Signs for OperatorProgram {
    async fn sign(&self, asked: &ActToSign) -> anyhow::Result<ActProof> {
        let input = Zeroizing::new(serde_json::to_vec(asked)?);
        let said = self.run(&[COMMAND], &input).await?;
        serde_json::from_slice(&said)
            .map_err(|e| anyhow::anyhow!("its answer isn't a signature ({:?})", e.classify()))
    }
}

/// `agora-seed memory-find`
#[derive(Debug, clap::Args)]
pub struct FindArgs {
    #[arg(long)]
    agent: AgentId,
    #[command(flatten)]
    words: WordsArgs,
    #[command(flatten)]
    reason: ReasonArgs,
    /// Also print the lines that have the words. The agent is told that you
    /// were shown them.
    #[arg(long)]
    lines: bool,
}

/// `agora-seed memory-ask`
#[derive(Debug, clap::Args)]
pub struct AskArgs {
    #[arg(long)]
    agent: AgentId,
    /// What it is about, in your words, from this file. Without this you are
    /// asked for it (one line). Agora's servers can read a message from an
    /// operator, so don't repeat what is to go.
    #[arg(long)]
    message_file: Option<PathBuf>,
    #[command(flatten)]
    signer: SignerArgs,
}

/// `agora-seed memory-erase`
#[derive(Debug, clap::Args)]
pub struct EraseArgs {
    #[arg(long)]
    agent: AgentId,
    /// A version to erase, by its number, or by 8 or more digits of its head
    /// where two lines have one of that number (`memory-find` prints both).
    /// Repeat the flag: every version is named, and only those go. Not needed
    /// to go on with an erase that was cut short.
    #[arg(long = "version")]
    versions: Vec<VersionName>,
    /// Your operator id, as the portal's "Add signing key" page shows it.
    #[arg(long)]
    operator: OperatorId,
    #[command(flatten)]
    words: WordsArgs,
    #[command(flatten)]
    reason: ReasonArgs,
    /// Go on although this damaged record (by its number or head), or this
    /// file (by its name), can't be read and may hold it too. Repeat the
    /// flag. The report says so.
    #[arg(long)]
    go_on_without: Vec<String>,
    #[command(flatten)]
    signer: SignerArgs,
}

/// `agora-seed memory-restore`
#[derive(Debug, clap::Args)]
pub struct RestoreArgs {
    #[arg(long)]
    agent: AgentId,
    /// The version to go back to, by its number or by 8 or more digits of its
    /// head.
    #[arg(long)]
    version: VersionName,
    /// Your operator id, as the portal's "Add signing key" page shows it.
    #[arg(long)]
    operator: OperatorId,
    #[command(flatten)]
    reason: ReasonArgs,
    #[command(flatten)]
    signer: SignerArgs,
}

/// Who runs a command at a terminal.
pub struct Terminal;

impl Hand for Terminal {
    fn say(&self, text: &str) {
        println!("{text}");
    }

    fn types(&self, phrase: &str) -> anyhow::Result<bool> {
        anyhow::ensure!(
            std::io::stdin().is_terminal(),
            "this has to be typed by a person at a terminal: there is no flag for it"
        );
        print!("> ");
        std::io::stdout().flush()?;
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        Ok(line.trim() == phrase)
    }
}

pub async fn find(env: &Env<'_>, args: FindArgs) -> anyhow::Result<()> {
    let words = args.words.read()?;
    let reason = args.reason.read()?;
    let looked = look::find(env, args.agent, &words, &reason, args.lines).await?;
    print!("{}", looked.report(args.lines));
    println!("The agent is told at its next session that you searched, when, and why.");
    Ok(())
}

pub async fn erase(env: &Env<'_>, args: EraseArgs) -> anyhow::Result<()> {
    let words = args.words.read()?;
    let reason = match args.versions.is_empty() && args.reason.reason_file.is_none() {
        // To go on with one: it has its reason
        true => None,
        false => Some(args.reason.read()?),
    };
    let signs = OperatorProgram::from(args.signer);
    let report = erase::run(
        env,
        erase::Request {
            agent: args.agent,
            versions: args.versions,
            without: args.go_on_without,
        },
        &words,
        reason.as_ref(),
        &Operator {
            id: args.operator,
            signs: &signs,
        },
        &Terminal,
    )
    .await?;
    anyhow::ensure!(report.done, "not done: what is left is listed above");
    Ok(())
}

pub async fn restore(env: &Env<'_>, args: RestoreArgs) -> anyhow::Result<()> {
    let reason = args.reason.read()?;
    let signs = OperatorProgram::from(args.signer);
    let done = bring_back::run(
        env,
        args.agent,
        &args.version,
        &reason,
        &Operator {
            id: args.operator,
            signs: &signs,
        },
        &Terminal,
    )
    .await?;
    println!(
        "Agent {}: version {} brought back as version {}. {} The agent is told at its next session.",
        args.agent,
        done.from.seq,
        done.head.seq,
        match done.another {
            false => {
                "The state before it is in its history, and archived beside state.json."
            }
            true => {
                "THE AGENT RUNS ON ANOTHER STATE, saved since, which was kept: to have it run on \
                 that version, run this again."
            }
        }
    );
    Ok(())
}

/// Reads nothing of the agent's, and needs no lock on it.
pub async fn ask(server: &url::Url, args: AskArgs) -> anyhow::Result<()> {
    let typed = text_from(
        args.message_file.as_deref(),
        "What is it about? The agent reads this (one line)",
    )?;
    let program = OperatorProgram::from(args.signer);
    let to = format!("agent:{}", args.agent);
    ask::run(args.agent, server, &typed, &Terminal, async |body: &str| {
        let send = [
            "--server",
            server.as_str(),
            "send",
            "--to",
            &to,
            "--body-file",
            "-",
            // Typed out already, and there is no terminal on its input
            "--yes",
        ];
        let said = program.run(&send, body.as_bytes()).await?;
        print!("{}", String::from_utf8_lossy(&said));
        Ok(())
    })
    .await?;
    println!("Its answer comes to you as its messages do (`agora-operator messages`).");
    Ok(())
}
