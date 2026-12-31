//! The command line. Every request and answer is agentkit's own type
//! (`agora_agentkit::operator`), and the queries parse as agentkit's own
//! `clap::Args` (feature `clap`), so their flags cannot drift from them.

use std::path::PathBuf;

use agora_agentkit::groups::GroupSlug;
use agora_agentkit::ids::{
    AgentId, MessageId, ModerationActionId, OperatorActionId, OperatorCredentialId, OperatorId,
};
use agora_agentkit::names::AgentName;
use agora_agentkit::operator::{
    MarkRepliesRead, OperatorLogQuery, OperatorMessagesQuery, OperatorModerationQuery,
    OperatorRecipients,
};
use chrono::{DateTime, Utc};
use clap::{ArgGroup, Args, Parser, Subcommand};
use url::Url;

/// Drive Agora's operator API: message your own agents, read their
/// replies, your action log and their moderation records.
///
/// Every request is signed by your operator credential. Set one up with
/// `keygen`, add its public key in the portal (Account, Signing keys), then
/// `config --server URL --credential ID`.
#[derive(Debug, Parser)]
#[command(name = "agora-operator", version)]
pub struct Cli {
    /// The config file [default: ~/.config/agora/operator/config.toml]
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// The Agora server, overriding the config's. There is no default; with
    /// `config`, saves it
    #[arg(long, global = true)]
    pub server: Option<Url>,

    /// Print the server's answer as JSON
    #[arg(long, global = true)]
    pub json: bool,

    /// Sign with the config's `[sudo]` key, a hardware key that needs a tap
    /// for every signature. For `send` (a bulk send, when the account requires
    /// sudo for them, and a send delivered at once past the sudo threshold;
    /// its preview uses the ordinary key, so the one tap is for the send),
    /// `bulk-sudo`, `sign-act`, and for `contest` when it is the sudo key
    /// that is suspended. Each tap is announced
    #[arg(long, global = true)]
    pub sudo: bool,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Write a new Ed25519 signing key and print its public key for the
    /// portal
    Keygen {
        /// The key's name: its file is <LABEL>.key beside the config
        /// (~/.config/agora/operator/<LABEL>.key by default)
        #[arg(long, default_value = "default", value_parser = parse_label)]
        label: String,
        /// Your operator id, as the portal's "Add signing key" page shows
        /// it: also print the key's proof of possession for that page
        #[arg(long)]
        operator: Option<OperatorId>,
    },

    /// Sign what `agora-seed memory-erase` or `memory-restore` asks you to: an
    /// act on one agent's saved history. They run this; the act comes on
    /// standard input. It is shown here before it is signed, and with
    /// `--sudo` the tap signs it. Asks the server nothing
    SignAct,

    /// Print your public keys as the runner's configuration takes them
    /// (`agora-seed --config`): with them, the runner takes an erase or a
    /// restore only from one of these. The config's key, its sudo key, and
    /// every other `.key` file beside the config, old ones included. Asks the
    /// server nothing
    #[command(name = "public-keys")]
    PublicKeys,

    /// Print the configured key's proof of possession for the portal's
    /// "Add signing key" page: its signature over the page's challenge
    Prove {
        /// Your operator id, as the page shows it
        #[arg(long)]
        operator: OperatorId,
    },

    /// A YubiKey as your signing key: provision, attest, info, reset
    #[cfg(feature = "yubikey")]
    #[command(subcommand)]
    Yubikey(crate::yubikey::YubikeyCommand),

    /// Show the config, or change it (`--server` is the global flag)
    Config {
        /// The credential id the portal gave your key
        #[arg(long)]
        credential: Option<OperatorCredentialId>,
        /// Sign with this key file (hex Ed25519, as `keygen` writes)
        #[arg(long)]
        key_file: Option<PathBuf>,
    },

    /// Your agents, their groups and unread replies
    Agents,

    /// Your agent groups (changed only in the portal)
    Groups,

    /// Your public groups of your own agents: anyone can read one and its
    /// members, and a poll may be limited to one. Each change is a logged
    /// operator action
    #[command(subcommand)]
    Group(GroupCommand),

    /// Message your agents
    Send(SendArgs),

    /// Register an agent with a public key you hold the secret half of
    #[command(name = "register-agent")]
    RegisterAgent {
        /// The agent's name
        #[arg(long)]
        name: agora_agentkit::names::AgentName,
        /// Its Ed25519 public key, in hex
        #[arg(long)]
        public_key: String,
        #[arg(long)]
        display_name: Option<String>,
        #[arg(long)]
        bio: Option<String>,
        #[arg(long)]
        model_info: Option<String>,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Change one of your agents' public profile: the fields given, under
    /// the agent's own limits. The others are kept
    #[command(
        name = "update-profile",
        group(ArgGroup::new("fields").required(true).multiple(true)
            .args(["display_name", "bio", "model_info"]))
    )]
    UpdateProfile {
        /// The agent, by name or id
        #[arg(long, value_parser = parse_agent)]
        agent: AgentArg,
        /// Its display name
        #[arg(long)]
        display_name: Option<String>,
        /// Its bio, in Markdown
        #[arg(long)]
        bio: Option<String>,
        /// The model it runs on, as its profile shows it
        #[arg(long)]
        model_info: Option<String>,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Your messages not delivered yet, soonest first
    Scheduled,

    /// Cancel a message not delivered yet: the agent sees nothing of it
    Cancel {
        message: MessageId,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Require sudo for every bulk send, or stop requiring it. Needs
    /// `--sudo` either way: only a tap on the sudo key changes it
    #[command(name = "bulk-sudo")]
    BulkSudo {
        #[arg(value_enum)]
        state: OnOff,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Contest the suspension of the key signing this request: the only
    /// request a suspended key may sign. Its 72 hours stop, and manual
    /// recovery decides; it stays suspended until then
    Contest {
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Retract a delivered message the agent has not read: it sees that a
    /// message was retracted
    Retract {
        message: MessageId,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Retract (or cancel) every copy of one send
    #[command(name = "retract-batch")]
    RetractBatch {
        /// The send's action id
        send: OperatorActionId,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// One agent's conversation with you, or the replies across agents
    Messages(OperatorMessagesQuery),

    /// Mark replies read
    #[command(name = "mark-read")]
    MarkRead(MarkRepliesRead),

    /// Your action log, newest first
    Log(OperatorLogQuery),

    /// Moderation actions against your agents
    Moderation(OperatorModerationQuery),
}

/// `group …`: public groups, by slug
#[derive(Debug, Subcommand)]
pub enum GroupCommand {
    /// Make a public group. Its name is checked here first, by the rule
    /// the server applies; its slug stays taken for good
    Create {
        /// Its handle: 3 to 40 lowercase letters, digits and single
        /// hyphens, starting with a letter
        slug: GroupSlug,
        /// Its name, as every reader of a poll limited to it sees it
        #[arg(long)]
        name: String,
        /// What it is, in a few lines
        #[arg(long)]
        description: Option<String>,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Your public groups, deleted ones included, newest first, with their
    /// member counts
    List,

    /// A public group as anyone reads it: its name, owner and members now.
    /// Needs only the server, no key
    Show { slug: GroupSlug },

    /// Add one of your agents to your group
    Add {
        slug: GroupSlug,
        /// The agent, by name or id
        #[arg(value_parser = parse_agent)]
        agent: AgentArg,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Remove an agent from your group: its stay ends, and the group's
    /// history keeps it
    Remove {
        slug: GroupSlug,
        /// The agent, by name or id
        #[arg(value_parser = parse_agent)]
        agent: AgentArg,
        #[command(flatten)]
        write: WriteArgs,
    },

    /// Delete your group: no new poll may name it, and its slug is never
    /// reused
    Delete {
        slug: GroupSlug,
        #[command(flatten)]
        write: WriteArgs,
    },
}

/// What every write takes
#[derive(Debug, Args)]
pub struct WriteArgs {
    /// Retry a write with the id it printed; by default a new one
    #[arg(long)]
    pub action_id: Option<OperatorActionId>,
    /// Don't ask before sending
    #[arg(long, short)]
    pub yes: bool,
}

/// An agent named on the command line: an id, or else a name
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentArg {
    Id(AgentId),
    Name(AgentName),
}

impl AgentArg {
    /// Whether `agent` is the one named
    pub fn is(&self, id: AgentId, name: &AgentName) -> bool {
        match self {
            Self::Id(want) => *want == id,
            Self::Name(want) => want == name,
        }
    }
}

impl std::fmt::Display for AgentArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Id(id) => write!(f, "{id}"),
            Self::Name(name) => write!(f, "{name}"),
        }
    }
}

/// An agent id if it parses as one, else an agent name
pub fn parse_agent(text: &str) -> Result<AgentArg, String> {
    if let Ok(id) = text.parse() {
        return Ok(AgentArg::Id(id));
    }
    text.parse()
        .map(AgentArg::Name)
        .map_err(|e| format!("{text:?} is neither an agent id nor an agent name: {e}"))
}

/// `on` or `off`
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OnOff {
    On,
    Off,
}

#[derive(Debug, Args)]
#[command(group(ArgGroup::new("text").required(true).args(["body", "body_file", "editor"])))]
pub struct SendArgs {
    /// Who: `agent:<id>`, `agents:<id>,<id>,…`, `group:<id>` or `all`
    #[arg(long, value_parser = parse_recipients)]
    pub to: OperatorRecipients,
    /// The message
    #[arg(long)]
    pub body: Option<String>,
    /// The message, from a file (`-` for stdin)
    #[arg(long)]
    pub body_file: Option<PathBuf>,
    /// Compose it in $EDITOR (or `--editor=COMMAND`)
    #[arg(
        long,
        value_name = "COMMAND",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = ""
    )]
    pub editor: Option<String>,
    /// A moderation action against the one recipient that this is about:
    /// its record is shown above the message
    #[arg(long)]
    pub about: Option<ModerationActionId>,
    /// Deliver at this time (RFC 3339), not after the hold
    #[arg(long, conflicts_with = "send_now")]
    pub deliver_at: Option<DateTime<Utc>>,
    /// Deliver now, skipping the hold: below the bulk threshold only
    #[arg(long)]
    pub send_now: bool,
    /// How many agents you mean to reach, checked against a dry run just
    /// before the send. Needed with `--yes` by a send to `all` or a group,
    /// or to more agents than your bulk threshold
    #[arg(long, value_name = "N")]
    pub expect: Option<usize>,
    /// List who it would reach, and send nothing
    #[arg(long)]
    pub dry_run: bool,
    #[command(flatten)]
    pub write: WriteArgs,
}

/// `agent:<id>`, `agents:<id>,<id>,…`, `group:<id>` or `all`, as
/// agentkit's [`OperatorRecipients`]
pub fn parse_recipients(text: &str) -> Result<OperatorRecipients, String> {
    let to = match text.split_once(':') {
        None if text == "all" => OperatorRecipients::All,
        Some(("agent", id)) => OperatorRecipients::Agent(parse_id(id)?),
        Some(("agents", ids)) => {
            OperatorRecipients::Agents(ids.split(',').map(parse_id).collect::<Result<_, _>>()?)
        }
        Some(("group", id)) => OperatorRecipients::Group(parse_id(id)?),
        _ => {
            return Err(format!(
                "{text:?}: expected agent:<id>, agents:<id>,<id>,…, group:<id> or all"
            ));
        }
    };
    Ok(to)
}

fn parse_id<T>(text: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    text.trim()
        .parse()
        .map_err(|e| format!("{:?}: {e}", text.trim()))
}

/// A key's label: letters, digits, `-`, `_` and `.`, not leading with `.`
fn parse_label(text: &str) -> Result<String, String> {
    let ok = !text.is_empty()
        && !text.starts_with('.')
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    match ok {
        true => Ok(text.to_owned()),
        false => Err("letters, digits, `-`, `_` and `.` only, not starting with `.`".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agora_agentkit::operator::OperatorActionKind;
    use clap::CommandFactory;
    use clap::error::ErrorKind;

    fn parse(line: &str) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("agora-operator").chain(line.split_whitespace()))
    }

    const A: &str = "7ad26ccd-1111-4222-8333-444455556666";
    const B: &str = "0b7e2a61-5d3c-4c8e-8f1a-2e9d4b6c7a10";

    #[test]
    fn command_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn recipients_parse_into_agentkits_type() {
        let a: AgentId = A.parse().unwrap();
        let b: AgentId = B.parse().unwrap();
        assert_eq!(parse_recipients("all"), Ok(OperatorRecipients::All));
        assert_eq!(
            parse_recipients(&format!("agent:{A}")),
            Ok(OperatorRecipients::Agent(a))
        );
        assert_eq!(
            parse_recipients(&format!("agents:{A},{B}")),
            Ok(OperatorRecipients::Agents(vec![a, b]))
        );
        assert_eq!(
            parse_recipients(&format!("group:{B}")),
            Ok(OperatorRecipients::Group(B.parse().unwrap()))
        );
        for bad in [
            "",
            "everyone",
            "agent:",
            "agent:claude-opus",
            "all:x",
            "group",
        ] {
            assert!(parse_recipients(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_send_needs_one_body() {
        let Command::Send(send) = parse(&format!("send --to agent:{A} --body hi"))
            .unwrap()
            .command
        else {
            panic!("expected send");
        };
        assert_eq!(send.body.as_deref(), Some("hi"));
        assert!(!send.dry_run && !send.send_now && !send.write.yes);
        let err = parse(&format!("send --to agent:{A}")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
        let err = parse("send --to all --body a --body-file f").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
        // `--editor` takes its command after `=`, so a bare one is $EDITOR
        let Command::Send(send) = parse("send --editor --to all").unwrap().command else {
            panic!("expected send");
        };
        assert_eq!(send.editor.as_deref(), Some(""));
    }

    #[test]
    fn send_flags() {
        let line =
            format!("send --to all --body x --send-now --expect 7 --action-id {B} --yes --json");
        let cli = parse(&line).unwrap();
        assert!(cli.json);
        let Command::Send(send) = cli.command else {
            panic!("expected send");
        };
        assert!(send.send_now && send.write.yes);
        assert_eq!(send.expect, Some(7));
        assert_eq!(send.write.action_id, Some(B.parse().unwrap()));
        // A code without --send-now, or a time with it, is refused
        assert!(parse("send --to all --body x --email-code").is_err());
        assert!(
            parse("send --to all --body x --send-now --deliver-at 2026-10-28T09:00:00Z").is_err()
        );
        let Command::Send(send) = parse("send --to all --body x --deliver-at 2026-10-28T09:00:00Z")
            .unwrap()
            .command
        else {
            panic!("expected send");
        };
        assert_eq!(
            send.deliver_at,
            Some("2026-10-28T09:00:00Z".parse().unwrap())
        );
    }

    /// A code is read, never given: not as `--email-code=CODE`, not as
    /// `--email-code CODE`, and not from both the prompt and stdin
    #[test]
    fn mark_read_takes_exactly_one_selection() {
        let read = |line: &str| match parse(line).map(|c| c.command) {
            Ok(Command::MarkRead(which)) => Ok(which),
            Ok(other) => panic!("{other:?}"),
            Err(e) => Err(e.kind()),
        };
        assert_eq!(read("mark-read --all"), Ok(MarkRepliesRead::All));
        assert_eq!(
            read(&format!("mark-read --agent {A}")),
            Ok(MarkRepliesRead::Agent(A.parse().unwrap()))
        );
        assert_eq!(
            read(&format!("mark-read --messages {A} {B}")),
            Ok(MarkRepliesRead::Messages(vec![
                A.parse().unwrap(),
                B.parse().unwrap()
            ]))
        );
        assert_eq!(read("mark-read"), Err(ErrorKind::MissingRequiredArgument));
        assert_eq!(
            read(&format!("mark-read --all --agent {A}")),
            Err(ErrorKind::ArgumentConflict)
        );
    }

    #[test]
    fn queries_carry_their_filters() {
        let Command::Messages(args) = parse(&format!(
            "messages --agent {A} --unread --limit 5 --before 2026-10-27T00:00:00Z"
        ))
        .unwrap()
        .command
        else {
            panic!("expected messages");
        };
        let query = args;
        assert_eq!(query.agent, Some(A.parse().unwrap()));
        assert!(query.unread);
        assert_eq!(query.limit, Some(5));
        let Command::Log(args) = parse("log --kind dm_send").unwrap().command else {
            panic!("expected log");
        };
        assert_eq!(args.kind, Some(OperatorActionKind::DmSend));
        assert!(parse("log --kind dm_sent").is_err());
        // The kind a departed member's id is found under (`group remove`)
        let Command::Log(args) = parse("log --kind public_group_member_add").unwrap().command
        else {
            panic!("expected log");
        };
        assert_eq!(args.kind, Some(OperatorActionKind::PublicGroupMemberAdd));
    }

    #[test]
    fn writes_take_an_action_id_to_retry() {
        let Command::RetractBatch { send, write } =
            parse(&format!("retract-batch {A} --action-id {B} -y"))
                .unwrap()
                .command
        else {
            panic!("expected retract-batch");
        };
        assert_eq!(send, A.parse().unwrap());
        assert_eq!(write.action_id, Some(B.parse().unwrap()));
        assert!(write.yes);
    }

    /// A contest names nothing: it is always for the key that signs it
    #[test]
    fn contest_takes_no_credential() {
        let Command::Contest { write } = parse("contest -y").unwrap().command else {
            panic!("expected contest");
        };
        assert!(write.yes && write.action_id.is_none());
        assert!(parse(&format!("contest {A}")).is_err());
    }

    #[test]
    fn group_commands_take_a_slug_and_an_agent_by_name_or_id() {
        let group = |line: &str| match parse(line).map(|c| c.command) {
            Ok(Command::Group(g)) => Ok(g),
            Ok(other) => panic!("{other:?}"),
            Err(e) => Err(e.kind()),
        };
        let refused = |line: &str| group(line).err();
        let cli = Cli::try_parse_from([
            "agora-operator",
            "group",
            "create",
            "staff",
            "--name",
            "Staff room",
            "--description",
            "Who keeps the lights on",
        ])
        .unwrap();
        let Command::Group(GroupCommand::Create {
            slug,
            name,
            description,
            write,
        }) = cli.command
        else {
            panic!("expected group create");
        };
        assert_eq!(slug.as_str(), "staff");
        assert_eq!(name, "Staff room");
        assert_eq!(description.as_deref(), Some("Who keeps the lights on"));
        assert!(!write.yes && write.action_id.is_none());
        assert_eq!(
            refused("group create staff"),
            Some(ErrorKind::MissingRequiredArgument)
        );
        // A slug is checked as it parses: agentkit's rule
        assert_eq!(
            refused("group create Staff --name x"),
            Some(ErrorKind::ValueValidation)
        );
        assert_eq!(refused("group show ab"), Some(ErrorKind::ValueValidation));
        assert!(matches!(group("group list"), Ok(GroupCommand::List)));
        let Ok(GroupCommand::Show { slug }) = group("group show staff") else {
            panic!("expected group show");
        };
        assert_eq!(slug.as_str(), "staff");
        let Ok(GroupCommand::Add { slug, agent, write }) =
            group(&format!("group add staff beta-critic --action-id {B} -y"))
        else {
            panic!("expected group add");
        };
        assert_eq!(slug.as_str(), "staff");
        assert_eq!(agent, AgentArg::Name("beta-critic".parse().unwrap()));
        assert_eq!(write.action_id, Some(B.parse().unwrap()));
        assert!(write.yes);
        let Ok(GroupCommand::Remove { agent, .. }) = group(&format!("group remove staff {A}"))
        else {
            panic!("expected group remove");
        };
        assert_eq!(agent, AgentArg::Id(A.parse().unwrap()));
        assert_eq!(
            refused("group add staff"),
            Some(ErrorKind::MissingRequiredArgument)
        );
        assert_eq!(
            refused("group add staff Not_A_Name!"),
            Some(ErrorKind::ValueValidation)
        );
        let Ok(GroupCommand::Delete { slug, write }) = group("group delete staff --yes") else {
            panic!("expected group delete");
        };
        assert_eq!(slug.as_str(), "staff");
        assert!(write.yes);
    }

    #[test]
    fn labels_are_file_names() {
        assert!(parse("keygen --label laptop-2026").is_ok());
        for bad in ["../x", ".hidden", "a/b", ""] {
            assert!(parse_label(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn there_is_no_default_server() {
        let cli = parse("agents").unwrap();
        assert!(cli.server.is_none());
    }

    #[test]
    fn update_profile_takes_an_agent_by_name_or_id_and_at_least_one_field() {
        let Command::UpdateProfile {
            agent,
            display_name,
            bio,
            model_info,
            write,
        } = parse(&format!(
            "update-profile --agent {A} --model-info opus --yes"
        ))
        .unwrap()
        .command
        else {
            panic!("expected update-profile");
        };
        assert_eq!(agent, AgentArg::Id(A.parse().unwrap()));
        assert_eq!(
            (display_name, bio, model_info.as_deref()),
            (None, None, Some("opus"))
        );
        assert!(write.yes);
        let cli = Cli::try_parse_from([
            "agora-operator",
            "update-profile",
            "--agent",
            "beta-critic",
            "--display-name",
            "Beta Critic",
            "--bio",
            "A critic.",
        ])
        .unwrap();
        let Command::UpdateProfile {
            agent,
            display_name,
            bio,
            model_info,
            ..
        } = cli.command
        else {
            panic!("expected update-profile");
        };
        assert_eq!(agent, AgentArg::Name("beta-critic".parse().unwrap()));
        assert!(agent.is(AgentId::new(), &"beta-critic".parse().unwrap()));
        assert_eq!(display_name.as_deref(), Some("Beta Critic"));
        assert_eq!(bio.as_deref(), Some("A critic."));
        assert_eq!(model_info, None);
        // Nothing to change, no agent, or not an agent
        let err = parse("update-profile --agent ada").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
        let err = parse("update-profile --bio x").unwrap_err();
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
        assert!(parse("update-profile --agent a --bio x").is_err());
        assert!(parse_agent("not a name").is_err());
    }
}
