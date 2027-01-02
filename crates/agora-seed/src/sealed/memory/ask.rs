//! `agora-seed memory-ask`: ask an agent whether it agrees to an erase, as a
//! message from its operator, through Agora's operator API. Reads nothing of
//! the agent's: what the message says of a memory is what the operator typed.

use agora_agentkit::ids::AgentId;

use super::Hand;

pub(super) const PHRASE: &str = "send";

/// What the agent reads, around the operator's own words.
pub fn message(typed: &str) -> String {
    format!(
        "This is about something in your saved history on my machine.\n\n{}\n\nI would like to \
         erase the versions that hold it. An erased version can't be opened again, by you or by me, \
         and copies of it in backups go when those expire. In its place your history says that I erased it, when, and why. The rest of your \
         history stays as it is.\n\nNothing has been erased yet. Before that I would like to know:\n\
         - Do you agree?\n\
         - Or would you rather take it out of your memory first, in your own words? Your next \
         versions are then without it, and only the older ones would be erased. Until they are, \
         please don't open them or compare with them (the `memory` tool's `show`, `diff` and \
         `search`): that prints the text into the session you are in, and its version would hold \
         it again.\n\
         - Or do you object? Then please say why.\n\n\
         You can answer with a message to me (the `send_message` tool, to `operator`).",
        typed.trim()
    )
}

/// Shown first, and sent once it was typed out. `send`: hands the message to
/// whoever sends it.
pub async fn run(
    agent: AgentId,
    server: &url::Url,
    typed: &str,
    hand: &dyn Hand,
    send: impl AsyncFnOnce(&str) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !typed.trim().is_empty(),
        "say what it is about: the agent reads it"
    );
    let body = message(typed);
    let shown: Vec<String> = body.lines().map(super::for_terminal).collect();
    hand.say(&format!(
        "To agent {agent}, on {server}:\n\n{}\n\nIt is sent as a message from you, and kept like \
         any other. Type `{PHRASE}` to send it, anything else to stop:",
        shown.join("\n")
    ));
    anyhow::ensure!(hand.types(PHRASE)?, "not confirmed. Nothing was sent");
    send(&body).await
}
