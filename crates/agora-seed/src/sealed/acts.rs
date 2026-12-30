//! What an operator did to an agent's saved history, as the runner reads it
//! (agora `docs/design-memory-tombstones.md`): whole versions erased, each
//! with a tombstone in its place, and an earlier version brought back as a
//! new one. **Readers only**: nothing here, or anywhere in the runner yet,
//! erases a version, brings one back or writes an entry that says so.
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
use agora_agentkit::state::SignedStateEntry;
use agora_agentkit::state::acts::{ActError, SignedStateAct};
use agora_agentkit::state::storage::{ActProblem, OutboxItem};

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

/// Refuse to set `aside` a tombstone: the line that goes on would hold the
/// erased version without its mark (and Agora may still have its content),
/// so an erase would be undone without a word. The way on is to erase it
/// again there, which this runner can't do yet.
pub fn refuse_losing<'a>(aside: impl IntoIterator<Item = &'a OutboxItem>) -> anyhow::Result<()> {
    let n = aside
        .into_iter()
        .filter(|i| i.entry.entry.kind == StateEntryKind::Deleted)
        .count();
    anyhow::ensure!(
        n == 0,
        "this would set aside the record that {n} version(s) of the agent's history were \
         erased: the line that goes on would hold them again with no mark, and Agora may still \
         have their content. This runner can't erase them there again yet, so nothing was \
         changed"
    );
    Ok(())
}

// Why a reason couldn't be checked or read, in the agent's words: after
// "Your runner couldn't check that your operator signed it:" and "The reason
// they gave couldn't be read:" (agentkit's `OperatorReason`).

/// The signature is good, and nothing here says whose key made it.
pub const KEY_NOT_KNOWN: &str = "it doesn't know your operator's key";
/// The signature isn't one over this reason.
pub const NOT_SIGNED: &str = "the signature with it doesn't match";
/// A passkey's signature without the touch.
pub const NOT_TOUCHED: &str = "the security key that signed it wasn't touched";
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

/// Why an act is not this entry's, or not one, in the agent's words.
fn unread(e: &ActError) -> &'static str {
    match e {
        ActError::AnotherAgent => "it is about another agent",
        ActError::AnotherVersion => "it is about another version",
        ActError::AnotherPlace => "it was signed for another place in your history",
        ActError::AnotherDeed => "it is about something else your operator did",
        ActError::UnknownVersion(_) => "it was written by a newer program than your runner",
        _ => "it isn't in a form your runner can read",
    }
}

/// What the agent is told of an act that opened: its reason, and how far
/// the runner could check it.
///
/// Never [`OperatorReason::Checked`] today: the signature shows that the key
/// beside it signed, not whose key that is, and the runner is told nowhere
/// what its operator's key is. When it is, this is where it is compared.
pub fn reason(act: Result<SignedStateAct, ActError>) -> OperatorReason {
    let act = match act {
        Ok(act) => act,
        Err(e) => {
            return OperatorReason::Unread {
                why: unread(&e).into(),
            };
        }
    };
    let why = match act.verify() {
        Ok(_) => KEY_NOT_KNOWN,
        Err(ActError::NotTouched) => NOT_TOUCHED,
        Err(_) => NOT_SIGNED,
    };
    OperatorReason::Unchecked {
        reason: act.act.reason,
        why: why.into(),
    }
}

/// [`reason`], of the act sealed with a version brought back.
pub fn reason_with(act: Result<SignedStateAct, ActProblem>) -> OperatorReason {
    match act {
        Ok(act) => reason(Ok(act)),
        Err(ActProblem::Missing) => OperatorReason::Unread {
            why: NO_REASON.into(),
        },
        // agentkit keeps the error's text only: the same one is found again
        Err(ActProblem::Refused(said)) => {
            let e = [
                ActError::AnotherAgent,
                ActError::AnotherVersion,
                ActError::AnotherPlace,
                ActError::AnotherDeed,
            ]
            .into_iter()
            .find(|e| e.to_string() == said)
            .unwrap_or(ActError::Unreadable);
            reason(Err(e))
        }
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
    let unchecked = [KEY_NOT_KNOWN, NOT_SIGNED, NOT_TOUCHED]
        .map(|why| format!("Your runner couldn't check that your operator signed it: {why}."));
    let refused = [
        ActError::AnotherAgent,
        ActError::AnotherVersion,
        ActError::AnotherPlace,
        ActError::AnotherDeed,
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
            NO_REASON,
        ])
        .map(|why| format!("The reason they gave couldn't be read: {why}."));
    unchecked
        .into_iter()
        .chain(unread)
        .map(|text| Text::new("OperatorReason", To::Any, text))
        .collect()
}
