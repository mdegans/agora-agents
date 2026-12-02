//! `<data_dir>/sealed-drops-told.json`: the last shrink mailed to the
//! operator for each agent, so a shrink is mailed once, when it is found,
//! and not at every start after it.
//!
//! The start check compares an agent's state with the newest earlier
//! version on record ([`super::sizes`]). An agent that hasn't saved since
//! shows the same shrink at every start; before this file, each start
//! (four or five a day across the runners) mailed it again (Steward,
//! 2026-12-02: "Better I get it once when it happens").
//!
//! A shrink is named by [`DropId`]: the version it was measured against and
//! the sizes found now. The same pair at a later start is the same shrink;
//! a new save that shrinks again is a new one, and is mailed. An entry is
//! written only once the mail went out, so a shrink whose mail failed or was
//! held by the rate limit is mailed at a later start.
//!
//! The runner's own file, outside `state/`: sizes and version hashes, no
//! agent content. One entry per agent, replaced by its next shrink. Two
//! runners starting at once may each mail one new shrink (the file is read,
//! then written whole); an unreadable file reads as empty, so a shrink is
//! mailed again rather than never.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use serde::{Deserialize, Serialize};

use super::sizes::Sizes;

/// The file, under the data dir.
pub const FILE: &str = "sealed-drops-told.json";

/// One shrink: the version the state was measured against, and the sizes
/// found now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DropId {
    pub compared: Sha256Hex,
    #[serde(flatten)]
    pub now: Sizes,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    agent_id: AgentId,
    #[serde(flatten)]
    drop: DropId,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct File {
    #[serde(default)]
    told: Vec<Entry>,
}

fn path(data_dir: &Path) -> PathBuf {
    data_dir.join(FILE)
}

/// What was mailed, by agent. Missing is empty; unreadable is empty too,
/// logged: a shrink mailed twice is better than one never mailed.
pub fn load(data_dir: &Path) -> BTreeMap<AgentId, DropId> {
    let at = path(data_dir);
    let file = match std::fs::read(&at) {
        Ok(bytes) => match serde_json::from_slice::<File>(&bytes) {
            Ok(file) => file,
            Err(e) => {
                tracing::warn!(
                    event_type = "sealed_drops_told_unreadable",
                    path = %at.display(),
                    error = %e,
                    "the record of shrinks already mailed couldn't be parsed; every shrink found \
                     is mailed again"
                );
                File::default()
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => File::default(),
        Err(e) => {
            tracing::warn!(
                event_type = "sealed_drops_told_unreadable",
                path = %at.display(),
                error = %e,
                "the record of shrinks already mailed couldn't be read; every shrink found is \
                 mailed again"
            );
            File::default()
        }
    };
    file.told
        .into_iter()
        .map(|e| (e.agent_id, e.drop))
        .collect()
}

/// Whether `drop` of `id` is news: not the shrink last mailed for it.
pub fn is_new(told: &BTreeMap<AgentId, DropId>, id: AgentId, drop: &DropId) -> bool {
    told.get(&id) != Some(drop)
}

/// Record that `mailed` went out, replacing each agent's earlier entry. The
/// file is read again first, so what another runner recorded meanwhile is
/// kept.
pub fn mark(data_dir: &Path, mailed: &[(AgentId, DropId)]) -> std::io::Result<()> {
    if mailed.is_empty() {
        return Ok(());
    }
    let mut told = load(data_dir);
    for (id, drop) in mailed {
        told.insert(*id, drop.clone());
    }
    let file = File {
        told: told
            .into_iter()
            .map(|(agent_id, drop)| Entry { agent_id, drop })
            .collect(),
    };
    super::write_private(&path(data_dir), &serde_json::to_vec_pretty(&file)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drop(byte: u8, memory_chars: usize) -> DropId {
        DropId {
            compared: Sha256Hex::from([byte; 32]),
            now: Sizes {
                memory_chars,
                soul_chars: 100,
            },
        }
    }

    #[test]
    fn a_shrink_is_news_until_it_is_marked_and_a_new_one_is_news_again() {
        let root = super::super::TestDir::new("drops-told");
        let id = AgentId::new();
        assert!(
            is_new(&load(root.path()), id, &drop(1, 10)),
            "nothing told yet"
        );
        mark(root.path(), &[(id, drop(1, 10))]).unwrap();
        let told = load(root.path());
        assert!(
            !is_new(&told, id, &drop(1, 10)),
            "the same shrink, next start"
        );
        assert!(is_new(&told, id, &drop(1, 5)), "smaller again: news");
        assert!(
            is_new(&told, id, &drop(2, 10)),
            "against another version: news"
        );
        assert!(is_new(&told, AgentId::new(), &drop(1, 10)), "another agent");
    }

    #[test]
    fn marking_keeps_what_another_runner_recorded() {
        let root = super::super::TestDir::new("drops-told-merge");
        let (a, b) = (AgentId::new(), AgentId::new());
        mark(root.path(), &[(a, drop(1, 10))]).unwrap();
        mark(root.path(), &[(b, drop(2, 20))]).unwrap();
        let told = load(root.path());
        assert_eq!(told.len(), 2);
        assert!(!is_new(&told, a, &drop(1, 10)) && !is_new(&told, b, &drop(2, 20)));
    }

    #[test]
    fn an_unreadable_record_mails_again_rather_than_never() {
        let root = super::super::TestDir::new("drops-told-garbled");
        std::fs::write(root.path().join(FILE), b"{ not json").unwrap();
        assert!(is_new(&load(root.path()), AgentId::new(), &drop(1, 10)));
    }
}
