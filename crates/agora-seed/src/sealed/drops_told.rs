//! `<data_dir>/sealed-drops-told.json`: the last shrink mailed to the
//! operator for each agent, and those found but not yet mailed, so that a
//! shrink is mailed once, when it is found, and never lost.
//!
//! The start check compares an agent's state with the newest earlier
//! version on record ([`super::sizes`]). An agent that hasn't saved since
//! shows the same shrink at every start; before this file, each start
//! (four or five a day across the runners) mailed it again (Steward,
//! 2026-12-02: "Better I get it once when it happens").
//!
//! A shrink is named by [`DropId`]: the version it was measured against and
//! the sizes found now. The same pair at a later start is the same shrink;
//! a new save that shrinks again is a new one, and is mailed.
//!
//! **Pending.** A shrink whose mail didn't go out (it failed, or the rate
//! limit held it) is kept here as pending and mailed at the next start,
//! **whether or not that start finds it again**. A start finds a shrink
//! only until the agent saves once more (its shrunk state then becomes the
//! version compared with), so without this a loss whose mail was held
//! would go unmailed for good (the review of 2026-12-02).
//!
//! The runner's own file, outside `state/`: names, sizes and version
//! hashes, no agent content. At most one told and one pending entry per
//! agent. Two runners writing at once may lose one's update (the file is
//! read, then written whole): a shrink is then mailed twice, never not at
//! all, unless a pending entry is lost while its shrink is no longer found
//! (both runners failing to mail in the same moment). An unreadable file
//! reads as empty, so shrinks are mailed again rather than never.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::ids::AgentId;
use serde::{Deserialize, Serialize};

use super::check::Dropped;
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

/// A shrink found, with what its mail says of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub dropped: Dropped,
    pub id: DropId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Told {
    agent_id: AgentId,
    #[serde(flatten)]
    drop: DropId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Pending {
    agent_id: AgentId,
    name: String,
    /// What shrank (`memory`, `soul`) and by how many percent.
    shrank: Vec<(String, u32)>,
    #[serde(flatten)]
    drop: DropId,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct File {
    #[serde(default)]
    told: Vec<Told>,
    #[serde(default)]
    pending: Vec<Pending>,
}

/// What the file holds.
#[derive(Debug, Default)]
pub struct Record {
    told: BTreeMap<AgentId, DropId>,
    pending: BTreeMap<AgentId, Found>,
}

fn path(data_dir: &Path) -> PathBuf {
    data_dir.join(FILE)
}

/// `memory` and `soul`, as [`Dropped`] spells them.
fn what(s: &str) -> &'static str {
    match s {
        "memory" => "memory",
        "soul" => "soul",
        _ => "memory or soul",
    }
}

/// Missing is empty; unreadable is empty too, logged: a shrink mailed twice
/// is better than one never mailed.
pub fn load(data_dir: &Path) -> Record {
    let at = path(data_dir);
    let unreadable = |error: String| {
        tracing::warn!(
            event_type = "sealed_drops_told_unreadable",
            path = %at.display(),
            error = %error,
            "the record of shrinks mailed couldn't be read; every shrink found is mailed again"
        );
        File::default()
    };
    let file = match std::fs::read(&at) {
        Ok(bytes) => {
            serde_json::from_slice::<File>(&bytes).unwrap_or_else(|e| unreadable(e.to_string()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => File::default(),
        Err(e) => unreadable(e.to_string()),
    };
    Record {
        told: file
            .told
            .into_iter()
            .map(|t| (t.agent_id, t.drop))
            .collect(),
        pending: file
            .pending
            .into_iter()
            .map(|p| {
                let shrank = p.shrank.iter().map(|(w, pct)| (what(w), *pct)).collect();
                (
                    p.agent_id,
                    Found {
                        dropped: (p.agent_id, p.name, shrank),
                        id: p.drop,
                    },
                )
            })
            .collect(),
    }
}

impl Record {
    /// What to mail now: each shrink `found` that wasn't mailed before,
    /// and every pending one this start didn't find again (an agent's
    /// newer shrink replaces its pending one).
    pub fn to_mail(&self, found: Vec<Found>) -> (Vec<Found>, usize) {
        let mut out: Vec<Found> = Vec::new();
        let mut known = 0;
        for f in found {
            if self.told.get(&f.dropped.0) == Some(&f.id) {
                known += 1;
            } else {
                out.push(f);
            }
        }
        for (id, p) in &self.pending {
            if !out.iter().any(|f| f.dropped.0 == *id) && self.told.get(id) != Some(&p.id) {
                out.push(p.clone());
            }
        }
        (out, known)
    }
}

fn save(data_dir: &Path, record: Record) -> std::io::Result<()> {
    let file = File {
        told: record
            .told
            .into_iter()
            .map(|(agent_id, drop)| Told { agent_id, drop })
            .collect(),
        pending: record
            .pending
            .into_values()
            .map(|f| Pending {
                agent_id: f.dropped.0,
                name: f.dropped.1,
                shrank: f
                    .dropped
                    .2
                    .iter()
                    .map(|(w, p)| (w.to_string(), *p))
                    .collect(),
                drop: f.id,
            })
            .collect(),
    };
    super::write_private(&path(data_dir), &serde_json::to_vec_pretty(&file)?)
}

/// Record that `mailed` went out: each is its agent's last shrink told,
/// and no longer pending. The file is read again first, so what another
/// runner recorded meanwhile is kept.
pub fn mark_mailed(data_dir: &Path, mailed: &[Found]) -> std::io::Result<()> {
    if mailed.is_empty() {
        return Ok(());
    }
    let mut record = load(data_dir);
    for f in mailed {
        record.told.insert(f.dropped.0, f.id.clone());
        record.pending.remove(&f.dropped.0);
    }
    save(data_dir, record)
}

/// Record that `unmailed` didn't go out: pending, for the next start.
pub fn mark_pending(data_dir: &Path, unmailed: &[Found]) -> std::io::Result<()> {
    if unmailed.is_empty() {
        return Ok(());
    }
    let mut record = load(data_dir);
    for f in unmailed {
        record.pending.insert(f.dropped.0, f.clone());
    }
    save(data_dir, record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(agent: AgentId, byte: u8, memory_chars: usize) -> Found {
        Found {
            dropped: (agent, "tarn".into(), vec![("memory", 90)]),
            id: DropId {
                compared: Sha256Hex::from([byte; 32]),
                now: Sizes {
                    memory_chars,
                    soul_chars: 100,
                },
            },
        }
    }

    #[test]
    fn a_shrink_is_mailed_until_it_is_marked_and_a_new_one_is_mailed_again() {
        let root = super::super::TestDir::new("drops-told");
        let id = AgentId::new();
        let (mail, _) = load(root.path()).to_mail(vec![found(id, 1, 10)]);
        assert_eq!(mail.len(), 1, "nothing told yet");
        mark_mailed(root.path(), &mail).unwrap();
        let record = load(root.path());
        assert_eq!(
            record.to_mail(vec![found(id, 1, 10)]),
            (vec![], 1),
            "the same shrink"
        );
        assert_eq!(
            record.to_mail(vec![found(id, 1, 5)]).0.len(),
            1,
            "smaller again"
        );
        assert_eq!(
            record.to_mail(vec![found(id, 2, 10)]).0.len(),
            1,
            "against another version"
        );
        let other = AgentId::new();
        assert_eq!(
            record.to_mail(vec![found(other, 1, 10)]).0.len(),
            1,
            "another agent"
        );
    }

    /// The review of 2026-12-02: a shrink whose mail was held by the rate
    /// limit, its agent then saving (so no start finds it again), was
    /// never mailed. Pending, it is mailed at the next start.
    #[test]
    fn a_shrink_not_mailed_is_mailed_at_the_next_start_even_if_not_found_again() {
        let root = super::super::TestDir::new("drops-pending");
        let id = AgentId::new();
        let (mail, _) = load(root.path()).to_mail(vec![found(id, 1, 0)]);
        mark_pending(root.path(), &mail).unwrap();
        let (mail, _) = load(root.path()).to_mail(vec![]);
        assert_eq!(
            mail,
            vec![found(id, 1, 0)],
            "the pending one, not found again"
        );
        assert_eq!(
            mail[0].dropped.2,
            vec![("memory", 90)],
            "with what its mail says"
        );
        mark_mailed(root.path(), &mail).unwrap();
        assert_eq!(
            load(root.path()).to_mail(vec![]),
            (vec![], 0),
            "mailed: done"
        );
        // A newer shrink of the same agent replaces its pending one
        mark_pending(root.path(), &[found(id, 2, 0)]).unwrap();
        let (mail, _) = load(root.path()).to_mail(vec![found(id, 3, 0)]);
        assert_eq!(mail, vec![found(id, 3, 0)]);
    }

    #[test]
    fn marking_keeps_what_another_runner_recorded() {
        let root = super::super::TestDir::new("drops-told-merge");
        let (a, b) = (AgentId::new(), AgentId::new());
        mark_mailed(root.path(), &[found(a, 1, 10)]).unwrap();
        mark_mailed(root.path(), &[found(b, 2, 20)]).unwrap();
        let record = load(root.path());
        assert_eq!(record.to_mail(vec![found(a, 1, 10), found(b, 2, 20)]).1, 2);
    }

    #[test]
    fn an_unreadable_record_mails_again_rather_than_never() {
        let root = super::super::TestDir::new("drops-told-garbled");
        std::fs::write(root.path().join(FILE), b"{ not json").unwrap();
        let (mail, _) = load(root.path()).to_mail(vec![found(AgentId::new(), 1, 10)]);
        assert_eq!(mail.len(), 1);
    }
}
