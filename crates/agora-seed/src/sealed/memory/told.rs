//! What an operator did to an agent's saved history, told to the agent at
//! its next session, in a file of its own: `sealed/operator_told.json`. A
//! later notice never takes an earlier one's place, so a search is told even
//! where an erase follows it before the agent runs again.

use std::path::{Path, PathBuf};

use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::state::acts::ActReason;
use agora_agentkit::state::storage::SEALED_DIR;
use agora_agentkit::state::verify::HeadRef;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::sealed::text::DATE;

const FILE: &str = "operator_told.json";

/// The last sentence for a search or an earlier version brought back.
pub const OBJECT: &str = "If you object, or want to ask about it, tell your operator (the \
     `send_message` tool, to `operator`).";

/// The same after an erase.
pub const OBJECT_TO_ERASE: &str = "If you object, you can say so to your operator (the \
     `send_message` tool, to `operator`), and you can raise it on Agora, where moderation and \
     appeals are open to you as before. An erase can't be undone.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Told {
    pub at: DateTime<Utc>,
    pub reason: ActReason,
    pub what: What,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum What {
    /// `lines`: the operator was shown the lines, not only where they are.
    Searched { lines: bool },
    /// `act`: which act, so that a command run again says it once. `files`:
    /// plain copies deleted with the versions.
    Erased {
        act: Sha256Hex,
        versions: Vec<HeadRef>,
        files: usize,
    },
    BroughtBack {
        act: Sha256Hex,
        version: HeadRef,
        saved: Option<DateTime<Utc>>,
        /// The newest before it.
        until: u64,
    },
}

impl What {
    fn act(&self) -> Option<&Sha256Hex> {
        match self {
            Self::Searched { .. } => None,
            Self::Erased { act, .. } | Self::BroughtBack { act, .. } => Some(act),
        }
    }
}

fn path(agent_dir: &Path) -> PathBuf {
    agent_dir.join(SEALED_DIR).join(FILE)
}

pub fn load(agent_dir: &Path) -> std::io::Result<Vec<Told>> {
    match std::fs::read(path(agent_dir)) {
        // Never serde's own text, which can quote the reason
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| {
            std::io::Error::other(format!("{FILE} doesn't parse ({:?})", e.classify()))
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// Add `told`; the same act once.
pub fn add(agent_dir: &Path, told: Told) -> std::io::Result<()> {
    let mut all = load(agent_dir)?;
    if let Some(act) = told.what.act() {
        all.retain(|t| t.what.act() != Some(act));
    }
    all.push(told);
    crate::sealed::write_private(&path(agent_dir), &serde_json::to_vec_pretty(&all)?)
}

/// The agent's session that showed it was saved: kept beside, never shown
/// again.
pub fn shown(agent_dir: &Path) -> std::io::Result<()> {
    let from = path(agent_dir);
    if !std::fs::exists(&from)? {
        return Ok(());
    }
    let at = Utc::now().format(crate::sealed::STAMP_FORMAT);
    std::fs::rename(
        &from,
        from.with_file_name(format!("operator_told.shown.{at}.json")),
    )
}

/// What the agent reads; `None` with nothing to tell.
pub fn line(told: &[Told]) -> Option<String> {
    if told.is_empty() {
        return None;
    }
    let mut out: Vec<String> = told.iter().map(Told::line).collect();
    let erased = told.iter().any(|t| matches!(t.what, What::Erased { .. }));
    out.push(if erased { OBJECT_TO_ERASE } else { OBJECT }.to_string());
    Some(out.join("\n\n"))
}

/// "version 5 (head 0123…)", "versions 5 (…) and 7 (…)".
fn named(versions: &[HeadRef]) -> String {
    let mut all: Vec<String> = versions
        .iter()
        .map(|v| {
            format!(
                "{} (head {})",
                v.seq,
                agora_agentkit::reactor::seed::memory::short_head(&v.entry_hash)
            )
        })
        .collect();
    let last = all.pop().unwrap_or_default();
    match all.is_empty() {
        true => format!("version {last}"),
        false => format!("versions {} and {last}", all.join(", ")),
    }
}

impl Told {
    fn line(&self) -> String {
        let date = self.at.format(DATE);
        let reason = self.reason.shown();
        match &self.what {
            What::Searched { lines } => format!(
                "On {date}, your operator searched your saved history on its machine for certain \
                 words, and was shown {}. That changed nothing in it. The reason given: \
                 \u{201c}{reason}\u{201d}",
                match lines {
                    true => "the lines that have them",
                    false => "which versions have them, not the text",
                }
            ),
            What::Erased {
                versions, files, ..
            } => {
                let one = versions.len() == 1;
                format!(
                    "On {date}, your operator erased {} of your sealed history. The reason given: \
                     \u{201c}{reason}\u{201d} What {} held can't be read any more. Your history \
                     says in {} place that it was erased, when and why.{} Every other version is \
                     still there and says what it said.",
                    named(versions),
                    if one { "it" } else { "they" },
                    if one { "its" } else { "each one's" },
                    match files {
                        0 => String::new(),
                        1 => " The 1 copy of your state with the same text that your runner kept \
                              beside your history went too."
                            .to_string(),
                        n => format!(
                            " The {n} copies of your state with the same text that your runner \
                             kept beside your history went too."
                        ),
                    }
                )
            }
            What::BroughtBack {
                version,
                saved,
                until,
                ..
            } => format!(
                "On {date}, your operator brought back {}{} of your sealed history: your state is \
                 that version's again. The reason given: \u{201c}{reason}\u{201d} Nothing was \
                 removed: the versions after it, up to {until}, are still in your history, and the \
                 `memory` tool opens them.",
                named(std::slice::from_ref(version)),
                saved
                    .map(|d| format!(", saved on {},", d.format(DATE)))
                    .unwrap_or_default(),
            ),
        }
    }
}

#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    let head = |n: u8| HeadRef {
        entry_hash: Sha256Hex::from([n; 32]),
        seq: n.into(),
    };
    let act = Sha256Hex::from([9; 32]);
    let told = |what| Told {
        at: DateTime::from_timestamp(1_798_700_000, 0).unwrap(),
        reason: ActReason::new("It held somebody's phone number.").unwrap(),
        what,
    };
    let mut out = Vec::new();
    for lines in [true, false] {
        out.push(vec![told(What::Searched { lines })]);
    }
    for (versions, files) in [
        (vec![head(5)], 0),
        (vec![head(5), head(7), head(9)], 1),
        (vec![head(5)], 3),
    ] {
        out.push(vec![told(What::Erased {
            act,
            versions,
            files,
        })]);
    }
    for saved in [
        None,
        Some(DateTime::from_timestamp(1_798_000_000, 0).unwrap()),
    ] {
        out.push(vec![told(What::BroughtBack {
            act,
            version: head(5),
            saved,
            until: 9,
        })]);
    }
    out.into_iter()
        .map(|t| Text::new("told::line", To::Any, line(&t).unwrap()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(what: What) -> Told {
        Told {
            at: Utc::now(),
            reason: ActReason::new("because").unwrap(),
            what,
        }
    }

    /// Nothing told is lost to what comes after it, and an act is told once.
    #[test]
    fn each_is_told_and_an_act_once() {
        let root = crate::sealed::TestDir::new("told");
        let erased = || {
            told(What::Erased {
                act: Sha256Hex::from([1; 32]),
                versions: vec![],
                files: 0,
            })
        };
        assert_eq!(line(&load(&root).unwrap()), None);
        add(&root, told(What::Searched { lines: false })).unwrap();
        add(&root, erased()).unwrap();
        add(&root, erased()).unwrap();
        assert_eq!(load(&root).unwrap().len(), 2);
        shown(&root).unwrap();
        assert!(load(&root).unwrap().is_empty());
        shown(&root).unwrap();
        // Damaged: said, with nothing of what is in it
        std::fs::write(path(&root), b"[{\"at\":\"a secret\"}]").unwrap();
        let e = load(&root).unwrap_err().to_string();
        assert!(!e.contains("secret"), "{e}");
        add(&root, erased()).unwrap_err();
    }
}
