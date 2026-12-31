//! The copy of an agent's memory of 3 May 2026 that the operator recovered
//! ([`crate::consent::memory_restore`]), after an erase. It is outside the
//! agent's directory, and the runner may show it to the agent, or seal it into
//! its history, months after the same words were erased from there. So **every
//! erase leaves a word on it here**, and nothing is shown or sealed of it
//! against that word.

use std::path::{Path, PathBuf};

use agora_agentkit::state::acts::ActReason;
use anyhow::Context as _;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::words::Words;
use crate::consent::memory_restore::{Listing, RestoreOffer};
use crate::sealed::text::DATE;

const FILE: &str = "recovered.json";

/// `sealed/erase/recovered.json`: what the last erase says of that copy. None
/// at all: nothing was ever erased.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "standing", rename_all = "snake_case")]
pub enum Standing {
    /// It hasn't the words, or is gone, or the operator said to show it.
    Free,
    /// It has the words, and stays.
    Held {
        at: DateTime<Utc>,
        reason: ActReason,
        /// The agent was told.
        #[serde(default)]
        told: bool,
    },
    /// Something was erased, and nobody looked into it for that.
    NotLooked {
        at: DateTime<Utc>,
        #[serde(default)]
        told: bool,
    },
    /// The file couldn't be read just now (a failing disk, no descriptor
    /// left), so whether anything was erased isn't known. Never written. The
    /// copy waits for the next session, and nobody is told of an erase.
    #[serde(skip)]
    Unread(String),
}

fn path(agent_dir: &Path) -> PathBuf {
    let sealed = agent_dir.join(agora_agentkit::state::storage::SEALED_DIR);
    sealed.join(super::erase::DIR).join(FILE)
}

/// One that doesn't parse holds the copy back: only an erase writes it, and
/// nobody knows what it said. So does one that can't be read, for as long.
pub fn standing(agent_dir: &Path) -> Option<Standing> {
    match std::fs::read(path(agent_dir)) {
        Ok(bytes) => Some(
            serde_json::from_slice(&bytes).unwrap_or(Standing::NotLooked {
                at: Utc::now(),
                told: false,
            }),
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => Some(Standing::Unread(e.to_string())),
    }
}

pub fn set(agent_dir: &Path, standing: &Standing) -> anyhow::Result<()> {
    crate::sealed::write_private(&path(agent_dir), &serde_json::to_vec_pretty(standing)?)
        .context("writing down what an erase says of the recovered copy")
}

/// Whether the copy is neither shown, nor offered, nor sealed into the
/// history: the standing that says so.
pub fn withheld(agent_dir: &Path) -> Option<Standing> {
    standing(agent_dir).filter(|s| *s != Standing::Free)
}

/// The agent read why.
pub fn mark_told(agent_dir: &Path) -> anyhow::Result<()> {
    let Some(mut standing) = withheld(agent_dir) else {
        return Ok(());
    };
    if let Standing::Held { told, .. } | Standing::NotLooked { told, .. } = &mut standing {
        *told = true;
    }
    set(agent_dir, &standing)
}

impl Standing {
    pub fn is_told(&self) -> bool {
        matches!(
            self,
            Self::Held { told: true, .. } | Self::NotLooked { told: true, .. }
        )
    }

    /// What the agent reads, once, where it would have been shown the copy
    /// (`chosen`) or asked whether it wants to see it.
    pub fn line(&self, chosen: bool) -> Option<String> {
        let why = match self {
            Self::Free | Self::Unread(_) => return None,
            Self::Held { at, reason, .. } => format!(
                "On {}, something was erased from your saved history, and that copy has the same \
                 text in it. The reason given for the erase: \u{201c}{}\u{201d}",
                at.format(DATE),
                reason.shown()
            ),
            Self::NotLooked { at, .. } => format!(
                "Something was erased from your saved history (noted on {}), and nobody has \
                 looked yet whether that copy has the same text in it.",
                at.format(DATE)
            ),
        };
        let what = match chosen {
            true => {
                "The copy of your memory as it stood on 2026-05-03, which you asked to see, isn't \
                 shown to you now: it is held back."
            }
            false => {
                "Your operator keeps a copy of your memory as it stood on 2026-05-03 (it was lost \
                 on 2026-05-05 through an error on our side, and recovered since). You would have \
                 been asked whether you want to see it, but it is held back."
            }
        };
        Some(format!(
            "{what} {why} Your operator can have it shown to you all the same, or have it \
             deleted. You can ask about it, or say what you would want, with the `send_message` \
             tool, to `operator`. Nothing in your memory now was changed by this."
        ))
    }
}

/// What a look into the copy found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Copy {
    /// The configuration given names no such copies, so none was looked for.
    NotConfigured,
    /// None is this agent's.
    None,
    Read {
        path: PathBuf,
        written: DateTime<Utc>,
        /// How often the words are in it.
        matches: usize,
        /// It is this agent's alone, and an ordinary file: only then can it be
        /// deleted.
        its_own: bool,
    },
    Unread {
        path: PathBuf,
        error: String,
    },
}

/// Look into the one file that is this agent's, by its name and its id. No
/// other's is opened.
pub fn look(
    offer: Option<&RestoreOffer>,
    state: &serde_json::Value,
    id: agora_agentkit::ids::AgentId,
    words: &Words,
    mut each: impl FnMut(&str),
) -> Copy {
    let Some(offer) = offer else {
        return Copy::NotConfigured;
    };
    let name = state.pointer("/soul/name").and_then(|n| n.as_str());
    let Some(name) =
        name.and_then(|n| agora_agentkit::reactor::seed::ShortString::<64>::new(n).ok())
    else {
        return Copy::None;
    };
    if offer.listing(&name, id) != Listing::Listed {
        return Copy::None;
    }
    let path = offer.path_for(&name);
    let unread = |error: String| Copy::Unread {
        path: path.clone(),
        error,
    };
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Copy::None,
        Err(e) => return unread(e.to_string()),
    };
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => zeroize::Zeroizing::new(bytes),
        Err(e) => return unread(e.to_string()),
    };
    // Never serde's text, which can quote it
    let value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(e) => return unread(format!("it doesn't parse ({:?})", e.classify())),
    };
    let mut matches = 0;
    super::words::texts(&value, &mut |_: &str, text: &str| {
        let hits = words.in_text(text);
        matches += hits.matches;
        for line in hits.lines {
            each(&line);
        }
    });
    use std::os::unix::fs::MetadataExt as _;
    let alone = value
        .as_object()
        .is_some_and(|o| o.len() == 1 && o.get("content").is_some_and(|c| c.is_string()));
    Copy::Read {
        written: meta
            .modified()
            .map(Into::into)
            .unwrap_or_else(|_| Utc::now()),
        matches,
        its_own: alone && meta.is_file() && meta.nlink() == 1,
        path,
    }
}

#[cfg(test)]
pub(crate) fn agent_texts() -> Vec<crate::sealed::text::Text> {
    use crate::sealed::text::{Text, To};
    let at = DateTime::from_timestamp(1_798_700_000, 0).unwrap();
    let held = Standing::Held {
        at,
        reason: ActReason::new("It held somebody's phone number.").unwrap(),
        told: false,
    };
    let not = Standing::NotLooked { at, told: false };
    [held, not]
        .iter()
        .flat_map(|s| [true, false].map(|chosen| s.line(chosen).unwrap()))
        .map(|line| Text::new("recovered::line", To::Any, line))
        .collect()
}
