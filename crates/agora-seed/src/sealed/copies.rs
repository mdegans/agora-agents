//! The plain copies of a state beside an agent's sealed history: the
//! archives `state.<utc>.json`, rescue files, saves cut short. For the
//! operator's erase, which has to delete those of what it erases.
//!
//! **Found by what they hold, never by a recorded hash.** The runner has the
//! hash of a version it sealed itself; one rebuilt from Agora has none, and
//! its archive then reads as an ordinary version, erased text and all. So a
//! version's copies are looked for while it still opens, before its tombstone
//! is written: afterwards nothing here can tell them any more.

use std::path::{Path, PathBuf};

use agora_agentkit::govlog::Sha256Hex;
use agora_agentkit::state::storage::{as_reloaded, plaintext_hash};
use anyhow::Context as _;

use super::records::Unread;

/// What a look for copies found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Copies {
    /// The files that hold the state, whole.
    pub holding: Vec<PathBuf>,
    /// Files that may be a state's and couldn't be read as one: whether one
    /// holds it isn't known, and the operator has to be told.
    pub unread: Vec<Unread>,
}

/// The files beside `sealed/` in `agent_dir` that hold `state`: compared as a
/// load reads both, whatever a file is called or recorded as. `state.json`
/// too, where the agent runs on that state now.
pub fn of(agent_dir: &Path, state: &serde_json::Value) -> anyhow::Result<Copies> {
    let wanted = hash(state).context("the state won't serialize")?;
    let mut files = std::fs::read_dir(agent_dir)
        .and_then(|d| {
            d.map(|e| e.map(|e| e.path()))
                .collect::<Result<Vec<_>, _>>()
        })
        .with_context(|| format!("listing {}", agent_dir.display()))?;
    files.sort();
    let mut out = Copies::default();
    for path in files {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        // agentkit's names for a state and its saves, and the runner's for
        // one it rescued; with whatever a rename put after them
        if !(name.starts_with("state.") || name.starts_with("unsaved.")) || !path.is_file() {
            continue;
        }
        match super::enroll::envelope_state(&path)
            .map_err(|e| e.to_string())
            .and_then(|(_, state)| hash(&state).map_err(|e| e.to_string()))
        {
            Ok(h) if h == wanted => out.holding.push(path),
            Ok(_) => {}
            Err(error) => out.unread.push(Unread { path, error }),
        }
    }
    Ok(out)
}

fn hash(state: &serde_json::Value) -> Result<Sha256Hex, serde_json::Error> {
    Ok(plaintext_hash(&as_reloaded(state)?))
}
