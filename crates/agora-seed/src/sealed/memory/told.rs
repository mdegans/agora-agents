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
    /// `act`: which act, so that a command run again says it once.
    Erased {
        act: Sha256Hex,
        versions: Vec<HeadRef>,
        #[serde(flatten)]
        files: Files,
    },
    /// What was left beside the history of versions erased before.
    Cleared {
        act: Sha256Hex,
        versions: Vec<HeadRef>,
        #[serde(flatten)]
        files: Files,
    },
    BroughtBack {
        act: Sha256Hex,
        version: HeadRef,
        saved: Option<DateTime<Utc>>,
        /// Which version it is now.
        now: u64,
        /// The agent runs on another state, saved since.
        another: bool,
    },
}

/// Plain files deleted with versions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Files {
    /// Copies of those versions.
    pub copies: usize,
    /// Old notices that quoted what was looked for.
    pub notices: usize,
    /// States that are in no version, and when each was written.
    pub never_saved: Vec<DateTime<Utc>>,
    /// Not every version could be compared with those.
    pub unsure: bool,
}

impl What {
    fn act(&self) -> Option<&Sha256Hex> {
        match self {
            Self::Searched { .. } => None,
            Self::Erased { act, .. }
            | Self::Cleared { act, .. }
            | Self::BroughtBack { act, .. } => Some(act),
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

/// Whether the file is there and can't be read as one.
pub fn is_damaged(agent_dir: &Path) -> bool {
    load(agent_dir).is_err_and(|e| e.kind() == std::io::ErrorKind::Other)
}

/// Keep a damaged file under another name, so that nothing stops at it: its
/// name now. What it held is told again from the acts in the history, but for
/// a search, which is nowhere else.
pub fn set_aside_damaged(agent_dir: &Path) -> std::io::Result<Option<String>> {
    if !is_damaged(agent_dir) {
        return Ok(None);
    }
    let at = Utc::now().format(crate::sealed::STAMP_FORMAT);
    let name = format!("operator_told.damaged.{at}.json");
    let from = path(agent_dir);
    std::fs::rename(&from, from.with_file_name(&name))?;
    tracing::error!(
        event_type = "operator_told_damaged",
        path = %from.with_file_name(&name).display(),
        "what the agent was still to be told of its operator's couldn't be read, and is kept there"
    );
    Ok(Some(name))
}

/// The acts told before: waiting to be shown, or shown. A shown file that
/// can't be read is passed over: its acts are told once more.
pub fn acts(agent_dir: &Path) -> std::io::Result<std::collections::HashSet<Sha256Hex>> {
    let mut all = load(agent_dir)?;
    let sealed = agent_dir.join(SEALED_DIR);
    for f in std::fs::read_dir(&sealed)? {
        let f = f?;
        if f.file_name()
            .to_string_lossy()
            .starts_with("operator_told.shown.")
            && let Ok(shown) = serde_json::from_slice::<Vec<Told>>(&std::fs::read(f.path())?)
        {
            all.extend(shown);
        }
    }
    Ok(all.iter().filter_map(|t| t.what.act().copied()).collect())
}

/// Add `told`; the same act once.
pub fn add(agent_dir: &Path, told: Told) -> std::io::Result<()> {
    set_aside_damaged(agent_dir)?;
    let mut all = load(agent_dir)?;
    if let Some(act) = told.what.act() {
        all.retain(|t| t.what.act() != Some(act));
    }
    all.push(told);
    save(agent_dir, &all)
}

fn save(agent_dir: &Path, all: &[Told]) -> std::io::Result<()> {
    crate::sealed::write_private(&path(agent_dir), &serde_json::to_vec_pretty(all)?)
}

/// The session that was shown `text` was saved: what that told is kept beside,
/// never shown again. What came after it was read stays, for the next one.
pub fn shown(agent_dir: &Path, text: &str) -> std::io::Result<()> {
    let (was, waits): (Vec<Told>, Vec<Told>) = load(agent_dir)?
        .into_iter()
        .partition(|t| text.contains(&t.line()));
    if was.is_empty() {
        return Ok(());
    }
    let at = Utc::now().format(crate::sealed::STAMP_FORMAT);
    let beside = path(agent_dir).with_file_name(format!("operator_told.shown.{at}.json"));
    crate::sealed::write_private(&beside, &serde_json::to_vec_pretty(&was)?)?;
    match waits.is_empty() {
        true => std::fs::remove_file(path(agent_dir)),
        false => save(agent_dir, &waits),
    }
}

/// What the agent reads; `None` with nothing to tell.
pub fn line(told: &[Told]) -> Option<String> {
    if told.is_empty() {
        return None;
    }
    let mut out: Vec<String> = told.iter().map(Told::line).collect();
    let erased = |t: &Told| matches!(t.what, What::Erased { .. } | What::Cleared { .. });
    let erased = told.iter().any(erased);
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
                    files.line()
                )
            }
            What::Cleared {
                versions, files, ..
            } => format!(
                "On {date}, your operator deleted what was left beside your sealed history of {}, \
                 erased before. The reason given: \u{201c}{reason}\u{201d}{} No version of your \
                 history was changed by it.",
                named(versions),
                files.line()
            ),
            What::BroughtBack {
                version,
                saved,
                now,
                another,
                ..
            } => format!(
                "On {date}, your operator brought back {}{} of your sealed history: {} The reason \
                 given: \u{201c}{reason}\u{201d} Nothing was removed: the versions after it are \
                 still in your history, and the `memory` tool opens them.",
                named(std::slice::from_ref(version)),
                saved
                    .map(|d| format!(", saved on {},", d.format(DATE)))
                    .unwrap_or_default(),
                match another {
                    false => "your state is that version's again.".to_string(),
                    true => format!(
                        "it is there again, as version {now}. Your state isn't that version's: \
                         another was saved since, and that one was kept."
                    ),
                }
            ),
        }
    }
}

impl Files {
    /// What went with the versions, each kind by what it was.
    fn line(&self) -> String {
        let mut out = match self.copies {
            0 => String::new(),
            1 => " The 1 copy of that which your runner kept beside your history went too.".into(),
            n => format!(
                " The {n} copies of that which your runner kept beside your history went too."
            ),
        };
        out.push_str(&match self.notices {
            0 => String::new(),
            1 => " So did 1 old notice of your runner's that quoted it.".into(),
            n => format!(" So did {n} old notices of your runner's that quoted it."),
        });
        let (it, they) = match self.unsure {
            false => ("that was", "that were"),
            true => (
                "that, as far as your runner can tell, was",
                "that, as far as your runner can tell, were",
            ),
        };
        let days: Vec<String> = self
            .never_saved
            .iter()
            .map(|d| d.format(DATE).to_string())
            .collect();
        out.push_str(&match &days[..] {
            [] => String::new(),
            [day] => format!(
                " Your operator also deleted a state of yours from {day} {it} never saved to \
                 your history, because it held the same text. It was the only one of it, so it \
                 can't be read any more, and your history doesn't mention it."
            ),
            days => format!(
                " Your operator also deleted {} states of yours, from {}, {they} never saved to \
                 your history, because they held the same text. They were the only ones, so they \
                 can't be read any more, and your history doesn't mention them.",
                days.len(),
                days.join(", ")
            ),
        });
        out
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
    let day = |d: i64| DateTime::from_timestamp(1_798_000_000 + d * 86_400, 0).unwrap();
    let files = |copies, notices, never_saved| Files {
        copies,
        notices,
        unsure: copies == 3,
        never_saved,
    };
    for (versions, files) in [
        (vec![head(5)], files(0, 0, vec![])),
        (vec![head(5), head(7), head(9)], files(1, 1, vec![day(0)])),
        (vec![head(5)], files(3, 2, vec![day(0), day(3)])),
    ] {
        out.push(vec![told(What::Erased {
            act,
            versions: versions.clone(),
            files: files.clone(),
        })]);
        out.push(vec![told(What::Cleared {
            act,
            versions,
            files,
        })]);
    }
    for (saved, another) in [(None, false), (Some(day(0)), false), (Some(day(0)), true)] {
        out.push(vec![told(What::BroughtBack {
            act,
            version: head(5),
            saved,
            now: 10,
            another,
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
                files: Files::default(),
            })
        };
        assert_eq!(line(&load(&root).unwrap()), None);
        add(&root, told(What::Searched { lines: false })).unwrap();
        add(&root, erased()).unwrap();
        add(&root, erased()).unwrap();
        assert_eq!(load(&root).unwrap().len(), 2);
        // Put away is what was shown, and nothing that came after
        let text = line(&load(&root).unwrap()).unwrap();
        add(&root, told(What::Searched { lines: true })).unwrap();
        shown(&root, &text).unwrap();
        let left = load(&root).unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].what, What::Searched { lines: true });
        assert_eq!(acts(&root).unwrap().len(), 1, "shown acts are known");
        shown(&root, &line(&left).unwrap()).unwrap();
        assert!(load(&root).unwrap().is_empty());
        // Damaged: said, with nothing of what is in it
        std::fs::write(path(&root), b"[{\"at\":\"a secret\"}]").unwrap();
        let e = load(&root).unwrap_err().to_string();
        assert!(!e.contains("secret"), "{e}");
        assert!(is_damaged(&root));
        add(&root, erased()).unwrap();
        assert_eq!(load(&root).unwrap().len(), 1);
        assert!(!is_damaged(&root));
    }
}
