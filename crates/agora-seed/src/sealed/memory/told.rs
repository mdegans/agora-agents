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

use super::prompt_logs::{Fate, Logs};
use crate::sealed::acts::By;
use crate::sealed::text::DATE;

const FILE: &str = "operator_told.json";

/// The last sentence for a search or an earlier version brought back.
pub const OBJECT: &str = "If you object, or want to ask about it, tell your operator (the \
     `send_message` tool, to `operator`).";

/// The same after an erase.
pub const OBJECT_TO_ERASE: &str = "If you object, you can say so to your operator (the \
     `send_message` tool, to `operator`), and you can raise it on Agora, where moderation and \
     appeals are open to you as before. An erase can't be undone.";

/// Said once, after every erase: each alone would deny the others.
pub const REST_STAYS: &str = "The versions of your history that weren't erased are still there and \
     say what they said.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Told {
    pub at: DateTime<Utc>,
    pub reason: ActReason,
    pub by: By,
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
    /// The operator's logs of sessions, looked into after an erase.
    Logs { logs: Logs },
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
    /// The copy of its memory of 3 May 2026 that the operator kept.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub recovered: bool,
    /// Not every version could be compared with those.
    pub unsure: bool,
}

impl What {
    fn act(&self) -> Option<&Sha256Hex> {
        match self {
            Self::Searched { .. } | Self::Logs { .. } => None,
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

/// Say, or say anew, what became of the operator's logs: one notice for each
/// look into them, known by its time.
pub fn set_logs(agent_dir: &Path, told: Told) -> std::io::Result<()> {
    set_aside_damaged(agent_dir)?;
    let mut all = load(agent_dir)?;
    all.retain(|t| !(t.at == told.at && matches!(t.what, What::Logs { .. })));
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
    if told.iter().any(|t| matches!(t.what, What::Erased { .. })) {
        out.push(REST_STAYS.to_string());
    }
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
                "On {date}, your saved history was searched for certain words, on your operator's \
                 machine, and whoever searched was shown {}. That changed nothing in it. The \
                 reason given: \u{201c}{reason}\u{201d}",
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
                    "On {date}, {} The reason given: \u{201c}{reason}\u{201d} What {} held can't \
                     be read in your history any more. Your history says in {} place that it was erased, when and \
                     why.{}",
                    self.done(
                        &format!("erased {} of your sealed history.", named(versions)),
                        &format!(
                            "{} of your sealed history {} erased.",
                            named(versions),
                            if one { "was" } else { "were" }
                        ),
                    ),
                    if one { "it" } else { "they" },
                    if one { "its" } else { "each one's" },
                    files.line()
                )
            }
            What::Cleared {
                versions, files, ..
            } => format!(
                "On {date}, {} The reason given: \u{201c}{reason}\u{201d}{} No version of your \
                 history was changed by it.",
                self.done(
                    &format!(
                        "deleted what was left beside your sealed history of {}, erased before.",
                        named(versions)
                    ),
                    &format!(
                        "what was left beside your sealed history of {}, erased before, was \
                         deleted.",
                        named(versions)
                    ),
                ),
                files.line()
            ),
            What::Logs { logs } => format!(
                "On {date}, after an erase from your saved history, your operator's machine was \
                 searched for certain words in the logs of sessions that are kept there. Those \
                 logs are your operator's and no part of your history; each holds a whole \
                 session, with the memory it began with. {} The reason given: \
                 \u{201c}{reason}\u{201d}",
                logs.line()
            ),
            What::BroughtBack {
                version,
                saved,
                now,
                another,
                ..
            } => {
                let which = format!(
                    "{}{} of your sealed history",
                    named(std::slice::from_ref(version)),
                    saved
                        .map(|d| format!(", saved on {},", d.format(DATE)))
                        .unwrap_or_default()
                );
                format!(
                    "On {date}, {} {} The reason given: \u{201c}{reason}\u{201d} Nothing was \
                     removed: the versions after it are still in your history, and the `memory` \
                     tool opens them.",
                    self.done(
                        &format!("brought back {which}."),
                        &format!("{which} was brought back."),
                    ),
                    match another {
                        false => "Your state is that version's again.".to_string(),
                        true => format!(
                            "It is there again, as version {now}. Your state isn't that \
                             version's: another was saved since, and that one was kept."
                        ),
                    }
                )
            }
        }
    }

    /// Who did it, as far as that was checked: "your operator `active`", or
    /// `passive` with why it isn't known.
    fn done(&self, active: &str, passive: &str) -> String {
        match &self.by {
            By::Checked => format!("your operator {active}"),
            By::Unchecked { why } => format!(
                "{passive} It is signed as your operator's, but that couldn't be checked: {why}."
            ),
            By::Here => format!("{passive} It was done on your operator's machine."),
        }
    }
}

impl Logs {
    fn line(&self) -> String {
        let fate = |f: &Fate| -> String {
            let some: Vec<String> = [
                (f.deleted, "was deleted", "were deleted"),
                (f.kept, "was kept", "were kept"),
                (f.failed, "couldn't be deleted", "couldn't be deleted"),
                (
                    f.unsure,
                    "was to be deleted, and whether that was finished isn't known",
                    "were to be deleted, and whether that was finished isn't known",
                ),
            ]
            .iter()
            .filter(|(n, ..)| *n > 0)
            .map(|(n, one, more)| match (*n == f.all(), n) {
                (true, 1) => format!("it {one}"),
                (true, _) => format!("they {more}"),
                (false, 1) => format!("1 {one}"),
                (false, n) => format!("{n} {more}"),
            })
            .collect();
            some.join(", ")
        };
        let mut out = match self.its.all() {
            0 => "No log known to be of a session of yours was found to have them.".to_string(),
            1 => format!("1 log of a session of yours had them: {}.", fate(&self.its)),
            n => format!(
                "{n} logs of sessions of yours had them: {}.",
                fate(&self.its)
            ),
        };
        out.push_str(&match self.nobodys.all() {
            0 => String::new(),
            1 => format!(
                " 1 more had them that may be of a session of yours or of another agent's, for \
                 nothing there says whose: {}.",
                fate(&self.nobodys)
            ),
            n => format!(
                " {n} more had them that may be of sessions of yours or of other agents', for \
                 nothing there says whose: {}.",
                fate(&self.nobodys)
            ),
        });
        out.push_str(&match self.shared {
            0 => String::new(),
            1 => " 1 more had them that is a log of a session of yours and of another agent's as \
                  well: it was kept."
                .into(),
            n => format!(
                " {n} more had them that are logs of sessions of yours and of other agents' as \
                 well: they were kept."
            ),
        });
        out.push_str(&match self.unread {
            0 => String::new(),
            1 => " 1 log of a session of yours couldn't be looked into, and is still there.".into(),
            n => format!(
                " {n} logs of sessions of yours couldn't be looked into, and are still there."
            ),
        });
        if self.partly {
            out.push_str(
                " Not everything that is kept there could be looked into, so there may be more.",
            );
        }
        out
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
                " A state of yours from {day} {it} never saved to your history was deleted too, \
                 because it held words that were looked for. It was the only one of it, so it \
                 can't be read any more, and your history doesn't mention it."
            ),
            days => format!(
                " {} states of yours, from {}, {they} never saved to your history were deleted \
                 too, because they held words that were looked for. They were the only ones, so they \
                 can't be read any more, and your history doesn't mention them.",
                days.len(),
                days.join(", ")
            ),
        });
        if self.recovered {
            out.push_str(
                " The copy of your memory as it stood on 2026-05-03, which was kept on your \
                 operator's machine, was deleted too, because it held words that were looked for. It can't be \
                 shown to you any more.",
            );
        }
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
    let by = |by: By, what| Told {
        at: DateTime::from_timestamp(1_798_700_000, 0).unwrap(),
        reason: ActReason::new("It held somebody's phone number.").unwrap(),
        by,
        what,
    };
    let told = |what| by(By::Checked, what);
    let unchecked = || By::Unchecked {
        why: crate::sealed::acts::KEY_NOT_KNOWN.into(),
    };
    let mut out = Vec::new();
    for lines in [true, false] {
        out.push(vec![by(By::Here, What::Searched { lines })]);
    }
    let day = |d: i64| DateTime::from_timestamp(1_798_000_000 + d * 86_400, 0).unwrap();
    let files = |copies, notices, never_saved| Files {
        copies,
        notices,
        unsure: copies == 3,
        recovered: notices == 1,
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
    let fate = |deleted, kept, failed, unsure| Fate {
        deleted,
        kept,
        failed,
        unsure,
    };
    for (its, nobodys, shared, unread, partly) in [
        (fate(0, 0, 0, 0), fate(0, 0, 0, 0), 0, 0, false),
        (fate(1, 0, 0, 0), fate(0, 1, 0, 0), 1, 1, false),
        (fate(0, 3, 0, 0), fate(2, 0, 0, 0), 2, 2, true),
        (fate(2, 0, 1, 0), fate(0, 0, 2, 0), 0, 0, true),
        (fate(0, 0, 0, 1), fate(0, 1, 0, 2), 0, 0, false),
    ] {
        let logs = Logs {
            its,
            nobodys,
            shared,
            unread,
            partly,
        };
        out.push(vec![by(By::Here, What::Logs { logs })]);
    }
    // The same where it isn't known whose key signed
    let again: Vec<Vec<Told>> = out
        .iter()
        .flatten()
        .filter(|t| t.by == By::Checked)
        .map(|t| vec![by(unchecked(), t.what.clone())])
        .collect();
    out.extend(again);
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
            by: By::Checked,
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
