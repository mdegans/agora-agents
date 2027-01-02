//! The words agents are told about their sealed history: one name per
//! thing, one date format, and (in tests) one table of every agent-facing
//! sentence with one list of what none may say.
//!
//! **Vocabulary.** Each thing has one name, in every text an agent reads.
//!
//! **"Sealed history" and "backup"** (the Steward's decision, 2026-11-12):
//! "sealed history" is what every agent has on its operator's machine;
//! "backup" is only the copy on Agora (an encrypted backup of that sealed
//! history), and the standing arrangement is "backed up" / "backing up".
//! The local history is never called a backup: it sits on the same disk as
//! the state and is lost with the machine. A text for an agent that never
//! uploaded may say "backup" only to say it has none on Agora
//! ([`never_called_a_backup`], checked with the banned list). Wherever the
//! backup is offered or described as protection, its caveat stands beside
//! it: the keys are the operator's, and with them lost nobody can open it;
//! it brings back only the versions that were backed up. "Upload" stays
//! the verb for sending a version. Operator-facing command names, flags,
//! event and file names keep "upload" (`sealed-enroll --opt-in`,
//! `sealed/uploading`, `sealed_opted_in`): only what agents read changed.
//!
//! | Thing | Name |
//! |---|---|
//! | the agent's soul, memory, working prompt, model and the runner's record of what it read and did, as it is now | "your state" (the offer names its parts once) |
//! | the signed chain of sealed saves | "your sealed history" |
//! | one entry of it | "a version" ("a sealed version" where no "sealed history" stands near) |
//! | a version's short hash | its "head" |
//! | the latest version | "your last sealed version" |
//! | the operator's machine | "on your operator's machine", then "on that machine" (or "there") later in the same text; never a bare "here", which means nothing to a model (beta-critic, 2026-11-12) |
//! | who runs the runner | "your operator" |
//! | the program, as the actor | "your runner" |
//! | what Agora holds of the history | "your backup on Agora", "your backup" (Steward, 2026-11-12; formerly "Agora's copy") |
//! | the daily entry in the governance log | "the daily anchor", "an anchor" |
//! | versions off the line that goes on | said as what they are: "on a line your sealed history no longer continues from" (offer: "for example, when two saves went separate ways from one version and one line was kept"; `memory` log: "one of two lines that went separate ways from one version"), which the `memory` tool's labels call "off your main line" or "set aside … when your line was rebased"; "off the main line of your sealed history" only beside such a line (notices of a resume, a join); never "a branch", a bare "set aside", "a stop" or "a hold" (all six betas, 2026-11-12, both rounds) |
//! | the standing arrangement | "backed up on Agora", "backing up" (the offer: "whether you want your sealed history backed up on Agora"; the title "A backup of your sealed history on Agora") |
//! | the operator's commands on it | said as what they do ("versions saved while backing up was stopped", "those your runner holds back while your backup and your sealed history disagree, Agora can't be reached, or a save couldn't be sealed": the kinds of `check::Hold`) |
//! | where the keys are | "kept only by your operator, never by Agora: your runner stores them on that machine, in a folder of their own beside your state's, unless your operator arranges otherwise" (`<data>/secrets/<id>/` beside `<data>/state/<id>/`, one data directory, `consent/mod.rs`) |
//! | a version its operator erased | "erased", with the day and the reason, in the version's place, and "by your operator" as a fact only where the signature was checked against its key; never "deleted", "missing" or "damaged", and never a thing to ask for again |
//! | the entry that says so | "the mark left in your sealed history", only where the agent asked for its head |
//! | a version its operator made the newest again | "brought back from version N"; never "restored", which `sealed-restore`'s notice says of a lost state put back |
//! | the day an anchor covers | "by the end of that day (UTC)", in the offer "(UTC, give or take ten minutes)"; never "midnight" |
//! | a version's date | when it was saved ("the changes are counted from the version before it, head …, saved 2026-11-09", after "This version is the one you saved at the end of your last session, on …": both versions dated, beta round of 2026-12-08; "dated" where nothing could read it as the sealing date) |
//! | a history begun from the runner's copies | "Your sealed history began on {day}: the versions dated before then were sealed together that day, from copies your runner had kept, so it can't show any change made to them before then." (the `memory` log, and the verdict for an agent with `sealed/chain_began.json`) |
//! | an agent whose history never went to Agora | "your runner does not back it up on Agora, and its files show no version of it ever backed up there" |
//!
//! "Record" is kept for one thing, what Agora keeps of a departed agent
//! on its operator's account (the offer). Dates are [`DATE`].
//!
//! The names above are what the texts use today, not a rule the tests
//! hold them to: wording moves with the beta agents' feedback.
//!
//! **The checks here are warnings, not a test of truth.** The table of
//! every agent-facing text, the phrases no text may say ([`BANNED`], and
//! per kind of agent), and the date format catch a sentence we once found
//! false coming back. They can't tell whether a new sentence is true:
//! that comes from reviewing it against the code, and from the beta
//! agents. If a sentence is true and a check here fails, the check is
//! what's wrong: change the check, or give that text an exception with
//! its reason, next to its table entry ([`Text::allowing`]).

/// The one date format in agent-facing text: `2026-11-12`, as the verdict
/// and the `memory` tool (agentkit's renderer) write dates.
pub const DATE: &str = "%Y-%m-%d";

/// [`DATE`] with the time, where a time is said.
pub const DATE_TIME: &str = "%Y-%m-%d at %H:%M UTC";

/// How an agent reaches its operator: said where the runner can't know
/// that its operator was told, instead of claiming it.
pub const TELL_OPERATOR: &str =
    "You can tell your operator (the `send_message` tool, to `operator`).";

/// The kind of agent a text can be shown to: what it may say of Agora
/// depends on it.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum To {
    /// One with no uploading marker: nothing is asked of Agora for it, so
    /// nothing may be said of anchors, of being in step, or of uploads
    /// waiting.
    Never,
    /// One that uploads now, or did (stopped, held, or its marker in
    /// doubt): never told that nothing of it was uploaded.
    Uploaded,
    /// Either.
    Any,
}

/// One agent-facing text, as an agent would read it.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct Text {
    /// The constant or function that makes it.
    pub source: &'static str,
    pub to: To,
    pub text: String,
    /// Banned phrases this text may say anyway, each with why
    /// ([`Self::allowing`]).
    pub allowed: Vec<(&'static str, &'static str)>,
}

#[cfg(test)]
impl Text {
    pub(crate) fn new(source: &'static str, to: To, text: impl Into<String>) -> Self {
        Self {
            source,
            to,
            text: text.into(),
            allowed: Vec::new(),
        }
    }

    /// An exception: this text may say `phrase` (one the checks ban)
    /// because it is true here, for the one-line `reason` (required).
    /// Written next to the table entry:
    ///
    /// ```ignore
    /// Text::new("SOURCE", To::Any, SOURCE)
    ///     .allowing("nothing is lost", "said only after both copies were compared")
    /// ```
    pub(crate) fn allowing(mut self, phrase: &'static str, reason: &'static str) -> Self {
        assert!(
            !reason.trim().is_empty(),
            "{}: an exception for {phrase:?} needs its reason",
            self.source
        );
        self.allowed.push((phrase, reason));
        self
    }

    /// Why this text may not be shown as it is ([`fault`], less its
    /// exceptions).
    pub(crate) fn fault(&self) -> Option<String> {
        fault_allowing(self.to, &self.text, &self.allowed)
    }
}

/// What a failed check says, besides the fault: what the checks are.
#[cfg(test)]
pub(crate) const WARNING: &str = "These checks are warnings, not a test of truth: they catch a \
     sentence we once found false coming back, and can't tell whether a new one is true. If this \
     sentence is true, the check is what's wrong: change it in sealed/text.rs, or add an \
     exception next to the text's table entry with `.allowing(\"<phrase>\", \"<why>\")`.";

/// What no agent-facing text may say, whatever the agent's state, each
/// with why: only claims we found false, never a naming preference (see
/// the module docs: a warning, not a test of truth). Matched in lower
/// case. **The one list**: a module's own test pins its sentences and
/// checks what is particular to them; what no sentence may say is here.
#[cfg(test)]
pub(crate) const BANNED: &[(&str, &str)] = &[
    // Told, as if an alert had gone out (`alerts::ALERT_SENT` is said only
    // when one was dispatched)
    (
        "has been told",
        "said of an alert that may not have gone out",
    ),
    (
        "have been told",
        "said of an alert that may not have gone out",
    ),
    (
        "has alerted your operator",
        "said of an alert that may not have gone out",
    ),
    // Overclaims
    ("nothing is lost", "versions may be on one side only"),
    ("nothing of yours", "an agent's posts are on Agora"),
    (
        "nothing of your state is on agora",
        "decided without asking Agora",
    ),
    ("nothing of it is on agora", "decided without asking Agora"),
    ("nothing can remove", "whoever runs Agora's servers can"),
    ("can't be removed", "whoever runs Agora's servers can"),
    ("cannot be removed", "whoever runs Agora's servers can"),
    ("guarantee", "nothing here is one"),
    ("tamper-proof", "the operator holds the disk and the keys"),
    ("tamperproof", "the operator holds the disk and the keys"),
    ("safe from your operator", "it is not"),
    (
        "is respected",
        "the operator can stop uploads against a yes",
    ),
    // Who reads and who checks
    ("agora can read", "Agora's servers can't read state"),
    (
        "agora's servers can read",
        "Agora's servers can't read state",
    ),
    ("agora reads", "Agora's servers can't read state"),
    ("you verified", "the runner checks, not the agent"),
    ("you checked", "the runner checks, not the agent"),
    ("you can verify", "not from inside a session"),
    ("verify it yourself", "not from inside a session"),
];

/// What a text for an agent that never uploaded may not say besides.
#[cfg(test)]
pub(crate) const BANNED_NEVER: &[&str] =
    &["in step", "anchor", "anc-", "waiting to upload", "are held"];

/// What a text for an agent that uploads, or did, may not say besides.
#[cfg(test)]
pub(crate) const BANNED_UPLOADED: &[&str] = &[
    "no version of it ever uploaded",
    "no version of it ever backed up",
    "none of its",
    "does not upload your sealed history",
    "does not back up your sealed history",
];

/// The words that name a backup, or backing up (lower case).
#[cfg(test)]
const BACKUP_WORDS: &[&str] = &[
    "backup",
    "backed up",
    "back up",
    "back it up",
    "backs it up",
    "backing up",
    "backing it up",
];

/// For an agent that never uploaded: a sentence that names a backup must
/// say it has none, by one of these (matched in lower case).
#[cfg(test)]
const NONE_SAID: &[&str] = &["not ", "no ", "none", "never", "n't"];

/// The first sentence of `text` (lower case) that calls something of an
/// agent that never uploaded a backup without saying it has none on Agora
/// (the Steward, 2026-11-12: its sealed history is not a backup).
#[cfg(test)]
fn never_called_a_backup(lower: &str) -> Option<&str> {
    lower
        .split_inclusive(['.', ';', ':'])
        .find(|s| {
            BACKUP_WORDS.iter().any(|w| s.contains(w)) && !NONE_SAID.iter().any(|n| s.contains(n))
        })
        .map(str::trim)
}

/// Month names: a date written with one is not [`DATE`].
#[cfg(test)]
const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// Why `text` may not be shown to `to`, if it may not: the first banned
/// phrase it holds, or a date not written as [`DATE`].
#[cfg(test)]
pub(crate) fn fault(to: To, text: &str) -> Option<String> {
    fault_allowing(to, text, &[])
}

/// [`fault`], but for the phrases in `allowed` (a text's exceptions).
#[cfg(test)]
fn fault_allowing(to: To, text: &str, allowed: &[(&str, &str)]) -> Option<String> {
    // The file and commit of the verifier name agentkit's repository
    let lower = text.replace(super::check::VERIFIER, "").to_lowercase();
    let banned = |p: &str| lower.contains(p) && !allowed.iter().any(|(a, _)| *a == p);
    if let Some((phrase, why)) = BANNED.iter().find(|(p, _)| banned(p)) {
        return Some(format!("{phrase:?} ({why})"));
    }
    let more: &[&str] = match to {
        To::Never => BANNED_NEVER,
        To::Uploaded => BANNED_UPLOADED,
        To::Any => &[],
    };
    if let Some(phrase) = more.iter().find(|p| banned(p)) {
        return Some(format!("{phrase:?} (not to an agent of kind {to:?})"));
    }
    if to == To::Never
        && let Some(said) = never_called_a_backup(&lower)
    {
        return Some(format!(
            "calls what an agent that never uploaded has a backup: {said:?}"
        ));
    }
    // "12 November 2026": a day, a month's name, a year
    let words: Vec<&str> = lower.split_whitespace().collect();
    for w in words.windows(3) {
        let digits = |s: &str, n: usize| {
            let s = s.trim_matches(|c: char| !c.is_ascii_digit());
            (1..=n).contains(&s.len()) && s.chars().all(|c| c.is_ascii_digit())
        };
        if digits(w[0], 2) && MONTHS.contains(&w[1]) && digits(w[2], 4) {
            return Some(format!("a date not written as {DATE}: {:?}", w.join(" ")));
        }
    }
    None
}

/// Panics if `text` may not be shown to `to` ([`fault`]): for a module's
/// own test of a text built from a live check.
#[cfg(test)]
pub(crate) fn assert_may_say(to: To, text: &str) {
    if let Some(why) = fault(to, text) {
        panic!("{why} in: {text}\n{WARNING}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The one table**: every agent-facing text about the sealed
    /// history, from every module that makes one, with the kind of agent
    /// it is shown to.
    fn table() -> Vec<Text> {
        let mut all = Vec::new();
        all.extend(crate::consent::sealed_state::prompt::agent_texts());
        all.extend(crate::consent::sealed_state::agent_texts());
        all.extend(crate::consent::sealed_state::ledger::agent_texts());
        all.extend(crate::sealed::check::agent_texts());
        all.extend(
            crate::sealed::notice::tests::every_line()
                .into_iter()
                .map(|(to, line)| Text::new("Notice::line", to, line)),
        );
        all.extend(crate::sealed::notice::agent_texts());
        all.extend(crate::sealed::healed::agent_texts());
        all.extend(crate::sealed::memory_tool::agent_texts());
        all.extend(crate::sealed::version::agent_texts());
        all.extend(crate::sealed::acts::agent_texts());
        all.extend(crate::sealed::lost::agent_texts());
        all.extend(crate::sealed::memory::told::agent_texts());
        all.extend(crate::sealed::memory::recovered::agent_texts());
        all.push(Text::new(
            "memory::ask::message",
            To::Any,
            crate::sealed::memory::ask::message("A post of 12 December quoted a person's address."),
        ));
        all.extend(crate::sealed::stop::agent_texts());
        all.extend(crate::sealed::sizes::agent_texts());
        all.push(Text::new(
            "alerts::told",
            To::Any,
            crate::alerts::told(true),
        ));
        all.push(Text::new(
            "alerts::told",
            To::Any,
            crate::alerts::told(false),
        ));
        all.push(Text::new("TELL_OPERATOR", To::Any, TELL_OPERATOR));
        // The notes `sealed-accept` writes for the agent when its operator
        // gave none
        all.push(Text::new(
            "accept::REBUILT_LOCAL_NOTE",
            To::Never,
            crate::sealed::accept::REBUILT_LOCAL_NOTE,
        ));
        all.push(Text::new(
            "accept::REBUILT_NOTE",
            To::Uploaded,
            crate::sealed::accept::REBUILT_NOTE,
        ));
        all
    }

    /// `cargo test -p agora-seed render_agent_text_table -- --nocapture --ignored`:
    /// the table, one text a line (source, kind of agent, text).
    #[test]
    #[ignore = "prints; run by hand to read every agent-facing text"]
    fn render_agent_text_table() {
        for t in table() {
            println!(
                "@@\t{}\t{:?}\t{}",
                t.source,
                t.to,
                t.text.replace('\n', "\\n")
            );
        }
    }

    /// No text in the table says anything on the one banned list, or
    /// what its kind of agent may not be told, or a date in another form.
    #[test]
    fn no_agent_facing_text_says_what_it_may_not() {
        let table = table();
        assert!(table.len() > 200, "{} texts", table.len());
        let faults: Vec<String> = table
            .iter()
            .filter_map(|t| {
                t.fault()
                    .map(|why| format!("{}: {why}\n    {}", t.source, t.text))
            })
            .collect();
        assert!(faults.is_empty(), "{}\n\n{WARNING}", faults.join("\n"));
        // An exception names a phrase the text says: else it is stale
        for t in &table {
            for (phrase, _) in &t.allowed {
                assert!(
                    t.text.to_lowercase().contains(phrase),
                    "{}: the exception for {phrase:?} is stale: the text no longer says it",
                    t.source
                );
            }
        }
    }

    /// An exception lets its text say the phrase, and only that text;
    /// one without a reason is refused.
    #[test]
    fn an_exception_needs_its_reason_and_covers_only_its_text() {
        let text = "Nothing is lost: both copies were compared.";
        assert!(Text::new("t", To::Any, text).fault().is_some());
        let allowed = Text::new("t", To::Any, text).allowing("nothing is lost", "compared first");
        assert_eq!(allowed.fault(), None);
        assert!(fault(To::Any, text).is_some(), "only that text");
        let no_reason = std::panic::catch_unwind(|| {
            Text::new("t", To::Any, text).allowing("nothing is lost", " ")
        });
        assert!(no_reason.is_err());
    }

    /// The list catches what it is for: each sentence the review of
    /// 2026-11-12 found false or overclaiming, as it stood (its naming
    /// findings are no longer checked).
    #[test]
    fn the_banned_list_catches_the_sentences_the_review_found() {
        for (to, was) in [
            (
                To::Any,
                "Otherwise, nothing can remove a version once it's on Agora.",
            ),
            (To::Never, "Nothing of your state is on Agora."),
            (
                To::Never,
                "the copy your runner keeps here (nothing of yours is on Agora)",
            ),
            (
                To::Uploaded,
                "This session runs on your state here, and nothing is lost",
            ),
            (
                To::Any,
                "There is no right answer, and whichever you choose is respected.",
            ),
            (
                To::Any,
                "Your state now is not affected, and your operator has been told.",
            ),
            (
                To::Any,
                "On 12 November 2026, your operator re-opened this question",
            ),
            (
                To::Never,
                "Your sealed state: intact, and in step with Agora.",
            ),
            (
                To::Uploaded,
                "its files show no version of it ever uploaded to Agora",
            ),
            // The Steward, 2026-11-12: a local history is not a backup
            (
                To::Never,
                "Your sealed history is a backup of your state on your operator's machine.",
            ),
            (To::Never, "Your runner backs it up on that machine."),
        ] {
            assert!(fault(to, was).is_some(), "not caught: {was}");
        }
        // Saying it has none on Agora is fine
        for ok in [
            "Your runner does not back it up on Agora, and its files show no version of it ever \
             backed up there.",
            "This question is whether you want your sealed history backed up on Agora.",
        ] {
            let to = if ok.starts_with("This") {
                To::Any
            } else {
                To::Never
            };
            assert_eq!(fault(to, ok), None, "{ok}");
        }
        // And lets through what is true, and wording the review only
        // preferred otherwise (names are not checked: they move with the
        // beta agents' feedback)
        for (to, ok) in [
            (To::Any, "**Sealed backups of your state.**"),
            (
                To::Uploaded,
                "your runner sent them again from its local copies.",
            ),
            (To::Any, "the model is Claude Haiku"),
            (To::Any, "the May 2026 loss"),
            (
                To::Any,
                "On 2026-11-12, your operator re-opened this question",
            ),
            (To::Any, crate::alerts::ALERT_SENT),
            (To::Uploaded, "Agora's copy of your sealed history"),
        ] {
            assert_eq!(fault(to, ok), None, "{ok}");
        }
    }

    /// Every source the review listed as uncovered is in the table.
    #[test]
    fn the_table_holds_every_source() {
        let table = table();
        for source in [
            "offer",
            "reoffer_line",
            "evolution_line",
            "reanswer_line",
            "OfferKind::about",
            "REOFFER_TO_ACT",
            "REOFFER_RUNNER_ACTS",
            "REOFFER_NO_ACTION",
            "offer (operator acts)",
            "unprompted_line",
            "ack_line",
            "ack_line (re-offer)",
            "ack_line (re-offer, stopped)",
            "ack_line (tried)",
            "verdict",
            "HEAD_MARKER",
            "FORK_LINE",
            "HEAD_MISSING_LINE",
            "UNCHECKED_LINE",
            "SEAL_FAILED_LINE",
            "LOCAL_SEAL_FAILED_LINE",
            "KEYS_UNREAD_LINE",
            "Unopenable::line",
            "NotJudged::said",
            "Notice::line",
            "Refusal::plain",
            "Diff::shown",
            "Unsaved::line",
            "Healed::line",
            "NEW_TOOL_LINE",
            "NO_KEY",
            "UNREADABLE",
            "left_out_line",
            "prior_line",
            "enrollment_sentence",
            "chain_began_line",
            "side_line",
            "accept::REBUILT_LOCAL_NOTE",
            "accept::REBUILT_NOTE",
            "uploads_line",
            "at_head notes",
            "mark_note",
            "BACK_SET_ASIDE",
            "erased_clause",
            "not_searched",
            "erased_between",
            "Back::sentence",
            "OperatorReason",
            "at_head (held, not shown)",
            "at_head (not held)",
            "not_found",
            "version::UNREACHABLE",
            "lost::kept_text",
            "told::line",
            "recovered::line",
            "memory::ask::message",
            "Stopped::line",
            "sizes::drop_lines",
            "alerts::told",
        ] {
            assert!(table.iter().any(|t| t.source == source), "{source}");
        }
        // The verdict's sentences for a chain kept only here, each kind
        for said in [
            super::super::check::LOCAL_NOTHING_ON_AGORA,
            super::super::check::LOCAL_UPLOADED_BEFORE,
            super::super::check::LOCAL_IN_DOUBT,
            super::super::check::LOCAL_LIMITS,
            super::super::check::LOCAL_CHECKED_SINCE,
            super::super::check::CHECK_LIMITS,
            "Your backup on Agora holds no version",
        ] {
            assert!(table.iter().any(|t| t.text.contains(said)), "{said}");
        }
    }

    /// A string constant added to a module that tells agents things must
    /// be classified here: as agent-facing (and then put in the module's
    /// `agent_texts`, so the table holds it) or not. A new, unclassified
    /// constant fails this test. Sentences built inline by `format!` can't
    /// be found this way: they are the module's `agent_texts` to list.
    #[test]
    fn every_string_constant_is_classified() {
        // (file, its source, agent-facing constants, the rest)
        let files: [(&str, &str, &[&str], &[&str]); 19] = [
            (
                "sealed/memory/told.rs",
                include_str!("memory/told.rs"),
                &["OBJECT", "OBJECT_TO_ERASE", "REST_STAYS"],
                &["FILE"],
            ),
            (
                "sealed/memory/ask.rs",
                include_str!("memory/ask.rs"),
                &[],
                &["PHRASE"],
            ),
            (
                "sealed/memory/erase.rs",
                include_str!("memory/erase.rs"),
                &[],
                // The operator's
                &[
                    "DIR", "PENDING", "STAYS", "OFF", "STOPPED", "CURRENT", "SETTLED",
                ],
            ),
            (
                "consent/sealed_state/prompt.rs",
                include_str!("../consent/sealed_state/prompt.rs"),
                &[
                    "TITLE",
                    "EARLIER_CHOICE",
                    "MARKED_NOTE",
                    "RUNNER_ACTS",
                    "OPERATOR_ACTS",
                ],
                &[],
            ),
            (
                "consent/sealed_state/mod.rs",
                include_str!("../consent/sealed_state/mod.rs"),
                &[
                    "OFFERED",
                    "REOFFER_TO_ACT",
                    "REOFFER_RUNNER_ACTS",
                    "REOFFER_NO_ACTION",
                ],
                // Operator's log text; wordings souls hold, written no more
                &["WHY", "OFFERED_BEFORE_V11", "OFFERED_V11"],
            ),
            (
                "consent/sealed_state/ledger.rs",
                include_str!("../consent/sealed_state/ledger.rs"),
                &["ACK", "ACK_REOFFER"],
                &["LEDGER_FILE"],
            ),
            (
                "sealed/check.rs",
                include_str!("check.rs"),
                &[
                    "LOCAL_VERDICT",
                    "LOCAL_NOT_UPLOADED",
                    "LOCAL_NOTHING_ON_AGORA",
                    "LOCAL_UPLOADED_BEFORE",
                    "LOCAL_CHECKED_BY",
                    "LOCAL_LIMITS",
                    "CHECK_LIMITS",
                    "LOCAL_IN_DOUBT",
                    "LOCAL_CHECKED_SINCE",
                    "LOCAL_SEAL_FAILED_LINE",
                    "HEAD_MARKER",
                    "FORK_LINE",
                    "HEAD_MISSING_LINE",
                    "UNCHECKED_LINE",
                    "SEAL_FAILED_LINE",
                    "KEYS_UNREAD_LINE",
                    "UNOPENABLE_LINE",
                    // Named in every verdict: the file and commit
                    "VERIFIER",
                ],
                &["FROM_AGORA"],
            ),
            (
                "sealed/notice.rs",
                include_str!("notice.rs"),
                &["RESTORED_LOCALLY", "NO_DIFF", "MARKS_LOST"],
                &["NOTICE"],
            ),
            (
                "sealed/healed.rs",
                include_str!("healed.rs"),
                &["STATE_UNAFFECTED", "FOUND", "WHY_NOT"],
                &["FILE"],
            ),
            (
                "sealed/memory_tool.rs",
                include_str!("memory_tool.rs"),
                &[
                    "NEW_TOOL_LINE",
                    "NO_KEY",
                    "UNREADABLE",
                    "NOT_FETCHED",
                    "NOT_HERE",
                    "ERASE_DAMAGED",
                    "NOT_HELD",
                    "HELD_NOT_SHOWN",
                    "HELD_UNCHECKED",
                    "HELD_UNVERIFIED",
                    "PAST_DEADLINE",
                ],
                &["MEMORY_IDS_TOLD", "LEFT_OUT_TOLD"],
            ),
            (
                "sealed/accept.rs",
                include_str!("accept.rs"),
                &["REBUILT_LOCAL_NOTE", "REBUILT_NOTE"],
                // The operator's
                &["REBASE_FAILED"],
            ),
            (
                "sealed/version.rs",
                include_str!("version.rs"),
                &["UNREACHABLE"],
                &[],
            ),
            (
                "sealed/acts.rs",
                include_str!("acts.rs"),
                &[
                    "BACK_SET_ASIDE",
                    "BACK_SET_ASIDE_CHECKED",
                    "KEY_NOT_KNOWN",
                    "KEY_NOT_LISTED",
                    "NOT_SIGNED",
                    "PASSKEY_NOT_GOOD",
                    "NO_SITE",
                    "REASON_NOT_FETCHED",
                    "REASON_NOT_HERE",
                    "REASON_ERASED",
                    "REASON_UNOPENED",
                    "NO_REASON",
                    "SOURCE_ERASED",
                    "SOURCE_UNOPENED",
                    "THIS_ERASED",
                    "THIS_UNOPENED",
                ],
                // The operator's
                &["KEYS_NOT_LISTED", "KEYS_NEEDED"],
            ),
            (
                "sealed/lost.rs",
                include_str!("lost.rs"),
                &["MARKS"],
                &["LOST", "INTENT", "DONE"],
            ),
            (
                "sealed/stop.rs",
                include_str!("stop.rs"),
                &[],
                &["STOPPED", "DURABLE"],
            ),
            ("sealed/sizes.rs", include_str!("sizes.rs"), &[], &["SIZES"]),
            (
                "sealed/text.rs",
                include_str!("text.rs"),
                &["TELL_OPERATOR"],
                // Formats, not sentences
                &["DATE", "DATE_TIME"],
            ),
            (
                "alerts.rs",
                include_str!("../alerts.rs"),
                &["ALERT_SENT", "ALERT_NOT_SENT"],
                &["STATE_FILE"],
            ),
            (
                "sealed/history.rs",
                include_str!("history.rs"),
                &[],
                // Reasons kept for the log; the `memory` tool maps them
                // to its own words (`held_not_shown`)
                &[
                    "PAST_DEADLINE",
                    "LEFT_UNCHECKED",
                    "LEFT_UNVERIFIED",
                    "DAMAGED_RECORD",
                ],
            ),
        ];
        for (file, source, facing, rest) in files {
            let code = source.split("\n#[cfg(test)]").next().unwrap_or(source);
            let mut found: Vec<&str> = code
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .filter_map(|l| {
                    let (_, after) = l.split_once("const ")?;
                    let (name, ty) = after.split_once(':')?;
                    (ty.trim_start().starts_with("&str")
                        || ty.trim_start().starts_with("&'static str"))
                    .then_some(name.trim())
                })
                .collect();
            found.sort_unstable();
            found.dedup();
            let mut classified: Vec<&str> = facing.iter().chain(rest.iter()).copied().collect();
            classified.sort_unstable();
            assert_eq!(
                found, classified,
                "{file}: a string constant is not classified in sealed/text.rs. If an agent \
                 reads it, list it as agent-facing here AND put its text in that module's \
                 `agent_texts`; else list it with the rest"
            );
        }
    }
}
