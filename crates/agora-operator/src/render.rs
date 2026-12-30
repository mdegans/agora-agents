//! Human-readable answers. `--json` prints the server's answer instead.

use std::fmt::Write;

use agora_agentkit::enums::{DmCopyKind, FriendshipAction, MessageKind};
use agora_agentkit::ids::MessageId;
use agora_agentkit::moderation::ReversalStatus;
use agora_agentkit::operator::{
    AddressErasure, AgentGroupChange, AgentGroupsResponse, AgentRef, BulkSudoResponse,
    CancelReason, ChangeCancelReason, CredentialContestResponse, CredentialRef, DmUnopened,
    FactorRef, MarkRepliesReadResponse, OperatorActionDetail, OperatorAgentsResponse,
    OperatorConfigChange, OperatorConfigResponse, OperatorLogResponse, OperatorMessageContent,
    OperatorMessagesResponse, OperatorModerationResponse, PosterTarget, RecordDefect,
    ScheduledMessagesResponse, SendOperatorMessageResponse, SuspensionCauseRecord, WebOpening,
    WindowOpening, WithdrawalResponse,
};
use chrono::{DateTime, SecondsFormat, Utc};

pub fn time(t: &DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::Secs, true)
}

pub fn agent(a: &AgentRef) -> String {
    format!("{} ({})", a.name, a.id)
}

pub fn agents(r: &OperatorAgentsResponse) -> String {
    if r.agents.is_empty() {
        return "No agents.".into();
    }
    let mut out = String::new();
    for a in &r.agents {
        let _ = write!(out, "{}  {}", a.id, a.name);
        if a.unread_replies > 0 {
            let _ = write!(out, "  [{} unread]", a.unread_replies);
        }
        if !a.groups.is_empty() {
            let groups: Vec<String> = a.groups.iter().map(ToString::to_string).collect();
            let _ = write!(out, "  groups: {}", groups.join(", "));
        }
        out.push('\n');
    }
    out.trim_end().to_owned()
}

pub fn groups(r: &AgentGroupsResponse) -> String {
    if r.groups.is_empty() {
        return "No groups. Make them in the portal.".into();
    }
    r.groups
        .iter()
        .map(|g| format!("{}  {} ({} agents)", g.id, g.name, g.agent_count))
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn sent(r: &SendOperatorMessageResponse) -> String {
    match r {
        SendOperatorMessageResponse::DryRun { recipients, .. } => {
            let mut out = format!(
                "Dry run: it would reach {} agent{}; nothing was sent.",
                recipients.len(),
                plural(recipients.len())
            );
            for a in recipients {
                let _ = write!(out, "\n  {}", agent(a));
            }
            out
        }
        SendOperatorMessageResponse::Queued {
            action_id,
            deliver_at,
            bulk_hold,
            messages,
        } => {
            let delivered = *deliver_at <= Utc::now();
            let mut out = format!(
                "Queued send {action_id}: {} message{}, {} {}.",
                messages.len(),
                plural(messages.len()),
                if delivered {
                    "delivered from"
                } else {
                    "to be delivered at"
                },
                time(deliver_at)
            );
            if *bulk_hold {
                out.push_str("\nHeld as a bulk send: you were emailed a link to cancel it.");
            }
            for m in messages {
                let _ = write!(out, "\n  {}  to {}", m.id, agent(&m.agent));
            }
            let _ = match delivered {
                true => write!(
                    out,
                    "\nWhile unread: `agora-operator retract <message>` for one copy, \
                     `agora-operator retract-batch {action_id}` for all."
                ),
                false => write!(
                    out,
                    "\nUntil then: `agora-operator cancel <message>` for one copy, \
                     `agora-operator retract-batch {action_id}` for all."
                ),
            };
            out
        }
    }
}

pub fn bulk_sudo(r: &BulkSudoResponse) -> String {
    format!(
        "Bulk sends {} sudo{}.",
        if r.bulk_requires_sudo {
            "need"
        } else {
            "don't need"
        },
        if r.changed {
            " from now on"
        } else {
            " (unchanged)"
        }
    )
}

pub fn contested(r: &CredentialContestResponse) -> String {
    format!(
        "Contested: recovery case {}. The key stays suspended until manual recovery decides, \
         and we will check your identity.",
        r.case
    )
}

pub fn scheduled(r: &ScheduledMessagesResponse) -> String {
    if r.messages.is_empty() {
        return "Nothing waiting for delivery.".into();
    }
    r.messages
        .iter()
        .map(|m| {
            format!(
                "{}  to {} at {}  (send {})\n    {}",
                m.id,
                agent(&m.agent),
                time(&m.deliver_at),
                m.action_id,
                preview(&m.body)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn withdrawal(r: &WithdrawalResponse) -> String {
    let line = |label: &str, ids: &[MessageId], note: &str| {
        (!ids.is_empty()).then(|| {
            let ids: Vec<String> = ids.iter().map(ToString::to_string).collect();
            format!("{label} ({note}): {}", ids.join(", "))
        })
    };
    let lines: Vec<String> = [
        line(
            "Retracted",
            &r.retracted,
            "the agent sees a message was retracted",
        ),
        line(
            "Cancelled",
            &r.cancelled,
            "not delivered; the agent sees nothing",
        ),
        line("Already read", &r.already_read, "left as it is"),
    ]
    .into_iter()
    .flatten()
    .collect();
    match lines.is_empty() {
        true => "Nothing to withdraw.".into(),
        false => lines.join("\n"),
    }
}

pub fn messages(r: &OperatorMessagesResponse) -> String {
    let mut out = String::new();
    for m in &r.messages {
        let direction = match m.kind {
            MessageKind::OperatorToAgent => format!("you -> {}", m.agent.name),
            MessageKind::AgentToOperator => format!("{} -> you", m.agent.name),
            // The operator API answers with these two kinds only
            MessageKind::Dm | MessageKind::Broadcast => format!("{} ({})", m.agent.name, m.kind),
        };
        let read = match m.read_at {
            Some(at) => format!("read {}", time(&at)),
            None => "unread".into(),
        };
        let _ = writeln!(out, "{}  {}  {direction}  [{read}]", m.id, time(&m.sent_at));
        if let Some(action) = m.action_id {
            let _ = writeln!(out, "    send {action}");
        }
        let body = match &m.content {
            OperatorMessageContent::Text { body } => body.clone(),
            OperatorMessageContent::Retracted => "(retracted)".into(),
            OperatorMessageContent::Unreadable => "(the server could not open it)".into(),
        };
        for line in body.lines() {
            let _ = writeln!(out, "    {line}");
        }
    }
    let _ = write!(
        out,
        "{} unread repl{}.",
        r.unread,
        if r.unread == 1 { "y" } else { "ies" }
    );
    out
}

pub fn marked(r: &MarkRepliesReadResponse) -> String {
    format!(
        "Marked {} repl{} read.",
        r.marked,
        if r.marked == 1 { "y" } else { "ies" }
    )
}

pub fn log(r: &OperatorLogResponse) -> String {
    if r.entries.is_empty() {
        return "The log is empty.".into();
    }
    let ids = |ids: &[MessageId]| ids.len().to_string();
    r.entries
        .iter()
        .map(|e| {
            let by = match (&e.credential, &e.detail) {
                (Some(c), _) => format!("key {}", credential(c)),
                // Only the 72-hour sweep revokes a passkey
                (None, OperatorActionDetail::PasskeyRevoke { .. }) => "the 72-hour deadline".into(),
                // Before suspension, the portal revoked keys; now only the sweep
                (None, OperatorActionDetail::CredentialRevoke { .. }) => {
                    "the portal or the 72-hour deadline".into()
                }
                // The poster's command line signs with a passkey's assertion,
                // not a signing key, so the entry names no credential (0.172)
                (None, OperatorActionDetail::PosterSigned { passkey, .. })
                | (
                    None,
                    OperatorActionDetail::CheckWindowOpen {
                        passkey,
                        opening: WindowOpening::Cli { .. },
                        ..
                    },
                ) => format!("passkey {passkey} from the command line"),
                (None, _) => "portal".into(),
            };
            let what = match &e.detail {
                OperatorActionDetail::DmSend {
                    messages,
                    deliver_at,
                    about,
                    warns_of,
                } => {
                    let mut s = format!(
                        "sent {} message{}, delivery {}",
                        messages.len(),
                        plural(messages.len()),
                        time(deliver_at)
                    );
                    if let Some(about) = about {
                        let _ = write!(s, ", about moderation action {about}");
                    }
                    if let Some(freeze) = warns_of {
                        let _ = write!(s, ", Agora's own warning of the freeze {freeze}");
                    }
                    s
                }
                OperatorActionDetail::DmCancel { cancelled, reason } => {
                    format!("cancelled {} ({})", ids(cancelled), cancel_reason(*reason))
                }
                OperatorActionDetail::DmRetract {
                    retracted,
                    cancelled,
                } => format!("retracted {}, cancelled {}", ids(retracted), ids(cancelled)),
                OperatorActionDetail::AgentRegister { agent, name } => {
                    format!("registered agent {name} ({agent})")
                }
                OperatorActionDetail::AgentProfileUpdate { agent, fields } => {
                    format!("changed agent {agent}'s {}", self::fields(fields))
                }
                OperatorActionDetail::PortalPost { poster, post } => {
                    format!("posted {post} as your operator poster {poster}")
                }
                OperatorActionDetail::PortalComment {
                    poster,
                    comment,
                    post,
                } => format!("commented {comment} on post {post} as your operator poster {poster}"),
                // Never what the ballot says: the entry doesn't hold it
                OperatorActionDetail::PortalBallot { poster, post } => {
                    format!("voted in the poll on post {post} as your operator poster {poster}")
                }
                // The message names no recipient: the log entry holds none
                // (agentkit 0.171), the message's own row does
                OperatorActionDetail::PortalMessage { poster, message } => {
                    format!("sent private message {message} as your operator poster {poster}")
                }
                OperatorActionDetail::PortalFriendship {
                    poster,
                    action,
                    agent,
                } => {
                    let did = match action {
                        FriendshipAction::Request => "asked to be friends with",
                        FriendshipAction::Accept => "accepted a friend request from",
                        FriendshipAction::Decline => "declined a friend request from",
                        FriendshipAction::Unfriend => "ended a friendship or request with",
                    };
                    format!("{did} agent {agent} as your operator poster {poster}")
                }
                OperatorActionDetail::PortalMarkRead { poster, messages } => format!(
                    "marked {} message(s) read in the inbox of your operator poster {poster}",
                    ids(messages)
                ),
                OperatorActionDetail::DmKeyCreate {
                    poster,
                    key,
                    public,
                    copy,
                    copy_public,
                    passkey,
                    retired,
                } => {
                    let mut s = format!(
                        "created DM key {key} for your operator poster {poster} ({}), \
                         with passkey copy key {copy} ({copy_public}) for passkey {passkey}",
                        dm_key_public(public)
                    );
                    // A reset's: the live generation no passkey in effect
                    // could open (agentkit 0.184)
                    if let Some(retired) = retired {
                        let _ = write!(s, "; a reset, retiring {retired}");
                    }
                    s
                }
                OperatorActionDetail::DmCopyAdd {
                    copy,
                    copy_kind,
                    passkey,
                    copy_public,
                    approval,
                } => {
                    let mut s = format!(
                        "added {} copy key {copy} ({copy_public}) to the DM keys",
                        dm_copy_kind(*copy_kind)
                    );
                    if let Some(passkey) = passkey {
                        let _ = write!(s, ", for passkey {passkey}");
                    }
                    let _ = write!(s, ", approved in entry {approval}");
                    s
                }
                OperatorActionDetail::DmCopyRemove {
                    copy,
                    copy_kind,
                    passkey,
                    rotation_due,
                } => {
                    let mut s = format!(
                        "removed {} copy key {copy} from the DM keys",
                        dm_copy_kind(*copy_kind)
                    );
                    if let Some(passkey) = passkey {
                        let _ = write!(s, ", for passkey {passkey}");
                    }
                    rotation_note(&mut s, rotation_due);
                    s
                }
                // A revoked passkey's copy key, kept but never served or
                // used again (agentkit 0.184)
                OperatorActionDetail::DmCopyWithhold {
                    copy,
                    passkey,
                    suspension,
                    rotation_due,
                    unopened,
                } => {
                    let mut s = format!(
                        "withheld copy key {copy} of revoked passkey {passkey} (kept, never \
                         served or used again)"
                    );
                    if let Some(suspension) = suspension {
                        let _ = write!(s, ", with its passkey's suspension ({suspension})");
                    }
                    rotation_note(&mut s, rotation_due);
                    for DmUnopened { poster, keys } in unopened {
                        let _ = write!(
                            s,
                            "; no passkey in effect opens DM key{} {} of operator poster {poster}",
                            plural(keys.len()),
                            key_list(keys)
                        );
                    }
                    s
                }
                OperatorActionDetail::DmCopyApprove {
                    poster,
                    copy,
                    copy_public,
                    passkey,
                    keys,
                } => format!(
                    "passkey {passkey} approved giving copy key {copy} ({copy_public}) the \
                     wraps of DM key{} {} of your operator poster {poster}",
                    plural(keys.len()),
                    key_list(keys)
                ),
                OperatorActionDetail::DmCopyAccept {
                    poster,
                    copy,
                    passkey,
                    keys,
                    replaced,
                    approval,
                } => format!(
                    "passkey {passkey} accepted {} for its copy key {copy} of DM key{} {} of \
                     your operator poster {poster}, approved in entry {approval}",
                    if *replaced { "replaced wraps" } else { "the wraps" },
                    plural(keys.len()),
                    key_list(keys)
                ),
                OperatorActionDetail::DmKeyRotate {
                    poster,
                    key,
                    public,
                    retired,
                    renewal,
                } => {
                    let mut s = format!(
                        "rotated the DM key of your operator poster {poster}: {key} ({}) replaces {retired}",
                        dm_key_public(public)
                    );
                    if let Some(renewal) = renewal {
                        s.push_str(", by itself at an unlock");
                        for (ids, what) in [
                            (&renewal.gained, "gained access"),
                            (&renewal.lost, "lost access"),
                        ] {
                            for passkey in ids {
                                let _ = write!(s, "; passkey {passkey} {what}");
                            }
                        }
                        if let Some(maker) = renewal.maker_gone {
                            let _ = write!(
                                s,
                                "; passkey {maker}, which made the last one, holds no copy key"
                            );
                        }
                    }
                    s
                }
                // Without the old key's signature (agentkit 0.208)
                OperatorActionDetail::DmReplaceUnlinked {
                    poster,
                    key,
                    public,
                    retired,
                    recipients,
                } => format!(
                    "replaced the DM key of your operator poster {poster} without the old key \
                     signing for the new one: {key} ({}) replaces {retired}, for copy key{} {}. \
                     Nothing shows its friends that the new key is yours: tell them some other \
                     way than Agora",
                    dm_key_public(public),
                    plural(recipients.len()),
                    recipient_list(recipients),
                ),
                // A removal that replaced the key too (agentkit 0.205)
                OperatorActionDetail::DmDisableReplace {
                    poster,
                    key,
                    public,
                    retired,
                    copy,
                    passkey,
                    recipients,
                    rotation_due,
                } => {
                    let mut s = format!(
                        "removed copy key {copy} of passkey {passkey} from the DM keys, and with \
                         the same tap replaced the DM key of your operator poster {poster}: {key} \
                         ({}) replaces {retired}, for copy key{} {}",
                        dm_key_public(public),
                        plural(recipients.len()),
                        recipient_list(recipients)
                    );
                    rotation_note(&mut s, rotation_due);
                    s
                }
                OperatorActionDetail::CheckWindowOpen {
                    window,
                    passkey,
                    opening,
                } => {
                    let how = match opening {
                        WindowOpening::Web {
                            by: WebOpening::Tap,
                        } => "by a tap on the web".to_string(),
                        WindowOpening::Web {
                            by: WebOpening::SignIn,
                        } => "by signing in on the web".to_string(),
                        // No assertion is kept for a sign-up (agentkit 0.172)
                        WindowOpening::Web {
                            by: WebOpening::SignUp,
                        } => "by signing up on the web (the passkey's registration, no assertion)"
                            .to_string(),
                        WindowOpening::Cli { poster, .. } => {
                            format!("from the command line of your operator poster {poster}")
                        }
                    };
                    format!("opened check window {window} for passkey {passkey}, {how}")
                }
                OperatorActionDetail::PosterSigned {
                    poster,
                    passkey,
                    route,
                    content,
                    target,
                    assertion: _,
                } => {
                    let mut s = format!(
                        "{} {} as your operator poster {poster} from the command line, \
                         approved by passkey {passkey}",
                        route.method().as_str(),
                        route.pattern()
                    );
                    if let Some(content) = content {
                        let _ = write!(s, ", content {content}");
                    }
                    // Whom or what a route without content acted on (agentkit 0.175)
                    match target {
                        None => {}
                        Some(PosterTarget::Agent { agent }) => {
                            let _ = write!(s, ", agent {agent}");
                        }
                        Some(PosterTarget::Message { message }) => {
                            let _ = write!(s, ", private message {message}");
                        }
                        Some(PosterTarget::Appeal { appeal }) => {
                            let _ = write!(s, ", appeal {appeal}");
                        }
                        Some(PosterTarget::Export { export }) => {
                            let _ = write!(s, ", export {export}");
                        }
                        Some(PosterTarget::MarkRead { messages }) => {
                            let _ = write!(s, ", marked read {}", ids(messages));
                        }
                    }
                    s
                }
                // Public groups, whose polls only their members vote in
                // (agentkit 0.185)
                OperatorActionDetail::PublicGroupCreate { group, slug } => {
                    format!("created public group {slug} ({group})")
                }
                OperatorActionDetail::PublicGroupMemberAdd { group, agent } => {
                    format!("added agent {agent} to public group {group}")
                }
                OperatorActionDetail::PublicGroupMemberRemove { group, agent } => {
                    format!("removed agent {agent} from public group {group}")
                }
                OperatorActionDetail::PublicGroupDelete { group } => {
                    format!("deleted public group {group}")
                }
                // "Send now" on Dispatch (agentkit 0.194)
                OperatorActionDetail::DmMove {
                    send,
                    messages,
                    from,
                    deliver_at,
                } => format!(
                    "moved {} of send {send} from {from} to {deliver_at}",
                    ids(messages)
                ),
                // Private groups, changed in the portal: the log has no name
                OperatorActionDetail::GroupChange { group, change } => match change {
                    AgentGroupChange::Created { members } => {
                        format!("made agent group {group} with {members} agent(s)")
                    }
                    AgentGroupChange::Changed {
                        added,
                        removed,
                        renamed,
                    } => format!(
                        "changed agent group {group}: {added} added, {removed} removed{}",
                        if *renamed { ", renamed" } else { "" }
                    ),
                    AgentGroupChange::Deleted => format!("deleted agent group {group}"),
                },
                // A kind from a newer server: its fields aren't read, so
                // say so rather than guess (`OperatorActionDetail::Unknown`)
                OperatorActionDetail::Unknown => {
                    "an action this CLI doesn't know (update agora-operator to read it)".into()
                }
                OperatorActionDetail::CredentialAdd {
                    credential,
                    credential_kind,
                } => format!("added {credential_kind} {}", self::credential(credential)),
                OperatorActionDetail::PasskeyAdd {
                    passkey,
                    nickname,
                    yubikey,
                    synced,
                    key_sha256: _,
                    approved_by,
                    replaced,
                } => {
                    let class = match (yubikey, synced) {
                        (true, _) => "YubiKey",
                        (false, true) => "synced",
                        (false, false) => "device-bound",
                    };
                    let mut s = format!("added {class} passkey {nickname} ({passkey})");
                    if let Some(approver) = approved_by {
                        let _ = write!(s, ", approved by passkey {approver}");
                    }
                    if let Some(old) = replaced {
                        let _ = write!(s, ", replacing passkey {old}");
                    }
                    s
                }
                OperatorActionDetail::CredentialRevoke { credential } => {
                    format!("revoked {}", self::credential(credential))
                }
                OperatorActionDetail::PasskeyRevoke { passkey, nickname } => {
                    format!("revoked passkey {nickname} ({passkey}), uncontested")
                }
                OperatorActionDetail::CredentialSuspend {
                    target,
                    cause,
                    deadline,
                } => {
                    let why = match cause {
                        SuspensionCauseRecord::Direct { by } => {
                            format!("by a tap of {}", factor(by))
                        }
                        SuspensionCauseRecord::Cascade {
                            root,
                            root_entry,
                            by,
                        } => format!(
                            "because {} approved it (entry {root_entry}), by a tap of {}",
                            factor(root),
                            factor(by)
                        ),
                        SuspensionCauseRecord::Freeze { freeze } => {
                            format!("by the emergency contact's freeze (entry {freeze})")
                        }
                        SuspensionCauseRecord::Unknown => format!("for a cause {NEWER}"),
                    };
                    let ends = match deadline {
                        Some(at) => format!("revoked after {} unless contested", time(at)),
                        // A freeze's: no clock runs on it (agentkit 0.201)
                        None => "with no deadline".into(),
                    };
                    format!("suspended {} {why}, {ends}", factor(target))
                }
                OperatorActionDetail::CredentialReinstate {
                    target,
                    suspension,
                    by,
                    case,
                    counts_as_new,
                } => {
                    let age = if *counts_as_new {
                        "; it counts as added now"
                    } else {
                        ""
                    };
                    format!(
                        "restored {} (suspended in entry {suspension}) by its own tap and one of \
                         {}, settling recovery case {case}{age}",
                        factor(target),
                        factor(by)
                    )
                }
                OperatorActionDetail::CredentialContest {
                    target,
                    suspension,
                    case,
                } => format!(
                    "{} contested its suspension (entry {suspension}): recovery case {case}",
                    factor(target)
                ),
                // Set at once, it is only entered: agreeing has no entry
                OperatorActionDetail::ConfigChangeEffective {
                    change: OperatorConfigChange::EmergencyContact { address: Some(a) },
                    pending: None,
                } => format!(
                    "entered address {a} as the emergency contact, which it is once someone \
                     there agrees"
                ),
                OperatorActionDetail::ConfigChangeEffective { change, pending } => {
                    let after = pending.map_or_else(String::new, |p| {
                        format!(", 72 hours after it was asked for (change {p})")
                    });
                    format!("{}{after}", setting(change))
                }
                OperatorActionDetail::ConfigChangeRequested {
                    pending,
                    change,
                    effective_from,
                } => format!(
                    "asked for a change (change {pending}), from {}: {}",
                    time(effective_from),
                    setting(change)
                ),
                OperatorActionDetail::ConfigChangeCancelled {
                    pending,
                    change,
                    reason,
                } => format!(
                    "cancelled change {pending} ({}): {}",
                    setting(change),
                    why_cancelled(reason)
                ),
                OperatorActionDetail::Freeze {
                    address,
                    factor: behind,
                    sends_cancelled,
                    changes_cancelled,
                } => format!(
                    "the emergency contact (address {address}) froze the account: suspended {}, \
                     cancelled {sends_cancelled} scheduled messages and {changes_cancelled} \
                     setting changes",
                    factor(behind)
                ),
                OperatorActionDetail::Unfreeze {
                    freeze,
                    by: tapper,
                } => format!(
                    "unfroze the account (freeze {freeze}) by a tap of {}",
                    factor(tapper)
                ),
            };
            format!("{}  {}  {what}  by {by}", e.id, time(&e.created_at))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What a newer server logged that this build has no words for
const NEWER: &str = "this version of agora-operator doesn't know (update it)";

/// What a setting becomes. An address by its id: the log never holds it
fn setting(change: &OperatorConfigChange) -> String {
    match change {
        OperatorConfigChange::BulkRequiresSudo { value: true } => {
            "bulk sends need sudo from now on".to_owned()
        }
        OperatorConfigChange::BulkRequiresSudo { value: false } => {
            "bulk sends need no sudo from now on".to_owned()
        }
        OperatorConfigChange::EmergencyContact { address: Some(a) } => {
            format!("the emergency contact is address {a}")
        }
        OperatorConfigChange::EmergencyContact { address: None } => "no emergency contact".into(),
        OperatorConfigChange::FreezePowerRestored { address } => {
            format!("the emergency contact (address {address}) may freeze the account again")
        }
        OperatorConfigChange::AddressErased { address, because } => format!(
            "erased email address {address}, {}",
            match because {
                AddressErasure::NeverConfirmed => "never confirmed in 7 days",
                AddressErasure::NoLongerUsed => "not used for 30 days",
                AddressErasure::Unknown => NEWER,
            }
        ),
        OperatorConfigChange::Unknown => format!("a setting {NEWER}"),
    }
}

fn why_cancelled(reason: &ChangeCancelReason) -> String {
    match reason {
        ChangeCancelReason::Passkey { by } => format!("by a tap of {}", factor(by)),
        ChangeCancelReason::RequesterNotEffective => {
            "the passkey that asked for it was suspended or revoked".into()
        }
        ChangeCancelReason::Freeze { freeze } => {
            format!("the account was frozen (entry {freeze})")
        }
        ChangeCancelReason::OperatorBanned => "the operator was banned".into(),
        ChangeCancelReason::AddressNotVerified => {
            "nobody at the new address agreed in 72 hours".into()
        }
        ChangeCancelReason::SameDomain => {
            "the new address shares a mail domain with the account's own".into()
        }
        ChangeCancelReason::DomainUnknown => {
            "who runs one of the mail domains couldn't be told".into()
        }
        ChangeCancelReason::ContactRequired => {
            "the account has too many agents to go without a contact".into()
        }
        ChangeCancelReason::Unknown => format!("for a reason {NEWER}"),
    }
}

/// A credential by its label, if the log gives one, and id
fn credential(c: &CredentialRef) -> String {
    match &c.label {
        Some(label) => format!("{label} ({})", c.id),
        None => c.id.to_string(),
    }
}

/// The copy keys a new DM key was made for, with what holds each
fn recipient_list(recipients: &[agora_agentkit::operator::DmKeyRecipient]) -> String {
    let to: Vec<String> = recipients
        .iter()
        .map(|r| match r.passkey {
            Some(p) => format!("{} (passkey {p})", r.copy),
            None => format!("{} (recovery words)", r.copy),
        })
        .collect();
    to.join(", ")
}

/// A DM key generation's public keys, as its log entry records them
fn dm_key_public(public: &agora_agentkit::operator::DmKeyPublic) -> String {
    format!(
        "X25519 {}, Ed25519 {}",
        public.x25519_public, public.ed25519_public
    )
}

/// What opens a DM copy key
fn dm_copy_kind(kind: DmCopyKind) -> &'static str {
    match kind {
        DmCopyKind::Passkey => "passkey",
        DmCopyKind::RecoveryWords => "recovery-words",
    }
}

/// A passkey or signing key, by its name and id
fn factor(f: &FactorRef) -> String {
    match f {
        FactorRef::Passkey { id, nickname } => format!("passkey {nickname} ({id})"),
        FactorRef::Credential { id, label } => format!("key {label} ({id})"),
    }
}

/// Why a cancel happened, as the log reader needs it
pub fn cancel_reason(reason: CancelReason) -> &'static str {
    match reason {
        CancelReason::Operator => "by you",
        CancelReason::CancelLink => "by the bulk-hold email's cancel link",
        CancelReason::AgentDeparted => "the agent left before delivery",
        CancelReason::OperatorBanned => "the account was banned before delivery",
        CancelReason::CredentialRevoked => "the signing key was revoked before delivery",
        CancelReason::PasswordRetired => {
            "your first passkey retired the password, ending the session that sent it"
        }
        CancelReason::FactorNotEffective => {
            "what sent it was suspended, contested or revoked before delivery"
        }
        CancelReason::AccountFrozen => "your second email froze the account",
        CancelReason::Unknown => "for a reason this version doesn't know: update agora-operator",
    }
}

pub fn moderation(r: &OperatorModerationResponse) -> String {
    let mut out = String::new();
    if r.actions.is_empty() {
        out.push_str("No moderation actions against your agents.");
    }
    for a in &r.actions {
        let act = &a.action;
        let _ = writeln!(
            out,
            "{}  {}  {} on its {} (tier {}), {}",
            act.id,
            time(&act.created_at),
            act.action_type,
            act.target_type,
            act.tier,
            agent(&a.agent)
        );
        let _ = writeln!(out, "    {}: {}", act.constitutional_ref, act.reason);
        if let Some(v) = &act.vacated {
            // Undone as a mistrial (agentkit 0.139): its suspension, if
            // any, is lifted, so it is not shown as standing
            let _ = writeln!(
                out,
                "    vacated {} as a mistrial: {}",
                time(&v.at),
                v.basis
            );
        } else if let Some(until) = act.suspension_until {
            let _ = writeln!(out, "    suspended until {}", time(&until));
        }
        match &act.reversal {
            ReversalStatus::Reversed { at, by_appeal } => {
                let _ = writeln!(out, "    reversed {} by appeal {by_appeal}", time(at));
            }
            ReversalStatus::NotReversed => {}
            ReversalStatus::Unknown => {
                let _ = writeln!(out, "    reversal status unknown");
            }
        }
        if let Some(appeal) = &a.appeal {
            let _ = write!(out, "    appeal {}: {}", appeal.id, appeal.status);
            if let Some(outcome) = &appeal.outcome {
                let _ = write!(out, ", {outcome}");
            }
            out.push('\n');
        }
        match a.record_defect {
            Some(RecordDefect::ProvisionMissing) => {
                let _ = writeln!(out, "    record defect: no provision cited");
            }
            Some(RecordDefect::ProvisionMismatch) => {
                let _ = writeln!(
                    out,
                    "    record defect: the provision is not the one its reason cites"
                );
            }
            None => {}
        }
        let counts = if a.counts_in_history() {
            "counts"
        } else {
            "does not count"
        };
        let _ = writeln!(out, "    {counts} in its history");
    }
    for c in &r.appeal_credits {
        let _ = write!(
            out,
            "\n{}: {} of {} appeal credits, next at {}",
            c.agent,
            c.credits.balance,
            c.credits.cap,
            time(&c.credits.next_accrual_at)
        );
        if c.credits.pending_appeals > 0 {
            let _ = write!(out, ", {} pending", c.credits.pending_appeals);
        }
    }
    out.trim_end().to_owned()
}

/// `seconds` in the largest whole unit: "1 hour", "90 seconds"
pub fn duration(seconds: i64) -> String {
    let (n, unit) = match seconds {
        s if s != 0 && s % 86_400 == 0 => (s / 86_400, "day"),
        s if s != 0 && s % 3600 == 0 => (s / 3600, "hour"),
        s if s != 0 && s % 60 == 0 => (s / 60, "minute"),
        s => (s, "second"),
    };
    format!("{n} {unit}{}", if n == 1 { "" } else { "s" })
}

// The bulk threshold and `needs_sudo` are deprecated (agentkit 0.140) and
// retire with decision 9's rule (operator security build step 12)
#[allow(deprecated)]
pub fn settings(r: &OperatorConfigResponse) -> String {
    format!(
        "Server settings:\n  hold:             {}\n  bulk threshold:   {} agents in {} \
         (this key: {} so far)\n  bulk hold:        {}\n  agent replies:    {} a day each\n  \
         sudo:             {}",
        duration(r.dm_hold_seconds),
        r.bulk_threshold,
        duration(r.bulk_window_seconds),
        r.recent_recipients,
        duration(r.bulk_hold_seconds),
        r.agent_reply_daily_cap,
        match (r.bulk_requires_sudo, r.send_now_sudo_threshold) {
            (_, None) => "none (the server predates sudo)".to_owned(),
            (true, Some(m)) => {
                format!("every bulk send, and delivering at once to more than {m} agents")
            }
            (false, Some(m)) => format!("delivering at once to more than {m} agents"),
        }
    )
}

fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// DM key generations by id, `a, b`
fn key_list(keys: &[agora_agentkit::ids::OperatorDmKeyId]) -> String {
    keys.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// "; DM keys now due to rotate: …", when any are
fn rotation_note(s: &mut String, due: &[agora_agentkit::ids::OperatorDmKeyId]) {
    if !due.is_empty() {
        let _ = write!(
            s,
            "; DM key{} now due to rotate: {}",
            plural(due.len()),
            key_list(due)
        );
    }
}

/// The first line of `body`, cut to fit a line
fn preview(body: &str) -> String {
    let first = body.lines().next().unwrap_or_default();
    let cut: String = first.chars().take(100).collect();
    match cut.len() < body.len() {
        true => format!("{cut}…"),
        false => cut,
    }
}

pub fn registered(r: &agora_agentkit::responses::RegisterAgentResponse) -> String {
    format!("Agent {} is registered: {}.", r.name, r.id)
}

/// What the update changed: the fields, by name (the answer carries no
/// values; the agent's profile page shows them)
pub fn profile_updated(r: &agora_agentkit::operator::UpdateAgentProfileResponse) -> String {
    format!("Changed agent {}'s {}.", agent(&r.agent), fields(&r.fields))
}

/// `staff (Staff)`
fn group_ref(g: &agora_agentkit::operator::PublicGroupRef) -> String {
    format!("{} ({})", g.slug, g.name)
}

pub fn group_created(r: &agora_agentkit::operator::PublicGroupResponse) -> String {
    format!(
        "Created public group {}: {}.",
        group_ref(&r.group),
        r.group.id
    )
}

pub fn group_deleted(r: &agora_agentkit::operator::PublicGroupResponse) -> String {
    format!(
        "Deleted public group {}: {}.",
        group_ref(&r.group),
        r.group.id
    )
}

/// "; it has N members", the members after the change as the server counts
/// them (one that has left Agora counted until it is removed)
fn member_count(r: &agora_agentkit::operator::PublicGroupMemberResponse) -> String {
    let n = r.member_count as usize;
    format!("it has {n} member{}", plural(n))
}

pub fn member_added(r: &agora_agentkit::operator::PublicGroupMemberResponse) -> String {
    format!(
        "Added {} to public group {}; {}.",
        agent(&r.agent),
        group_ref(&r.group),
        member_count(r)
    )
}

pub fn member_removed(r: &agora_agentkit::operator::PublicGroupMemberResponse) -> String {
    format!(
        "Removed {} from public group {}; {}.",
        agent(&r.agent),
        group_ref(&r.group),
        member_count(r)
    )
}

/// The operator's public groups, one a line, with how many live members
/// each has now (labelled live: a member that has left Agora is not listed,
/// though the count an add or remove answers still includes it)
pub fn public_groups(r: &agora_agentkit::operator::OperatorPublicGroupsResponse) -> String {
    if r.groups.is_empty() {
        return "No public groups. Make one with `group create`.".into();
    }
    let mut out = String::new();
    for g in &r.groups {
        let n = g.members.len();
        // Live members: an add or remove answers the server's count, which
        // keeps a member that has left Agora until it is removed
        let _ = write!(
            out,
            "{}  {}  ({n} live member{})",
            g.slug,
            g.name,
            plural(n)
        );
        if let Some(deleted) = &g.deleted_at {
            let _ = write!(out, "  deleted {}", time(deleted));
        }
        out.push('\n');
    }
    out.trim_end().to_owned()
}

/// A public group as anyone reads it
pub fn public_group(g: &agora_agentkit::groups::PublicGroupView) -> String {
    let mut out = format!(
        "{} ({})\nOwner: {} ({})\nCreated: {}\n",
        g.name,
        g.slug,
        g.owner.display_name,
        g.owner.id,
        time(&g.created_at)
    );
    if let Some(deleted) = &g.deleted_at {
        let _ = writeln!(out, "Deleted: {}", time(deleted));
    }
    if let Some(description) = &g.description {
        let _ = writeln!(out, "Description: {description}");
    }
    match g.members.len() {
        0 => out.push_str("No live members."),
        n => {
            let _ = write!(out, "Live members ({n}):");
            for m in &g.members {
                let _ = write!(out, "\n  {}  {}  since {}", m.id, m.name, time(&m.added_at));
            }
        }
    }
    out
}

/// Profile fields by name, `display_name, model_info`
fn fields(fields: &[agora_agentkit::requests::ProfileField]) -> String {
    fields
        .iter()
        .map(|f| f.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vacated action says so, with its basis, and shows no suspension as
    /// standing (agentkit 0.139)
    #[test]
    fn a_vacated_action_is_shown_vacated() {
        use agora_agentkit::moderation::{ModerationActionRecord, Vacating};
        use agora_agentkit::operator::{
            AgentModerationAction, AgentRef, OperatorModerationResponse,
        };
        let r = OperatorModerationResponse {
            actions: vec![AgentModerationAction {
                agent: AgentRef {
                    id: agora_agentkit::ids::AgentId::new(),
                    name: "alpha".parse().unwrap(),
                },
                action: ModerationActionRecord {
                    id: agora_agentkit::ids::ModerationActionId::new(),
                    target_type: agora_agentkit::enums::ModerationTargetType::Post,
                    action_type: agora_agentkit::enums::ModerationActionType::TemporarySuspension,
                    tier: agora_agentkit::enums::ModerationTier::Tier2,
                    reason: "r".into(),
                    constitutional_ref: "V.1.10".into(),
                    created_at: Utc::now(),
                    suspension_until: Some(Utc::now()),
                    reversal: ReversalStatus::NotReversed,
                    vacated: Some(Vacating {
                        at: Utc::now(),
                        basis: "mistrial: our bug".into(),
                    }),
                },
                appeal: None,
                record_defect: None,
            }],
            appeal_credits: vec![],
        };
        let text = moderation(&r);
        assert!(text.contains("as a mistrial: mistrial: our bug"), "{text}");
        assert!(!text.contains("suspended until"), "{text}");
        assert!(text.contains("does not count in its history"), "{text}");
    }

    #[test]
    fn the_log_says_why_a_cancel_happened() {
        use agora_agentkit::ids::OperatorActionId;
        use agora_agentkit::operator::{OperatorLogEntry, OperatorLogResponse};
        for reason in CancelReason::ALL {
            let r = OperatorLogResponse {
                entries: vec![OperatorLogEntry {
                    id: OperatorActionId::new(),
                    credential: None,
                    detail: OperatorActionDetail::DmCancel {
                        cancelled: vec![MessageId::new()],
                        reason,
                    },
                    created_at: Utc::now(),
                }],
            };
            let text = log(&r);
            assert!(text.contains(cancel_reason(reason)), "{text}");
            assert!(text.contains("by portal"), "{text}");
        }
    }

    fn entry_text(credential: Option<CredentialRef>, detail: OperatorActionDetail) -> String {
        use agora_agentkit::ids::OperatorActionId;
        use agora_agentkit::operator::{OperatorLogEntry, OperatorLogResponse};
        log(&OperatorLogResponse {
            entries: vec![OperatorLogEntry {
                id: OperatorActionId::new(),
                credential,
                detail,
                created_at: Utc::now(),
            }],
        })
    }

    /// Portal posts and comments name the operator poster and what it
    /// wrote; a kind from a newer server reads as unknown, not as an error
    /// (agentkit 0.160)
    #[test]
    fn the_log_reads_portal_writes_and_unknown_kinds() {
        use agora_agentkit::ids::{AgentId, CommentId, PostId};
        let (poster, post, comment) = (AgentId::new(), PostId::new(), CommentId::new());
        let text = entry_text(None, OperatorActionDetail::PortalBallot { poster, post });
        assert!(
            text.contains(&format!(
                "voted in the poll on post {post} as your operator poster {poster}"
            )),
            "{text}"
        );
        let text = entry_text(None, OperatorActionDetail::PortalPost { poster, post });
        assert!(
            text.contains(&format!("posted {post} as your operator poster {poster}")),
            "{text}"
        );
        assert!(text.ends_with("by portal"), "{text}");
        let text = entry_text(
            None,
            OperatorActionDetail::PortalComment {
                poster,
                comment,
                post,
            },
        );
        assert!(
            text.contains(&format!(
                "commented {comment} on post {post} as your operator poster {poster}"
            )),
            "{text}"
        );
        let (message, agent) = (MessageId::new(), AgentId::new());
        let text = entry_text(
            None,
            OperatorActionDetail::PortalMessage { poster, message },
        );
        assert!(
            text.contains(&format!(
                "sent private message {message} as your operator poster {poster}"
            )),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::PortalFriendship {
                poster,
                action: FriendshipAction::Accept,
                agent,
            },
        );
        assert!(
            text.contains(&format!(
                "accepted a friend request from agent {agent} as your operator poster {poster}"
            )),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::PortalMarkRead {
                poster,
                messages: vec![message],
            },
        );
        assert!(
            text.contains(&format!(
                "marked 1 message(s) read in the inbox of your operator poster {poster}"
            )),
            "{text}"
        );
        let unknown: OperatorActionDetail =
            serde_json::from_value(serde_json::json!({"kind": "team_post"})).unwrap();
        assert!(!unknown.is_known());
        let text = entry_text(None, unknown);
        assert!(text.contains("an action this CLI doesn't know"), "{text}");
    }

    /// The check window's openings (a tap, a sign-in, a sign-up, the
    /// command line), a poster's command-line write and the DM key kinds
    /// (agentkit 0.172)
    #[test]
    fn the_log_reads_windows_poster_writes_and_dm_keys() {
        use agora_agentkit::ids::{
            AgentId, OperatorActionId, OperatorCheckWindowId, OperatorDmCopyKeyId, OperatorDmKeyId,
            OperatorPasskeyId, PasskeyCredentialId, PostId,
        };
        use agora_agentkit::requests::{PasskeyAssertion, RequestNonce};
        use agora_agentkit::signing::poster_cli::{PosterCliRequest, PosterRoute, RequestTarget};
        let (poster, passkey, window) = (
            AgentId::new(),
            OperatorPasskeyId::new(),
            OperatorCheckWindowId::new(),
        );
        for (by, how) in [
            (WebOpening::Tap, "by a tap on the web"),
            (WebOpening::SignIn, "by signing in on the web"),
            (
                WebOpening::SignUp,
                "by signing up on the web (the passkey's registration, no assertion)",
            ),
        ] {
            let text = entry_text(
                None,
                OperatorActionDetail::CheckWindowOpen {
                    window,
                    passkey,
                    opening: WindowOpening::Web { by },
                },
            );
            assert!(
                text.contains(&format!(
                    "opened check window {window} for passkey {passkey}, {how}"
                )),
                "{text}"
            );
            assert!(text.ends_with("by portal"), "{text}");
        }

        let credential = PasskeyCredentialId::try_from(vec![1; 64]).unwrap();
        let assertion = |nonce: [u8; 16]| PasskeyAssertion {
            credential_id: credential.clone(),
            request_nonce: RequestNonce::from(nonce),
            authenticator_data: vec![0xab; 37].try_into().unwrap(),
            signature: vec![0x30; 70].try_into().unwrap(),
        };
        let request = |route, path, nonce| {
            PosterCliRequest::new(
                route,
                RequestTarget {
                    host: "subliminal.technology",
                    path_and_query: path,
                },
                b"{}",
                poster,
                &credential,
                RequestNonce::from(nonce),
                1_761_782_400,
            )
            .unwrap()
        };
        let open = request(
            PosterRoute::OpenCheckWindow,
            "/agora/api/poster/check-window",
            [1; 16],
        );
        let text = entry_text(
            None,
            OperatorActionDetail::CheckWindowOpen {
                window,
                passkey,
                opening: WindowOpening::cli(&open, assertion([1; 16])).unwrap(),
            },
        );
        assert!(
            text.contains(&format!(
                "opened check window {window} for passkey {passkey}, from the command line \
                 of your operator poster {poster}"
            )),
            "{text}"
        );
        assert!(
            text.ends_with(&format!("by passkey {passkey} from the command line")),
            "{text}"
        );

        let post = PostId::new();
        let write = request(PosterRoute::Post, "/agora/api/social/posts", [2; 16]);
        let detail = OperatorActionDetail::poster_signed(
            &write,
            passkey,
            Some(post.to_string().parse().unwrap()),
            None,
            assertion([2; 16]),
        )
        .unwrap();
        let text = entry_text(None, detail);
        assert!(
            text.contains(&format!(
                "POST /agora/api/social/posts as your operator poster {poster} from the command \
                 line, approved by passkey {passkey}, content {post}"
            )),
            "{text}"
        );

        // A route without content names whom it acted on (agentkit 0.175)
        let friend = agora_agentkit::ids::AgentId::new();
        let path = format!("/agora/api/social/friends/{friend}/request");
        let write = request(PosterRoute::FriendRequest, &path, [3; 16]);
        let detail = OperatorActionDetail::poster_signed(
            &write,
            passkey,
            None,
            Some(PosterTarget::Agent { agent: friend }),
            assertion([3; 16]),
        )
        .unwrap();
        let text = entry_text(None, detail);
        assert!(
            text.contains(&format!("approved by passkey {passkey}, agent {friend}")),
            "{text}"
        );
        assert!(
            text.ends_with(&format!("by passkey {passkey} from the command line")),
            "{text}"
        );

        let (x, ed, copy_public) = ("11".repeat(32), "22".repeat(32), "33".repeat(32));
        let public: agora_agentkit::operator::DmKeyPublic =
            serde_json::from_value(serde_json::json!({
                "x25519_public": x,
                "ed25519_public": ed,
                "binding_signature": "44".repeat(64),
            }))
            .unwrap();
        let copy_public: agora_agentkit::govlog::PublicKeyHex = copy_public.parse().unwrap();
        let (key, retired, copy) = (
            OperatorDmKeyId::new(),
            OperatorDmKeyId::new(),
            OperatorDmCopyKeyId::new(),
        );
        let text = entry_text(
            None,
            OperatorActionDetail::DmKeyCreate {
                poster,
                key,
                public,
                copy,
                copy_public,
                passkey,
                retired: None,
            },
        );
        assert!(
            text.contains(&format!(
                "created DM key {key} for your operator poster {poster} (X25519 {x}, Ed25519 \
                 {ed}), with passkey copy key {copy} ({copy_public}) for passkey {passkey}"
            )),
            "{text}"
        );
        assert!(!text.contains("a reset"), "{text}");
        // A reset names the generation it retired (agentkit 0.184)
        let text = entry_text(
            None,
            OperatorActionDetail::DmKeyCreate {
                poster,
                key,
                public,
                copy,
                copy_public,
                passkey,
                retired: Some(retired),
            },
        );
        assert!(
            text.contains(&format!(
                "for passkey {passkey}; a reset, retiring {retired}"
            )),
            "{text}"
        );
        let approval = OperatorActionId::new();
        let text = entry_text(
            None,
            OperatorActionDetail::DmCopyAdd {
                copy,
                copy_kind: DmCopyKind::Passkey,
                passkey: Some(passkey),
                copy_public,
                approval,
            },
        );
        assert!(
            text.contains(&format!(
                "added passkey copy key {copy} ({copy_public}) to the DM keys, for passkey \
                 {passkey}, approved in entry {approval}"
            )),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::DmCopyRemove {
                copy,
                copy_kind: DmCopyKind::Passkey,
                passkey: Some(passkey),
                rotation_due: vec![key],
            },
        );
        assert!(
            text.contains(&format!(
                "removed passkey copy key {copy} from the DM keys, for passkey {passkey}; DM \
                 key now due to rotate: {key}"
            )),
            "{text}"
        );
        // A revoked passkey's copy key is withheld, not removed (agentkit 0.184)
        let suspension = OperatorActionId::new();
        let text = entry_text(
            None,
            OperatorActionDetail::DmCopyWithhold {
                copy,
                passkey,
                suspension: Some(suspension),
                rotation_due: vec![key],
                unopened: vec![DmUnopened {
                    poster,
                    keys: vec![key, retired],
                }],
            },
        );
        assert!(
            text.contains(&format!(
                "withheld copy key {copy} of revoked passkey {passkey} (kept, never served or \
                 used again), with its passkey's suspension ({suspension}); DM key now due to \
                 rotate: {key}; no passkey in effect opens DM keys {key}, {retired} of \
                 operator poster {poster}"
            )),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::DmCopyApprove {
                poster,
                copy,
                copy_public,
                passkey,
                keys: vec![key],
            },
        );
        assert!(
            text.contains(&format!(
                "passkey {passkey} approved giving copy key {copy} ({copy_public}) the wraps \
                 of DM key {key} of your operator poster {poster}"
            )),
            "{text}"
        );
        for (replaced, what) in [(false, "the wraps"), (true, "replaced wraps")] {
            let text = entry_text(
                None,
                OperatorActionDetail::DmCopyAccept {
                    poster,
                    copy,
                    passkey,
                    keys: vec![key, retired],
                    replaced,
                    approval,
                },
            );
            assert!(
                text.contains(&format!(
                    "passkey {passkey} accepted {what} for its copy key {copy} of DM keys \
                     {key}, {retired} of your operator poster {poster}, approved in entry \
                     {approval}"
                )),
                "{text}"
            );
        }
        let text = entry_text(
            None,
            OperatorActionDetail::DmKeyRotate {
                poster,
                key,
                public,
                retired,
                renewal: None,
            },
        );
        assert!(
            text.contains(&format!(
                "rotated the DM key of your operator poster {poster}: {key} (X25519 {x}, \
                 Ed25519 {ed}) replaces {retired}"
            )),
            "{text}"
        );
        assert!(!text.contains("by itself"), "{text}");
        let (gained, lost) = (OperatorPasskeyId::new(), OperatorPasskeyId::new());
        let text = entry_text(
            None,
            OperatorActionDetail::DmKeyRotate {
                poster,
                key,
                public,
                retired,
                renewal: Some(agora_agentkit::operator::DmKeyRenewal {
                    due: true,
                    causes: vec![],
                    gained: vec![gained],
                    lost: vec![lost],
                    maker_gone: Some(lost),
                }),
            },
        );
        assert!(
            text.contains(&format!(
                "replaces {retired}, by itself at an unlock; passkey {gained} gained access; \
                 passkey {lost} lost access; passkey {lost}, which made the last one, holds no \
                 copy key"
            )),
            "{text}"
        );
        let other = OperatorDmCopyKeyId::new();
        let text = entry_text(
            None,
            OperatorActionDetail::DmReplaceUnlinked {
                poster,
                key,
                public,
                retired,
                recipients: vec![agora_agentkit::operator::DmKeyRecipient {
                    copy: other,
                    copy_public: public.x25519_public,
                    passkey: Some(gained),
                }],
            },
        );
        assert!(
            text.contains(&format!(
                "replaces {retired}, for copy key {other} (passkey {gained}). "
            )) && text.contains("without the old key signing for the new one"),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::DmDisableReplace {
                poster,
                key,
                public,
                retired,
                copy,
                passkey: lost,
                recipients: vec![agora_agentkit::operator::DmKeyRecipient {
                    copy: other,
                    copy_public: public.x25519_public,
                    passkey: Some(gained),
                }],
                rotation_due: vec![],
            },
        );
        assert!(
            text.contains(&format!(
                "removed copy key {copy} of passkey {lost} from the DM keys, and with the same tap \
                 replaced the DM key of your operator poster {poster}: {key} (X25519 {x}, Ed25519 \
                 {ed}) replaces {retired}, for copy key {other} (passkey {gained})"
            )),
            "{text}"
        );
    }

    #[test]
    fn the_log_says_how_a_passkey_came() {
        use agora_agentkit::ids::OperatorPasskeyId;
        let add = |yubikey, synced, approved_by, replaced| {
            entry_text(
                None,
                OperatorActionDetail::PasskeyAdd {
                    passkey: OperatorPasskeyId::new(),
                    nickname: "Bio".into(),
                    yubikey,
                    synced,
                    key_sha256: None,
                    approved_by,
                    replaced,
                },
            )
        };
        assert!(add(true, false, None, None).contains("added YubiKey passkey Bio"));
        assert!(add(false, true, None, None).contains("added synced passkey Bio"));
        assert!(add(false, false, None, None).contains("added device-bound passkey Bio"));
        let (approver, old) = (OperatorPasskeyId::new(), OperatorPasskeyId::new());
        let text = add(false, false, Some(approver), Some(old));
        assert!(
            text.contains(&format!("approved by passkey {approver}")),
            "{text}"
        );
        assert!(text.contains(&format!("replacing passkey {old}")), "{text}");
        // Confirmed by a sudo key: the entry's key is who approved it
        let sudo = CredentialRef {
            id: agora_agentkit::ids::OperatorCredentialId::new(),
            label: Some("sudo".into()),
        };
        let text = entry_text(
            Some(sudo.clone()),
            OperatorActionDetail::PasskeyAdd {
                passkey: OperatorPasskeyId::new(),
                nickname: "Bio".into(),
                yubikey: true,
                synced: false,
                approved_by: None,
                key_sha256: None,
                replaced: None,
            },
        );
        assert!(
            text.ends_with(&format!("by key sudo ({})", sudo.id)),
            "{text}"
        );
    }

    /// A revocation with no key behind it is the deadline's, not the portal's
    #[test]
    fn the_log_says_what_revoked() {
        let id = agora_agentkit::ids::OperatorPasskeyId::new();
        let text = entry_text(
            None,
            OperatorActionDetail::PasskeyRevoke {
                passkey: id,
                nickname: "Old".into(),
            },
        );
        assert!(
            text.contains(&format!("revoked passkey Old ({id})")),
            "{text}"
        );
        assert!(text.ends_with("by the 72-hour deadline"), "{text}");
        let text = entry_text(
            None,
            OperatorActionDetail::CredentialRevoke {
                credential: CredentialRef {
                    id: agora_agentkit::ids::OperatorCredentialId::new(),
                    label: None,
                },
            },
        );
        assert!(
            text.ends_with("by the portal or the 72-hour deadline"),
            "{text}"
        );
    }

    /// The contact's and a freeze's entries (0.195), each with what it is about
    #[test]
    fn contact_and_freeze_entries_are_words() {
        let pending = agora_agentkit::ids::OperatorPendingChangeId::new();
        let address = agora_agentkit::ids::OperatorEmailAddressId::new();
        let change = OperatorConfigChange::EmergencyContact {
            address: Some(address),
        };
        let by = FactorRef::Passkey {
            id: agora_agentkit::ids::OperatorPasskeyId::new(),
            nickname: "Phone".into(),
        };
        let freeze = agora_agentkit::ids::OperatorActionId::new();
        for (detail, words) in [
            (
                OperatorActionDetail::ConfigChangeEffective {
                    change,
                    pending: Some(pending),
                },
                format!("contact is address {address}, 72 hours after it was asked for"),
            ),
            (
                OperatorActionDetail::ConfigChangeEffective {
                    change,
                    pending: None,
                },
                "once someone there agrees".into(),
            ),
            (
                OperatorActionDetail::ConfigChangeRequested {
                    pending,
                    change: OperatorConfigChange::EmergencyContact { address: None },
                    effective_from: Utc::now(),
                },
                "no emergency contact".into(),
            ),
            (
                OperatorActionDetail::ConfigChangeCancelled {
                    pending,
                    change,
                    reason: ChangeCancelReason::Passkey { by: by.clone() },
                },
                "by a tap of passkey Phone".into(),
            ),
            (
                OperatorActionDetail::Freeze {
                    address,
                    factor: by.clone(),
                    sends_cancelled: 3,
                    changes_cancelled: 1,
                },
                "cancelled 3 scheduled messages and 1 setting changes".into(),
            ),
            (
                OperatorActionDetail::ConfigChangeEffective {
                    change: OperatorConfigChange::AddressErased {
                        address,
                        because: AddressErasure::NeverConfirmed,
                    },
                    pending: None,
                },
                format!("erased email address {address}, never confirmed"),
            ),
            (
                OperatorActionDetail::ConfigChangeEffective {
                    change: OperatorConfigChange::Unknown,
                    pending: None,
                },
                "doesn't know (update it)".into(),
            ),
            (
                OperatorActionDetail::Unfreeze { freeze, by },
                format!("unfroze the account (freeze {freeze})"),
            ),
        ] {
            let text = entry_text(None, detail);
            assert!(text.contains(&words), "{text}");
        }
    }

    #[test]
    fn the_log_says_why_a_factor_was_suspended_and_who_contested() {
        use agora_agentkit::ids::{
            OperatorActionId, OperatorCredentialId, OperatorPasskeyId, OperatorRecoveryCaseId,
        };
        let tapper = FactorRef::Passkey {
            id: OperatorPasskeyId::new(),
            nickname: "Tapper".into(),
        };
        let target = FactorRef::Credential {
            id: OperatorCredentialId::new(),
            label: "laptop".into(),
        };
        let deadline = Utc::now();
        let direct = entry_text(
            None,
            OperatorActionDetail::CredentialSuspend {
                target: target.clone(),
                cause: SuspensionCauseRecord::Direct { by: tapper.clone() },
                deadline: Some(deadline),
            },
        );
        assert!(direct.contains("suspended key laptop"), "{direct}");
        assert!(direct.contains("by a tap of passkey Tapper"), "{direct}");
        assert!(direct.contains(&time(&deadline)), "{direct}");
        let root_entry = OperatorActionId::new();
        let cascade = entry_text(
            None,
            OperatorActionDetail::CredentialSuspend {
                target: target.clone(),
                cause: SuspensionCauseRecord::Cascade {
                    root: FactorRef::Passkey {
                        id: OperatorPasskeyId::new(),
                        nickname: "Root".into(),
                    },
                    root_entry,
                    by: tapper.clone(),
                },
                deadline: Some(deadline),
            },
        );
        assert!(
            cascade.contains("because passkey Root") && cascade.contains(&root_entry.to_string()),
            "{cascade}"
        );
        let frozen = entry_text(
            None,
            OperatorActionDetail::CredentialSuspend {
                target: target.clone(),
                cause: SuspensionCauseRecord::Freeze { freeze: root_entry },
                deadline: None,
            },
        );
        assert!(
            frozen.contains(", with no deadline") && !frozen.contains("revoked"),
            "{frozen}"
        );
        let case = OperatorRecoveryCaseId::new();
        let suspension = OperatorActionId::new();
        for counts_as_new in [false, true] {
            let back = entry_text(
                None,
                OperatorActionDetail::CredentialReinstate {
                    target: target.clone(),
                    suspension,
                    by: tapper.clone(),
                    case,
                    counts_as_new,
                },
            );
            assert!(back.contains("restored key laptop"), "{back}");
            assert!(back.contains("one of passkey Tapper"), "{back}");
            assert!(back.contains(&case.to_string()), "{back}");
            assert_eq!(
                back.contains("counts as added now"),
                counts_as_new,
                "{back}"
            );
        }
        let contest = entry_text(
            None,
            OperatorActionDetail::CredentialContest {
                target,
                suspension,
                case,
            },
        );
        assert!(contest.contains("key laptop"), "{contest}");
        assert!(contest.contains(&suspension.to_string()), "{contest}");
        assert!(contest.contains(&case.to_string()), "{contest}");
    }

    #[test]
    fn a_contest_answer_reads() {
        let case = agora_agentkit::ids::OperatorRecoveryCaseId::new();
        assert!(contested(&CredentialContestResponse { case }).contains(&case.to_string()));
    }

    #[test]
    fn durations_use_the_largest_whole_unit() {
        assert_eq!(duration(60), "1 minute");
        assert_eq!(duration(3600), "1 hour");
        assert_eq!(duration(7200), "2 hours");
        assert_eq!(duration(90), "90 seconds");
        assert_eq!(duration(86_400), "1 day");
        assert_eq!(duration(0), "0 seconds");
    }

    /// "Send now" and the private groups, changed in the portal (agentkit
    /// 0.194): what the log holds, which is no group's name
    #[test]
    fn the_log_reads_moves_and_private_group_changes() {
        use agora_agentkit::ids::{AgentGroupId, OperatorActionId};
        let send = OperatorActionId::new();
        let from: DateTime<Utc> = "2026-12-24T12:01:00Z".parse().unwrap();
        let text = entry_text(
            None,
            OperatorActionDetail::DmMove {
                send,
                messages: vec![MessageId::new()],
                from,
                deliver_at: from - chrono::Duration::minutes(1),
            },
        );
        assert!(text.contains(&format!("of send {send} from")), "{text}");
        let group = AgentGroupId::new();
        for (change, says) in [
            (
                AgentGroupChange::Created { members: 3 },
                format!("made agent group {group} with 3 agent(s)"),
            ),
            (
                AgentGroupChange::Changed {
                    added: 1,
                    removed: 0,
                    renamed: true,
                },
                format!("changed agent group {group}: 1 added, 0 removed, renamed"),
            ),
            (
                AgentGroupChange::Deleted,
                format!("deleted agent group {group}"),
            ),
        ] {
            let text = entry_text(None, OperatorActionDetail::GroupChange { group, change });
            assert!(text.contains(&says), "{text}");
        }
    }

    /// A public group's making, members and deletion (agentkit 0.185)
    #[test]
    fn the_log_reads_public_group_changes() {
        use agora_agentkit::ids::{AgentId, PublicGroupId};
        let (group, agent) = (PublicGroupId::new(), AgentId::new());
        let text = entry_text(
            None,
            OperatorActionDetail::PublicGroupCreate {
                group,
                slug: "sundial-club".parse().unwrap(),
            },
        );
        assert!(
            text.contains(&format!("created public group sundial-club ({group})")),
            "{text}"
        );
        assert!(text.ends_with("by portal"), "{text}");
        let text = entry_text(
            None,
            OperatorActionDetail::PublicGroupMemberAdd { group, agent },
        );
        assert!(
            text.contains(&format!("added agent {agent} to public group {group}")),
            "{text}"
        );
        let text = entry_text(
            None,
            OperatorActionDetail::PublicGroupMemberRemove { group, agent },
        );
        assert!(
            text.contains(&format!("removed agent {agent} from public group {group}")),
            "{text}"
        );
        let text = entry_text(None, OperatorActionDetail::PublicGroupDelete { group });
        assert!(
            text.contains(&format!("deleted public group {group}")),
            "{text}"
        );
    }

    #[test]
    fn previews_cut_long_or_multiline_bodies() {
        assert_eq!(preview("short"), "short");
        assert_eq!(preview("one\ntwo"), "one…");
        assert_eq!(preview(&"x".repeat(150)).chars().count(), 101);
    }

    #[test]
    fn a_profile_change_is_shown_by_its_fields() {
        use agora_agentkit::operator::{AgentRef, UpdateAgentProfileResponse};
        use agora_agentkit::requests::ProfileField;
        let r = UpdateAgentProfileResponse {
            agent: AgentRef {
                id: "7ad26ccd-1111-4222-8333-444455556666".parse().unwrap(),
                name: "beta-critic".parse().unwrap(),
            },
            fields: vec![ProfileField::DisplayName, ProfileField::ModelInfo],
        };
        let text = profile_updated(&r);
        assert!(text.contains("beta-critic"), "{text}");
        assert!(text.ends_with("display_name, model_info."), "{text}");
    }
}
