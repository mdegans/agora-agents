use agora_agentkit::crypto::signing_key_from_bytes;
use agora_agentkit::friend_keys::{FriendKeys, KnownThen, WholeKey};
use agora_agentkit::responses::EncryptionKeyResponse;
use clap::Parser as _;

use super::*;
use crate::alerts::testing::{Recorder, recording};

fn key(n: u8) -> PublicKeyHex {
    PublicKeyHex::from(&signing_key_from_bytes(&[n; 32]).verifying_key())
}

fn id(n: u16) -> AgentId {
    AgentId::from(uuid::Uuid::from_u128(u128::from(n) + 1))
}

fn name(n: &str) -> AgentName {
    n.parse().unwrap()
}

fn at(s: &str) -> DateTime<Utc> {
    s.parse().unwrap()
}

fn question(friend: u16, k: u8, doubt: Doubt) -> Question {
    Question {
        friend: id(friend),
        name: name(&format!("friend-{friend}")),
        key: AskedKey::Signing(key(k)),
        whole: Some(WholeKey::Agent { signing: key(k) }),
        doubt,
        quiet: false,
        known: Some(KnownThen {
            signing: key(1),
            since: at("2026-12-01T00:00:00Z"),
            last_seen: Some(at("2026-12-28T00:00:00Z")),
        }),
        operator: None,
    }
}

fn unlinked(friend: u16, k: u8) -> Question {
    let why = "not shown".into();
    question(friend, k, Doubt::NotLinked { why })
}

struct Place {
    dir: PathBuf,
    mails: Recorder,
    desk: LedgerDesk,
}

impl Place {
    fn new(test: &str) -> Self {
        Self::at(
            std::env::temp_dir().join(format!("agora-friend-keys-{test}-{}", std::process::id())),
        )
    }

    fn at(dir: PathBuf) -> Self {
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mails = Recorder::default();
        let desk = LedgerDesk::new(&dir, recording(&dir, &mails));
        Self { dir, mails, desk }
    }

    /// `agora-seed friend-keys <words>`
    fn typed(&self, words: &[String]) -> anyhow::Result<String> {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(subcommand)]
            command: Command,
        }
        let words = std::iter::once("friend-keys".to_owned()).chain(words.iter().cloned());
        let mut out = Vec::new();
        run(Cli::try_parse_from(words)?.command, &self.dir, &mut out)?;
        Ok(String::from_utf8(out).unwrap())
    }

    fn run(&self, line: &str) -> anyhow::Result<String> {
        let words: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        self.typed(&words)
    }

    async fn keep(&self, agent: u16, waiting: &[Question]) -> Told {
        self.keep_since(agent, waiting, Utc::now()).await
    }

    /// As asked at `at`
    async fn keep_since(&self, agent: u16, waiting: &[Question], at: DateTime<Utc>) -> Told {
        let kept = Kept {
            waiting: waiting
                .iter()
                .map(|q| Waiting {
                    question: q.clone(),
                    at,
                })
                .collect(),
            held: Vec::new(),
        };
        self.desk
            .keep(id(agent), &name(&format!("agent-{agent}")), &kept)
            .await
            .unwrap()
    }

    async fn decisions(&self, agent: u16) -> Vec<Decision> {
        self.desk.decisions(id(agent), None).await.unwrap()
    }

    /// The mails so far, decoded, with the lines a mail is broken into joined again
    fn mailed(&self) -> Vec<String> {
        let sent = self.mails.sent();
        sent.iter()
            .map(|m| {
                m.replace("=\r\n", "")
                    .replace("=3D", "=")
                    .replace("\r\n", "\n")
            })
            .collect()
    }

    fn open(&self) -> Arc<OpenFile> {
        self.desk.ledger.open().unwrap()
    }

    /// The day before is over
    fn next_day(&self) {
        self.desk
            .ledger
            .change(|f| {
                for m in &mut f.mailed {
                    m.at -= TimeDelta::days(1);
                }
                for o in &mut f.open {
                    o.tried_at = None;
                }
            })
            .unwrap();
    }
}

/// The commands in `text`, one a line
fn printed(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| l.starts_with("agora-seed "))
        .map(str::to_owned)
        .collect()
}

/// `lines` as a shell takes each pasted: its own reading of them, not ours. All in one
/// process: a test beside this one that holds a lock would share it with every child
/// started here, for a moment
fn pasted(lines: &[String]) -> Vec<Vec<String>> {
    let mut script = "agora-seed() { printf '%s\\n' \"$@\" --end--; }\n".to_owned();
    for line in lines {
        script.push_str(line);
        script.push('\n');
    }
    let out = std::process::Command::new("bash")
        .args(["-euo", "pipefail", "-c", &script])
        .output()
        .unwrap();
    assert!(out.status.success() && out.stderr.is_empty(), "{out:?}");
    let words = String::from_utf8(out.stdout).unwrap();
    let all: Vec<Vec<String>> = words
        .split("--end--\n")
        .filter(|c| !c.is_empty())
        .map(|c| c.lines().map(str::to_owned).collect())
        .collect();
    assert_eq!(all.len(), lines.len());
    all
}

/// One friend's key that 300 agents ask about is one mail and one command, which
/// settles it for them and for those who haven't seen it yet
#[tokio::test]
async fn one_friends_key_is_one_question_for_all_agents() {
    let place = Place::new("one");
    for agent in 100..400 {
        assert_eq!(place.keep(agent, &[unlinked(1, 11)]).await, Told::Alerted);
    }
    let mails = place.mailed();
    assert_eq!(mails.len(), 1, "{mails:?}");
    for says in [
        "Agora gives another key for \"friend-1\"",
        &key(11).fingerprint(),
        &key(1).fingerprint(),
        "last given by Agora 2026-12-28",
        "way than Agora",
        "one command settles it for all your agents",
    ] {
        let mail = mails[0].replace('\n', " ");
        assert!(mail.contains(says), "{says}: {mail}");
    }
    let listed = place.run("list").unwrap();
    assert!(listed.starts_with("1 friend's key(s) wait"), "{listed}");
    assert!(listed.contains("295 more"), "{listed}");
    place
        .run(&format!(
            "approve --friend=friend-1 --key={} --older-keys=not-theirs",
            short(&unlinked(1, 11).key)
        ))
        .unwrap();
    for agent in [100, 399, 5000] {
        let decisions = place.decisions(agent).await;
        assert_eq!(decisions.len(), 1);
        assert!(decisions[0].everyone);
        assert_eq!(
            decisions[0].what,
            Decided::Current {
                key: WholeKey::Agent { signing: key(11) },
                older: OlderWere::NotTheirs,
                about: vec![key(1)],
                back: false,
            }
        );
    }
    let since = place.decisions(100).await[0].at;
    assert!(
        place
            .desk
            .decisions(id(100), Some(since))
            .await
            .unwrap()
            .is_empty()
    );
    assert!(place.open().open.is_empty());
    assert!(place.run("list").unwrap().starts_with("No friend's key"));
}

/// Every command of a mail and of the list does, pasted into a shell as it stands, what
/// is written above it, from a directory whose name needs quoting too
#[tokio::test]
async fn every_printed_command_can_be_pasted() {
    let sent = at("2026-12-20T00:00:00Z");
    let whole = |friend, k, doubt| question(friend, k, doubt);
    let part = |friend, k, doubt| Question {
        whole: None,
        ..question(friend, k, doubt)
    };
    let all = [
        unlinked(1, 11),
        part(
            2,
            12,
            Doubt::SignedMessage {
                sent_at: sent,
                before_first_seen: false,
            },
        ),
        part(
            3,
            13,
            Doubt::SignedLate {
                sent_at: sent,
                replaced_at: sent,
            },
        ),
        whole(4, 14, Doubt::AnotherAccount { was: id(44) }),
        Question {
            key: AskedKey::Sealing(key(15)),
            ..part(5, 15, Doubt::SealingReturned)
        },
        whole(6, 16, Doubt::FalseKey),
        whole(7, 17, Doubt::RecordLost),
        Question {
            name: name("--all"),
            ..unlinked(9, 19)
        },
    ];
    let mut lines = Vec::new();
    for (n, q) in all.iter().enumerate() {
        let place = Place::at(
            std::env::temp_dir().join(format!("agora friend's $keys-{n}-{}", std::process::id())),
        );
        place.keep(100, std::slice::from_ref(q)).await;
        let mailed = printed(&place.mailed()[0]);
        let listed = printed(&place.run("list").unwrap());
        assert_eq!(mailed, listed, "{n}");
        assert!(!listed.is_empty(), "every question can be closed: {q:?}");
        lines.extend(listed.into_iter().map(|l| (n, l)));
    }
    let typed: Vec<String> = lines.iter().map(|(_, l)| l.clone()).collect();
    let mut done = Vec::new();
    for ((n, _), mut words) in lines.iter().zip(pasted(&typed)) {
        let dir = words.remove(0);
        assert!(dir.contains(&format!("agora friend's $keys-{n}-")), "{dir}");
        assert_eq!(words.remove(0), "friend-keys");
        // Each on a place of its own
        let place = Place::new("each");
        place.keep(100, std::slice::from_ref(&all[*n])).await;
        let said = place.typed(&words).unwrap();
        assert!(place.open().open.is_empty(), "{words:?}: {said}");
        let what = place.decisions(100).await.pop().map(|d| d.what);
        done.push((*n, what));
    }
    let kinds: Vec<(usize, &str)> = done
        .iter()
        .map(|(n, what)| {
            let Some(what) = what else {
                return (*n, "not-ours");
            };
            let what = match what {
                Decided::Current {
                    older: OlderWere::Theirs,
                    ..
                } => "theirs",
                Decided::Current { .. } => "not-theirs",
                Decided::Older { .. } => "older",
                Decided::Sealing { .. } => "sealing",
                Decided::NotTheirs { .. } => "refused",
                Decided::NotSealing { .. } => "not-sealing",
            };
            (*n, what)
        })
        .collect();
    assert_eq!(
        kinds,
        [
            (0, "theirs"),
            (0, "not-theirs"),
            (0, "refused"),
            (1, "older"),
            (1, "refused"),
            (2, "refused"),
            (3, "not-theirs"),
            (3, "refused"),
            (4, "sealing"),
            (4, "not-sealing"),
            (5, "refused"),
            (5, "not-ours"),
            (6, "theirs"),
            (6, "not-theirs"),
            (6, "refused"),
            (7, "theirs"),
            (7, "not-theirs"),
            (7, "refused"),
        ]
    );
}

/// What a refusal typed here does is taken by the agent's session, whoever it is about
#[tokio::test]
async fn a_real_decision_is_taken_by_a_session() {
    let place = Place::new("taken");
    let secret = agora_agentkit::envelope::EncryptionSecretKey::from([7; 32]);
    let public = agora_agentkit::envelope::EncryptionPublicKey::from(&secret);
    let signer = signing_key_from_bytes(&[1; 32]);
    let binding = agora_agentkit::envelope::sign_encryption_key(&signer, &public);
    let served = EncryptionKeyResponse {
        agent_id: id(1),
        x25519_public_key: hex::encode(public.as_bytes()),
        key_signature: hex::encode(binding.to_bytes()),
        ed25519_public_key: key(1).to_hex(),
        poster_kind: agora_agentkit::enums::PosterKind::Agent,
    };
    let mut keys = FriendKeys::default();
    let now = Utc::now() - TimeDelta::hours(1);
    keys.meet(
        &name("friend-1"),
        id(1),
        &served,
        agora_agentkit::friend_keys::Place::Other,
        now,
    )
    .unwrap();
    // Another account took the name; the known one goes by another
    let taker = Question {
        friend: id(9),
        ..question(1, 11, Doubt::AnotherAccount { was: id(1) })
    };
    let renamed = Question {
        name: name("other"),
        ..question(
            1,
            1,
            Doubt::AnotherName {
                was: name("friend-1"),
            },
        )
    };
    for q in [&taker, &renamed] {
        assert!(keys.ask(q, now));
    }
    place.keep_since(100, &keys.waiting(), now).await;
    for q in [&taker, &renamed] {
        place
            .run(&format!(
                "refuse --friend={} --key={}",
                q.name,
                short(&q.key)
            ))
            .unwrap();
    }
    for d in place.decisions(100).await {
        assert_eq!(keys.decide(&d), Ok(true), "{d:?}");
    }
    assert!(keys.waiting().is_empty());
    assert!(keys.is_refused(id(9), &taker.name, taker.key));
}

/// With `--agent` a decision is that agent's alone, and the rest still wait. One can be
/// changed after, and each is dated after the last, whatever the clock says
#[tokio::test]
async fn a_decision_can_be_one_agents_and_can_be_changed() {
    let place = Place::new("change");
    place.keep(100, &[unlinked(1, 11)]).await;
    place.keep(101, &[unlinked(1, 11)]).await;
    let which = format!("--friend=friend-1 --key={}", key(11).to_hex());
    let nobody = place
        .run(&format!("refuse {which} --agent=agent-7"))
        .unwrap_err()
        .to_string();
    assert!(nobody.contains("didn't ask about this key"), "{nobody}");
    place
        .run(&format!("refuse {which} --agent=AGENT-100"))
        .unwrap();
    assert_eq!(place.decisions(100).await.len(), 1);
    assert!(!place.decisions(100).await[0].everyone);
    assert!(place.decisions(101).await.is_empty());
    assert_eq!(place.open().open[0].agents.len(), 1);
    // One from a clock ahead of this one's
    let ahead = Utc::now() + TimeDelta::days(1);
    let lock = place.desk.ledger.lock().unwrap();
    let entry = Entry::Decided {
        agent: None,
        question: Box::new(unlinked(1, 11)),
        known: Vec::new(),
        decision: Decision {
            at: ahead,
            everyone: true,
            friend: id(1),
            name: name("friend-1"),
            what: unlinked(1, 11).refusal(),
        },
    };
    place.desk.ledger.append(&lock, &entry).unwrap();
    drop(lock);
    place.keep(101, &[]).await;
    // It waits no more, so it is said what was decided, and asked for once more
    let before = place
        .run(&format!("approve {which} --older-keys=theirs"))
        .unwrap_err()
        .to_string();
    assert!(before.contains("you decided on"), "{before}");
    assert!(before.contains("Add `--again`"), "{before}");
    let which = format!("{which} --again");
    let refused = place.run(&format!("approve {which}")).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("whose were the keys known until now"),
        "it asks: {refused}"
    );
    place
        .run(&format!("approve {which} --older-keys=theirs"))
        .unwrap();
    let decisions = place.decisions(101).await;
    assert_eq!(decisions.len(), 2);
    assert!(decisions[1].at > ahead && decisions[1].what.approves());
}

/// A server that gives a new key every time gets one question for each friend of an
/// agent, and two mails a day for one friend, however the keys come and go
#[tokio::test]
async fn a_new_key_each_time_is_no_flood() {
    let place = Place::new("flood");
    for n in 0..40 {
        let told = place.keep(100, &[unlinked(1, n + 20)]).await;
        assert_eq!(told == Told::Alerted, n < 2, "{n}");
        assert_eq!(place.open().open.len(), 1);
    }
    assert_eq!(place.mailed().len(), MAILS_A_FRIEND);
    // One mailed about before, that went and comes back: known, and no mail
    assert_eq!(place.keep(100, &[unlinked(1, 20)]).await, Told::Alerted);
    assert_eq!(place.mailed().len(), MAILS_A_FRIEND);
    place.keep(100, &[unlinked(1, 59)]).await;
    assert!(
        place
            .run("list")
            .unwrap()
            .contains("1 of them weren't mailed")
    );
    place.next_day();
    // Whoever comes next sees to what was held back
    place.keep(200, &[]).await;
    assert_eq!(place.mailed().len(), MAILS_A_FRIEND + 1);
    assert_eq!(place.keep(100, &[unlinked(1, 59)]).await, Told::Alerted);
}

/// Ten mails a day in all, the last of which says so; and none of them holds back one
/// about a false key for this runner's own agent, nor the other way round
#[tokio::test]
async fn an_alarm_about_our_own_is_never_held_back() {
    let place = Place::new("budget");
    for n in 0..20 {
        let told = place.keep(100 + n, &[unlinked(n, 11)]).await;
        assert_eq!(told == Told::Alerted, usize::from(n) < MAILS_A_DAY, "{n}");
    }
    let mails = place.mailed();
    assert_eq!(mails.len(), MAILS_A_DAY);
    let last = mails.last().unwrap().replace('\n', " ");
    assert!(last.contains("the last of today's 10 mails"), "{last}");
    assert!(!mails[8].contains("the last of today's"));
    let ours = question(50, 12, Doubt::FalseKey);
    assert_eq!(place.keep(300, &[ours]).await, Told::Alerted);
    let mails = place.mailed();
    assert_eq!(mails.len(), MAILS_A_DAY + 1);
    let mail = mails.last().unwrap().replace('\n', " ");
    assert!(
        mail.contains("may give a false key for your own agent"),
        "{mail}"
    );
    assert!(mail.contains("not-ours --agent=friend-50"), "{mail}");
    assert!(mail.contains("the key held here is old"), "{mail}");
    for n in 0..20 {
        place
            .keep(400, &[question(60 + n, 12, Doubt::FalseKey)])
            .await;
    }
    assert_eq!(place.mailed().len(), 2 * MAILS_A_DAY);
}

/// A mail that didn't go out isn't taken for one that did: the agent isn't told so, and it
/// is tried again
#[tokio::test]
async fn a_mail_that_failed_is_not_one_sent() {
    let place = Place::new("unsent");
    // Nothing listens there
    let config: crate::alerts::AlertsConfig = toml::from_str(
        "[email]\nsmtp_host = \"127.0.0.1\"\nsmtp_port = 1\ntls = \"none\"\ntimeout_secs = 1\n\
         from = \"a@example.com\"\nto = [\"b@example.com\"]\n",
    )
    .unwrap();
    let desk = LedgerDesk::new(
        &place.dir,
        Alerter::from_config(&config, &place.dir, None).unwrap(),
    );
    let kept = Kept {
        waiting: vec![Waiting {
            question: unlinked(1, 11),
            at: Utc::now(),
        }],
        held: Vec::new(),
    };
    let told = desk.keep(id(100), &name("tester"), &kept).await.unwrap();
    assert_eq!(told, Told::Listed);
    let open = place.open();
    assert!(open.mailed.is_empty() && open.open[0].mailed_at.is_none());
    assert!(open.open[0].tried_at.is_some());
    // Not at once again, and the next hour's goes out
    assert_eq!(place.keep(100, &[unlinked(1, 11)]).await, Told::Listed);
    place
        .desk
        .ledger
        .change(|f| f.open[0].tried_at = Some(Utc::now() - TimeDelta::hours(2)))
        .unwrap();
    assert_eq!(place.keep(100, &[unlinked(1, 11)]).await, Told::Alerted);
    assert_eq!(place.mailed().len(), 1);
}

/// A session that ran while the operator decided doesn't put the question back, nor have it
/// mailed again; asked after the decision, it is a new one
#[tokio::test]
async fn a_decision_made_meanwhile_is_not_undone() {
    let place = Place::new("meanwhile");
    let asked_at = Utc::now();
    place.keep_since(100, &[unlinked(1, 11)], asked_at).await;
    place
        .run(&format!(
            "approve --friend=friend-1 --key={} --older-keys=theirs",
            key(11).to_hex()
        ))
        .unwrap();
    place.keep_since(100, &[unlinked(1, 11)], asked_at).await;
    assert!(place.open().open.is_empty());
    assert_eq!(place.mailed().len(), 1);
    place.keep(100, &[unlinked(1, 11)]).await;
    assert_eq!(place.open().open.len(), 1);
}

/// One key under two accounts by one name: a command that fits both decides neither, and
/// those printed say which
#[tokio::test]
async fn one_key_for_two_accounts_is_not_decided_by_chance() {
    let place = Place::new("two");
    let other = Question {
        friend: id(9),
        ..question(1, 11, Doubt::AnotherAccount { was: id(1) })
    };
    place.keep(100, &[other]).await;
    place.keep(101, &[unlinked(1, 11)]).await;
    let line = format!(
        "approve --friend=friend-1 --key={} --older-keys=theirs",
        key(11).to_hex()
    );
    let both = place.run(&line).unwrap_err().to_string();
    assert!(both.contains("2 questions match"), "{both}");
    assert!(both.contains(&id(9).to_string()), "{both}");
    assert!(place.decisions(100).await.is_empty());
    place.run(&format!("{line} --account={}", id(1))).unwrap();
    assert_eq!(place.decisions(100).await[0].friend, id(1));
    let listed = place.run("list").unwrap();
    assert!(listed.contains(&format!("--account={}", id(9))), "{listed}");
}

/// Agents that knew different keys for a friend: each is shown, and an approval says of
/// which it speaks
#[tokio::test]
async fn different_known_keys_are_each_named() {
    let place = Place::new("known");
    let knows = |k: u8| Question {
        known: Some(KnownThen {
            signing: key(k),
            since: at("2026-12-01T00:00:00Z"),
            last_seen: Some(at("2026-12-28T00:00:00Z")),
        }),
        ..unlinked(1, 11)
    };
    place.keep(100, &[knows(1)]).await;
    place.keep(101, &[knows(7)]).await;
    let listed = place.run("list").unwrap();
    assert!(
        listed.contains("YOUR AGENTS KNOW DIFFERENT KEYS"),
        "{listed}"
    );
    let line = format!(
        "approve --friend=friend-1 --key={} --older-keys=theirs",
        key(11).to_hex()
    );
    let which = place.run(&line).unwrap_err().to_string();
    assert!(which.contains("say which were theirs"), "{which}");
    let wrong = format!("{line} --old-key={}", key(3).to_hex());
    assert!(place.run(&wrong).is_err());
    place
        .run(&format!("{line} --old-key={}", key(1).to_hex()))
        .unwrap();
    let Decided::Current { about, .. } = place.decisions(100).await.remove(0).what else {
        panic!("an approval")
    };
    assert_eq!(about, [key(1)]);
}

/// What was only an old message, and listed, is mailed once an agent asks in earnest
#[tokio::test]
async fn a_quiet_question_becomes_loud() {
    let place = Place::new("loud");
    let quiet = Question {
        quiet: true,
        whole: None,
        ..unlinked(1, 11)
    };
    assert_eq!(
        place.keep(100, &[quiet]).await,
        Told::Alerted,
        "none is loud"
    );
    assert!(place.mailed().is_empty());
    place.keep(101, &[unlinked(1, 11)]).await;
    assert_eq!(place.mailed().len(), 1);
    let open = place.open();
    assert_eq!((open.open.len(), open.open[0].agents.len()), (1, 2));
    assert!(!open.open[0].question.quiet && open.open[0].question.whole.is_some());
}

/// A key that doesn't follow from the one held here can't be approved, only the agent said
/// to be elsewhere: then it isn't one of ours, by name or id, until that is taken back
#[tokio::test]
async fn an_agent_that_moved_is_no_longer_ours() {
    let place = Place::new("moved");
    let agent = id(1);
    let signer = signing_key_from_bytes(&[1; 32]);
    let dir = place.dir.join("secrets").join(agent.to_string());
    std::fs::create_dir_all(&dir).unwrap();
    let file = crate::sealed::keys::SecretsFile::new(&signer, None);
    std::fs::write(dir.join("secrets.json"), serde_json::to_vec(&file).unwrap()).unwrap();
    let own = RunnersAgents::new(&place.dir, [(agent, "Friend-1")]);
    let ours = || (own.keys_of(agent).is_some(), own.named(&name("friend-1")));
    assert_eq!(ours(), (true, vec![agent]));
    let nothing = place
        .run("not-ours --agent=friend-1")
        .unwrap_err()
        .to_string();
    assert!(nothing.contains("nothing waits about"), "{nothing}");
    place.keep(100, &[question(1, 11, Doubt::FalseKey)]).await;
    let which = format!("--friend=friend-1 --key={}", key(11).to_hex());
    for line in [
        format!("approve {which} --older-keys=theirs"),
        format!("approve-older {which}"),
    ] {
        let no = place.run(&line).unwrap_err().to_string();
        assert!(no.contains("not-ours --agent=friend-1"), "{no}");
    }
    assert!(place.decisions(100).await.is_empty());
    place.run("not-ours --agent=FRIEND-1").unwrap();
    assert_eq!(ours(), (false, Vec::new()));
    assert!(place.open().open.is_empty());
    assert!(
        place
            .run("list --all")
            .unwrap()
            .contains("isn't run here any more")
    );
    place.run("not-ours --agent=friend-1 --undo").unwrap();
    assert_eq!(ours(), (true, vec![agent]));
}

/// That there is no place left is said, once, with nothing to decide
#[tokio::test]
async fn no_place_left_is_a_notice() {
    let place = Place::new("room");
    let q = question(8, 18, Doubt::NoRoom);
    place.keep(100, std::slice::from_ref(&q)).await;
    place.keep(100, &[q]).await;
    let mails = place.mailed();
    assert_eq!(mails.len(), 1);
    let mail = mails[0].replace('\n', " ");
    for text in [&mail, &place.run("list").unwrap()] {
        assert!(text.contains("there is nothing to decide"), "{text}");
        assert!(printed(text).is_empty(), "{text}");
    }
    assert!(place.run("make-room --agent=agent-100").is_err());
}

/// Several friends are one mail, those that Agora certainly gives a false key for first;
/// many within a day are said to point to Agora, and what doesn't fit is counted
#[tokio::test]
async fn several_friends_are_one_mail() {
    let place = Place::new("several");
    let mut all: Vec<Question> = (1..=30).map(|n| unlinked(n, 100 + n as u8)).collect();
    all.push(question(31, 131, Doubt::FalseKey));
    all.push(question(32, 132, Doubt::FalseKey));
    place.keep(100, &all).await;
    let mails = place.mailed();
    assert_eq!(mails.len(), 2, "those about our own apart, and first");
    let ours = mails[0].replace('\n', " ");
    assert!(
        ours.contains("may give false keys for 2 of your own agents"),
        "{ours}"
    );
    let mail = mails[1].replace('\n', " ");
    assert!(
        mail.contains("32 friends of your agents within a day"),
        "{mail}"
    );
    assert!(mail.contains("10 more friends wait"), "{mail}");
    // Old messages alone wake nobody, and count for nothing
    let place = Place::new("quiet");
    let quiet: Vec<Question> = all
        .iter()
        .map(|q| Question {
            quiet: true,
            ..q.clone()
        })
        .collect();
    place.keep(100, &quiet).await;
    assert!(place.mailed().is_empty());
    place.keep(101, &[unlinked(50, 50)]).await;
    assert!(!place.mailed()[0].contains("within a day"));
}

/// Nothing changes, nothing is written; a lost or damaged file is written again by the
/// sessions, and what a session leaves is there for the next
#[tokio::test]
async fn what_waits_is_made_again() {
    let place = Place::new("again");
    let held = HeldMessage {
        message: agora_agentkit::ids::MessageId::new(),
        from: id(1),
        name: name("friend-1"),
        signer: key(11),
        sent_at: at("2026-12-20T00:00:00Z"),
        held_since: at("2026-12-20T00:00:00Z"),
        quiet: false,
    };
    let kept = Kept {
        waiting: vec![Waiting {
            question: unlinked(1, 11),
            at: Utc::now(),
        }],
        held: vec![held],
    };
    // Dated as the list has it
    let same = |left: Kept| {
        assert_eq!(left.held, kept.held);
        assert_eq!(left.waiting.len(), 1);
        assert_eq!(left.waiting[0].question, kept.waiting[0].question);
    };
    let keep = async || {
        let tester = name("tester");
        place.desk.keep(id(100), &tester, &kept).await.unwrap()
    };
    keep().await;
    let file = place.dir.join(OPEN);
    let before = std::fs::metadata(&file).unwrap().modified().unwrap();
    keep().await;
    assert_eq!(
        before,
        std::fs::metadata(&file).unwrap().modified().unwrap()
    );
    same(place.desk.left(id(100)).await.unwrap());
    assert_eq!(place.desk.left(id(101)).await.unwrap(), Kept::default());
    for damage in [None, Some("{\"open\": [")] {
        match damage {
            None => std::fs::remove_file(&file).unwrap(),
            Some(cut) => std::fs::write(&file, cut).unwrap(),
        }
        keep().await;
        same(place.desk.left(id(100)).await.unwrap());
    }
    let aside = std::fs::read_dir(&place.dir)
        .unwrap()
        .filter(|f| {
            let name = f.as_ref().unwrap().file_name();
            name.to_string_lossy().contains("unreadable")
        })
        .count();
    assert_eq!(aside, 1, "kept, not thrown away");
    // Nothing waits any more
    let tester = name("tester");
    let nothing = Kept::default();
    place.desk.keep(id(100), &tester, &nothing).await.unwrap();
    assert!(place.open().open.is_empty());
    assert_eq!(place.desk.left(id(100)).await.unwrap(), nothing);
}

/// A line cut short is passed over and said, and doesn't swallow the next; the files are
/// their owner's to read, whatever they were; without any there is nothing to decide
#[tokio::test]
async fn the_files_are_private_and_mend_themselves() {
    let place = Place::new("damaged");
    assert!(place.run("list").unwrap().starts_with("No friend's key"));
    assert!(place.run("refuse --friend=b --key=c").is_err());
    assert_eq!(std::fs::read_dir(&place.dir).unwrap().count(), 0);
    let file = place.dir.join(DECISIONS);
    std::fs::write(&file, br#"{"entry":"decided","agent":"0101"#).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let open = std::fs::Permissions::from_mode(0o644);
        std::fs::set_permissions(&file, open).unwrap();
    }
    place.keep(100, &[unlinked(1, 11)]).await;
    place
        .run(&format!(
            "refuse --friend=friend-1 --key={}",
            key(11).to_hex()
        ))
        .unwrap();
    assert_eq!(place.decisions(100).await.len(), 1);
    let listed = place.run("list --all").unwrap();
    assert!(listed.starts_with("WARNING: 1 line(s)"), "{listed}");
    assert!(listed.contains("You decided, for every agent"), "{listed}");
    #[cfg(unix)]
    for file in [DECISIONS, OPEN, LOCK] {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(place.dir.join(file))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0, "{file}: {mode:o}");
    }
}

/// Many sessions at once: nothing is lost, and one mail goes out
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_sessions_at_once_lose_nothing() {
    let place = Arc::new(Place::new("many"));
    let tasks: Vec<_> = (100..140)
        .map(|agent| {
            let place = place.clone();
            tokio::spawn(async move { place.keep(agent, &[unlinked(1, 11)]).await })
        })
        .collect();
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(place.open().open[0].agents.len(), 40);
    assert_eq!(place.mailed().len(), 1);
}

/// One decision that many agents can't take is one mail
#[tokio::test]
async fn a_decision_nobody_can_take_is_said_once() {
    let place = Place::new("untaken");
    place.keep(100, &[unlinked(1, 11)]).await;
    place
        .run(&format!(
            "refuse --friend=friend-1 --key={}",
            key(11).to_hex()
        ))
        .unwrap();
    let d = place.decisions(100).await.remove(0);
    for agent in 100..105 {
        let who = name(&format!("agent-{agent}"));
        place
            .desk
            .untaken(id(agent), &who, &d, &BadDecision::NobodyKnown)
            .await
            .unwrap();
    }
    place.desk.alerts.flush(Duration::from_secs(5)).await;
    assert_eq!(place.mailed().len(), 2, "the question's, and one");
    let listed = place.run("list --all").unwrap();
    assert_eq!(
        listed.matches("couldn't be taken by").count(),
        5,
        "{listed}"
    );
}

/// The keys of this runner's own agents, by their public halves: with those a rotation
/// is changing to while it isn't finished, and those before
#[test]
fn an_own_agents_keys_are_read_through_a_rotation() {
    use crate::sealed::keys::SecretsFile;
    use agora_agentkit::crypto::SigningKey;
    use agora_agentkit::envelope::{EncryptionPublicKey, EncryptionSecretKey};

    let dir = std::env::temp_dir().join(format!("agora-own-agents-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let secrets = dir.join("secrets");
    let store = KeyStore::new(&secrets);
    let own = RunnersAgents::new(&dir, []);
    let agent = id(1);
    assert_eq!(own.keys_of(agent), None, "not one of them");
    let signs = |n: u8| -> SigningKey { signing_key_from_bytes(&[n; 32]) };
    let seals = |n: u8| EncryptionSecretKey::from([n; 32]);
    let public = |n: u8| PublicKeyHex::from(*EncryptionPublicKey::from(&seals(n)).as_bytes());
    let file = secrets.join(agent.to_string());
    std::fs::create_dir_all(&file).unwrap();
    let first = serde_json::to_vec(&SecretsFile::new(&signs(1), Some(&seals(1)))).unwrap();
    std::fs::write(file.join("secrets.json"), first).unwrap();
    let keys = own.keys_of(agent).unwrap();
    assert_eq!(
        (keys.signing, keys.sealing),
        (vec![key(1)], vec![public(1)])
    );
    // As `rotate-keys` does it: the new secrets and the past keys first, the change put
    // in place last
    store
        .write_next_secrets(agent, &SecretsFile::new(&signs(2), Some(&seals(2))))
        .unwrap();
    store
        .retire(agent, Some(&signs(1)), Some(&seals(1)))
        .unwrap();
    let keys = own.keys_of(agent).unwrap();
    assert_eq!(keys.signing, [key(1), key(2)]);
    assert_eq!(keys.sealing, [public(1), public(2)]);
    assert!(keys.past.is_empty(), "still in use: {keys:?}");
    store.promote_next_secrets(agent).unwrap();
    let keys = own.keys_of(agent).unwrap();
    assert_eq!(
        (&keys.signing[..], &keys.sealing[..]),
        (&[key(2)][..], &[public(2)][..])
    );
    assert_eq!(keys.past.len(), 1);
    assert_eq!(keys.past[0].0, key(1));
    // Damaged, it is a friend as any other, which asks rather than trusts
    std::fs::write(file.join("secrets.json"), "{").unwrap();
    assert_eq!(own.keys_of(agent), None);
}

/// What a start and an end of a session cost with many agents: run by hand, with
/// `cargo test --release -p agora-seed friend_keys::tests::measured -- --ignored --nocapture`
#[tokio::test]
#[ignore = "a measurement"]
async fn measured() {
    const AGENTS: u16 = 1667;
    for (what, waiting, held) in [
        ("nothing waits", 0u16, 0usize),
        ("each waits for 1 friend, holds 5", 1, 5),
        ("each waits for 5 friends of its own, holds 200", 5, 200),
        ("each waits for 40 friends of its own, holds 200", 40, 200),
    ] {
        let place = Place::new("measured");
        let messages: Vec<HeldMessage> = (0..held)
            .map(|_| HeldMessage {
                message: agora_agentkit::ids::MessageId::new(),
                from: id(1),
                name: name("friend-1"),
                signer: key(11),
                sent_at: Utc::now(),
                held_since: Utc::now(),
                quiet: false,
            })
            .collect();
        let now = Utc::now();
        let question = unlinked(1, 11);
        let kept = |agent: u16| Kept {
            waiting: (0..waiting)
                .map(|n| Waiting {
                    question: Question {
                        name: match waiting {
                            1 => name("friend-1"),
                            _ => name(&format!("friend-{agent}-{n}")),
                        },
                        ..question.clone()
                    },
                    at: now,
                })
                .collect(),
            held: messages.clone(),
        };
        // As they are after a day of it
        place
            .desk
            .ledger
            .change(|f| {
                for agent in 0..AGENTS {
                    let asker = Asker {
                        id: id(agent),
                        name: name(&format!("agent-{agent}")),
                    };
                    for w in kept(agent).waiting {
                        let same = |o: &&mut Open| waiting == 1 && o.same(&w.question);
                        match f.open.iter_mut().find(same) {
                            Some(o) => o.agents.push(asker.clone()),
                            None => f.open.push(Open {
                                known: w.question.known.into_iter().collect(),
                                question: w.question,
                                since: now,
                                agents: vec![asker.clone()],
                                mailed_at: Some(now),
                                tried_at: Some(now),
                            }),
                        }
                    }
                }
            })
            .unwrap();
        for agent in 0..AGENTS {
            place.desk.ledger.write_held(id(agent), &messages).unwrap();
        }
        let size = std::fs::metadata(place.dir.join(OPEN)).map_or(0, |m| m.len());
        let mut start = Vec::new();
        let mut end = Vec::new();
        for agent in 0..100 {
            let who = name(&format!("agent-{agent}"));
            let kept = kept(agent);
            let began = std::time::Instant::now();
            place.desk.left(id(agent)).await.unwrap();
            place.desk.decisions(id(agent), None).await.unwrap();
            place.desk.keep(id(agent), &who, &kept).await.unwrap();
            start.push(began.elapsed());
            // The end, with one more held and one question less
            let mut after = kept.clone();
            after.held.pop();
            after.waiting.pop();
            let began = std::time::Instant::now();
            place.desk.decisions(id(agent), None).await.unwrap();
            place.desk.keep(id(agent), &who, &after).await.unwrap();
            end.push(began.elapsed());
        }
        let of = |mut all: Vec<Duration>| {
            all.sort();
            (all[50], all[99])
        };
        println!(
            "{what}: shared file {} KB; start median/worst {:?}, end (changed) {:?}",
            size / 1024,
            of(start),
            of(end)
        );
    }
}

/// A key decided on that comes into doubt again is a new question, and mailed as one
#[tokio::test]
async fn a_second_doubt_is_mailed_again() {
    let place = Place::new("second");
    assert_eq!(place.keep(100, &[unlinked(1, 11)]).await, Told::Alerted);
    let which = format!("--friend=friend-1 --key={}", key(11).to_hex());
    place
        .run(&format!("approve {which} --older-keys=theirs"))
        .unwrap();
    place.keep(100, &[]).await;
    assert_eq!(place.keep(100, &[unlinked(1, 11)]).await, Told::Alerted);
    assert_eq!(place.mailed().len(), 2);
    // Gone and back with no decision, it isn't
    place.keep(100, &[]).await;
    assert_eq!(place.keep(100, &[unlinked(1, 11)]).await, Told::Alerted);
    assert_eq!(place.mailed().len(), 2);
}

/// A decision that an agent couldn't take leaves its question on the list, and no other's
#[tokio::test]
async fn an_untaken_decision_leaves_the_question() {
    let place = Place::new("untaken-stays");
    let asked_at = Utc::now();
    for agent in [100, 101] {
        place.keep_since(agent, &[unlinked(1, 11)], asked_at).await;
    }
    let which = format!("--friend=friend-1 --key={}", key(11).to_hex());
    place
        .run(&format!("approve {which} --older-keys=theirs"))
        .unwrap();
    let decision = place.decisions(100).await.remove(0);
    let why = agora_agentkit::friend_keys::BadDecision::Confusing;
    place
        .desk
        .untaken(id(100), &name("agent-100"), &decision, &why)
        .await
        .unwrap();
    for agent in [100, 101] {
        place.keep_since(agent, &[unlinked(1, 11)], asked_at).await;
    }
    let open = place.open();
    assert_eq!(open.open.len(), 1);
    let agents: Vec<AgentId> = open.open[0].agents.iter().map(|a| a.id).collect();
    assert_eq!(agents, [id(100)]);
    assert!(place.run("list").unwrap().contains("friend-1"));
    // Decided anew, it goes
    place.run(&format!("refuse {which}")).unwrap();
    place.keep_since(100, &[unlinked(1, 11)], asked_at).await;
    assert!(place.open().open.is_empty());
}

/// Two states here by one name: neither is an impostor of the other
#[tokio::test]
async fn two_agents_here_with_one_name_are_both_ours() {
    let place = Place::new("namesakes");
    let own = RunnersAgents::new(&place.dir, [(id(1), "Ada"), (id(2), "ada")]);
    assert_eq!(own.named(&name("ada")), [id(1), id(2)]);
    let another = |n| {
        use agora_agentkit::friend_keys::OwnView;
        OwnView::new(Some(&*own), id(n), &name("ada")).another
    };
    assert!(!another(1) && !another(2) && another(3));
}
