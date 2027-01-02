//! The logs of prompts after an erase: whose they are, that only what was
//! typed goes, and that the agent is told.

use super::*;
use crate::sealed::memory::prompt_logs::{Dirs, Fate, Logs};
use crate::sealed::memory::tests::seventh::told_line;

/// What a log of a made-up session holds: `tag` makes each another one.
fn prompt(tag: &str, text: &str) -> String {
    json!({ "messages": [{ "role": "user", "content": format!("{tag}: met {text}") }] }).to_string()
}

fn sha(content: &str) -> String {
    erase::sha256(content.as_bytes()).to_hex()
}

/// Where the runner puts `content`, which is written there.
fn write_log(prompts: &std::path::Path, content: &str) -> PathBuf {
    let sha = sha(content);
    let path = prompts.join(&sha[..2]).join(format!("{sha}.json"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, content).unwrap();
    path
}

/// The line of a run log that says whose `content` is.
fn names(content: &str, whose: AgentId) -> String {
    let fields =
        json!({ "message": "prompt logged", "agent_id": whose, "prompt_sha256": sha(content) });
    format!("{}\n", json!({ "fields": fields }))
}

fn write_run(path: PathBuf, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn another() -> AgentId {
    AgentId::from(uuid::Uuid::from_u128(77))
}

/// The directories of a runner with the fleet's data directory and no flag.
fn dirs_of(fleet: &Fleet) -> Dirs {
    let dirs = Dirs::new(&fleet.root, None, None);
    std::fs::create_dir_all(&dirs.prompts).unwrap();
    dirs
}

/// The tags of [`logs`], and whether each has the name.
const TAGS: [(&str, bool); 6] = [
    ("own1", true),
    ("own2", true),
    ("own3", false),
    ("other", true),
    ("lost1", true),
    ("lost2", false),
];

fn tagged(tag: &str) -> String {
    let name = TAGS.iter().any(|(t, name)| *t == tag && *name);
    prompt(tag, if name { NAME } else { "nobody" })
}

/// Logs of made-up sessions: three of the agent's (two with the name), another
/// agent's with the name, and two no run log names, one with it.
fn logs(fleet: &mut Fleet) -> Dirs {
    let dirs = dirs_of(fleet);
    let mut run = String::from("not json\n");
    for (tag, _) in TAGS {
        write_log(&dirs.prompts, &tagged(tag));
        match &tag[..3] {
            "own" => run.push_str(&names(&tagged(tag), fleet.id)),
            "oth" => run.push_str(&names(&tagged(tag), another())),
            _ => {}
        }
    }
    write_run(dirs.runs[0].join("seed-log.1.jsonl"), &run);
    fleet.logs = Some(dirs.clone());
    dirs
}

fn there(dirs: &Dirs) -> Vec<&'static str> {
    let at = |tag| {
        let sha = sha(&tagged(tag));
        dirs.prompts.join(&sha[..2]).join(format!("{sha}.json"))
    };
    TAGS.iter()
        .map(|(tag, _)| *tag)
        .filter(|tag| at(tag).exists())
        .collect()
}

fn told_logs(fleet: &Fleet) -> Vec<Logs> {
    let told = told::load(&fleet.dir).unwrap();
    told.iter()
        .filter_map(|t| match t.what {
            told::What::Logs { logs } => Some(logs),
            _ => None,
        })
        .collect()
}

fn fate(deleted: usize, kept: usize, failed: usize) -> Fate {
    Fate {
        deleted,
        kept,
        failed,
        unsure: 0,
    }
}

fn shown(fleet: &Fleet) -> String {
    fleet.hand.shown.lock().unwrap().clone()
}

/// The agent's only log, with the name, at this path by the run log.
fn one(fleet: &mut Fleet, path: impl Fn(&str) -> Option<PathBuf>) -> (Dirs, PathBuf) {
    let dirs = dirs_of(fleet);
    let content = prompt("one", NAME);
    let file = write_log(&dirs.prompts, &content);
    let sha = sha(&content);
    let fields = json!({ "agent_id": fleet.id, "prompt_sha256": sha, "path": path(&sha) });
    let line = json!({ "fields": fields }).to_string();
    write_run(dirs.runs[0].join("seed-log.1.jsonl"), &line);
    fleet.logs = Some(dirs.clone());
    (dirs, file)
}

#[tokio::test]
async fn its_own_go_where_that_is_typed() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    let report = fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(there(&dirs), ["own3", "other", "lost1", "lost2"]);
    let [told] = told_logs(&fleet)[..] else {
        panic!()
    };
    assert_eq!((told.its, told.nobodys), (fate(2, 0, 0), fate(0, 1, 0)));
    let text = told_line(&fleet);
    assert!(text.contains("2 logs of sessions of yours had them: they were deleted."));
    assert!(
        text.contains("nothing there says whose: it was kept."),
        "{text}"
    );
    let shown = shown(&fleet);
    let other = sha(&tagged("other"));
    assert!(!shown.contains(&other), "another agent's is named: {shown}");
    assert!(shown.contains(&sha(&tagged("lost1"))) && shown.contains("ANOTHER'S"));
    assert!(!holds(shown.as_bytes()));
}

/// Kept, they are said, and the erase is done all the same. Those nobody is
/// named for go only by their own phrase. And each can be asked for again.
#[tokio::test]
async fn kept_logs_are_asked_about_again() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    let report = fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(there(&dirs).len(), 6);
    assert_eq!(told_logs(&fleet)[0].its, fate(0, 2, 0));
    fleet.hand.deletes = vec!["1 unknown prompt logs"];
    assert!(fleet.erase(&["2", "3"], KEY).await.unwrap().done);
    assert_eq!(there(&dirs), ["own1", "own2", "own3", "other", "lost2"]);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert_eq!(there(&dirs), ["own3", "other", "lost2"]);
    let told = told_logs(&fleet);
    assert_eq!(told.len(), 3, "one notice for each look");
    assert_eq!(told[2].its, fate(2, 0, 0));
}

/// An erase that isn't finished asks nothing of the logs.
#[tokio::test]
async fn an_unfinished_erase_leaves_them() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    *fleet.agora.takes.lock().unwrap() = Some(1);
    let report = fleet.erase(&["2", "3"], KEY).await;
    assert!(report.is_err() || !report.unwrap().closed);
    assert_eq!(there(&dirs).len(), 6);
    assert!(!shown(&fleet).contains("Looking into the logs"));
    // Taken by Agora, and something is left all the same: that is said
    let mut fleet = Fleet::new(true).await;
    logs(&mut fleet);
    *fleet.agora.keeps.lock().unwrap() = true;
    let report = fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!report.closed);
    let said = shown(&fleet);
    assert!(
        said.contains("The logs of prompts weren't looked into") && said.contains("`--version`"),
        "{said}"
    );
}

/// Stopped at a question: what was deleted before is told, and the same
/// command asks again for the rest.
#[tokio::test]
async fn cut_at_a_question_it_is_told_and_asked_again() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    fleet.hand.stops = Some("1 unknown prompt logs");
    let e = format!("{:#}", fleet.erase(&["2", "3"], KEY).await.unwrap_err());
    assert!(e.contains("run this again"), "{e}");
    assert_eq!(there(&dirs), ["own3", "other", "lost1", "lost2"]);
    let told = told_logs(&fleet);
    assert_eq!(told[0].its, fate(2, 0, 0));
    assert_eq!(told[0].nobodys, fate(0, 1, 0));
    fleet.hand.stops = None;
    fleet.hand.deletes = vec!["1 unknown prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert_eq!(there(&dirs), ["own3", "other", "lost2"]);
    // Killed between the notice and the deletion
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    crash::at("logs:told");
    fleet.erase(&["2", "3"], KEY).await.unwrap_err();
    assert_eq!(there(&dirs).len(), 6);
    let unsure = Fate {
        unsure: 2,
        ..Fate::default()
    };
    assert_eq!(told_logs(&fleet)[0].its, unsure);
    // And after it, when nothing says any more that they went
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    crash::at("logs:deleted");
    fleet.erase(&["2", "3"], KEY).await.unwrap_err();
    assert_eq!(there(&dirs).len(), 4);
    let text = told_line(&fleet);
    assert!(
        text.contains("they were to be deleted, and whether that was finished isn't known"),
        "{text}"
    );
}

/// One file is one, by whatever path it is reached.
#[tokio::test]
async fn one_file_by_two_paths_is_counted_once() {
    let mut fleet = Fleet::new(true).await;
    let link = fleet.root.join("link");
    let (dirs, file) = one(&mut fleet, |sha| {
        Some(link.join(format!("prompts/{}/{sha}.json", &sha[..2])))
    });
    std::os::unix::fs::symlink(&dirs.runs[0], &link).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!file.exists());
    assert_eq!(told_logs(&fleet)[0].its, fate(1, 0, 0));
}

/// What a run log names is deleted only if it is what its name says.
#[tokio::test]
async fn another_file_under_a_logs_name_stays() {
    let mut fleet = Fleet::new(true).await;
    let elsewhere = fleet.root.join("elsewhere");
    let (_, file) = one(&mut fleet, |sha| {
        Some(elsewhere.join(format!("{sha}.json")))
    });
    let other = elsewhere.join(file.file_name().unwrap());
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::write(&other, json!({ "mine": NAME }).to_string()).unwrap();
    std::fs::remove_file(&file).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(other.exists());
    let shown = shown(&fleet);
    assert!(shown.contains("isn't what its name says"), "{shown}");
}

/// Whatever couldn't be looked into is said, to the operator and the agent.
#[tokio::test]
async fn what_it_could_not_look_into_is_said() {
    use std::os::unix::fs::PermissionsExt as _;
    // Cut, with the words broken over a line
    let mut fleet = Fleet::new(true).await;
    let (_, file) = one(&mut fleet, |_| None);
    std::fs::write(&file, r#"{"content":"met Erika\nMustermann tod"#).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!file.exists());
    let said = shown(&fleet);
    assert!(
        said.contains("(its content isn't what its name says: cut"),
        "{said}"
    );
    // Cut, without them
    let mut fleet = Fleet::new(true).await;
    let (dirs, file) = one(&mut fleet, |_| None);
    std::fs::write(&file, r#"{"content":"met Eri"#).unwrap();
    std::os::unix::fs::symlink(&file, dirs.prompts.join("dd01.json")).unwrap();
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    let said = shown(&fleet);
    assert!(
        said.contains("it isn't whole") && said.contains("a link"),
        "{said}"
    );
    assert_eq!(told_logs(&fleet)[0].unread, 1);
    // The wrong directories
    let mut fleet = Fleet::new(true).await;
    fleet.logs = Some(Dirs {
        runs: vec![fleet.root.join("no-runs")],
        prompts: fleet.root.join("no-prompts"),
    });
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    let said = shown(&fleet);
    for dir in ["no-runs", "no-prompts"] {
        let at = format!("NOT LOOKED INTO: {}", fleet.root.join(dir).display());
        assert!(said.contains(&at), "{said}");
    }
    assert!(told_logs(&fleet)[0].partly);
    let text = told_line(&fleet);
    assert!(
        text.contains("Not everything that is kept there could be looked into"),
        "{text}"
    );
    // It can't be deleted
    let mut fleet = Fleet::new(true).await;
    let (_, file) = one(&mut fleet, |_| None);
    let dir = file.parent().unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(file.exists());
    assert_eq!(told_logs(&fleet)[0].its, fate(0, 0, 1));
    let text = told_line(&fleet);
    assert!(
        text.contains("yours had them: it couldn't be deleted."),
        "{text}"
    );
}

/// The daily runner's run logs are in a directory of their own, and its logs of
/// prompts with everybody's. Another `--log-dir` doesn't hide them.
#[tokio::test]
async fn run_logs_below_and_beside_say_whose_they_are() {
    for elsewhere in [false, true] {
        let mut fleet = Fleet::new(true).await;
        let (own, other) = (prompt("own", NAME), prompt("other", NAME));
        let logs = fleet.root.join("logs");
        let run = names(&own, fleet.id) + &names(&other, another());
        write_run(logs.join("daily/seed-log.1.jsonl"), &run);
        let given = elsewhere.then(|| fleet.root.join("given"));
        if let Some(given) = &given {
            std::fs::create_dir_all(given).unwrap();
        }
        let dirs = Dirs::new(&fleet.root, given, None);
        let (own, other) = (
            write_log(&dirs.prompts, &own),
            write_log(&dirs.prompts, &other),
        );
        fleet.logs = Some(dirs);
        fleet.hand.deletes = vec!["2 unknown prompt logs", "1 of its prompt logs"];
        fleet.erase(&["2", "3"], KEY).await.unwrap();
        assert!(!own.exists() && other.exists(), "{elsewhere}");
        assert!(!told_logs(&fleet)[0].partly);
    }
    // No directory that was never there is missed, unless it is the only one
    let root = TestDir::new("log-dirs");
    let given = || Some(root.join("given"));
    assert_eq!(Dirs::new(&root, given(), None).runs, [root.join("given")]);
    assert_eq!(Dirs::new(&root, None, None).runs, [root.join("logs")]);
}

/// The directory may be one the operator keeps other files in.
#[tokio::test]
async fn only_what_is_named_as_a_log_is_one() {
    let mut fleet = Fleet::new(true).await;
    let dirs = dirs_of(&fleet);
    let content = prompt("notes", NAME);
    let sha = sha(&content);
    let others = [
        "interview-notes.json".to_string(),
        "aa/aa01.json".to_string(),
        format!("{sha}.json"),
        format!("zz/{sha}.json"),
        format!("{}/deep/{sha}.json", &sha[..2]),
    ];
    for other in &others {
        write_run(dirs.prompts.join(other), &content);
    }
    fleet.logs = Some(dirs.clone());
    fleet.hand.deletes = vec!["5 unknown prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    for other in &others {
        assert!(dirs.prompts.join(other).exists(), "{other}");
    }
    let said = shown(&fleet);
    assert!(said.contains("5 other file(s)"), "{said}");
    assert_eq!(told_logs(&fleet)[0].nobodys, fate(0, 0, 0));
}

/// Two agents' sessions that are the same are one file: it stays, whatever is
/// typed.
#[tokio::test]
async fn a_log_of_two_agents_stays() {
    let mut fleet = Fleet::new(true).await;
    let dirs = dirs_of(&fleet);
    let (own, both) = (prompt("own", NAME), prompt("both", NAME));
    let run = names(&own, fleet.id) + &names(&both, fleet.id) + &names(&both, another());
    write_run(dirs.runs[0].join("seed-log.1.jsonl"), &run);
    let (own, both) = (
        write_log(&dirs.prompts, &own),
        write_log(&dirs.prompts, &both),
    );
    fleet.logs = Some(dirs);
    fleet.hand.deletes = vec!["1 of its prompt logs", "2 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!own.exists() && both.exists());
    assert!(shown(&fleet).contains("AND ANOTHER'S"));
    let told = told_logs(&fleet)[0];
    assert_eq!((told.its, told.shared), (fate(1, 0, 0), 1));
    assert!(told_line(&fleet).contains("another agent's as well: it was kept"));
}

/// Where the run logs don't say it all, what nobody is named for stays.
#[tokio::test]
async fn unknown_logs_stay_while_the_run_logs_are_not_all_read() {
    use std::os::unix::fs::PermissionsExt as _;
    for torn in [false, true] {
        let mut fleet = Fleet::new(true).await;
        let dirs = logs(&mut fleet);
        let runs = dirs.runs[0].join("daily/seed-log.2.jsonl");
        let line = names(&tagged("lost1"), another());
        // Cut in the middle of the name, which comes last
        let cut = line.find(&sha(&tagged("lost1"))).unwrap() + 20;
        write_run(runs.clone(), if torn { &line[..cut] } else { &line });
        if !torn {
            std::fs::set_permissions(&runs, std::fs::Permissions::from_mode(0o000)).unwrap();
        }
        fleet.hand.deletes = vec!["2 of its prompt logs", "1 unknown prompt logs"];
        fleet.erase(&["2", "3"], KEY).await.unwrap();
        assert_eq!(there(&dirs), ["own3", "other", "lost1", "lost2"], "{torn}");
        let told = told_logs(&fleet)[0];
        assert_eq!((told.nobodys, told.partly), (fate(0, 1, 0), !torn));
        assert!(shown(&fleet).contains("this command deletes none of them"));
    }
}

/// A line cut before it names a log, or hardly has: it may have been any.
#[tokio::test]
async fn a_line_cut_before_the_name_keeps_the_unknown() {
    let line = |of: &str| names(&tagged(of), another());
    let full = line("lost1");
    let name = full.find(&sha(&tagged("lost1"))).unwrap();
    let key = full.find("prompt_sha256").unwrap();
    for cut in [name + 7, name, key + 6, 3] {
        let mut fleet = Fleet::new(true).await;
        let dirs = logs(&mut fleet);
        write_run(dirs.runs[0].join("seed-log.2.jsonl"), &full[..cut]);
        fleet.hand.deletes = vec!["1 unknown prompt logs"];
        fleet.erase(&["2", "3"], KEY).await.unwrap();
        assert!(there(&dirs).contains(&"lost1"), "{cut}");
        let said = shown(&fleet);
        assert!(said.contains("a line of it is cut"), "{cut}: {said}");
        assert!(told_logs(&fleet)[0].partly, "{cut}");
    }
}

/// A session that ends while it is looked: its log isn't taken for nobody's.
#[tokio::test]
async fn a_log_written_meanwhile_is_not_nobodys() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    let (reached, at) = std::sync::mpsc::channel();
    let (go_on, release) = std::sync::mpsc::channel();
    crash::pause_at("logs:listed", reached, release);
    let late = prompt("late", NAME);
    let writes = {
        let (dirs, late) = (dirs.clone(), late.clone());
        std::thread::spawn(move || {
            at.recv().unwrap();
            let path = write_log(&dirs.prompts, &late);
            write_run(
                dirs.runs[0].join("seed-log.9.jsonl"),
                &names(&late, another()),
            );
            go_on.send(()).unwrap();
            path
        })
    };
    fleet.hand.deletes = vec!["2 unknown prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(writes.join().unwrap().exists());
    assert!(!shown(&fleet).contains(&sha(&late)));
    assert_eq!(told_logs(&fleet)[0].nobodys, fate(0, 1, 0));
}

/// Nothing says that the erased text and the words looked for are the same.
#[tokio::test]
async fn the_agent_is_told_of_words_not_of_the_same_text() {
    let mut fleet = Fleet::new(true).await;
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    let dirs = dirs_of(&fleet);
    let other = prompt("own", "a wholly different thing");
    let path = write_log(&dirs.prompts, &other);
    write_run(
        dirs.runs[0].join("seed-log.1.jsonl"),
        &names(&other, fleet.id),
    );
    fleet.logs = Some(dirs);
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    let state_dir = fleet.state_dir();
    let request = erase::Request {
        agent: fleet.id,
        versions: ["2", "3"].map(|v| v.parse().unwrap()).to_vec(),
        without: vec![],
    };
    let operator = Operator {
        id: OperatorId::from(uuid::Uuid::from_u128(9)),
        signs: &Key(KEY),
    };
    let words = Words::read("wholly different").unwrap();
    let env = fleet.env(&state_dir);
    erase::run(&env, request, &words, Some(&why()), &operator, &fleet.hand)
        .await
        .unwrap();
    assert!(!path.exists());
    let text = told_line(&fleet);
    assert!(
        text.contains("searched for certain words in the logs"),
        "{text}"
    );
    assert!(!text.contains("same text"), "{text}");
}
