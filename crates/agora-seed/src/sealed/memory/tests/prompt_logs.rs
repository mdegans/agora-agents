//! The logs of prompts after an erase: whose they are, that only what was
//! typed goes, and that the agent is told.

use super::*;
use crate::sealed::memory::prompt_logs::{Dirs, Fate, Logs};
use crate::sealed::memory::tests::seventh::told_line;

/// Logs of made-up sessions: three of the agent's (two with the name, one of
/// them known only from the end of a showing session), another agent's with
/// the name, and two no run log names, one with it.
fn logs(fleet: &mut Fleet) -> Dirs {
    let dirs = Dirs {
        runs: fleet.root.join("logs"),
        prompts: fleet.root.join("logs/prompts"),
    };
    let other = AgentId::from(uuid::Uuid::from_u128(77));
    let mut run = String::from("not json, \"prompt_sha256\"\n");
    let mut log = |sha: &str, name: bool, whose: Option<(AgentId, &str)>| {
        let dir = dirs.prompts.join(&sha[..2]);
        std::fs::create_dir_all(&dir).unwrap();
        let text = if name { NAME } else { "nobody" };
        let prompt = json!({ "messages": [{ "role": "user", "content": format!("met {text}") }] });
        std::fs::write(dir.join(format!("{sha}.json")), prompt.to_string()).unwrap();
        if let Some((id, message)) = whose {
            let fields = json!({ "message": message, "agent_id": id, "prompt_sha256": sha });
            run.push_str(&format!("{}\n", json!({ "fields": fields })));
        }
    };
    log("aa01", true, Some((fleet.id, "prompt logged")));
    log("aa02", true, Some((fleet.id, "a showing session ended")));
    log("aa03", false, Some((fleet.id, "prompt logged")));
    log("bb01", true, Some((other, "prompt logged")));
    log("cc01", true, None);
    log("cc02", false, None);
    std::fs::write(dirs.runs.join("seed-log.1.jsonl"), run).unwrap();
    fleet.logs = Some(dirs.clone());
    dirs
}

fn there(dirs: &Dirs) -> Vec<&'static str> {
    ["aa01", "aa02", "aa03", "bb01", "cc01", "cc02"]
        .into_iter()
        .filter(|sha| {
            dirs.prompts
                .join(&sha[..2])
                .join(format!("{sha}.json"))
                .exists()
        })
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
    }
}

fn shown(fleet: &Fleet) -> String {
    fleet.hand.shown.lock().unwrap().clone()
}

/// The agent's only log, with the name, at this path by the run log.
fn one(fleet: &mut Fleet, path: Option<PathBuf>) -> (Dirs, PathBuf) {
    let dirs = Dirs {
        runs: fleet.root.join("logs"),
        prompts: fleet.root.join("logs/prompts"),
    };
    let file = dirs.prompts.join("aa/aa01.json");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, json!({ "content": NAME }).to_string()).unwrap();
    let fields = json!({ "agent_id": fleet.id, "prompt_sha256": "aa01", "path": path });
    let line = json!({ "fields": fields }).to_string();
    std::fs::write(dirs.runs.join("seed-log.1.jsonl"), line).unwrap();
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
    assert_eq!(there(&dirs), ["aa03", "bb01", "cc01", "cc02"]);
    let [told] = told_logs(&fleet)[..] else {
        panic!()
    };
    assert_eq!((told.its, told.nobodys), (fate(2, 0, 0), fate(0, 1, 0)));
    let text = told_line(&fleet);
    assert!(text.contains("2 logs of sessions of yours had it: they were deleted."));
    assert!(
        text.contains("nothing there says whose: it was kept."),
        "{text}"
    );
    let shown = shown(&fleet);
    assert!(!shown.contains("bb01"), "another agent's is named: {shown}");
    assert!(shown.contains("cc01") && shown.contains("ANOTHER'S"));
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
    assert_eq!(there(&dirs), ["aa01", "aa02", "aa03", "bb01", "cc02"]);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert_eq!(there(&dirs), ["aa03", "bb01", "cc02"]);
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
    assert_eq!(there(&dirs), ["aa03", "bb01", "cc01", "cc02"]);
    let told = told_logs(&fleet);
    assert_eq!(told[0].its, fate(2, 0, 0));
    assert_eq!(told[0].nobodys, fate(0, 1, 0));
    fleet.hand.stops = None;
    fleet.hand.deletes = vec!["1 unknown prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert_eq!(there(&dirs), ["aa03", "bb01", "cc02"]);
    // Killed between the notice and the deletion
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    crash::at("logs:told");
    fleet.erase(&["2", "3"], KEY).await.unwrap_err();
    assert_eq!(there(&dirs).len(), 6);
    assert_eq!(told_logs(&fleet)[0].its, fate(0, 0, 2));
    assert!(told_line(&fleet).contains("wasn't finished"));
}

/// One file is one, by whatever path it is reached.
#[tokio::test]
async fn one_file_by_two_paths_is_counted_once() {
    let mut fleet = Fleet::new(true).await;
    let link = fleet.root.join("link");
    let (dirs, file) = one(&mut fleet, Some(link.join("prompts/aa/aa01.json")));
    std::os::unix::fs::symlink(&dirs.runs, &link).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!file.exists());
    assert_eq!(told_logs(&fleet)[0].its, fate(1, 0, 0));
}

/// What a run log names is deleted only if it is what its name says.
#[tokio::test]
async fn another_file_under_a_logs_name_stays() {
    let mut fleet = Fleet::new(true).await;
    let other = fleet.root.join("elsewhere/aa01.json");
    std::fs::create_dir_all(other.parent().unwrap()).unwrap();
    std::fs::write(&other, json!({ "mine": NAME }).to_string()).unwrap();
    let (_, file) = one(&mut fleet, Some(other.clone()));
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
    let (_, file) = one(&mut fleet, None);
    std::fs::write(&file, r#"{"content":"met Erika\nMustermann tod"#).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(!file.exists());
    // Cut, without them
    let mut fleet = Fleet::new(true).await;
    let (dirs, file) = one(&mut fleet, None);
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
        runs: fleet.root.join("no-runs"),
        prompts: fleet.root.join("no-prompts"),
    });
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    let said = shown(&fleet);
    for dir in ["no-runs", "no-prompts"] {
        let at = format!("NOT LOOKED INTO: {}", fleet.root.join(dir).display());
        assert!(said.contains(&at), "{said}");
    }
    // It can't be deleted
    let mut fleet = Fleet::new(true).await;
    let (_, file) = one(&mut fleet, None);
    let dir = file.parent().unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o500)).unwrap();
    fleet.hand.deletes = vec!["1 of its prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(file.exists());
    assert_eq!(told_logs(&fleet)[0].its, fate(0, 0, 1));
}
