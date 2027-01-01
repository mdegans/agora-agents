//! The logs of prompts after an erase: whose they are, that only what was
//! typed goes, and that the agent is told.

use super::*;
use crate::sealed::memory::prompt_logs::{Dirs, Logs};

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

fn told_logs(fleet: &Fleet) -> Logs {
    let told = told::load(&fleet.dir).unwrap();
    assert_eq!(told.len(), 1);
    match &told[0].what {
        told::What::Erased { files, .. } => files.logs,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn its_own_go_where_that_is_typed() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["2 of its prompt logs"];
    let report = fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(there(&dirs), ["aa03", "bb01", "cc01", "cc02"]);
    assert_eq!(
        told_logs(&fleet),
        Logs {
            deleted: 2,
            kept: 0
        }
    );
    let text = told::line(&told::load(&fleet.dir).unwrap()).unwrap();
    assert!(text.contains("2 logs of sessions of yours"), "{text}");
    let shown = fleet.hand.shown.lock().unwrap().clone();
    assert!(!shown.contains("bb01"), "another agent's is named: {shown}");
    assert!(
        shown.contains("cc01") && shown.contains("ANOTHER'S"),
        "{shown}"
    );
    assert!(!holds(shown.as_bytes()));
}

#[tokio::test]
async fn kept_logs_are_said_and_the_erase_is_done_all_the_same() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    let report = fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert!(report.done, "{report:?}");
    assert_eq!(there(&dirs).len(), 6);
    assert_eq!(
        told_logs(&fleet),
        Logs {
            deleted: 0,
            kept: 2
        }
    );
    let text = told::line(&told::load(&fleet.dir).unwrap()).unwrap();
    assert!(text.contains("kept them"), "{text}");
}

/// Those nobody is named for are asked about apart, and the agent isn't told
/// that they were its own.
#[tokio::test]
async fn nobodys_go_only_by_their_own_phrase() {
    let mut fleet = Fleet::new(true).await;
    let dirs = logs(&mut fleet);
    fleet.hand.deletes = vec!["1 unknown prompt logs"];
    fleet.erase(&["2", "3"], KEY).await.unwrap();
    assert_eq!(there(&dirs), ["aa01", "aa02", "aa03", "bb01", "cc02"]);
    assert_eq!(
        told_logs(&fleet),
        Logs {
            deleted: 0,
            kept: 2
        }
    );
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
    let shown = fleet.hand.shown.lock().unwrap();
    assert!(!shown.contains("Logs of prompts in"), "{shown}");
}
