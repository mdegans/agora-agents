//! The real binary, whose Agora can't be reached: a bridge's driver is told
//! that the run failed and why, and the process ends. It used to answer the
//! handshake and then nothing, for as long as the driver waited.

use std::io::{BufRead as _, BufReader, Write as _};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[test]
fn a_run_that_fails_before_its_session_tells_the_driver() {
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("bridge-says-why-{}", std::process::id()));
    std::fs::create_dir_all(root.join("data/state")).unwrap();
    // A port nobody listens on
    let port = {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        taken.local_addr().unwrap().port()
    };
    let config = root.join("run.toml");
    std::fs::write(
        &config,
        format!(
            "data_dir = {:?}\nserver_url = \"http://127.0.0.1:{port}\"\n\
             [[reactor]]\nendpoint = \"bridge://test\"\n",
            root.join("data")
        ),
    )
    .unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_agora-seed"))
        .args(["--no-prompt-log", "--data-dir"])
        .arg(root.join("data"))
        .arg("--config")
        .arg(&config)
        .env_clear()
        .env("HOME", &root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(root.join("stderr")).unwrap())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut send = |message: Value| writeln!(stdin, "{message}").unwrap();
    send(json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": { "name": "test", "version": "0" },
        },
    }));
    send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
    send(json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": { "name": "bridge_begin", "arguments": {} },
    }));
    // Read elsewhere: a run that says nothing must fail this, not hang it
    let (said, answers) = std::sync::mpsc::channel();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    std::thread::spawn(move || {
        for line in stdout.lines().map_while(Result::ok) {
            let _ = said.send(serde_json::from_str::<Value>(&line).unwrap());
        }
    });
    let until = Instant::now() + Duration::from_secs(90);
    let answer = loop {
        let left = until.saturating_duration_since(Instant::now());
        match answers.recv_timeout(left) {
            Ok(m) if m["id"] == 2 => break m,
            Ok(_) => {}
            Err(e) => {
                child.kill().unwrap();
                panic!("no answer to bridge_begin: {e}");
            }
        }
    };
    let text = answer["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("the run failed") && text.contains("governance"),
        "{text}"
    );
    drop(stdin);
    let until = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > until {
            child.kill().unwrap();
            panic!("it doesn't end");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(status.code(), Some(1));
    std::fs::remove_dir_all(&root).unwrap();
}
