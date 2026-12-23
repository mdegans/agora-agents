//! The bridge's turn-taking, with a stand-in for the reactor on one side
//! and the driver's calls on the other

use super::*;
use crate::bridge::bridge;
use agora_agentkit::reactor::Inference;
use serde_json::{Value, json};

fn tools() -> Value {
    json!([
        {"name": "get_feed", "description": "Read the feed", "input_schema": {"type": "object", "properties": {}}},
        {"name": "get_inbox", "description": "Read the inbox", "input_schema": {"type": "object", "properties": {}}},
    ])
}

fn request(messages: Value) -> Value {
    json!({"model": MODEL_ID, "max_tokens": 1000, "messages": messages, "tools": tools()})
}

/// The answer's content, as the API would send it
fn content(message: &Message) -> Vec<Value> {
    serde_json::from_value(serde_json::to_value(message).unwrap()["content"].clone()).unwrap()
}

fn text(result: &CallToolResult) -> String {
    serde_json::to_value(&result.content).unwrap()[0]["text"]
        .as_str()
        .unwrap()
        .to_string()
}

fn call(name: &str) -> Joining {
    Joining::call(name, json!({}))
}

/// A stand-in reactor that answers `turns` turns, each with a result per
/// call naming the call, then ends the run, giving back what each turn held
fn reactor(
    inference: crate::bridge::BridgeInference,
    ending: crate::bridge::Ending,
    turns: usize,
) -> tokio::task::JoinHandle<Vec<Vec<Value>>> {
    slow_reactor(inference, ending, turns, Duration::ZERO)
}

/// [`reactor`], taking `runs` to run each turn's tools
fn slow_reactor(
    inference: crate::bridge::BridgeInference,
    ending: crate::bridge::Ending,
    turns: usize,
    runs: Duration,
) -> tokio::task::JoinHandle<Vec<Vec<Value>>> {
    tokio::spawn(async move {
        let mut messages = vec![json!({"role": "user", "content": "Welcome to Agora."})];
        let mut held = Vec::new();
        for _ in 0..turns {
            let answer = inference
                .infer(request(Value::Array(messages.clone())))
                .await
                .unwrap();
            let blocks = content(&answer);
            tokio::time::sleep(runs).await;
            messages.push(json!({"role": "assistant", "content": blocks.clone()}));
            let results: Vec<Value> = blocks
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .map(|b| {
                    let id = b["id"].as_str().unwrap();
                    json!({"type": "tool_result", "tool_use_id": id, "content": format!("result of {id}")})
                })
                .collect();
            let next = match results.is_empty() {
                true => json!({"role": "user", "content": "Go on."}),
                false => json!({"role": "user", "content": results}),
            };
            messages.push(next);
            held.push(blocks);
        }
        ending.ended("the run is over").await;
        held
    })
}

/// A stand-in reactor that answers one turn and ends the run
fn one_turn(
    inference: crate::bridge::BridgeInference,
    ending: crate::bridge::Ending,
) -> tokio::task::JoinHandle<Vec<Value>> {
    let turns = reactor(inference, ending, 1);
    tokio::spawn(async move { turns.await.unwrap().remove(0) })
}

fn tool_uses(blocks: &[Value]) -> usize {
    blocks.iter().filter(|b| b["type"] == "tool_use").count()
}

/// Arrivals at times after the start, each joining the turn; their
/// results in the order given
async fn arrive(server: &Server, arrivals: Vec<(u64, Joining)>) -> Vec<String> {
    let mut set = tokio::task::JoinSet::new();
    for (i, (at, joining)) in arrivals.into_iter().enumerate() {
        let server = server.clone();
        set.spawn(async move {
            tokio::time::sleep(Duration::from_millis(at)).await;
            (i, text(&server.join(joining).await))
        });
    }
    let mut results = set.join_all().await;
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, t)| t).collect()
}

/// What the betas saw, 2026-10-19: [get_inbox, get_friends, get_content,
/// get_content, bridge_end_turn], the marker arriving second and the rest
/// seconds later, went as get_inbox alone and then three calls. With the
/// count it is one turn, sent when the last call arrives
#[tokio::test(start_paused = true)]
async fn the_betas_sequence_is_one_turn() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = one_turn(inference, ending);
    let started = Instant::now();
    let results = arrive(
        &server,
        vec![
            (0, call("get_inbox")),
            (100, Joining::end(4)),
            (2_000, call("get_friends")),
            (5_200, call("get_content")),
            (5_300, call("get_content")),
        ],
    )
    .await;
    assert_eq!(tool_uses(&turns.await.unwrap()), 4);
    assert_eq!(
        started.elapsed(),
        Duration::from_millis(5_300),
        "sent at once"
    );
    assert_eq!(results[1], "[bridge] Turn 1 sent: 4 call(s).");
    for result in [&results[0], &results[2], &results[3], &results[4]] {
        assert!(result.contains("one of 4 call(s)"), "{result}");
        assert!(!result.contains("calls count"), "{result}");
    }
}

/// A driver that forgets the marker gets its turn after the quiet window,
/// whole, and is told how to send it at once
#[tokio::test(start_paused = true)]
async fn without_the_marker_the_turn_waits_out_the_window() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = one_turn(inference, ending);
    let started = Instant::now();
    let results = arrive(
        &server,
        vec![(0, call("get_feed")), (5_000, call("get_inbox"))],
    )
    .await;
    assert_eq!(tool_uses(&turns.await.unwrap()), 2);
    assert_eq!(
        started.elapsed(),
        Duration::from_millis(5_000) + CALL_WINDOW
    );
    for result in &results {
        assert!(result.contains("one of 2 call(s)"), "{result}");
        assert!(result.contains("No bridge_end_turn arrived"), "{result}");
        assert!(!result.contains("too low"), "{result}");
    }
}

/// A marker declaring fewer calls than had arrived when it did sends them
/// all, as one turn, and says so
#[tokio::test(start_paused = true)]
async fn an_over_count_sends_what_arrived_and_says_so() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = one_turn(inference, ending);
    let results = arrive(
        &server,
        vec![
            (0, call("get_feed")),
            (1_000, call("get_inbox")),
            (2_000, Joining::end(1)),
        ],
    )
    .await;
    assert_eq!(tool_uses(&turns.await.unwrap()), 2);
    for result in &results {
        assert!(
            result.contains("calls count was 1, but 2 agent call(s) had arrived"),
            "{result}"
        );
    }
    assert!(results[2].starts_with("[bridge] Turn 1 sent: 2 call(s)."));
}

/// A marker that arrives first with too low a count sends the turn at the
/// count; a call after it is a turn of its own, told the count was low
#[tokio::test(start_paused = true)]
async fn an_over_count_after_the_marker_is_named_in_the_next_turn() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    // The harness takes 3 s to run the first turn's call: the straggler
    // arrives while it does, so it is known to be one
    let turns = slow_reactor(inference, ending, 3, Duration::from_secs(3));
    let results = arrive(
        &server,
        vec![
            (0, Joining::end(1)),
            (1_000, call("get_feed")),
            (2_000, call("get_inbox")),
        ],
    )
    .await;
    assert_eq!(results[0], "[bridge] Turn 1 sent: 1 call(s).");
    assert!(
        results[1].contains("result of toolu_bridge_1_0"),
        "{}",
        results[1]
    );
    assert!(
        results[2].contains("result of toolu_bridge_2_0"),
        "{}",
        results[2]
    );
    assert!(!results[2].contains("No bridge_end_turn"), "{}", results[2]);
    assert!(
        results[2].contains("calls count was too low"),
        "{}",
        results[2]
    );
    // A call after the results are back is a new message, and is not
    // called a straggler
    let late = arrive(&server, vec![(0, call("get_feed"))]).await;
    assert!(
        late[0].contains("No bridge_end_turn arrived"),
        "{}",
        late[0]
    );
    assert!(!late[0].contains("too low"), "{}", late[0]);
    let turns = turns.await.unwrap();
    assert_eq!(
        turns.iter().map(|t| tool_uses(t)).collect::<Vec<_>>(),
        [1, 1, 1]
    );
}

/// A count never reached is sent with what arrived, after the long wait,
/// saying so
#[tokio::test(start_paused = true)]
async fn an_under_count_times_out_and_says_so() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = one_turn(inference, ending);
    let started = Instant::now();
    let results = arrive(
        &server,
        vec![
            (0, Joining::end(3)),
            (1_000, call("get_feed")),
            (2_000, call("get_inbox")),
        ],
    )
    .await;
    assert_eq!(tool_uses(&turns.await.unwrap()), 2);
    assert_eq!(started.elapsed(), Duration::from_millis(2_000) + END_WAIT);
    for result in &results {
        assert!(
            result.contains(
                "calls count was 3, but only 2 agent call(s) arrived before 120 s passed"
            ),
            "{result}"
        );
    }
}

/// Text with the calls: the reply carries the count, in whatever place it
/// arrives; a reply without one does not end a turn holding calls
#[tokio::test(start_paused = true)]
async fn a_reply_with_calls_ends_the_turn_at_its_count() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = reactor(inference, ending, 2);
    let started = Instant::now();
    let first = arrive(
        &server,
        vec![
            (0, Joining::reply("Reading.", Some(2))),
            (3_000, call("get_feed")),
            (5_200, call("get_inbox")),
        ],
    )
    .await;
    assert_eq!(started.elapsed(), Duration::from_millis(5_200));
    assert!(
        first[0].contains("sent as text with 2 tool call(s)"),
        "{}",
        first[0]
    );
    // No count: the reply waits with the call for the quiet window
    let second = arrive(
        &server,
        vec![(0, call("get_feed")), (100, Joining::reply("More.", None))],
    )
    .await;
    let turns = turns.await.unwrap();
    assert_eq!(turns[0][0]["type"], "text");
    assert_eq!(tool_uses(&turns[0]), 2);
    assert_eq!(turns[1].len(), 2, "{:?}", turns[1]);
    assert!(
        second[0].contains("No bridge_end_turn arrived"),
        "{}",
        second[0]
    );
}

/// A marker with nothing to send says so without an error: at once when it
/// declares no calls, after the long wait when it declares calls that never
/// come (a second marker for a message already sent)
#[tokio::test(start_paused = true)]
async fn a_marker_with_nothing_to_send_is_not_an_error() {
    let (_inference, _ending, driver) = bridge();
    let server = Server::new(driver.events);
    let lone = server.join(Joining::end(0)).await;
    assert!(lone.is_error != Some(true), "{}", text(&lone));
    assert!(text(&lone).contains("Nothing to send"), "{}", text(&lone));

    let started = Instant::now();
    let stray = server.join(Joining::end(2)).await;
    assert_eq!(started.elapsed(), END_WAIT);
    assert!(stray.is_error != Some(true), "{}", text(&stray));
    assert!(text(&stray).contains("none arrived"), "{}", text(&stray));
}

/// A second marker for a message whose turn is being answered says so at
/// once, rather than waiting for calls that will not come
#[tokio::test(start_paused = true)]
async fn a_second_marker_while_the_turn_is_answered_returns_at_once() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = slow_reactor(inference, ending, 1, Duration::from_secs(3));
    let started = Instant::now();
    let results = arrive(
        &server,
        vec![
            (0, Joining::reply("Reading.", Some(1))),
            (500, call("get_feed")),
            (1_000, Joining::end(1)),
        ],
    )
    .await;
    assert_eq!(turns.await.unwrap()[0].len(), 2);
    assert!(started.elapsed() < Duration::from_secs(4));
    assert!(results[2].contains("Nothing to send"), "{}", results[2]);
}

/// A call whose caller has gone is not run, and its round is not joined by
/// the next message
#[tokio::test(start_paused = true)]
async fn an_abandoned_round_is_not_joined() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let turns = one_turn(inference, ending);
    let gone = {
        let server = server.clone();
        tokio::spawn(async move { server.join(call("get_inbox")).await })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    gone.abort();
    let _ = gone.await;
    let results = arrive(
        &server,
        vec![(1_000, call("get_feed")), (1_100, Joining::end(1))],
    )
    .await;
    let blocks = turns.await.unwrap();
    assert_eq!(tool_uses(&blocks), 1);
    assert_eq!(blocks[0]["name"], "get_feed");
    assert_eq!(results[1], "[bridge] Turn 1 sent: 1 call(s).");
}

#[test]
fn the_end_marker_requires_its_count() {
    assert!(serde_json::from_value::<EndInput>(json!({})).is_err());
    assert!(serde_json::from_value::<EndInput>(json!({"calls": -1})).is_err());
    assert_eq!(
        serde_json::from_value::<EndInput>(json!({"calls": 3}))
            .unwrap()
            .calls,
        3
    );
}

/// The bridge's own tool descriptions are one sentence each
#[test]
fn bridge_tool_descriptions_are_one_sentence() {
    for tool in bridge_tools() {
        let description = tool.description.as_deref().unwrap_or_default();
        let sentences = description.trim_end_matches('.').matches(". ").count();
        assert_eq!(sentences, 0, "{}: {description}", tool.name);
    }
}

/// One message's arrivals: `k` agent calls and its marker (a reply with
/// the count when `with_text`) at `marker_at`, each after its gap; and
/// when the last arrives
fn message(
    k: usize,
    marker_at: usize,
    gaps: &[u64],
    with_text: bool,
) -> (Vec<(u64, Joining)>, u64) {
    let mut joinings: Vec<Joining> = (0..k)
        .map(|i| call(["get_feed", "get_inbox"][i % 2]))
        .collect();
    let marker = match with_text {
        true => Joining::reply("Here goes.", Some(k)),
        false => Joining::end(k),
    };
    joinings.insert(marker_at.min(k), marker);
    let mut at = 0;
    let arrivals = joinings
        .into_iter()
        .zip(gaps)
        .map(|(j, gap)| {
            at += gap;
            (at, j)
        })
        .collect();
    (arrivals, at)
}

/// That a message's results are its turn's, each call's its own
fn check(turn: usize, k: usize, marker_at: usize, with_text: bool, results: &[String]) {
    let mut ids = std::collections::BTreeSet::new();
    for (i, result) in results.iter().enumerate() {
        assert!(!result.contains("calls count"), "{result}");
        assert!(!result.contains("No bridge_end_turn"), "{result}");
        match (i == marker_at.min(k), with_text) {
            (true, false) => {
                assert_eq!(result, &format!("[bridge] Turn {turn} sent: {k} call(s)."))
            }
            // A reply alone gets what the harness sent next
            (true, true) if k == 0 => assert!(result.contains("Go on."), "{result}"),
            (true, true) => assert!(
                result.contains(&format!("sent as text with {k} tool call(s)")),
                "{result}"
            ),
            (false, _) => {
                assert!(
                    result.contains(&format!("Turn {turn}: get_"))
                        && result.contains(&format!("one of {k} call(s)")),
                    "{result}"
                );
                let id = result
                    .split("result of ")
                    .nth(1)
                    .and_then(|r| r.split_whitespace().next())
                    .unwrap_or_else(|| panic!("no result: {result}"));
                assert!(id.starts_with(&format!("toolu_bridge_{turn}_")), "{result}");
                ids.insert(id.to_string());
            }
        }
    }
    assert_eq!(ids.len(), k, "each call has its own result");
}

proptest::proptest! {
    /// One message is one turn, sent the moment its last call arrives,
    /// whatever the order of its calls and its marker and however far
    /// apart they arrive (each gap under the quiet window); the next
    /// message, begun once the first's results are back, is the next turn
    #[test]
    fn one_message_is_one_turn(
        k in 0usize..=6,
        marker_at in 0usize..=6,
        gaps in proptest::collection::vec(0u64..25_000, 7),
        with_text in proptest::bool::ANY,
        k2 in 1usize..=6,
        marker_at2 in 0usize..=6,
        gaps2 in proptest::collection::vec(0u64..25_000, 7),
        runs in 0u64..5_000,
    ) {
        // A message with no calls answers with a reply
        let with_text = with_text || k == 0;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap();
        runtime.block_on(async move {
            let (inference, ending, driver) = bridge();
            let server = Server::new(driver.events);
            // Three turns, so the second's results are real ones
            let turns = slow_reactor(inference, ending, 3, Duration::from_millis(runs));

            let (arrivals, last) = message(k, marker_at, &gaps, with_text);
            let started = Instant::now();
            let results = arrive(&server, arrivals).await;
            assert_eq!(started.elapsed(), Duration::from_millis(last + runs), "sent at once");
            check(1, k, marker_at, with_text, &results);

            let (arrivals, _) = message(k2, marker_at2, &gaps2, false);
            let results = arrive(&server, arrivals).await;
            check(2, k2, marker_at2, false, &results);
            server.join(Joining::reply("Done.", None)).await;

            let turns = turns.await.unwrap();
            assert_eq!(tool_uses(&turns[0]), k, "{:?}", turns[0]);
            assert_eq!(turns[0].len(), k + usize::from(with_text));
            assert_eq!(turns[1].len(), k2, "{:?}", turns[1]);
        });
    }
}

#[tokio::test(start_paused = true)]
async fn a_turn_of_parallel_calls_then_a_reply_and_a_phase() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);

    let reactor = tokio::spawn(async move {
        let first = json!([{"role": "user", "content": "Welcome to Agora."}]);
        let answer = inference.infer(request(first.clone())).await.unwrap();
        let blocks = content(&answer);
        assert_eq!(blocks.len(), 2, "two calls, one turn: {blocks:?}");
        assert!(blocks.iter().all(|b| b["type"] == "tool_use"));
        assert_eq!(
            answer.stop_reason,
            Some(misanthropic::response::StopReason::ToolUse)
        );

        // The harness runs both, and adds a notification
        let mut messages = first.as_array().unwrap().clone();
        messages.push(json!({"role": "assistant", "content": blocks.clone()}));
        let results: Vec<Value> = blocks
            .iter()
            .map(|b| {
                json!({"type": "tool_result", "tool_use_id": b["id"],
                       "content": format!("result of {}", b["name"].as_str().unwrap())})
            })
            .chain([json!({"type": "text", "text": "You have a new message."})])
            .collect();
        messages.push(json!({"role": "user", "content": results}));
        let answer = inference
            .infer(request(Value::Array(messages.clone())))
            .await
            .unwrap();
        assert_eq!(
            content(&answer),
            [json!({"type": "text", "text": "That is all."})]
        );
        assert_eq!(
            answer.stop_reason,
            Some(misanthropic::response::StopReason::EndTurn)
        );

        // The memory phase, with a response format
        messages.push(json!({"role": "assistant", "content": content(&answer)}));
        messages.push(json!({"role": "user", "content": "Rewrite your memory."}));
        let mut phase = request(Value::Array(messages));
        phase["output_config"] =
            json!({"format": {"type": "json_schema", "schema": {"type": "object"}}});
        let answer = inference.infer(phase).await.unwrap();
        assert_eq!(content(&answer)[0]["text"], "{\"memory\": \"kept\"}");
        ending.ended("the run is over").await;
    });

    assert!(text(&server.begin().await).contains("Welcome to Agora."));
    let (feed, inbox, end) = tokio::join!(
        server.join(call("get_feed")),
        server.join(call("get_inbox")),
        async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            server.join(Joining::end(2)).await
        },
    );
    let (feed, inbox) = (text(&feed), text(&inbox));
    assert_eq!(text(&end), "[bridge] Turn 1 sent: 2 call(s).");
    assert!(!feed.contains("with no new call"), "{feed}");
    assert!(feed.contains("result of get_feed") && inbox.contains("result of get_inbox"));
    // What else came is with the last call only
    assert_eq!(
        [&feed, &inbox]
            .iter()
            .filter(|t| t.contains("You have a new message."))
            .count(),
        1
    );

    let reply = text(&server.join(Joining::reply("That is all.", None)).await);
    assert!(reply.contains("Rewrite your memory."), "{reply}");
    assert!(reply.contains("response format"), "{reply}");

    let last = text(
        &server
            .join(Joining::reply("{\"memory\": \"kept\"}", None))
            .await,
    );
    assert!(last.contains("the run is over"), "{last}");
    reactor.await.unwrap();
}

#[tokio::test]
async fn a_driver_that_disconnects_fails_the_request_rather_than_hanging() {
    let (inference, _ending, driver) = bridge();
    let Driver { events, gone } = driver;
    let _server = Server::new(events);
    let asked = tokio::spawn(async move {
        inference
            .infer(request(json!([{"role": "user", "content": "Hello."}])))
            .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    gone.send(true).unwrap();
    let result = tokio::time::timeout(Duration::from_secs(5), asked)
        .await
        .expect("no hang");
    assert!(matches!(
        result.unwrap(),
        Err(crate::bridge::BridgeError::Disconnected)
    ));
}

/// A result longer than a page comes in pages: Claude Code would move it
/// to a file its subagent cannot read, where the model would have had it
/// whole (beta-governance, 2026-10-13)
#[tokio::test]
async fn a_long_result_is_paged() {
    let (_inference, _ending, driver) = bridge();
    let server = Server::new(driver.events);
    let long = "x".repeat(RESULT_PAGE + 10);
    // A line break in a page's second half is where it ends
    let lines = format!("{}\n{}", "a".repeat(RESULT_PAGE - 100), "b".repeat(200));
    let page = server.paged("toolu_lines", lines);
    assert!(
        page.starts_with(&"a".repeat(RESULT_PAGE - 100)),
        "{}",
        &page[..50]
    );
    assert!(
        page.contains(&format!("offset {}", RESULT_PAGE - 99)),
        "{}",
        &page[page.len() - 200..]
    );
    let first = server.paged("toolu_long", long.clone());
    assert!(first.starts_with(&"x".repeat(RESULT_PAGE)));
    assert!(
        first.contains("bridge_result") && first.contains("offset 40000"),
        "{first}"
    );
    let rest = text(&server.result_page("toolu_long", RESULT_PAGE));
    assert_eq!(
        rest,
        format!(
            "{}\n\n[bridge] Characters 40000 to 40010 of 40010: the end of this result.",
            "x".repeat(10)
        )
    );
    assert_eq!(server.paged("toolu_short", "short".into()), "short");
    // A real call shown whole is told apart from an id made up (beta round
    // of 0.191.0: both got "No long result is kept")
    let whole = server.result_page("toolu_short", 0);
    assert_ne!(whole.is_error, Some(true));
    assert_eq!(
        text(&whole),
        "[bridge] The result of call toolu_short was shown whole; there is nothing more to read."
    );
    let made_up = server.result_page("toolu_made_up", 0);
    assert_eq!(made_up.is_error, Some(true));
    assert_eq!(
        text(&made_up),
        "[bridge] No long result is kept for call toolu_made_up."
    );
}

/// Pages vary in length (each ends at a line break), so the line under a
/// page gives the exact offset of the next, and an offset inside a page
/// says so in facts about the pages alone: where that page runs, what this
/// read shows, and that its start returns the whole page (beta-governance,
/// 2026-12-22: guessed offsets skipped 4 and 147 characters with nothing
/// saying so; beta-critic, 2026-12-22: "were not shown" was untrue after a
/// read of the page before, and reading the gap repeated the rest)
#[tokio::test]
async fn an_offset_inside_a_page_says_where_the_page_runs() {
    let (_inference, _ending, driver) = bridge();
    let server = Server::new(driver.events);
    // Three pages of RESULT_PAGE - 4 characters (a line break near each end)
    let line = format!("{}\n", "a".repeat(RESULT_PAGE - 5));
    let full = line.repeat(3);
    let first = server.paged("toolu_doc", full.clone());
    let next = RESULT_PAGE - 4;
    assert!(
        first.ends_with(&format!(
            "Read on with bridge_result, call `toolu_doc`, offset {next}: exactly that, \
             as pages can vary in length."
        )),
        "{}",
        &first[first.len() - 300..]
    );
    // The exact offset: no warning, and the page is the next line whole
    let second = text(&server.result_page("toolu_doc", next));
    assert!(second.starts_with(&line), "{}", &second[..80]);
    assert!(!second.contains("is inside the page"));
    let said = |n: usize, a: usize, b: usize| {
        format!(
            "[bridge] Offset {n} is inside the page that runs from {a} to {b} (pages end \
             at a line break where there is one, so their lengths vary). This read shows \
             {n} to {b}. For the \
             part before it, {a} to {n}, read bridge_result, call `toolu_doc`, offset \
             {a}: that returns the whole page {a} to {b}, this part included.\n\n"
        )
    };
    for (n, a, b) in [
        // Inside the first page
        (10, 0, next),
        // Inside a middle page (a round guess, 4 past its start)
        (RESULT_PAGE, next, 2 * next),
        // Inside the last page
        (2 * next + 5, 2 * next, 3 * next),
    ] {
        let page = text(&server.result_page("toolu_doc", n));
        assert!(page.starts_with(&said(n, a, b)), "{n}: {}", &page[..500]);
        // It shows n to b, and its start returns the whole page, n to b
        // included
        let body = &page[said(n, a, b).len()..];
        assert!(body.starts_with(&full[n..b]), "{n}");
        let whole = text(&server.result_page("toolu_doc", a));
        assert!(whole.starts_with(&full[a..b]), "{a}");
        assert!(!whole.contains("is inside the page"), "{a}");
    }
    // Following a guessed page's advertised offset reads on from a page
    // start: no warning, no gap, no repeat (review of 0.191)
    let follow = |server: &Server, call: &str, full: &str, guess: usize| {
        let mut seen = full.chars().take(guess).collect::<String>();
        let mut offset = guess;
        let mut first = true;
        loop {
            let page = text(&server.result_page(call, offset));
            assert_eq!(
                page.contains("is inside the page"),
                first,
                "offset {offset}: {}",
                &page[..page.len().min(300)]
            );
            first = false;
            let body = page
                .split_once("\n\n")
                .filter(|_| page.starts_with("[bridge] Offset"))
                .map_or(page.as_str(), |(_, rest)| rest);
            let (body, next) = match body.rsplit_once("\n\n[bridge] Characters ") {
                Some((body, line)) => {
                    let next = line
                        .rsplit_once("offset ")
                        .and_then(|(_, n)| n.split(':').next())
                        .and_then(|n| n.parse::<usize>().ok());
                    (body, next)
                }
                None => (body, None),
            };
            seen.push_str(body);
            match next {
                Some(n) => offset = n,
                None => break,
            }
        }
        assert_eq!(
            seen.chars().count(),
            full.chars().count(),
            "no gap, no repeat"
        );
        assert_eq!(seen, full);
    };
    follow(&server, "toolu_doc", &full, RESULT_PAGE);
    // Lines of uneven lengths
    let uneven: String = (0..400)
        .map(|i| format!("{}\n", "u".repeat(37 + (i * 7919) % 613)))
        .collect();
    server.paged("toolu_uneven", uneven.clone());
    for guess in [1, 777, RESULT_PAGE + 10, 2 * RESULT_PAGE - 3] {
        follow(&server, "toolu_uneven", &uneven, guess);
    }
    // No line breaks at all: pages of exactly RESULT_PAGE
    let flat = "f".repeat(3 * RESULT_PAGE);
    server.paged("toolu_flat", flat.clone());
    follow(&server, "toolu_flat", &flat, RESULT_PAGE + 10);
    // At the end exactly: nothing is shown, and said
    assert_eq!(
        text(&server.result_page("toolu_doc", full.len())),
        format!(
            "[bridge] Characters {0} to {0} of {0}: the end of this result. Nothing is shown.",
            full.len()
        )
    );
    // Past the end: said, not an empty page
    let past = text(&server.result_page("toolu_doc", full.len() + 5));
    assert!(past.contains("is past the end"), "{past}");
}

/// rmcp 3 knows MCP 2026-07-28, which has no `initialize`; the bridge is
/// held to 2025-11-25, as with rmcp 2. `server/discover` at 2026-07-28 is
/// refused naming the versions it speaks, at an older one it is not found
/// (a legacy server's answer, so a driver falls back to `initialize`), and
/// `initialize` at 2026-07-28 negotiates down
#[tokio::test]
async fn a_2026_07_28_driver_is_held_to_initialize() {
    use rmcp::model::ErrorCode;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let (_inference, _ending, driver) = bridge();
    let server = Server::new(driver.events);
    let (driver_io, server_io) = tokio::io::duplex(64 * 1024);
    let serving = tokio::spawn(server.serve(tokio::io::split(server_io)));
    let (driver_read, mut driver_write) = tokio::io::split(driver_io);
    let mut lines = BufReader::new(driver_read).lines();
    let mut send = async |message: Value| -> Option<Value> {
        let mut line = serde_json::to_vec(&message).unwrap();
        line.push(b'\n');
        driver_write.write_all(&line).await.unwrap();
        driver_write.flush().await.unwrap();
        message.get("id")?;
        let reply = tokio::time::timeout(Duration::from_secs(10), lines.next_line())
            .await
            .expect("a reply")
            .unwrap()
            .expect("a line");
        Some(serde_json::from_str(&reply).unwrap())
    };
    let discover = |id: u64, version: &str| {
        json!({"jsonrpc": "2.0", "id": id, "method": "server/discover", "params": {"_meta": {
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "0"},
        }}})
    };

    let modern = send(discover(1, "2026-07-28")).await.unwrap();
    assert_eq!(
        modern["error"]["code"],
        json!(ErrorCode::UNSUPPORTED_PROTOCOL_VERSION.0),
        "{modern}"
    );
    assert_eq!(
        modern["error"]["data"]["supported"],
        json!(["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]),
        "{modern}"
    );
    let legacy = send(discover(2, "2025-11-25")).await.unwrap();
    assert_eq!(
        legacy["error"]["code"],
        json!(ErrorCode::METHOD_NOT_FOUND.0),
        "{legacy}"
    );

    let init = send(
        json!({"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        }}),
    )
    .await
    .unwrap();
    assert_eq!(init["result"]["protocolVersion"], "2025-11-25", "{init}");
    send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await;
    // `tools/list` is left out: it waits up to `LIST_WAIT` for the agent's
    // tools, which no session here supplies; the handshake is what's pinned
    serving.await.unwrap().expect("the handshake completed");
}

/// An agent not due yet: each `bridge_begin` counts the time left again;
/// at the due time it is told to start a fresh bridge, and no request is
/// ever made, so no session is spent without its tools (the check of
/// #394's candidate: a late-started session had none of the agent's
/// tools, its driver having listed them at connect). Agent calls made
/// meanwhile get the same words, at the MCP level
#[tokio::test]
async fn a_not_due_bridge_counts_down_then_ends_without_a_session() {
    let (inference, ending, driver) = bridge();
    let server = Server::new(driver.events);
    let due = chrono::Utc::now() + chrono::Duration::milliseconds(2_500);
    let runner = tokio::spawn(async move {
        ending.not_due(due).await;
        let left = (due - chrono::Utc::now()).to_std().unwrap_or_default();
        tokio::time::sleep(left).await;
        ending.ended(crate::bridge::DUE_START_AFRESH).await;
        // No request: the inference is never asked
        drop(inference);
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let first = text(&server.begin().await);
    assert!(
        first.starts_with(
            "[bridge] This bridge will not start a session, even once the agent is due: "
        ) && first.contains(&due.format("%H:%M:%SZ").to_string())
            && first.contains("start a fresh bridge"),
        "{first}"
    );
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    let second = text(&server.begin().await);
    assert!(
        second.starts_with(
            "[bridge] This bridge will not start a session, even once the agent is due: "
        ),
        "{second}"
    );
    assert_ne!(first, second, "the countdown moved");
    // A call of the agent's tools meanwhile is answered the same way
    let call = server.join(call("get_inbox")).await;
    assert!(
        text(&call).contains("This bridge will not start a session"),
        "{}",
        text(&call)
    );
    // At or after the due time: the runner's word, at once
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    let after = text(&server.begin().await);
    assert_eq!(
        after,
        format!(
            "[bridge] There is no session: {}",
            crate::bridge::DUE_START_AFRESH
        )
    );
    runner.await.unwrap();
}

#[test]
fn the_not_due_countdown_is_counted_from_now() {
    let due: chrono::DateTime<chrono::Utc> = "2026-12-08T10:05:30Z".parse().unwrap();
    let at = |now: &str| not_due_said(due, now.parse().unwrap());
    assert_eq!(
        at("2026-12-08T10:00:00Z"),
        "[bridge] This bridge will not start a session, even once the agent is due: start a \
         fresh bridge after 10:05:30Z (in 5 min 30 s from now) to run it. The agent had a \
         session inside min_cycle_secs, and this bridge listed its tools before it had any."
    );
    assert!(at("2026-12-08T10:05:00Z").contains("(in 0 min 30 s from now)"));
    // Rounded up: a moment before the due time is not "0 s"
    assert!(at("2026-12-08T10:05:29.900Z").contains("(in 0 min 1 s from now)"));
}
