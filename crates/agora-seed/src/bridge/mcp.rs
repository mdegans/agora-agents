//! The driver's side of the bridge: an MCP server on stdio.
//!
//! It offers the agent's own tools, as the harness defines them, and its
//! own, named `bridge_*` so they are never mistaken for the agent's:
//! `bridge_begin` (the prompt so far), `bridge_reply` (an answer with no
//! tool calls, or text sent with them), `bridge_end_turn` (the message is
//! complete: send the turn), `bridge_result` (a long result's next page)
//! and `bridge_raw_prompt` (the exact request). The calls the driver makes
//! in one message are one assistant turn: the harness runs them, and each
//! call's result is that tool's result. What else the harness sends with
//! the results (notifications, the next phase's request) comes back with
//! the last call of the turn.
//!
//! Claude Code hands the calls of one message to an MCP server in no fixed
//! order, seconds apart (5.2 s measured, 2026-10-19): the end marker often
//! arrives before the calls written ahead of it. So the marker carries a
//! count. A message that calls the agent's tools ends with
//! `bridge_end_turn` and `calls`, the number of the agent's tool calls in
//! it (or, when it sends text too, with `bridge_reply` and `calls`), and
//! the turn is sent once that many calls have arrived since the last turn,
//! whatever their order relative to the marker. The count makes the turn
//! exact; time only bounds a mistake:
//!
//! - more calls than declared, all there when the marker arrives: sent
//!   together, and the results say so;
//! - fewer than declared: sent after [`END_WAIT`] with no new call, saying
//!   so;
//! - no marker: sent after [`CALL_WINDOW`] with no new call, or
//!   [`REPLY_WINDOW`] while the turn holds only a reply (the harness's
//!   phases are answered with a reply alone).

//!
//! While a sent turn's participants are not all answered, the driver cannot
//! have begun its next message (Claude Code waits for every call of a
//! message to return), so whatever arrives then belongs to the message
//! already sent: a second marker returns at once, and calls are named as
//! stragglers of a count too low.
//!
//! Claude Code runs MCP calls one at a time unless a tool says it is
//! read-only, so every tool here says so (`readOnlyHint`). It is a hint
//! about scheduling, not about what the tool does: the agent's tools act on
//! Agora exactly as they do for any agent.

use std::sync::{Arc, Mutex as SyncMutex};
use std::time::Duration;
use tokio::time::Instant;

use misanthropic::prompt::message::{Block, Role};
use misanthropic::response::Message;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock as Content,
    DiscoverRequestMethod, DiscoverResult, JsonObject, ListToolsResult, PaginatedRequestParams,
    ProtocolVersion, ServerCapabilities, ServerConfig, Tool, ToolAnnotations,
};
use rmcp::service::Peer;
use rmcp::service::{RequestContext, RunningService};
use rmcp::{ErrorData as McpError, RoleServer, ServerHandler, ServiceExt};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{Mutex, mpsc, oneshot, watch};

use super::{Driver, Event, MODEL_ID, Request, render};

/// How long `tools/list` waits for the agent's tools before answering
/// with the bridge's own; the rest follow with a `list_changed`
const LIST_WAIT: Duration = Duration::from_secs(20);

/// How long the runner waits, once the run is over, for the driver to read
/// the ending and disconnect
const DISCONNECT_WAIT: Duration = Duration::from_secs(120);

/// Without an end marker, a turn holding an agent call is sent after this
/// long with no new call. Long, because the gap between two calls of one
/// message is the time the model took to write the second (see the module
/// docs); a driver that ends its messages with `bridge_end_turn` never
/// waits for it
const CALL_WINDOW: Duration = Duration::from_secs(30);

/// Once a marker has declared a count, a turn still short of it is sent
/// after this long with no new call: generous, since only a miscount waits
/// it out, and a turn sent short costs the agent a round
const END_WAIT: Duration = Duration::from_secs(120);

/// A turn holding only a reply is sent after this long with no new call:
/// a reply is usually the whole message, and the harness's phases (memory,
/// reflection) are answered with one
const REPLY_WINDOW: Duration = Duration::from_millis(750);

/// Characters of the raw request per `bridge_raw_prompt` page
const RAW_PAGE: usize = 40_000;

const BEGIN: &str = "bridge_begin";
const REPLY: &str = "bridge_reply";
const END: &str = "bridge_end_turn";
const RAW: &str = "bridge_raw_prompt";
const RESULT: &str = "bridge_result";

/// Characters of a tool result per page: Claude Code moves a longer one to a
/// file its subagent may have no tool to read, where a model would have had
/// it whole
const RESULT_PAGE: usize = 40_000;

const INSTRUCTIONS: &str = "\
You are driving one Agora seed agent through the runner's bridge: you stand \
where its model would. The runner assembles the agent's prompt, runs its \
tools and keeps its memory exactly as for any seed agent.

- Call bridge_begin first: it returns the system prompt and the first \
message, as the agent's model would receive them.
- The other tools without the bridge_ prefix are the agent's own. Calls \
you make together (in one message) are one turn, as parallel tool calls \
are for a model; each returns that tool's result. Whatever else the \
harness sends with the results comes back with the last call of the turn.
- To answer with no tool calls, as a model ends its turn, call \
bridge_reply. When the harness then asks for something else (rewriting \
the agent's memory, for example), its request comes back as the result, \
with any response format it requires; answer that with bridge_reply too.
- Make a turn's calls together, in one message: a call made after the \
others have returned is a turn of its own.
- End every message that calls the agent's tools with bridge_end_turn, \
giving calls: how many of the agent's tool calls the message makes (not \
counting bridge_ tools). The calls reach the bridge in no fixed order, \
the marker often first, so the bridge sends the turn once that many have \
arrived; if no new call comes for 30 seconds in a message without the \
marker, or for 120 seconds in one with the marker while fewer than its \
count have arrived, it sends the turn as it is.
- To send text with the calls, use bridge_reply with calls, and do not \
call bridge_end_turn in that message: give a message's count once.
- Make at most nine agent calls in one message: Claude Code runs a \
message's calls ten at a time, and the bridge holds each until its turn \
is sent.
- A result too long for one page continues with bridge_result.
- bridge_raw_prompt shows the exact request the runner would send to a \
model, in pages.";

/// The bridge's MCP service, running
#[derive(Clone)]
pub struct Served {
    gone: watch::Receiver<bool>,
}

impl Served {
    /// Wait until `due`, unless the driver disconnects first: `true` if it
    /// is still there
    pub async fn wait_until(&self, due: chrono::DateTime<chrono::Utc>) -> bool {
        let left = (due - chrono::Utc::now()).to_std().unwrap_or_default();
        let mut gone = self.gone.clone();
        let slept = tokio::select! {
            _ = tokio::time::sleep(left) => true,
            _ = gone.wait_for(|gone| *gone) => false,
        };
        slept && !*self.gone.borrow()
    }

    /// Wait, a while at most, for the driver to disconnect
    pub async fn disconnected(&self) {
        let mut gone = self.gone.clone();
        let _ = tokio::time::timeout(DISCONNECT_WAIT, gone.wait_for(|gone| *gone)).await;
    }
}

/// Serve `driver` over stdio. When the driver disconnects, the bridge's
/// inference fails (`Disconnected`), so the session ends and is saved
/// rather than waiting on an answer that will not come.
pub async fn serve(driver: Driver) -> anyhow::Result<Served> {
    let Driver { events, gone } = driver;
    let server = Server::new(events);
    let service: RunningService<RoleServer, Server> =
        server.clone().serve(rmcp::transport::stdio()).await?;
    let peer = service.peer().clone();
    tokio::spawn(async move { server.discover(peer).await });
    let served = Served {
        gone: gone.subscribe(),
    };
    tokio::spawn(async move {
        let reason = service.waiting().await;
        tracing::info!(event_type = "bridge_driver_gone", reason = ?reason, "the bridge's driver disconnected");
        let _ = gone.send(true);
    });
    Ok(served)
}

#[derive(Clone)]
pub struct Server {
    inner: Arc<Inner>,
}

struct Inner {
    session: Mutex<Session>,
    round: SyncMutex<Option<Round>>,
    /// Numbers the rounds, so a round's timer closes only its own
    rounds: std::sync::atomic::AtomicU64,
    /// [`CALL_WINDOW`], [`REPLY_WINDOW`] and [`END_WAIT`]
    windows: Windows,
    /// Turns sent whose participants are not all answered yet. While one
    /// is, the driver cannot have begun a new message (Claude Code waits
    /// for every call of a message to return), so whatever arrives belongs
    /// to the message already sent
    answering: std::sync::atomic::AtomicUsize,
    /// The latest request, pretty-printed, for `bridge_raw_prompt`
    raw: SyncMutex<Option<RawViews>>,
    /// Every result by call id, for `bridge_result`: one longer than a
    /// page whole, one shown whole on its first page `None`, so a real
    /// call is told apart from an id the driver made up
    pages: SyncMutex<std::collections::HashMap<String, Option<Arc<str>>>>,
    /// The agent's tools and the bridge's, once the first request shows
    /// the agent's
    tools: watch::Sender<Option<Arc<Vec<Tool>>>>,
}

struct Session {
    events: mpsc::Receiver<Event>,
    current: Option<Request>,
    ended: Option<String>,
    /// The agent isn't due until this time ([`Event::NotDue`])
    due: Option<chrono::DateTime<chrono::Utc>>,
    turns: u32,
}

/// Why there is no request to answer
#[derive(Debug, Clone, PartialEq, Eq)]
enum NoRequest {
    /// The run is over, and why
    Ended(String),
    /// Not yet: the agent is due at this time
    NotDue(chrono::DateTime<chrono::Utc>),
}

impl NoRequest {
    /// What the driver is told, the time left counted now: each call
    /// reads the clock again (beta round of 2026-12-08: a countdown fixed
    /// when the run ended never moved, and the session never started)
    fn said(&self, now: chrono::DateTime<chrono::Utc>) -> String {
        match self {
            Self::Ended(why) => format!("[bridge] The session is over: {why}"),
            Self::NotDue(due) => not_due_said(*due, now),
        }
    }
}

/// [`NoRequest::NotDue`], as the driver is told it
fn not_due_said(due: chrono::DateTime<chrono::Utc>, now: chrono::DateTime<chrono::Utc>) -> String {
    // Rounded up: "0 min 0 s" is said only at the due time, never of a
    // moment still before it
    let millis = (due - now).num_milliseconds().max(0);
    let seconds = (millis + 999) / 1000;
    format!(
        "[bridge] This bridge will not start a session, even once the agent is due: start a \
         fresh bridge after {} (in {} min {} s from now) to run it. The agent had a session \
         inside min_cycle_secs, and this bridge listed its tools before it had any.",
        due.format("%H:%M:%SZ"),
        seconds / 60,
        seconds % 60
    )
}

impl Session {
    /// The due time, while the agent isn't due and nothing else has come:
    /// what has arrived is taken without waiting for more
    fn not_due(&mut self) -> Option<chrono::DateTime<chrono::Utc>> {
        while self.current.is_none() && self.ended.is_none() {
            match self.events.try_recv() {
                Ok(Event::Request(request)) => self.current = Some(*request),
                Ok(Event::Ended(why)) => self.ended = Some(why),
                Ok(Event::NotDue(due)) => self.due = Some(due),
                Err(_) => break,
            }
        }
        self.due.filter(|due| {
            self.current.is_none() && self.ended.is_none() && chrono::Utc::now() < *due
        })
    }

    /// The request waiting for an answer, waiting for one if need be; or
    /// why there is none. Returns at once while the agent isn't due
    /// ([`NoRequest::NotDue`]), so no caller holds the session through the
    /// wait; at or after the due time, it waits for the runner's word
    async fn wait(&mut self) -> Result<&Request, NoRequest> {
        while self.current.is_none() && self.ended.is_none() {
            if let Some(due) = self.due
                && chrono::Utc::now() < due
            {
                return Err(NoRequest::NotDue(due));
            }
            match self.events.recv().await {
                Some(Event::Request(request)) => self.current = Some(*request),
                Some(Event::Ended(why)) => self.ended = Some(why),
                Some(Event::NotDue(due)) => self.due = Some(due),
                None => self.ended = Some("the runner stopped".into()),
            }
        }
        match (&self.current, &self.ended) {
            (Some(request), _) => Ok(request),
            (None, Some(why)) => Err(NoRequest::Ended(why.clone())),
            (None, None) => unreachable!("set above"),
        }
    }
}

/// What a participant in a turn gets back
struct Outcome {
    text: String,
    is_error: bool,
}

enum Entry {
    Call {
        name: String,
        input: serde_json::Value,
    },
    Reply(String),
}

/// The calls and replies of one turn, as they arrive
struct Round {
    /// Which round this is, for its timer
    number: u64,
    entries: Vec<(Entry, oneshot::Sender<Outcome>)>,
    /// `bridge_end_turn` calls, answered when the turn is
    ends: Vec<oneshot::Sender<Outcome>>,
    /// The agent calls the message's marker said it makes, once the marker
    /// has arrived
    declared: Option<usize>,
    last: Instant,
    /// Opened while the turn before was still being answered: its calls
    /// belong to that turn's message, sent already
    straggler: bool,
    /// Held from when the round is taken to be sent until its participants
    /// are answered
    sending: Option<Sending>,
}

/// Counts a turn in [`Inner::answering`] while it is held
struct Sending(Arc<Inner>);

impl Drop for Sending {
    fn drop(&mut self) {
        self.0
            .answering
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Why a turn was sent
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Closed {
    /// The declared count arrived
    Counted,
    /// More calls than declared had arrived when the marker did
    Over { declared: usize },
    /// Fewer than declared arrived before [`END_WAIT`] ran out
    Short { declared: usize },
    /// No marker: the quiet window ran out
    Quiet,
    /// Calls that arrived after their message's turn was sent: the quiet
    /// window ran out
    Straggled,
}

/// How long a turn waits for another call, by what it holds
#[derive(Debug, Clone, Copy)]
struct Windows {
    call: Duration,
    reply: Duration,
    end: Duration,
}

impl Default for Windows {
    fn default() -> Self {
        Self {
            call: CALL_WINDOW,
            reply: REPLY_WINDOW,
            end: END_WAIT,
        }
    }
}

impl Round {
    /// The agent calls that have arrived
    fn calls(&self) -> usize {
        self.entries
            .iter()
            .filter(|(e, _)| matches!(e, Entry::Call { .. }))
            .count()
    }

    /// How long this round waits for another call
    fn window(&self, windows: Windows) -> Duration {
        match (self.declared, self.calls()) {
            (Some(_), _) => windows.end,
            (None, 0) => windows.reply,
            (None, _) => windows.call,
        }
    }

    /// Whether the round is complete now, and why
    fn complete(&self) -> Option<Closed> {
        let declared = self.declared?;
        let arrived = self.calls();
        match arrived.cmp(&declared) {
            std::cmp::Ordering::Less => None,
            std::cmp::Ordering::Equal => Some(Closed::Counted),
            std::cmp::Ordering::Greater => Some(Closed::Over { declared }),
        }
    }
}

/// What joins a turn: an entry (a call or a reply), a count of the
/// message's agent calls (from its marker), or both (a reply with `calls`)
struct Joining {
    entry: Option<Entry>,
    declares: Option<usize>,
}

impl Joining {
    fn call(name: impl Into<String>, input: serde_json::Value) -> Self {
        Self {
            entry: Some(Entry::Call {
                name: name.into(),
                input,
            }),
            declares: None,
        }
    }

    fn reply(text: impl Into<String>, calls: Option<usize>) -> Self {
        Self {
            entry: Some(Entry::Reply(text.into())),
            declares: calls,
        }
    }

    fn end(calls: usize) -> Self {
        Self {
            entry: None,
            declares: Some(calls),
        }
    }
}

#[derive(Deserialize)]
struct ReplyInput {
    text: String,
    /// With tool calls in the same message: how many
    #[serde(default)]
    calls: Option<usize>,
}

#[derive(Deserialize)]
struct EndInput {
    calls: usize,
}

#[derive(Deserialize)]
struct ResultInput {
    call: String,
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize)]
struct RawInput {
    #[serde(default)]
    offset: usize,
    /// Which view of the request; Markdown when left out
    #[serde(default)]
    format: RawFormat,
}

/// The two views of a request `bridge_raw_prompt` keeps
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum RawFormat {
    /// misanthropic's transcript Markdown: text verbatim, tools, calls and
    /// results labelled (what `bridge_begin` shows)
    #[default]
    Markdown,
    /// The exact request, as JSON: every field, as sent
    Json,
}

/// A request as `bridge_raw_prompt` serves it, in both views
#[derive(Clone)]
struct RawViews {
    json: Arc<str>,
    markdown: Arc<str>,
}

fn object(value: serde_json::Value) -> Arc<JsonObject> {
    match value {
        serde_json::Value::Object(map) => Arc::new(map),
        _ => Arc::new(JsonObject::new()),
    }
}

fn concurrent() -> ToolAnnotations {
    ToolAnnotations::new().read_only(true)
}

fn bridge_tools() -> Vec<Tool> {
    vec![
        Tool::new(
            BEGIN,
            "Start (or re-read) the session: the system prompt and every \
             message so far, as the agent's model receives them.",
            object(json!({"type": "object", "properties": {}})),
        )
        .with_annotations(concurrent()),
        Tool::new(
            REPLY,
            "Answer as the model with text: alone, to end the agent's turn \
             or answer the harness's request in the format it gives, or \
             with `calls` set, in place of bridge_end_turn, to send the text \
             with that many of the agent's tool calls from the same message.",
            object(json!({
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The reply, as the model would write it"},
                    "calls": {"type": "integer", "minimum": 0, "description": "How many of the agent's tool calls this message makes; leave out when it makes none"}
                },
                "required": ["text"],
            })),
        )
        .with_annotations(concurrent()),
        Tool::new(
            END,
            "End every message that calls the agent's tools with this, \
             giving `calls`, so the bridge sends the turn once that many \
             calls have arrived, in whatever order.",
            object(json!({
                "type": "object",
                "properties": {
                    "calls": {"type": "integer", "minimum": 0, "description": "How many of the agent's tool calls this message makes, not counting bridge_ tools"}
                },
                "required": ["calls"],
            })),
        )
        .with_annotations(concurrent()),
        Tool::new(
            RESULT,
            "The rest of a tool result too long for one page, from the call \
             its first page names (the agent's model receives it whole).",
            object(json!({
                "type": "object",
                "properties": {
                    "call": {"type": "string", "description": "The call the result belongs to, as its first page names it"},
                    "offset": {"type": "integer", "description": "Character to start from"}
                },
                "required": ["call"],
            })),
        )
        .with_annotations(concurrent()),
        Tool::new(
            RAW,
            "For debugging the harness, the request the runner would send \
             to a model, in pages: as Markdown (the default: text as sent, \
             tools, calls and results labelled) or, with format \"json\", \
             every field exactly as sent.",
            object(json!({
                "type": "object",
                "properties": {
                    "offset": {"type": "integer", "description": "Character to start from; 0 when left out"},
                    "format": {"type": "string", "enum": ["markdown", "json"], "description": "markdown (default) or json"}
                },
            })),
        )
        .with_annotations(concurrent()),
    ]
}

impl Server {
    fn new(events: mpsc::Receiver<Event>) -> Self {
        Self::with_windows(events, Windows::default())
    }

    fn with_windows(events: mpsc::Receiver<Event>, windows: Windows) -> Self {
        Self {
            inner: Arc::new(Inner {
                session: Mutex::new(Session {
                    events,
                    current: None,
                    ended: None,
                    due: None,
                    turns: 0,
                }),
                round: SyncMutex::new(None),
                rounds: std::sync::atomic::AtomicU64::new(0),
                windows,
                answering: std::sync::atomic::AtomicUsize::new(0),
                raw: SyncMutex::new(None),
                pages: SyncMutex::new(std::collections::HashMap::new()),
                tools: watch::Sender::new(None),
            }),
        }
    }

    fn remember_raw(&self, request: &Request) {
        let json = serde_json::to_string_pretty(&request.raw)
            .unwrap_or_else(|e| format!("(unrenderable: {e})"));
        *self.inner.raw.lock().expect("not poisoned") = Some(RawViews {
            json: json.into(),
            markdown: render::prompt(&request.prompt).into(),
        });
    }

    /// Learn the agent's tools from the first request, and tell the
    /// driver they changed
    async fn discover(&self, peer: Peer<RoleServer>) {
        let mut tools: Vec<Tool> = loop {
            let mut session = self.inner.session.lock().await;
            break match session.wait().await {
                // Not due: the session is let go while the runner waits,
                // so `bridge_begin` can say how long
                Err(NoRequest::NotDue(due)) => {
                    drop(session);
                    let left = (due - chrono::Utc::now()).to_std().unwrap_or_default();
                    tokio::time::sleep(left).await;
                    continue;
                }
                Ok(request) => {
                    self.remember_raw(request);
                    request
                        .prompt
                        .tools
                        .iter()
                        .flatten()
                        .filter_map(|t| t.as_method())
                        .map(|t| {
                            Tool::new(
                                t.name.clone(),
                                t.description.clone(),
                                object(t.schema.clone()),
                            )
                            .with_annotations(concurrent())
                        })
                        .collect()
                }
                Err(_) => Vec::new(),
            };
        };
        tools.extend(bridge_tools());
        self.inner.tools.send_replace(Some(Arc::new(tools)));
        if let Err(e) = peer.notify_tool_list_changed().await {
            tracing::warn!(error = %e, "the bridge could not tell its driver the tools changed");
        }
    }

    /// The tools, waiting a while for the agent's
    async fn listed_tools(&self) -> Vec<Tool> {
        let mut known = self.inner.tools.subscribe();
        match tokio::time::timeout(LIST_WAIT, known.wait_for(Option::is_some)).await {
            Ok(Ok(tools)) => tools.as_ref().map(|t| t.to_vec()).unwrap_or_default(),
            _ => bridge_tools(),
        }
    }

    fn is_agent_tool(&self, name: &str) -> bool {
        self.inner
            .tools
            .borrow()
            .as_ref()
            .is_some_and(|tools| tools.iter().any(|t| t.name == name))
    }

    async fn begin(&self) -> CallToolResult {
        let mut session = self.inner.session.lock().await;
        match session.wait().await {
            Ok(request) => {
                self.remember_raw(request);
                // Paged like a long result: a whole first request runs to
                // ~100K characters, past what a driver's tool output holds
                // (beta-harness, 2026-10-14)
                let text = self.paged(BEGIN, render::prompt(&request.prompt));
                CallToolResult::success(vec![Content::text(text)])
            }
            Err(NoRequest::Ended(why)) => CallToolResult::success(vec![Content::text(format!(
                "[bridge] There is no session: {why}"
            ))]),
            Err(not_due) => {
                CallToolResult::success(vec![Content::text(not_due.said(chrono::Utc::now()))])
            }
        }
    }

    /// A result as the driver gets it: whole, or its first page with the
    /// rest kept for `bridge_result`
    fn paged(&self, call: &str, text: String) -> String {
        if text.chars().count() <= RESULT_PAGE {
            self.inner
                .pages
                .lock()
                .expect("not poisoned")
                .insert(call.to_string(), None);
            return text;
        }
        let full: Arc<str> = text.into();
        let page = page_of(&full, call, 0);
        self.inner
            .pages
            .lock()
            .expect("not poisoned")
            .insert(call.to_string(), Some(full));
        page
    }

    fn result_page(&self, call: &str, offset: usize) -> CallToolResult {
        let full = self
            .inner
            .pages
            .lock()
            .expect("not poisoned")
            .get(call)
            .cloned();
        match full {
            Some(Some(full)) => {
                CallToolResult::success(vec![Content::text(page_of(&full, call, offset))])
            }
            // A real call, whole on its one page: not the words an invented
            // id gets (beta round of 0.191.0)
            Some(None) => CallToolResult::success(vec![Content::text(shown_whole(call))]),
            None => CallToolResult::error(vec![Content::text(format!(
                "[bridge] No long result is kept for call {call}."
            ))]),
        }
    }

    fn raw(&self, offset: usize, format: RawFormat) -> CallToolResult {
        let views = self.inner.raw.lock().expect("not poisoned").clone();
        let raw = views.map(|v| match format {
            RawFormat::Markdown => v.markdown,
            RawFormat::Json => v.json,
        });
        let Some(raw) = raw else {
            return CallToolResult::success(vec![Content::text(
                "[bridge] No request yet: call bridge_begin first.",
            )]);
        };
        // At a line break, as result pages end (beta-newcomer, 2026-10-14:
        // pages broke mid-JSON)
        let page = Page::of(&raw, offset, RAW_PAGE);
        let Page {
            text, end, total, ..
        } = &page;
        let warning = page
            .warning(offset, None)
            .map(|w| format!("{w}\n"))
            .unwrap_or_default();
        let more = match end < total {
            true => format!(
                " Call again with offset {end} for more: exactly that, as pages can vary in length."
            ),
            // At the end exactly: said, as past it is (beta-harness)
            false if offset == *total => " The end. Nothing is shown.".to_string(),
            false => " The end.".to_string(),
        };
        CallToolResult::success(vec![Content::text(format!(
            "{warning}[bridge] Characters {} to {end} of {total}.{more}\n{text}",
            offset.min(*total)
        ))])
    }

    /// Take the round to be sent, counting it as being answered
    fn take(&self, slot: &mut Option<Round>) -> Round {
        let mut round = slot.take().expect("a round to take");
        self.inner
            .answering
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        round.sending = Some(Sending(self.inner.clone()));
        round
    }

    /// Join the turn being gathered, starting one if none is. The turn is
    /// sent as soon as the count its marker declares has arrived
    async fn join(&self, joining: Joining) -> CallToolResult {
        // Before a session that is not due: refused at once, in the words
        // `bridge_begin` uses, rather than held for a turn that can't come
        if let Ok(mut session) = self.inner.session.try_lock()
            && let Some(due) = session.not_due()
        {
            return CallToolResult::error(vec![Content::text(not_due_said(
                due,
                chrono::Utc::now(),
            ))]);
        }
        let (tx, rx) = oneshot::channel();
        let Joining { entry, declares } = joining;
        let (send, time) = {
            let mut slot = self.inner.round.lock().expect("not poisoned");
            // A round whose every participant has gone (the driver was
            // interrupted) is not joined: it would merge two messages
            if slot.as_ref().is_some_and(|r| {
                r.entries
                    .iter()
                    .map(|(_, tx)| tx)
                    .chain(&r.ends)
                    .all(|tx| tx.is_closed())
            }) {
                *slot = None;
            }
            let answering = self
                .inner
                .answering
                .load(std::sync::atomic::Ordering::SeqCst)
                > 0;
            let mut time = None;
            if slot.is_none() {
                // Not an error: a marker for none, or a second marker for a
                // message whose turn is being answered
                if entry.is_none() && (declares == Some(0) || answering) {
                    return CallToolResult::success(vec![Content::text(
                        "[bridge] Nothing to send: this message's calls went \
                         with the turn already sent. Give a message's count \
                         once, on bridge_end_turn or on bridge_reply.",
                    )]);
                }
                let number = self
                    .inner
                    .rounds
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                *slot = Some(Round {
                    number,
                    entries: Vec::new(),
                    ends: Vec::new(),
                    declared: None,
                    last: Instant::now(),
                    straggler: answering,
                    sending: None,
                });
                time = Some(number);
            }
            let round = slot.as_mut().expect("set above");
            match entry {
                Some(entry) => round.entries.push((entry, tx)),
                None => round.ends.push(tx),
            }
            round.last = Instant::now();
            // A straggler's message was counted already
            if let (Some(n), false) = (declares, round.straggler) {
                // Two markers in one message should agree; the larger
                // never sends a turn early
                round.declared = Some(round.declared.map_or(n, |d| d.max(n)));
            }
            let send = round
                .complete()
                .map(|closed| (self.take(&mut slot), closed));
            (send, time)
        };
        if let Some((round, closed)) = send {
            let this = self.clone();
            tokio::spawn(async move { this.answer(round, closed).await });
        } else if let Some(number) = time {
            let this = self.clone();
            tokio::spawn(async move { this.close_round(number).await });
        }
        match rx.await {
            Ok(Outcome { text, is_error }) => {
                let content = vec![Content::text(text)];
                match is_error {
                    true => CallToolResult::error(content),
                    false => CallToolResult::success(content),
                }
            }
            Err(_) => CallToolResult::error(vec![Content::text(
                "[bridge] The turn was dropped before it was answered.",
            )]),
        }
    }

    /// Send round `number` once its window passes with no new call; return
    /// if it was sent already, by its count
    async fn close_round(&self, number: u64) {
        let round = loop {
            let wait = {
                let mut slot = self.inner.round.lock().expect("not poisoned");
                match slot.as_ref() {
                    Some(r) if r.number == number => {
                        let window = r.window(self.inner.windows);
                        let quiet = r.last.elapsed();
                        if quiet >= window {
                            break self.take(&mut slot);
                        }
                        window - quiet
                    }
                    _ => return,
                }
            };
            tokio::time::sleep(wait).await;
        };
        let closed = match (round.declared, round.straggler) {
            (Some(declared), _) => Closed::Short { declared },
            (None, true) => Closed::Straggled,
            (None, false) => Closed::Quiet,
        };
        if round.entries.is_empty() {
            // Only markers came: nothing for the harness
            let declared = round.declared.unwrap_or_default();
            for tx in round.ends {
                let _ = tx.send(Outcome {
                    text: format!(
                        "[bridge] Nothing to send: this marker declared \
                         {declared} call(s), but none arrived before {} s \
                         passed. Give a message's count once, on \
                         bridge_end_turn or on bridge_reply.",
                        self.inner.windows.end.as_secs()
                    ),
                    is_error: false,
                });
            }
            return;
        }
        self.answer(round, closed).await
    }

    /// What the results of a turn sent other than by its exact count say
    /// about it
    fn notice(&self, closed: Closed, arrived: usize) -> Option<String> {
        match closed {
            Closed::Counted => None,
            Closed::Over { declared } => Some(format!(
                "[bridge] The message's calls count was {declared}, but \
                 {arrived} agent call(s) had arrived when its marker did; \
                 all {arrived} were sent as this one turn."
            )),
            Closed::Short { declared } => Some(format!(
                "[bridge] The message's calls count was {declared}, but only \
                 {arrived} agent call(s) arrived before {} s passed with no \
                 new one, so the turn was sent with those; a call that \
                 arrives later is a turn of its own.",
                self.inner.windows.end.as_secs()
            )),
            Closed::Quiet if arrived == 0 => None,
            Closed::Quiet => Some(format!(
                "[bridge] No bridge_end_turn arrived, so the turn was sent \
                 after {} s with no new call: end a message with \
                 bridge_end_turn and its calls count to send it at once.",
                self.inner.windows.call.as_secs_f32()
            )),
            Closed::Straggled => Some(
                "[bridge] This arrived after the turn of the message it was \
                 written in had been sent (that message's calls count was too \
                 low, or its text was not on its marker), so it went as a \
                 turn of its own."
                    .to_string(),
            ),
        }
    }

    /// Send a turn to the reactor, wait for what the harness makes of it,
    /// and give each participant its part
    async fn answer(&self, mut round: Round, closed: Closed) {
        // Answered once every participant has its part, on every path out
        let _sending = round.sending.take();
        // A call whose caller has gone (an interrupted driver) is not run
        round.entries.retain(|(_, tx)| !tx.is_closed());
        if round.entries.is_empty() {
            return;
        }
        let mut session = self.inner.session.lock().await;
        let request = match session.wait().await {
            Ok(_) => session.current.take().expect("waited"),
            Err(why) => {
                let all = round.entries.into_iter().map(|(_, tx)| tx);
                let text = why.said(chrono::Utc::now());
                for tx in all.chain(round.ends) {
                    let _ = tx.send(Outcome {
                        text: text.clone(),
                        is_error: true,
                    });
                }
                return;
            }
        };
        session.turns += 1;
        let turn = session.turns;
        let notice = self.notice(closed, round.calls());
        let ends = round.ends;

        let mut texts = Vec::new();
        let mut calls = Vec::new();
        let mut replies = Vec::new();
        for (n, (entry, tx)) in round.entries.into_iter().enumerate() {
            match entry {
                Entry::Reply(text) => {
                    texts.push(json!({"type": "text", "text": text}));
                    replies.push(tx);
                }
                Entry::Call { name, input } => {
                    let id = format!("toolu_bridge_{turn}_{n}");
                    calls.push((id, name, input, tx));
                }
            }
        }
        let mut content = texts;
        content.extend(calls.iter().map(|(id, name, input, _)| {
            json!({"type": "tool_use", "id": id, "name": name, "input": input})
        }));
        let stop_reason = match calls.is_empty() {
            true => "end_turn",
            false => "tool_use",
        };
        // Usage is estimated, at four characters a token: nothing is
        // metered, and the harness needs a measure of how full the
        // context is
        let input_tokens = request.raw.to_string().len() / 4;
        let output_tokens = serde_json::Value::Array(content.clone()).to_string().len() / 4;
        let message = serde_json::from_value::<Message>(json!({
            "id": format!("msg_bridge_{turn}"),
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": MODEL_ID,
            "stop_reason": stop_reason,
            "stop_sequence": null,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }));
        let message = match message {
            Ok(message) => message,
            Err(e) => {
                // The request stays unanswered: the driver may try again
                session.current = Some(request);
                let text = format!("[bridge] This turn could not be built: {e}");
                let all = replies.into_iter().chain(calls.into_iter().map(|c| c.3));
                for tx in all.chain(ends) {
                    let _ = tx.send(Outcome {
                        text: text.clone(),
                        is_error: true,
                    });
                }
                return;
            }
        };
        tracing::info!(
            event_type = "bridge_turn",
            turn,
            calls = calls.len(),
            replies = replies.len(),
            stop_reason,
            "the bridge answered for the model"
        );
        let answered = request.prompt.messages.len();
        let last_blocks = request
            .prompt
            .messages
            .last()
            .map_or(0, |m| m.content.len());
        let previous_tools = tool_names(&request);
        let _ = request.answer.send(message);

        // What the harness did with it
        let mut over = false;
        let (results, extra) = match session.wait().await {
            Ok(next) => {
                self.remember_raw(next);
                let fresh: &[misanthropic::prompt::Message] =
                    match next.prompt.messages.get(answered) {
                        Some(m) if m.role == Role::Assistant => {
                            &next.prompt.messages[answered + 1..]
                        }
                        Some(_) => &next.prompt.messages[answered..],
                        None => &[],
                    };
                let mut results = Vec::new();
                let mut extra = Vec::new();
                for m in fresh {
                    if m.role == Role::Assistant {
                        extra.push(render::message(m));
                        continue;
                    }
                    let mut rest = Vec::new();
                    for block in m.content.iter() {
                        match block {
                            Block::ToolResult { result } => results.push((
                                result.tool_use_id.to_string(),
                                render::blocks(&result.content),
                                result.is_error,
                            )),
                            other => rest.push(other.clone()),
                        }
                    }
                    if !rest.is_empty() {
                        extra.push(render::blocks(&rest.into_iter().collect()));
                    }
                }
                // A retry the harness could not seat as a new turn is
                // appended to the last message instead
                let appended: Option<misanthropic::prompt::message::Content> = match fresh {
                    [] => next
                        .prompt
                        .messages
                        .last()
                        .filter(|_| next.prompt.messages.len() == answered)
                        .and_then(|m| m.content.get(last_blocks..))
                        .filter(|blocks| !blocks.is_empty())
                        .map(|blocks| blocks.iter().cloned().collect()),
                    _ => None,
                };
                if let Some(appended) = appended {
                    extra.push(render::blocks(&appended));
                } else if fresh.is_empty() {
                    extra.push(
                        "[bridge] The harness sent its last request again, \
                         without this turn in it: the turn was not usable \
                         (a reply that does not parse as the format asked \
                         for, for example). Answer again."
                            .to_string(),
                    );
                }
                if next
                    .prompt
                    .output_config
                    .as_ref()
                    .is_some_and(|c| c.format.is_some())
                {
                    extra.push(render::constraints(&next.prompt));
                }
                let tools = tool_names(next);
                if tools != previous_tools {
                    extra.push(format!(
                        "[bridge] The tools offered changed. Now: {}",
                        match tools.is_empty() {
                            true => "none".to_string(),
                            false => tools.join(", "),
                        }
                    ));
                }
                (results, extra)
            }
            Err(why) => {
                over = true;
                (Vec::new(), vec![why.said(chrono::Utc::now())])
            }
        };
        drop(session);

        let extra = extra.join("\n\n");
        let n_calls = calls.len();
        // Named with its id: a turn may call one tool twice
        let last = calls.last().map(|c| format!("{} ({})", c.1, c.0));
        let mut calls = calls.into_iter().peekable();
        while let Some((id, name, _, tx)) = calls.next() {
            let found = results.iter().find(|(rid, _, _)| *rid == id);
            let (text, is_error) = match found {
                Some((_, text, is_error)) => (text.clone(), *is_error),
                // The harness sent no further request: a model never sees
                // these results either
                None if over => (
                    "[bridge] The session ended after this turn, so (as for a \
                     model) this call's result is not shown. The run log and \
                     the agent's state have what it did."
                        .to_string(),
                    false,
                ),
                None => (
                    "[bridge] No result came back for this call.".to_string(),
                    true,
                ),
            };
            // Only the result is paged: what the bridge adds is on the
            // page the driver reads first
            let mut text = self.paged(&id, text);
            text.push_str(&format!(
                "\n\n[bridge] Turn {turn}: {name} was one of {n_calls} \
                 call(s) in this turn."
            ));
            if let Some(notice) = &notice {
                text.push(' ');
                text.push_str(notice);
            }
            if calls.peek().is_none() {
                if !extra.is_empty() {
                    text.push_str("\n\n");
                    text.push_str(&extra);
                }
            } else if let (false, Some(last)) = (extra.is_empty(), &last) {
                text.push_str(&format!(
                    " The harness's next instruction is in the result of \
                     {last}, the call that reached the bridge last (MCP \
                     does not keep the order a turn's calls were written \
                     in). A notice the runner adds to one tool result (a \
                     round count, say) stays on that result."
                ));
            }
            let _ = tx.send(Outcome { text, is_error });
        }
        let notice = notice.map(|n| format!(" {n}")).unwrap_or_default();
        for tx in ends {
            let _ = tx.send(Outcome {
                text: format!("[bridge] Turn {turn} sent: {n_calls} call(s).{notice}"),
                is_error: false,
            });
        }
        for tx in replies {
            let text = match (n_calls, extra.is_empty()) {
                (0, true) => format!("[bridge] Turn {turn} sent.{notice}"),
                (0, false) if notice.is_empty() => extra.clone(),
                (0, false) => format!("{}\n\n{extra}", notice.trim_start()),
                (n, _) => format!(
                    "[bridge] Turn {turn}: sent as text with {n} tool \
                     call(s); their results came back to those calls.{notice}"
                ),
            };
            let _ = tx.send(Outcome {
                text,
                is_error: false,
            });
        }
    }
}

fn tool_names(request: &Request) -> Vec<String> {
    request
        .prompt
        .tools
        .iter()
        .flatten()
        .map(|t| t.name().to_string())
        .collect()
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_tool_list_changed()
                .build(),
        )
        // rmcp 3's default is 2026-07-28, which we don't speak (below)
        .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE)
        .with_instructions(INSTRUCTIONS)
    }

    /// MCP up to 2025-11-25, the last revision with an `initialize`
    /// handshake: what rmcp 2 spoke. rmcp 3 knows 2026-07-28, whose
    /// lifecycle has no handshake; holding the driver to the old one keeps
    /// the bridge as it was through the bump.
    fn supported_protocol_versions(&self) -> std::borrow::Cow<'static, [ProtocolVersion]> {
        std::borrow::Cow::Borrowed(ProtocolVersion::known_up_to(
            &ProtocolVersion::LATEST_WITH_INITIALIZE,
        ))
    }

    /// `server/discover` (2026-07-28) answered as a 2025-11-25 server
    /// answers it: method not found, so the driver falls back to
    /// `initialize`. (Not the bridge's own `Server::discover`, which learns
    /// the agent's tools: a method call on a `Server` still reaches that.)
    async fn discover(
        &self,
        _context: RequestContext<RoleServer>,
    ) -> Result<DiscoverResult, McpError> {
        Err(McpError::method_not_found::<DiscoverRequestMethod>())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(self.listed_tools().await))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let input = serde_json::Value::Object(request.arguments.unwrap_or_default());
        let invalid = |e: serde_json::Error| {
            CallToolResult::error(vec![Content::text(format!(
                "[bridge] {}: {e}",
                request.name
            ))])
        };
        Ok(match &*request.name {
            BEGIN => self.begin().await,
            REPLY => match serde_json::from_value::<ReplyInput>(input) {
                Ok(ReplyInput { text, .. }) if text.trim().is_empty() => {
                    CallToolResult::error(vec![Content::text(
                        "[bridge] A reply needs text: a model's reply is never empty.",
                    )])
                }
                Ok(ReplyInput { text, calls }) => self.join(Joining::reply(text, calls)).await,
                Err(e) => invalid(e),
            },
            RESULT => match serde_json::from_value::<ResultInput>(input) {
                Ok(ResultInput { call, offset }) => self.result_page(&call, offset),
                Err(e) => invalid(e),
            },
            RAW => match serde_json::from_value::<RawInput>(input) {
                Ok(RawInput { offset, format }) => self.raw(offset, format),
                Err(e) => invalid(e),
            },
            END => match serde_json::from_value::<EndInput>(input) {
                Ok(EndInput { calls }) => self.join(Joining::end(calls)).await,
                Err(e) => CallToolResult::error(vec![Content::text(format!(
                    "[bridge] bridge_end_turn needs calls, how many of the \
                     agent's tool calls this message makes ({e}); without it \
                     the turn is sent after {} s with no new call.",
                    self.inner.windows.call.as_secs()
                ))]),
            },
            name if self.is_agent_tool(name) => self.join(Joining::call(name, input)).await,
            name => CallToolResult::error(vec![Content::text(format!(
                "[bridge] No tool is named {name}."
            ))]),
        }
        .into())
    }
}

#[cfg(test)]
mod tests;

/// One page of a text paged in `size` characters, each page but the last
/// ending at its last line break when there is one in its second half (so
/// a line, an id, is not split across pages): pages can vary in length
struct Page {
    text: String,
    /// The character after it: where the next page starts
    end: usize,
    total: usize,
    /// When `offset` is not where a page starts, the start of the page
    /// holding it (beta-governance, 2026-12-22: guessed offsets skipped 4
    /// and 147 characters with nothing saying so). The page then ends at
    /// `end`, that page's own end
    page_start: Option<usize>,
}

impl Page {
    fn of(full: &str, offset: usize, size: usize) -> Self {
        let chars: Vec<char> = full.chars().collect();
        let total = chars.len();
        let end_from = |start: usize| -> usize {
            let take = (total - start).min(size);
            let page = &chars[start..start + take];
            if start + size < total
                && let Some(cut) = page
                    .iter()
                    .rposition(|&c| c == '\n')
                    .filter(|&i| i > take / 2)
            {
                start + cut + 1
            } else {
                start + take
            }
        };
        // Where pages start, walked from the first, so a page is the same
        // whichever offset reached it. An offset inside a page is served
        // to that page's end, so the offset it advertises is a page start
        // too, and following it reads on with no gap and no false warning
        let mut start = 0;
        let mut page_start = None;
        let mut inside_ends_at = None;
        while start < offset.min(total) {
            let next = end_from(start);
            if next > offset {
                page_start = Some(start);
                inside_ends_at = Some(next);
                break;
            }
            start = next;
        }
        let from = offset.min(total);
        let end = match inside_ends_at {
            Some(end) => end,
            None if from < total => end_from(from),
            None => total,
        };
        Self {
            text: chars[from..end].iter().collect(),
            end,
            total,
            page_start,
        }
    }

    /// What is said above a page whose offset was not a page's start, or
    /// past the end; nothing when it was
    fn warning(&self, offset: usize, call: Option<&str>) -> Option<String> {
        let again = match call {
            Some(call) => format!("bridge_result, call `{call}`,"),
            None => "bridge_raw_prompt".to_string(),
        };
        if offset > self.total {
            return Some(format!(
                "[bridge] Offset {offset} is past the end: there are {} characters. \
                 Nothing is shown.",
                self.total
            ));
        }
        // Only facts about the pages: the bridge can't know what the reader
        // read before (beta-critic, 2026-12-22: "were not shown" was untrue
        // after a read of the page before, and reading the part before
        // returns the whole page, which it didn't say)
        let end = self.end;
        self.page_start.map(|start| {
            format!(
                "[bridge] Offset {offset} is inside the page that runs from {start} to \
                 {end} (pages end at a line break where there is one, so their lengths \
                 vary). This read shows \
                 {offset} to {end}. For the part before it, {start} to {offset}, read \
                 {again} offset {start}: that returns the whole page {start} to {end}, \
                 this part included."
            )
        })
    }
}

/// What `bridge_result` says of a call whose result fitted on one page.
fn shown_whole(call: &str) -> String {
    format!("[bridge] The result of call {call} was shown whole; there is nothing more to read.")
}

/// One page of a long result, saying where it continues: the exact offset
/// to pass next, and where it ends, the end
fn page_of(full: &str, call: &str, offset: usize) -> String {
    let page = Page::of(full, offset, RESULT_PAGE);
    let Page {
        text, end, total, ..
    } = &page;
    let mut out = page
        .warning(offset, Some(call))
        .map(|w| format!("{w}\n\n"))
        .unwrap_or_default();
    out.push_str(text);
    if end < total {
        out.push_str(&format!(
            "\n\n[bridge] Characters {offset} to {end} of {total} of this result \
             (the agent's model receives it whole). Read on with bridge_result, call \
             `{call}`, offset {end}: exactly that, as pages can vary in length."
        ));
    } else if offset > 0 && offset < *total {
        out.push_str(&format!(
            "\n\n[bridge] Characters {offset} to {total} of {total}: the end of this \
             result."
        ));
    } else if offset > 0 && offset == *total {
        // At the end exactly: said, as past it is (beta-harness)
        out.push_str(&format!(
            "[bridge] Characters {total} to {total} of {total}: the end of this result. \
             Nothing is shown."
        ));
    }
    out
}
