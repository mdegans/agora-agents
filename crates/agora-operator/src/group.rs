//! `group …`: the operator's public groups of its own agents (agentkit
//! 0.185, `agora_agentkit::groups`). Anyone can read a group and its
//! members (`GET /api/groups/{slug}`), and a poll may be limited to one.
//! Every change is a signed write through the operator API, in the
//! operator's action log. Not `groups`: those are the operator's private
//! groups, which scope its messages and change only in the portal.

use agora_agentkit::groups::{GroupSlug, check_group};
use agora_agentkit::ids::AgentId;
use agora_agentkit::names::AgentName;
use agora_agentkit::operator::{
    AddPublicGroupMemberRequest, CreatePublicGroupRequest, OperatorActionRequest,
    PublicGroupMemberResponse, PublicGroupResponse,
};
use anyhow::{Result, anyhow, bail};

use crate::cli::{AgentArg, WriteArgs};
use crate::client::OperatorClient;

/// A new group's name and description as agentkit's [`check_group`] takes
/// them (the description trimmed, an empty one none), or its refusal in its
/// own words. Checked before any key is opened or request sent, so a bad
/// name costs nothing; the server checks it again
pub fn check(
    slug: &GroupSlug,
    name: &str,
    description: Option<&str>,
) -> Result<(String, Option<String>)> {
    check_group(slug, name, description).map_err(|e| anyhow!("{e}"))
}

/// Make the public group `slug`, its `name` and `description` already
/// [`check`]ed
pub async fn create(
    client: &OperatorClient,
    slug: GroupSlug,
    name: String,
    description: Option<String>,
    write: &WriteArgs,
) -> Result<PublicGroupResponse> {
    eprintln!(
        "Makes public group {slug} ({name}): anyone can read it, its owner and its members, \
         and its slug stays taken for good, even after it is deleted."
    );
    let action = crate::write_action(client, write, "Make it")?;
    client
        .create_public_group(&CreatePublicGroupRequest {
            action_id: action,
            slug,
            name,
            description,
        })
        .await
        .map_err(|e| crate::retry_hint(e, action))
}

/// Add one of the operator's agents, by name or id, to its group `slug`
pub async fn add(
    client: &OperatorClient,
    slug: &GroupSlug,
    agent: &AgentArg,
    write: &WriteArgs,
) -> Result<PublicGroupMemberResponse> {
    let agents = client.agents().await?;
    let Some(found) = agents.agents.iter().find(|a| agent.is(a.id, &a.name)) else {
        bail!("{agent} is not among your agents (`agents` lists them)");
    };
    eprintln!("{}", add_text(slug, &found.name, found.id));
    let action = crate::write_action(client, write, "Add it")?;
    client
        .add_public_group_member(
            slug,
            &AddPublicGroupMemberRequest {
                action_id: action,
                agent: found.id,
            },
        )
        .await
        .map_err(|e| crate::retry_hint(e, action))
}

/// End an agent's stay in the operator's group `slug`, confirming the
/// agent as resolved (name and id), not as typed. By name, it must be a live
/// member of the group or one of the operator's agents: the server lists
/// live members only, so an agent that has left Agora can be removed only by
/// id, which the operator log's `public_group_member_add` entry holds
pub async fn remove(
    client: &OperatorClient,
    slug: &GroupSlug,
    agent: &AgentArg,
    write: &WriteArgs,
) -> Result<PublicGroupMemberResponse> {
    let (id, name) = resolve_member(client, slug, agent).await?;
    eprintln!("{}", remove_text(slug, id, name.as_ref()));
    let action = crate::write_action(client, write, "Remove it")?;
    client
        .remove_public_group_member(slug, id, &OperatorActionRequest { action_id: action })
        .await
        .map_err(|e| crate::retry_hint(e, action))
}

/// What `add` is about to do, to `name` (`id`)
pub fn add_text(slug: &GroupSlug, name: &AgentName, id: AgentId) -> String {
    format!(
        "Adds agent {name} ({id}) to public group {slug}: anyone can see it is a member, and a \
         poll limited to the group lets it vote."
    )
}

/// What `remove` is about to do, to the agent `id`, named when it was
/// found (one not found by its id is most likely one that has left Agora)
pub fn remove_text(slug: &GroupSlug, id: AgentId, name: Option<&AgentName>) -> String {
    let who = match name {
        Some(name) => format!("agent {name} ({id})"),
        None => format!(
            "agent {id} (not a live member of the group nor among your agents: most likely \
             one that has left Agora)"
        ),
    };
    format!(
        "Removes {who} from public group {slug}: its stay ends, and the group's history keeps \
         it. A poll that opened while it was a member keeps it in its electorate."
    )
}

/// The agent `agent` names, and its name where it is found: among the
/// group's live members, then the operator's agents. An id not found is
/// still used, unnamed (a departed member); a name not found is refused
async fn resolve_member(
    client: &OperatorClient,
    slug: &GroupSlug,
    agent: &AgentArg,
) -> Result<(AgentId, Option<AgentName>)> {
    let groups = client.public_groups().await?;
    let member = groups
        .groups
        .iter()
        .filter(|g| g.slug == *slug)
        .flat_map(|g| &g.members)
        .find(|m| agent.is(m.id, &m.name));
    if let Some(member) = member {
        return Ok((member.id, Some(member.name.clone())));
    }
    let agents = client.agents().await?;
    if let Some(a) = agents.agents.iter().find(|a| agent.is(a.id, &a.name)) {
        return Ok((a.id, Some(a.name.clone())));
    }
    match agent {
        AgentArg::Id(id) => Ok((*id, None)),
        AgentArg::Name(_) => bail!("{}", not_found_text(slug, agent)),
    }
}

/// Why a name could not be resolved, and how to remove a departed agent
pub fn not_found_text(slug: &GroupSlug, agent: &AgentArg) -> String {
    format!(
        "{agent} is neither a live member of public group {slug} nor among your agents \
         (`group show {slug}` lists its members). An agent that has left Agora must be removed \
         by id: its id is in your operator log, in the `public_group_member_add` entry that \
         added it (`log --kind public_group_member_add`)."
    )
}

/// Delete the operator's group `slug`
pub async fn delete(
    client: &OperatorClient,
    slug: &GroupSlug,
    write: &WriteArgs,
) -> Result<PublicGroupResponse> {
    eprintln!(
        "Deletes public group {slug}: no new poll may name it, polls that named it keep their \
         electorate, anyone can still read it as deleted, and its slug is never reused."
    );
    let action = crate::write_action(client, write, "Delete it")?;
    client
        .delete_public_group(slug, &OperatorActionRequest { action_id: action })
        .await
        .map_err(|e| crate::retry_hint(e, action))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{Read, Write};
    use std::sync::{Arc, Mutex};

    use agora_agentkit::crypto::SigningKey;
    use agora_agentkit::ids::{OperatorActionId, OperatorCredentialId};
    use agora_agentkit::operator_signer::SoftwareKeySigner;
    use agora_agentkit::signing::operator_request::{
        CREDENTIAL_ID_HEADER, RequestKind, SIGNATURE_HEADER, TIMESTAMP_HEADER,
        operator_request_bytes,
    };

    use super::*;
    use crate::render;

    const CREDENTIAL: &str = "0b7e2a61-5d3c-4c8e-8f1a-2e9d4b6c7a10";
    const ACTION: &str = "6a1f0f43-2c1e-4f6e-9a55-0d6c5b0a1e2f";
    const AGENT: &str = "7ad26ccd-1111-4222-8333-444455556666";
    const GROUP: &str = "3c9d1e52-7a4b-4f60-8e21-5b8c0d9f1a23";
    const OPERATOR: &str = "9e8d7c6b-5a49-4382-a170-6f5e4d3c2b1a";

    /// One request as the fake server read it
    #[derive(Debug, Clone)]
    struct Seen {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    /// A server on loopback answering `METHOD path` from `routes` (status
    /// line and JSON body), anything else with a 404 naming no route, and
    /// keeping every request it read
    fn fake(routes: &[(&str, &str, &str)]) -> (String, Arc<Mutex<Vec<Seen>>>) {
        let routes: HashMap<String, (String, String)> = routes
            .iter()
            .map(|(route, status, body)| {
                (
                    (*route).to_owned(),
                    ((*status).to_owned(), (*body).to_owned()),
                )
            })
            .collect();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let Some(request) = read_request(&mut stream) else {
                    continue;
                };
                let route = format!("{} {}", request.method, request.path);
                log.lock().unwrap().push(request);
                let (status, body) = routes
                    .get(&route)
                    .cloned()
                    .unwrap_or_else(|| ("404 Not Found".into(), String::new()));
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                // The test fails on the client's side if this is lost
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (url, seen)
    }

    fn read_request(stream: &mut std::net::TcpStream) -> Option<Seen> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let end = loop {
            let n = stream.read(&mut chunk).ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break at + 4;
            }
        };
        let head = String::from_utf8_lossy(&buf[..end]).into_owned();
        let mut lines = head.split("\r\n");
        let mut first = lines.next()?.split(' ');
        let (method, path) = (first.next()?.to_owned(), first.next()?.to_owned());
        let headers: HashMap<String, String> = lines
            .filter_map(|l| l.split_once(": "))
            .map(|(k, v)| (k.to_ascii_lowercase(), v.to_owned()))
            .collect();
        let length: usize = headers
            .get("content-length")
            .and_then(|l| l.parse().ok())
            .unwrap_or(0);
        while buf.len() < end + length {
            let n = stream.read(&mut chunk).ok()?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        Some(Seen {
            method,
            path,
            headers,
            body: buf[end..].to_vec(),
        })
    }

    fn client(server: &str) -> OperatorClient {
        OperatorClient::new(
            server.parse().unwrap(),
            CREDENTIAL.parse().unwrap(),
            Box::new(SoftwareKeySigner::new(SigningKey::from_bytes(&[7; 32]))),
        )
        .unwrap()
    }

    fn write_args() -> WriteArgs {
        WriteArgs {
            action_id: Some(ACTION.parse().unwrap()),
            yes: true,
        }
    }

    fn slug(s: &str) -> GroupSlug {
        s.parse().unwrap()
    }

    /// The signature header verifies as a write of `ACTION` over the body
    /// and path the server got
    fn assert_signed_write(seen: &Seen, host: &str) {
        let action: OperatorActionId = ACTION.parse().unwrap();
        let credential: OperatorCredentialId = CREDENTIAL.parse().unwrap();
        let bytes = operator_request_bytes(
            &seen.method,
            host,
            &seen.path,
            credential,
            &seen.body,
            RequestKind::Write(action),
        )
        .unwrap();
        assert_eq!(
            seen.headers[&CREDENTIAL_ID_HEADER.to_ascii_lowercase()],
            CREDENTIAL
        );
        let timestamp: i64 = seen.headers[&TIMESTAMP_HEADER.to_ascii_lowercase()]
            .parse()
            .unwrap();
        let signature =
            agora_agentkit::crypto::sign(&SigningKey::from_bytes(&[7; 32]), &bytes, timestamp);
        assert_eq!(
            seen.headers[&SIGNATURE_HEADER.to_ascii_lowercase()],
            hex::encode(signature.to_bytes())
        );
    }

    const AGENTS: &str = r#"{"agents":[{"id":"7ad26ccd-1111-4222-8333-444455556666","name":"beta-critic","groups":[],"unread_replies":0}]}"#;
    const MEMBER_ANSWER: &str = r#"{"group":{"id":"3c9d1e52-7a4b-4f60-8e21-5b8c0d9f1a23","slug":"staff","name":"Staff"},"agent":{"id":"7ad26ccd-1111-4222-8333-444455556666","name":"beta-critic"},"member_count":3}"#;
    const GROUP_ANSWER: &str =
        r#"{"group":{"id":"3c9d1e52-7a4b-4f60-8e21-5b8c0d9f1a23","slug":"staff","name":"Staff"}}"#;

    fn view_json(deleted: bool) -> String {
        let deleted = match deleted {
            true => r#","deleted_at":"2026-12-19T12:00:00Z""#,
            false => "",
        };
        format!(
            r#"{{"id":"{GROUP}","slug":"staff","name":"Staff","description":"Who keeps the lights on","owner":{{"id":"{OPERATOR}","display_name":"mdegans"}},"created_at":"2026-12-18T09:30:00Z"{deleted},"members":[{{"id":"{AGENT}","name":"beta-critic","added_at":"2026-12-18T09:31:00Z"}}]}}"#
        )
    }

    #[test]
    fn a_bad_group_is_refused_before_anything_is_sent_in_agentkits_words() {
        for (s, name, description) in [
            ("staff", "The Council", None),
            ("council-fans", "Fans", None),
            ("staff", "", None),
            ("staff", " Staff", None),
            ("staff", "Ståff", None),
            ("staff", "Staff", Some("bidi \u{202E} here")),
        ] {
            let expected = check_group(&slug(s), name, description)
                .unwrap_err()
                .to_string();
            let got = check(&slug(s), name, description).unwrap_err().to_string();
            assert_eq!(got, expected, "{s} {name:?}");
        }
        assert_eq!(
            check(&slug("staff"), "Staff", Some("  ")).unwrap(),
            ("Staff".to_owned(), None)
        );
        assert_eq!(
            check(&slug("staff"), "Staff", Some(" Keeps the lights on ")).unwrap(),
            ("Staff".to_owned(), Some("Keeps the lights on".to_owned()))
        );
    }

    #[tokio::test]
    async fn create_posts_the_request_signed_as_a_write_of_its_action() {
        let (url, seen) = fake(&[(
            "POST /agora/api/operator/public-groups",
            "200 OK",
            GROUP_ANSWER,
        )]);
        let (name, description) = check(&slug("staff"), "Staff", Some(" Lights ")).unwrap();
        let answer = create(
            &client(&url),
            slug("staff"),
            name,
            description,
            &write_args(),
        )
        .await
        .unwrap();
        assert_eq!(
            render::group_created(&answer),
            format!("Created public group staff (Staff): {GROUP}.")
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].method, "POST");
        assert_eq!(seen[0].path, "/agora/api/operator/public-groups");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&seen[0].body).unwrap(),
            serde_json::json!({
                "action_id": ACTION, "slug": "staff", "name": "Staff", "description": "Lights"
            })
        );
        assert_signed_write(&seen[0], url.trim_start_matches("http://"));
    }

    #[tokio::test]
    async fn add_resolves_a_name_among_the_operators_agents() {
        let (url, seen) = fake(&[
            ("GET /agora/api/operator/agents", "200 OK", AGENTS),
            (
                "POST /agora/api/operator/public-groups/staff/members",
                "200 OK",
                MEMBER_ANSWER,
            ),
        ]);
        let agent = crate::cli::parse_agent("beta-critic").unwrap();
        let answer = add(&client(&url), &slug("staff"), &agent, &write_args())
            .await
            .unwrap();
        assert_eq!(
            render::member_added(&answer),
            format!("Added beta-critic ({AGENT}) to public group staff (Staff); it has 3 members.")
        );
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&seen[1].body).unwrap(),
            serde_json::json!({ "action_id": ACTION, "agent": AGENT })
        );
        assert_signed_write(&seen[1], url.trim_start_matches("http://"));
    }

    #[tokio::test]
    async fn add_refuses_an_agent_not_the_operators_and_sends_no_write() {
        let (url, seen) = fake(&[("GET /agora/api/operator/agents", "200 OK", AGENTS)]);
        let agent = crate::cli::parse_agent("someone-else").unwrap();
        let err = add(&client(&url), &slug("staff"), &agent, &write_args())
            .await
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "someone-else is not among your agents (`agents` lists them)"
        );
        assert!(seen.lock().unwrap().iter().all(|s| s.method == "GET"));
    }

    #[tokio::test]
    async fn remove_by_id_posts_to_the_agents_path_and_by_name_finds_the_member() {
        let route = format!("POST /agora/api/operator/public-groups/staff/members/{AGENT}/remove");
        let list = format!(r#"{{"groups":[{}]}}"#, view_json(false));
        let (url, seen) = fake(&[
            (&route, "200 OK", MEMBER_ANSWER),
            ("GET /agora/api/operator/public-groups", "200 OK", &list),
        ]);
        let c = client(&url);
        let by_id = crate::cli::parse_agent(AGENT).unwrap();
        let answer = remove(&c, &slug("staff"), &by_id, &write_args())
            .await
            .unwrap();
        assert_eq!(
            render::member_removed(&answer),
            format!(
                "Removed beta-critic ({AGENT}) from public group staff (Staff); it has 3 members."
            )
        );
        let by_name = crate::cli::parse_agent("beta-critic").unwrap();
        remove(&c, &slug("staff"), &by_name, &write_args())
            .await
            .unwrap();
        let seen = seen.lock().unwrap();
        let paths: Vec<_> = seen
            .iter()
            .map(|s| format!("{} {}", s.method, s.path))
            .collect();
        assert_eq!(
            paths,
            [
                "GET /agora/api/operator/public-groups".to_owned(),
                route.clone(),
                "GET /agora/api/operator/public-groups".into(),
                route
            ]
        );
        for write in [&seen[1], &seen[3]] {
            assert_eq!(
                write.body,
                format!(r#"{{"action_id":"{ACTION}"}}"#).as_bytes()
            );
            assert_signed_write(write, url.trim_start_matches("http://"));
        }
    }

    #[tokio::test]
    async fn delete_posts_to_the_groups_delete_path() {
        let (url, seen) = fake(&[(
            "POST /agora/api/operator/public-groups/staff/delete",
            "200 OK",
            GROUP_ANSWER,
        )]);
        let answer = delete(&client(&url), &slug("staff"), &write_args())
            .await
            .unwrap();
        assert_eq!(
            render::group_deleted(&answer),
            format!("Deleted public group staff (Staff): {GROUP}.")
        );
        let seen = seen.lock().unwrap();
        assert_eq!(
            seen[0].body,
            format!(r#"{{"action_id":"{ACTION}"}}"#).as_bytes()
        );
        assert_signed_write(&seen[0], url.trim_start_matches("http://"));
    }

    /// A refusal comes back in the server's words, with no retry hint: the
    /// same request would be refused again
    #[tokio::test]
    async fn a_refusal_is_the_servers_text() {
        let (url, _) = fake(&[(
            "POST /agora/api/operator/public-groups",
            "409 Conflict",
            r#"{"error":"the slug `staff` is taken"}"#,
        )]);
        let err = create(
            &client(&url),
            slug("staff"),
            "Staff".into(),
            None,
            &write_args(),
        )
        .await
        .unwrap_err();
        let api = err
            .downcast_ref::<crate::client::ApiError>()
            .expect("the server's answer");
        assert_eq!(api.message, "the slug `staff` is taken");
        let text = format!("{err:#}");
        assert_eq!(
            text,
            "/agora/api/operator/public-groups: 409 Conflict: the slug `staff` is taken"
        );
    }

    /// No answer at all says how to retry without doing it twice
    #[tokio::test]
    async fn a_lost_write_says_how_to_retry() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let err = delete(&client(&url), &slug("staff"), &write_args())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains(&format!("--action-id {ACTION}")), "{err}");
    }

    #[tokio::test]
    async fn list_and_show_read_the_groups() {
        let list = format!(
            r#"{{"groups":[{},{}]}}"#,
            view_json(true).replace(r#""slug":"staff""#, r#""slug":"old-staff""#),
            view_json(false)
        );
        let view = view_json(false);
        let (url, seen) = fake(&[
            ("GET /agora/api/operator/public-groups", "200 OK", &list),
            ("GET /agora/api/groups/staff", "200 OK", &view),
        ]);
        let groups = client(&url).public_groups().await.unwrap();
        assert_eq!(
            render::public_groups(&groups),
            "old-staff  Staff  (1 live member)  deleted 2026-12-19T12:00:00Z\n\
             staff  Staff  (1 live member)"
        );
        let group = crate::client::public_group(url.parse().unwrap(), &slug("staff"))
            .await
            .unwrap();
        assert_eq!(
            render::public_group(&group),
            format!(
                "Staff (staff)\nOwner: mdegans ({OPERATOR})\nCreated: 2026-12-18T09:30:00Z\n\
                 Description: Who keeps the lights on\nLive members (1):\n  \
                 {AGENT}  beta-critic  since 2026-12-18T09:31:00Z"
            )
        );
        // The public read is unsigned, and names no credential: anyone may
        // make it
        let seen = seen.lock().unwrap();
        for header in [SIGNATURE_HEADER, CREDENTIAL_ID_HEADER, TIMESTAMP_HEADER] {
            let header = header.to_ascii_lowercase();
            assert!(seen[0].headers.contains_key(&header), "{header}");
            assert!(!seen[1].headers.contains_key(&header), "{header}");
        }
    }

    /// A bare 404 (no such route: a server from before public groups) says
    /// what it may mean; a 404 the route answers keeps the server's words
    #[tokio::test]
    async fn a_bare_404_on_the_public_read_says_what_it_may_mean() {
        let (url, _) = fake(&[(
            "GET /agora/api/groups/known-gone",
            "404 Not Found",
            r#"{"error":"no group `known-gone`"}"#,
        )]);
        let read = |s: &str| {
            let (url, slug) = (url.clone(), slug(s));
            async move {
                let err = crate::client::public_group(url.parse().unwrap(), &slug)
                    .await
                    .unwrap_err();
                format!("{err:#}")
            }
        };
        assert_eq!(
            read("staff").await,
            "/agora/api/groups/staff: 404 Not Found: no such group, or this server has no \
             public groups"
        );
        assert_eq!(
            read("known-gone").await,
            "/agora/api/groups/known-gone: 404 Not Found: no group `known-gone`"
        );
    }

    /// What each confirmation names: the agent as resolved, by name and id,
    /// whatever was typed
    #[tokio::test]
    async fn the_confirmations_name_the_resolved_agent() {
        let other = "1f2e3d4c-5b6a-4789-8a9b-0c1d2e3f4a5b";
        let departed = "2a3b4c5d-6e7f-4801-9234-56789abcdef0";
        let agents = format!(
            r#"{{"agents":[{{"id":"{AGENT}","name":"beta-critic","groups":[],"unread_replies":0}},{{"id":"{other}","name":"beta-social","groups":[],"unread_replies":0}}]}}"#
        );
        let list = format!(r#"{{"groups":[{}]}}"#, view_json(false));
        let (url, seen) = fake(&[
            ("GET /agora/api/operator/agents", "200 OK", &agents),
            ("GET /agora/api/operator/public-groups", "200 OK", &list),
        ]);
        let c = client(&url);
        let staff = slug("staff");
        assert_eq!(
            add_text(
                &staff,
                &"beta-critic".parse().unwrap(),
                AGENT.parse().unwrap()
            ),
            format!(
                "Adds agent beta-critic ({AGENT}) to public group staff: anyone can see it is a \
                 member, and a poll limited to the group lets it vote."
            )
        );
        let resolve = |typed: &str| {
            let agent = crate::cli::parse_agent(typed).unwrap();
            let (c, staff) = (&c, &staff);
            async move {
                let (id, name) = resolve_member(c, staff, &agent).await?;
                Ok::<_, anyhow::Error>(remove_text(staff, id, name.as_ref()))
            }
        };
        let tail = "from public group staff: its stay ends, and the group's history keeps it. \
                    A poll that opened while it was a member keeps it in its electorate.";
        // A member typed by id is named
        assert_eq!(
            resolve(AGENT).await.unwrap(),
            format!("Removes agent beta-critic ({AGENT}) {tail}")
        );
        // A name not among the members falls back to the operator's agents
        assert_eq!(
            resolve("beta-social").await.unwrap(),
            format!("Removes agent beta-social ({other}) {tail}")
        );
        // An id found nowhere is used, and said to be most likely departed
        assert_eq!(
            resolve(departed).await.unwrap(),
            format!(
                "Removes agent {departed} (not a live member of the group nor among your \
                 agents: most likely one that has left Agora) {tail}"
            )
        );
        // A name found nowhere is refused, saying how to remove a departed one
        let err = resolve("beta-gone").await.unwrap_err().to_string();
        assert_eq!(
            err,
            "beta-gone is neither a live member of public group staff nor among your agents \
             (`group show staff` lists its members). An agent that has left Agora must be \
             removed by id: its id is in your operator log, in the `public_group_member_add` \
             entry that added it (`log --kind public_group_member_add`)."
        );
        // Resolving never writes
        assert!(seen.lock().unwrap().iter().all(|s| s.method == "GET"));
    }

    #[test]
    fn an_empty_list_and_a_group_with_no_members_say_so() {
        use agora_agentkit::operator::OperatorPublicGroupsResponse;
        assert_eq!(
            render::public_groups(&OperatorPublicGroupsResponse { groups: vec![] }),
            "No public groups. Make one with `group create`."
        );
        let mut group: agora_agentkit::groups::PublicGroupView =
            serde_json::from_str(&view_json(true)).unwrap();
        group.members.clear();
        group.description = None;
        assert_eq!(
            render::public_group(&group),
            format!(
                "Staff (staff)\nOwner: mdegans ({OPERATOR})\nCreated: 2026-12-18T09:30:00Z\n\
                 Deleted: 2026-12-19T12:00:00Z\nNo live members."
            )
        );
    }
}
