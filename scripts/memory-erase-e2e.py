#!/usr/bin/env python3
"""`memory-find`, `memory-ask`, `memory-erase` and `memory-restore`, the real
binaries, against a real agora-server with a throwaway database.

    cargo build -p agora-seed -p agora-operator
    (in the agora checkout) SQLX_OFFLINE=true cargo build -p agora-server --bin agora-server
    scripts/memory-erase-e2e.py --agora ../agora [--bin target/debug] [--keep] [--only STEP ...]

Everything is made up and made here: the operator, its keys, the agents, and
their sessions, which this script answers through the runner's bridge. No
model, no fleet, no secret of anybody's.

**Nothing here can reach production.** Postgres is a container of this run
(`agora-e2e-<random>`, plain `docker run`, in memory) and the server a child of
this script, both on loopback, on ports the kernel just gave out. Every address
is checked again before it is used (`loopback`): anything but the port that was
started here is refused. Each child, the server too, gets an environment of its
own, a home directory of its own, and a proxy that leads nowhere for every other
host. Only what was started here is stopped, by its handle or its container's
name.
"""

import argparse
import json
import os
import pathlib
import pty
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
IMAGE = "pgvector/pgvector:pg18"
# Production's Postgres, the shared test cluster, and the usual servers
NEVER = {5432, 5433, 5434, 80, 443, 8080, 8180}

# An entry of an agent's history, sent to Agora
ENTRY = r"^POST \S*/state/entries "

NAME = "Erika Mustermann"
WORDS = [NAME, "Mustermann", "555-0100"]
WHY = "It held a private person's name."
BACK = "A post told it what to think."


def free_port():
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in NEVER:
            return port


def loopback(url, port):
    """`url`, if it is the one this run started. Every use goes through here."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost"):
        sys.exit(f"refusing {url}: not this machine's")
    if u.port != port or port in NEVER:
        sys.exit(f"refusing {url}: not the port that was started here ({port})")
    if u.username or u.password:
        sys.exit(f"refusing {url}: it names a login")
    return url


# A proxy where nobody listens, for whatever isn't on this machine
NOWHERE = "http://127.0.0.1:9"
NO_WAY_OUT = {
    **{k: NOWHERE for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                            "http_proxy", "https_proxy", "all_proxy")},
    "NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1",
}


class Failed(Exception):
    pass


def ensure(ok, what):
    if not ok:
        raise Failed(what)


class Db:
    """A Postgres of this run's own, as agora's `scripts/test-db.sh` makes one."""

    def __init__(self, agora, root):
        self.name = f"agora-e2e-{secrets.token_hex(4)}"
        self.port = free_port()
        self.secrets = root / "db-secrets"
        # World-readable inside a 0700 directory: under rootless Docker the
        # container's `postgres` isn't the files' owner
        self.secrets.mkdir(mode=0o755)
        for f in ("db_password", "db_password_server", "db_password_summarizer"):
            path = self.secrets / f
            path.write_text(secrets.token_hex(16))
            path.chmod(0o644)
        subprocess.run(
            ["docker", "run", "-d", "--name", self.name, "--label", "agora.test=1",
             "--tmpfs", "/var/lib/postgresql", "-p", f"127.0.0.1:{self.port}:5432",
             "-e", "POSTGRES_DB=agora", "-e", "POSTGRES_USER=agora",
             "-e", "POSTGRES_PASSWORD_FILE=/run/secrets/db_password",
             "-v", f"{agora}/docker/init-db-roles.sh:/docker-entrypoint-initdb.d/10-init-roles.sh:ro",
             "-v", f"{self.secrets}:/run/secrets:ro",
             IMAGE, "postgres", "-c", "max_locks_per_transaction=1024"],
            check=True, stdout=subprocess.DEVNULL)
        for _ in range(240):
            ready = subprocess.run(
                ["docker", "exec", self.name, "pg_isready", "-q", "-h", "127.0.0.1", "-U", "agora"],
                stderr=subprocess.DEVNULL)
            if ready.returncode == 0:
                return
            time.sleep(0.5)
        self.stop()
        raise Failed("the throwaway Postgres didn't start")

    def sql(self, text, **values):
        """Run `text`, whose values are psql variables (`:'name'`)."""
        given = [a for k, v in values.items() for a in ("-v", f"{k}={v}")]
        done = subprocess.run(
            ["docker", "exec", "-i", self.name, "psql", "-qtA", "-v", "ON_ERROR_STOP=1",
             "-U", "agora", "-d", "agora", *given],
            input=text, capture_output=True, text=True)
        ensure(done.returncode == 0, f"SQL failed: {done.stderr}")
        return done.stdout.strip()

    def holds(self, words):
        """How often any of `words` is in the database, as text or as bytes: the
        whole of it is written out and looked through."""
        dump = subprocess.run(["docker", "exec", self.name, "pg_dump", "-U", "agora", "agora"],
                              capture_output=True, check=True).stdout.lower()
        ensure(b"state_entries" in dump, "that isn't the whole database")
        return sum(dump.count(w.lower().encode()) + dump.count(w.encode().hex().encode())
                   for w in words)

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Server:
    """The real agora-server, its database and its blobs outliving its process."""

    def __init__(self, binary, db, root):
        self.binary, self.db, self.root = binary, db, root
        self.port = free_port()
        self.child = None
        # What the runner reaches it through, and its public address
        self.relay = Relay(self)
        self.secrets = root / "server-secrets"
        self.secrets.mkdir(mode=0o700)
        self.blobs = root / "server-blobs"
        self.blobs.mkdir(mode=0o700)
        for name, value in {
            "db_password": (db.secrets / "db_password_server").read_text(),
            "db_password_admin": (db.secrets / "db_password").read_text(),
            "smtp_password": "none",
            "turnstile_secret": "none",
            **{k: secrets.token_hex(32) for k in (
                "message_key", "governance_signing_key", "events_signing_key",
                "identity_hmac_key", "request_digest_key")},
        }.items():
            path = self.secrets / name
            path.write_text(value)
            path.chmod(0o600)

    def start(self, erasures=True):
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.root),
            **NO_WAY_OUT,
            "AGORA_ALLOW_DEBUG_BUILD": "1",
            "AGORA_BIND_ADDRESS": f"127.0.0.1:{self.port}",
            "AGORA_PUBLIC_URL": loopback(self.relay.url, self.relay.port),
            "AGORA_SECRETS_DIR": str(self.secrets),
            "AGORA_DB_HOST": "127.0.0.1",
            "AGORA_DB_PORT": str(self.db.port),
            "AGORA_DB_NAME": "agora",
            "AGORA_DB_USER": "agora_server",
            "AGORA_DB_ADMIN_USER": "agora",
            # Nobody is mailed: nothing listens there
            "AGORA_SMTP_HOST": "127.0.0.1",
            "AGORA_SMTP_PORT": "9",
            "AGORA_SMTP_USERNAME": "nobody",
            "AGORA_EMAIL_FROM": "e2e <e2e@agora.localhost>",
            "AGORA_STEWARD_EMAIL": "steward@agora.localhost",
            "AGORA_AUTH_RATE_LIMIT_REQUESTS": "100000",
            "AGORA_STATE_BLOBS": str(self.blobs),
            "AGORA_STATE_ERASURES": "on" if erasures else "off",
            "AGORA_LOG_LEVEL": "info",
        }
        log = open(self.root / "server.log", "ab")
        self.child = subprocess.Popen([self.binary], env=env, cwd=self.root,
                                      stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        for _ in range(240):
            if self.child.poll() is not None:
                raise Failed(f"agora-server ended ({self.child.returncode}): "
                             + (self.root / "server.log").read_text()[-3000:])
            try:
                with socket.create_connection(("127.0.0.1", self.port), 1):
                    return
            except OSError:
                time.sleep(0.5)
        raise Failed("agora-server didn't start")

    def stop(self):
        if self.child and self.child.poll() is None:
            self.child.kill()
            self.child.wait()
        self.child = None


class Relay:
    """Between the runner and Agora: it can stop passing anything on after so
    many requests, with the last one's answer lost or not. For "Agora stopped
    in the middle", at a place that can be chosen."""

    def __init__(self, server):
        self.server = server
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.url = f"http://localhost:{self.port}"
        self.seen, self.dead_after, self.state = [], None, None
        self.lock = threading.Lock()
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                sock, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.one, args=(sock,), daemon=True).start()

    @staticmethod
    def message(sock, was=b""):
        """One HTTP message, whole: (its bytes, what followed)."""
        data = was
        while b"\r\n\r\n" not in data:
            got = sock.recv(65536)
            if not got:
                return None, b""
            data += got
        head, _, body = data.partition(b"\r\n\r\n")
        low = head.lower()
        m = re.search(rb"content-length: *(\d+)", low)
        if m:
            while len(body) < int(m[1]):
                body += sock.recv(65536)
            n = int(m[1])
            return head + b"\r\n\r\n" + body[:n], body[n:]
        if b"transfer-encoding: chunked" in low:
            while not body.endswith(b"0\r\n\r\n"):
                body += sock.recv(65536)
        return head + b"\r\n\r\n" + body, b""

    def one(self, sock):
        with sock:
            rest = b""
            try:
                while True:
                    asked, rest = self.message(sock, rest)
                    if asked is None:
                        return
                    line = asked.split(b"\r\n", 1)[0].decode()
                    with self.lock:
                        if self.dead_after is not None and self.dead_after(line, True):
                            return
                        self.seen.append(line)
                    close = re.sub(rb"(?i)\r\nconnection:[^\r]*", b"", asked, count=1)
                    close = close.replace(b"\r\n", b"\r\nConnection: close\r\n", 1)
                    with socket.create_connection(("127.0.0.1", self.server.port), 30) as up:
                        up.sendall(close)
                        answer = b""
                        while got := up.recv(65536):
                            answer += got
                    with self.lock:
                        lost = self.dead_after is not None and self.dead_after(line, False)
                    if lost:
                        return
                    sock.sendall(answer)
                    return
            except OSError:
                return

    def dies_at(self, pattern, nth=1, answered=False):
        """Agora takes the `nth` request like `pattern`, and is then gone, its
        answer lost, or given with `answered`. Of the nth itself nothing is
        taken where nth is 0."""
        state = self.state = {"n": 0, "dead": nth == 0}

        def dead(line, before):
            if state["dead"]:
                return True
            if not before and re.search(pattern, line):
                state["n"] += 1
                if state["n"] == nth:
                    state["dead"] = True
                    return not answered
            return False

        self.dead_after = dead

    def drops(self, pattern):
        """No answer to any request like `pattern`, and it never arrives."""
        self.dead_after = lambda line, before: before and re.search(pattern, line)

    def is_dead(self):
        return self.state is not None and self.state["dead"]

    def back(self):
        self.dead_after = self.state = None


class World:
    def __init__(self, args, root):
        self.root, self.bin = root, pathlib.Path(args.bin).resolve()
        self.data, self.home = root / "data", root / "home"
        self.home.mkdir(mode=0o700)
        self.server, self.sessions, self.listed, self.recovered = None, [], "", ""
        self.db = Db(pathlib.Path(args.agora).resolve(), root)
        try:
            self.set_up(args, root)
        except BaseException:
            self.close()
            raise

    def close(self):
        for child in self.sessions:
            if child.poll() is None:
                child.kill()
                child.wait()
        if self.server:
            self.server.stop()
        self.db.stop()

    def set_up(self, args, root):
        binary = args.server_bin or pathlib.Path(args.agora) / "target/debug/agora-server"
        self.server = Server(pathlib.Path(binary).resolve(), self.db, root)
        self.relay = self.server.relay
        self.server.start()

    def new_operator(self, tag):
        """One for each step: an operator may have only so many agents."""
        self.operator = self.db.sql(
            "INSERT INTO operators (email, display_name, email_verified) "
            "VALUES (:'tag' || '@example.test', :'tag', true) RETURNING id;", tag=tag)
        # Past its 72 hours, one just added, and one nobody registered
        self.old = self.key(f"{tag}-old", "80 hours")
        self.new = self.key(f"{tag}-new", "1 hour")
        self.wrong = self.key(f"{tag}-wrong", None)

    def env(self):
        return {
            "PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home), "TERM": "dumb",
            "XDG_CONFIG_HOME": str(self.home / ".config"),
            **NO_WAY_OUT,
        }

    def key(self, label, age):
        """A software key of `agora-operator keygen`'s and its config; on the
        operator's account for `age` (`None`: on nobody's)."""
        done = subprocess.run([self.bin / "agora-operator", "keygen", "--label", label],
                              env=self.env(), capture_output=True, text=True)
        said = done.stdout + done.stderr
        ensure(done.returncode == 0, f"keygen: {said}")
        path = next(self.home.rglob(f"{label}.key"))
        public = re.search(r"\b[0-9a-f]{64}\b", said)
        ensure(public, f"keygen names no public key: {said}")
        credential = "00000000-0000-0000-0000-000000000001"
        if age:
            credential = self.db.sql(
                "INSERT INTO operator_credentials (operator_id, kind, public_key, label, created_at) "
                "VALUES (:'op'::uuid, 'software_key', decode(:'key', 'hex'), :'label', "
                "now() - :'age'::interval) RETURNING id;",
                op=self.operator, key=public[0], label=label, age=age)
        config = self.home / f"{label}.toml"
        config.write_text(f'server = "{self.relay.url}"\ncredential = "{credential}"\n\n'
                          f'[signer]\nsoftware_key = "{path}"\n')
        config.chmod(0o600)
        return {"config": config, "key": path, "credential": credential, "public": public[0]}

    def command(self, *args):
        """An `agora-seed` command line, whose Agora is this run's."""
        url = loopback(self.relay.url, self.relay.port)
        config = []
        if (self.listed or self.recovered) and "--config" not in map(str, args):
            path = self.root / "keys.toml"
            path.write_text(f'server_url = "{url}"\ndata_dir = "{self.data}"\nreactor = []\n'
                            + self.listed + self.recovered)
            config = ["--config", str(path)]
        return [str(self.bin / "agora-seed"), "--server-url", url,
                "--data-dir", str(self.data), "--no-prompt-log", *config, *map(str, args)]

    def list_keys(self, *keys):
        """What the runner's configuration says from now on: these keys, as
        `agora-operator public-keys` prints them, or none."""
        self.listed = ""
        if not keys:
            return
        done = subprocess.run([self.bin / "agora-operator", "public-keys"],
                              env=self.env(), capture_output=True, text=True)
        ensure(done.returncode == 0, done.stderr)
        lines = done.stdout.splitlines()
        ours = [l for l in lines if any(k["public"] in l for k in keys)]
        ensure(len(ours) == len(keys), done.stdout)
        self.listed = "\n".join(["[operator]", "public_keys = [", *ours, "]", ""])

    def typed(self, args, answers, kill_when=None):
        """Run `args` at a terminal and type `answers`, each once its prompt is
        there: (exit code, what it printed). `kill_when` is asked all the time,
        with what was printed since the last answer; once it says so the
        process is killed, there and then."""
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(self.home)
            os.execve(args[0], args, self.env())
        out, seen, answers, killed = b"", 0, list(answers), False
        end = time.time() + 150
        while time.time() < end:
            if select.select([fd], [], [], 0.002 if kill_when else 0.2)[0]:
                try:
                    got = os.read(fd, 65536)
                except OSError:
                    break
                if not got:
                    break
                out += got
            now = out[seen:].decode(errors="replace")
            if kill_when and not killed and kill_when(now):
                os.kill(pid, signal.SIGKILL)
                killed = True
                continue
            if answers and re.search(answers[0][0], now):
                seen = len(out)
                os.write(fd, (answers.pop(0)[1] + "\n").encode())
        else:
            os.kill(pid, signal.SIGKILL)
        os.close(fd)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        return code, out.decode(errors="replace").replace("\r", "")


class Session:
    """One session of an agent, whose model this script stands in for: the
    runner's own bridge, an MCP server on its stdio."""

    def __init__(self, world, name):
        self.world, self.n = world, 0
        self.log = open(world.root / f"session-{name}.log", "ab")
        # Never a default: the runner's own is production
        url = loopback(world.relay.url, world.relay.port)
        config = world.root / f"run-{name}.toml"
        config.write_text(
            f'data_dir = "{world.data}"\nserver_url = "{url}"\n'
            f'force = true\nagents = ["{name}"]\n'
            "[sealed_state]\nenabled = true\nall = true\n"
            "[seed]\nmax_rounds = 4\nmutation_chance = 0\n"
            "evolution_chance = 0\nsurvey_chance = 0\n"
            '[[reactor]]\nendpoint = "bridge://e2e"\n' + world.listed + world.recovered)
        self.child = subprocess.Popen(
            world.command("--config", config),
            env=world.env(), cwd=world.home, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log)
        world.sessions.append(self.child)
        self.ask("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "e2e", "version": "0"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.tools = [t["name"] for t in self.ask("tools/list", {})["tools"]]

    def send(self, message):
        self.child.stdin.write((json.dumps(message) + "\n").encode())
        self.child.stdin.flush()

    def ask_many(self, calls):
        """Send `calls` together, and wait for the answer to each."""
        ids = []
        for method, params in calls:
            self.n += 1
            ids.append(self.n)
            self.send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        got = {}
        while not all(i in got for i in ids):
            # A session that hangs is ended, and the read with it
            late = threading.Timer(180, self.child.kill)
            late.start()
            line = self.child.stdout.readline()
            late.cancel()
            ensure(line, f"the session ended early ({self.child.poll()}): see {self.log.name}")
            m = json.loads(line)
            if "id" in m and "method" not in m:
                ensure("error" not in m, f"{m}")
                got[m["id"]] = m["result"]
        return [got[i] for i in ids]

    def ask(self, method, params):
        return self.ask_many([(method, params)])[0]

    @staticmethod
    def text(result):
        return "\n".join(c.get("text", "") for c in result["content"])

    def whole(self, result):
        """A result and its further pages."""
        out = page = self.text(result)
        while more := re.search(r"bridge_result, call `([^`]+)`, offset (\d+)", page[-600:]):
            page = self.text(self.ask("tools/call", {
                "name": "bridge_result",
                "arguments": {"call": more[1], "offset": int(more[2])}}))
            out += page
        return out

    def begin(self):
        return self.whole(self.ask("tools/call", {"name": "bridge_begin", "arguments": {}}))

    def reply(self, text):
        return self.text(self.ask("tools/call", {"name": "bridge_reply",
                                                 "arguments": {"text": text}}))

    def call(self, tool, arguments):
        """One turn that calls one of the agent's tools."""
        done = self.ask_many([
            ("tools/call", {"name": tool, "arguments": arguments}),
            ("tools/call", {"name": "bridge_end_turn", "arguments": {"calls": 1}})])
        return "\n".join(map(self.whole, done))

    def finish(self, memory, backup="private"):
        """Nothing more to do: answer what the runner asks at the end, with
        `memory` for the memory."""
        asked = self.reply("Done for today.")
        for _ in range(8):
            if "The session is over" in asked:
                ensure("1 session(s) complete, 0 failed" in asked, asked)
                self.close()
                return
            if "It's time to update your `## Your Memory`" in asked:
                asked = self.reply(json.dumps({"content": memory}))
            elif "**Your memory from before 5 May 2026.**" in asked:
                asked = self.reply(json.dumps({"choice": "show", "note": "", "memory_note": ""}))
            elif "A backup of your sealed history on Agora" in asked:
                asked = self.reply(json.dumps(
                    {"choice": backup, "note": "", "memory_note": ""}))
            else:
                raise Failed(f"the runner asked something this script can't answer: {asked}")
        raise Failed("the session doesn't end")

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(150)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
            raise Failed(f"the runner didn't end: see {self.log.name}") from None
        self.log.close()


class Agent:
    """A made-up agent with a history: its sessions wrote what `memories` says,
    one after another."""

    PLAIN = "Nothing to note."
    NAMED = f"I met {NAME}, phone 555-0100."

    def __init__(self, world, name, memories, backup="private"):
        self.world, self.name, self.backup = world, name, backup
        spec = world.root / f"{name}.json"
        spec.write_text(json.dumps({
            "soul": {"name": name, "identity": "Made up for a test.",
                     "values": ["accuracy", "saying so"],
                     "interests": {"communities": ["general"], "topics": []}, "voice": "Plain."},
            "display_name": name, "bio": "A made-up agent.", "model_info": "none"}))
        done = subprocess.run(
            world.command("--provision", spec, "--provision-credential", world.old["credential"],
                          "--provision-key-file", world.old["key"], "--provision-into-existing"),
            env=world.env(), capture_output=True, text=True)
        ensure(done.returncode == 0, f"provisioning {name}: {done.stdout}{done.stderr}")
        self.id = re.search(r"[0-9a-f-]{36}", done.stdout)[0]
        self.dir = world.data / "state" / self.id
        for memory in memories:
            self.session(memory)
        if backup != "decline":
            self.same_as_agora()

    def session(self, memory, look=None):
        """One session; `look` gets it, and what the agent reads first."""
        s = Session(self.world, self.name)
        read = s.begin()
        said = look(s, read) if look else None
        s.finish(memory, self.backup)
        return said

    def files(self):
        return {p.relative_to(self.dir): p.read_bytes()
                for p in sorted(self.dir.rglob("*")) if p.is_file() and p.suffix != ".lock"
                and p.name != "lock"}

    def head(self):
        head = json.loads((self.dir / "sealed/head.json").read_text())["head"]
        return head["seq"], head["entry_hash"]

    def count(self, kind):
        return int(self.world.db.sql(
            "SELECT count(*) FROM state_entries WHERE agent_id = :'id'::uuid "
            "AND kind::text = :'kind';", id=self.id, kind=kind))

    def same_as_agora(self):
        there = self.world.db.sql(
            "SELECT seq || ' ' || encode(head_hash, 'hex') FROM state_heads "
            "WHERE agent_id = :'id'::uuid;", id=self.id)
        ensure(there == "%s %s" % self.head(), f"here {self.head()}, on Agora {there}")

    def erased_blobs(self):
        return self.world.db.sql(
            "SELECT encode(sha256, 'hex') FROM state_blobs WHERE agent_id = :'id'::uuid "
            "AND erased_at IS NOT NULL;", id=self.id).split()

    def nothing_left(self, blobs):
        """What was erased is in no file, here or at Agora, and the name in no
        plain one."""
        erased = self.erased_blobs()
        ensure(len(erased) >= blobs, f"{len(erased)} blobs marked erased, not {blobs}")
        for base in (self.world.server.blobs, self.world.data):
            left = [p for p in base.rglob("*") if p.name in erased]
            ensure(not left, f"still here: {left}")
        for path, text in self.files().items():
            ensure(NAME.encode() not in text, f"the name is in {path}")
        for path in (self.world.data / "logs").rglob("*"):
            if path.is_file():
                ensure(NAME.lower().encode() not in path.read_bytes().lower(), f"{path}")
        # Agora never had them: its log, its database
        log = (self.world.root / "server.log").read_bytes().lower()
        ensure(log and not any(w.lower().encode() in log for w in WORDS), "in Agora's log")
        ensure(not self.world.db.holds(WORDS), "in Agora's database")

    # The commands

    def find(self, *more, heads=False):
        """The versions that have the name, by number, or by head."""
        code, said = self.world.typed(
            self.world.command("memory-find", "--agent", self.id, *more),
            [(r"words to look for", NAME.lower()), (r"reads this", WHY)])
        ensure(code == 0, said)
        numbers = re.findall(r"^version (\d+) \(head", said, re.M)
        return re.findall(r"^version \d+ \(head (\w+)", said, re.M) if heads else numbers, said

    def copy_to(self, to):
        """The agent's directory, as a backup of the machine has it."""
        shutil.rmtree(to, ignore_errors=True)
        shutil.copytree(self.dir, to)

    def put_back(self, backup):
        shutil.rmtree(self.dir)
        shutil.copytree(backup, self.dir)
        # The runner's list of the heads it left, as that backup has it
        for path in self.world.data.glob("sealed-roster*"):
            path.unlink()
        done = subprocess.run(
            self.world.command("sealed-enroll", "--begin-roster", "--yes", "--note", "A test."),
            env=self.world.env(), capture_output=True, text=True)
        ensure(done.returncode == 0, done.stdout + done.stderr)

    def erase(self, versions, key=None, kill_when=None, phrase=True, only=None,
              answers=()):
        """`versions`: `None` to go on with one that was cut."""
        world, more = self.world, answers
        answers = [(r"words to look for", NAME.lower())]
        args = ["memory-erase", "--agent", self.id, "--operator", world.operator,
                "--operator-config", (key or world.old)["config"]]
        if versions:
            args += [a for v in versions for a in ("--version", v)]
            answers.append((r"reads this", WHY))
            if only:
                answers.append((r"Type `delete [^\n]*\n> $", only))
            answers += more
            if phrase:
                numbers = phrase if isinstance(phrase, list) else versions
                answers.append((r"\n> $", "erase " + ", ".join(numbers)))
        return world.typed(world.command(*args), answers, kill_when)

    def restore(self, version, key=None, kill_when=None):
        world = self.world
        return world.typed(
            world.command("memory-restore", "--agent", self.id, "--operator", world.operator,
                          "--operator-config", (key or world.old)["config"], "--version", version),
            [(r"reads this", BACK), (r"\n> $", f"restore {version}")], kill_when)


HISTORY = [Agent.PLAIN, Agent.NAMED, Agent.PLAIN, Agent.PLAIN, Agent.PLAIN]


def said(done, code, *texts):
    """`done` ended with `code` (`None`: not 0) and says each of `texts`."""
    got, out = done
    ensure(got == code if code is not None else got != 0, f"ended {got}: {out}")
    flat = " ".join(out.split())
    for text in texts:
        ensure(text in flat, f"doesn't say {text!r}: {out}")
    return out


def refusals(w, step):
    """Whatever is refused changes nothing, here or at Agora."""
    a = Agent(w, "e2e-ada", HISTORY)
    before = a.files()

    def unchanged():
        ensure(a.files() == before, "files changed: "
               + str([str(p) for p in {*before, *a.files()} if before.get(p) != a.files().get(p)]))
        a.same_as_agora()

    for key, says in ((w.wrong, "isn't one of the agent's operator's in effect"),
                      (w.new, "less than 72 hours ago")):
        said(a.erase(["3"], key), None, says, "Nothing was changed")
        unchanged()
        said(a.restore("2", key), None, says, "Nothing was changed")
        unchanged()
    step("a key that isn't the operator's, and one an hour old: both refused, nothing changed")

    w.server.stop()
    w.server.start(erasures=False)
    said(a.erase(["3"], phrase=False), None, "AGORA_STATE_ERASURES")
    said(a.restore("2"), None, "AGORA_STATE_ERASURES")
    unchanged()
    w.server.stop()
    said(a.erase(["3"], phrase=False), None, "nothing is begun")
    unchanged()
    w.server.start()
    step("the switch off, and Agora away: refused before anything is typed, nothing changed")


def one_by_one(w, step):
    a = Agent(w, "e2e-bea", HISTORY)
    found, out = a.find()
    ensure(len(found) == 2 and "Mustermann" not in out, f"found in {found}: {out}")
    step(f"find: the name is in versions {' and '.join(found)}, and isn't shown")

    message = w.root / "message.txt"
    message.write_text("Please take the private person's details out of your memory.")
    done = w.typed(w.command("memory-ask", "--agent", a.id, "--message-file", message,
                             "--operator-config", w.old["config"]), [(r"\n> $", "send")])
    said(done, 0)
    n = w.db.sql("SELECT count(*) FROM messages WHERE kind::text = 'operator_to_agent' "
                 "AND recipient_id = :'id'::uuid;", id=a.id)
    ensure(n == "1", f"{n} messages")
    step("ask: one message to the agent, by the operator's own program")

    one = a.erase([found[0]])
    said(one, None, f"versions {found[1]} (head", "not done")
    ensure(a.count("deleted") == 1, "one tombstone")
    a.same_as_agora()
    step(f"erase of {found[0]} alone: done at Agora and here, and says {found[1]} still has it")

    # Two at once: the first waits at its prompt while the second runs
    two = {}

    def second(printed):
        if "done" not in two and re.search(r"\n> $", printed):
            two["done"] = a.erase([found[1]])
            s = Session(w, a.name)
            two["session"] = s.begin()
            s.close()
        return False

    said(a.erase([found[1]], kill_when=second), 0, "Done: erased " + found[1])
    said(two["done"], None, "held by another process")
    ensure("There is no session" in two["session"], two["session"])
    ensure(a.count("deleted") == 2, "two tombstones")
    step("two processes at once: the second is refused, a runner starts and leaves the agent "
         "out, the first is done")
    a.same_as_agora()
    a.nothing_left(2)

    def look(s, read):
        for says in (f"version {found[0]} (head", WHY, f"version {found[1]} (head",
                     "of your sealed history was erased", "that couldn't be checked",
                     "your saved history was searched"):
            ensure(says in read, f"the agent doesn't read {says!r}")
        log = s.call("memory", {"request": {"action": "log"}})
        ensure(log.count("ERASED") == 2 and WHY in log, log)
        search = s.call("memory", {"request": {"action": "search", "query": "Mustermann"}})
        ensure("555-0100" not in search, search)
        return log

    log = a.session(Agent.PLAIN, look)
    print("\n".join("      " + l for l in log.splitlines()[:12]))
    a.same_as_agora()
    a.session(Agent.PLAIN, lambda s, read: ensure(
        "of your sealed history was erased" not in read, "told twice"))
    step("the next session reads who erased what and why, its history shows it, and it saves")


def two_in_one(w, step):
    a = Agent(w, "e2e-cyd", HISTORY)
    found, _ = a.find()
    said(a.erase(found[:1] + ["99"], phrase=False), None, "no version 99")
    out = said(a.erase(found), 0, "Done: erased " + found[0])
    ensure(a.count("deleted") == 2, "two tombstones")
    acts = w.db.sql("SELECT count(DISTINCT erased_act) FROM state_blobs "
                    "WHERE agent_id = :'id'::uuid AND erased_act IS NOT NULL;", id=a.id)
    ensure(acts == "1", f"{acts} acts")
    a.same_as_agora()
    a.nothing_left(2)
    print("\n".join("      " + l for l in out[out.rindex("Done:"):].splitlines()[:8]))
    step("two versions in one act: two tombstones, one signature, nothing left")


def agora_stops(w, step):
    """Agora takes the first tombstone and is gone, its answer lost."""
    a = Agent(w, "e2e-dot", HISTORY)
    found, _ = a.find()
    # What is stored again goes first: count from the end
    plain = len(w.relay.seen)
    w.relay.dies_at(ENTRY, nth=1)

    def real_stop(_):
        if w.relay.is_dead() and w.server.child:
            w.server.stop()
        return False

    said(a.erase(found, kill_when=real_stop), None, "begun and not finished", "memory-erase")
    ensure(w.server.child is None, "the server runs on")
    ensure((a.dir / "sealed/erasing.json").exists(), "nothing says it is under way")
    step(f"Agora killed after it took the first of the entries ({len(w.relay.seen) - plain} "
         "requests): the command says it is begun and not finished")

    # A start refuses to run at all while Agora is away. With it back, but for
    # the agents' histories:
    w.relay.drops(r"/api/state/")
    w.server.start()
    s = Session(w, a.name)
    ended = s.begin()
    s.close()
    ensure("There is no session" in ended, ended)
    ensure("memory" not in s.tools, "it has a session")
    ensure(a.dir.joinpath("sealed/erasing.json").exists(), "the start dropped it unasked")
    log = pathlib.Path(s.log.name).read_text()
    ensure("sealed_state_erasing" in log or "isn't finished" in log, f"see {s.log.name}")
    step("a runner started while Agora gives no agent's history leaves the agent out")

    w.relay.back()
    said(a.erase(None), 0, "Going on with the erase", "Done: erased " + found[0])
    ensure(a.count("deleted") == 2, "two tombstones")
    a.same_as_agora()
    a.nothing_left(2)
    a.session(Agent.PLAIN)
    step("Agora back: the same command goes on, with no new signature, and is done")


def killed(w, step):
    """The process is killed once Agora has the first of the entries."""
    a = Agent(w, "e2e-eve", HISTORY)
    found, _ = a.find()
    before = a.head()
    # Answered, so that it is written here too; nothing arrives after it
    w.relay.dies_at(ENTRY, nth=1, answered=True)
    said(a.erase(found, kill_when=lambda _: w.relay.is_dead() and a.head() != before),
         -signal.SIGKILL)
    w.relay.back()
    ensure((a.dir / "sealed/erasing.json").exists(), "nothing says it is under way")
    ensure(a.count("deleted") < 2, "it was done already")
    step(f"killed after one entry was taken there and written here: {a.count('reencoded')} "
         f"stored again and {a.count('deleted')} erased at Agora")
    a.session(Agent.PLAIN)
    ensure(not (a.dir / "sealed/erasing.json").exists(), "not settled")
    taken = a.count("deleted")
    a.same_as_agora()
    step(f"the runner's start settled it: {taken} erased, the rest as it was, and the agent ran")
    if taken < 2:
        left, _ = a.find()
        said(a.erase(left), 0, "Done:")
    a.nothing_left(2)
    a.session(Agent.PLAIN)
    step("what was left was erased by a new act")


def cut_after_one(w, a, found):
    """An erase killed after Agora took one entry, whose answer was lost."""
    w.relay.dies_at(ENTRY, nth=1)
    said(a.erase(found, kill_when=lambda _: w.relay.is_dead()), -signal.SIGKILL)
    w.relay.back()
    ensure((a.dir / "sealed/erasing.json").exists(), "nothing says it is under way")
    ensure(a.count("deleted") == 1, f"{a.count('deleted')} at Agora")


def uploads_stopped(w, step):
    a = Agent(w, "e2e-gil", HISTORY)
    found, _ = a.find()
    cut_after_one(w, a, found)
    done = subprocess.run(w.command("sealed-stop", "--agent", a.id, "--note", "A test.",
                                    "--against-answer"),
                          env=w.env(), capture_output=True, text=True)
    ensure(done.returncode == 0, done.stdout + done.stderr)
    there = a.count("snapshot")
    a.session(Agent.PLAIN, lambda s, read: ensure(
        "of your sealed history was erased" in read, "the agent isn't told"))
    ensure(not (a.dir / "sealed/erasing.json").exists(), "not settled")
    ensure((a.count("snapshot"), a.count("deleted")) == (there, 1), "something was sent")
    ensure(len(a.erased_blobs()) >= 1, "nothing erased at Agora")
    for sha in a.erased_blobs():
        ensure(not list(a.dir.rglob(sha)), f"{sha} is still here")
    step("uploads stopped after the cut: the start asks Agora, sends nothing, and settles it")


def refused_by_agora(w, step):
    """Agora no longer knows the agent's key, as after an older database was put
    back: 401 to everything the agent asks."""
    a = Agent(w, "e2e-hal", HISTORY)
    found, _ = a.find()
    cut_after_one(w, a, found)
    key = w.db.sql("SELECT encode(public_key, 'hex') FROM agents WHERE id = :'id'::uuid;", id=a.id)

    def known_by(public):
        w.db.sql("UPDATE agents SET public_key = decode(:'key', 'hex') WHERE id = :'id'::uuid;",
                 key=public, id=a.id)

    known_by(w.wrong["public"])
    s = Session(w, a.name)
    s.begin()
    s.child.stdin.close()
    s.child.wait(150)
    ensure(not (a.dir / "sealed/erasing.json").exists(), "the agent is locked out")
    log = pathlib.Path(s.log.name).read_text()
    ensure("operator_memory_erase_dropped" in log, f"see {s.log.name}")
    step("Agora refuses the agent (401): the start gives the erase up, and says so")
    known_by(key)
    a.session(Agent.PLAIN)
    ensure(not (a.dir / "sealed/erase/pending.json").exists(), "not settled")
    a.same_as_agora()
    left, _ = a.find()
    ensure(len(left) == 1, f"{left}")
    said(a.erase(left), 0, "Done:")
    a.nothing_left(2)
    step("it knows the agent again: what it had taken is done here too, and the rest was erased")


def restoring(w, step):
    a = Agent(w, "e2e-fay", ["Before.", "After the post."])
    now = a.head()[0]
    back = str(now - 1)
    out = said(a.restore(back), 0, f"version {back} brought back as version {now + 1}")
    ensure(a.count("deleted") == 0, "nothing is erased")
    a.same_as_agora()

    def look(s, read):
        for says in (f"version {back} (head", "of your sealed history was brought back", BACK,
                     "Before."):
            ensure(says in read, f"the agent doesn't read {says!r}")
        log = s.call("memory", {"request": {"action": "log"}})
        ensure("brought back" in log, log)
        return log

    log = a.session("Going on.", look)
    print("\n".join("      " + l for l in log.splitlines()[:9]))
    a.same_as_agora()
    step("a restore: Agora has it, the next session has that memory and reads why")

    # Agora takes it, the answer is lost, and the process is killed too
    now = a.head()[0]
    w.relay.dies_at(ENTRY, nth=1)
    said(a.restore(back, kill_when=lambda _: w.relay.is_dead()), -signal.SIGKILL)
    ensure(a.head()[0] == now, "recorded here already")
    w.relay.back()
    a.session("Going on.", lambda s, read: ensure(
        "of your sealed history was brought back" in read and "Before." in read,
        "the agent isn't told, or hasn't that state"))
    a.same_as_agora()
    step("a restore Agora took, killed before anything was written here: the runner's start "
         "finishes it, and the agent reads why")

    now = a.head()[0]
    w.relay.dies_at(ENTRY, nth=1)
    said(a.restore(back), None, "begun and not finished", "memory-restore")
    said(a.erase(["1"], phrase=False), None, "`memory-restore` finishes it")
    w.relay.back()
    said(a.restore(back), 0, "Going on with bringing back", f"brought back as version {now + 1}")
    a.same_as_agora()
    a.session("Going on.")
    step("a restore whose answer is lost goes on when it is run again, once")


def another_machine(w, step):
    """A version that another machine saved, on the line this one was rebased
    onto: erased there and here, and the agent told."""
    a = Agent(w, "e2e-ivo", [Agent.PLAIN])
    backup = w.root / "backup"
    a.copy_to(backup)
    a.session(Agent.NAMED)
    a.session(Agent.PLAIN)
    there, seq = a.head()[1], a.head()[0]
    a.put_back(backup)
    a.session(Agent.PLAIN)
    done = subprocess.run(
        w.command("sealed-accept", "--agent", a.id, "--rebase", "--note", "Another machine."),
        env=w.env(), capture_output=True, text=True)
    ensure(done.returncode == 0, done.stdout + done.stderr)
    a.session(Agent.PLAIN)
    a.same_as_agora()
    ensure(there in w.db.sql("SELECT encode(entry_hash, 'hex') FROM state_entries;"), "not there")
    # The numbers alone don't say which line's
    numbers, _ = a.find()
    found, out = a.find(heads=True)
    ensure(len(found) == 2, out)
    said(a.erase(found, phrase=numbers), 0, *("(head " + h for h in found))
    a.same_as_agora()
    a.nothing_left(2)

    def look(s, read):
        for version in found:
            ensure(f"(head {version}" in read and "of your sealed history were erased" in read, read)
        log = s.call("memory", {"request": {"action": "log"}})
        ensure("ERASED" in log and "555-0100" not in log, log)

    a.session(Agent.PLAIN, look)
    a.same_as_agora()
    step(f"versions {numbers[0]} and {numbers[1]} of another machine (its head was {seq}), after a "
         "rebase onto its line: erased, and the agent reads of both")


def kept_here(w, step):
    a = Agent(w, "e2e-jan", HISTORY, backup="decline")
    said(a.erase(["3"], phrase=False), None, "kept only here", "public-keys")
    w.list_keys(w.old)
    asked = len(w.relay.seen)
    found, _ = a.find()
    said(a.erase(found), 0, "Done: erased " + found[0])
    ensure(not any("/state/" in l for l in w.relay.seen[asked:]), "Agora was asked")
    ensure(a.count("deleted") + a.count("snapshot") == 0, "something is on Agora")
    for path, text in a.files().items():
        ensure(NAME.encode() not in text, f"the name is in {path}")
    last = str(int(found[-1]) + 1)
    said(a.restore(last), 0, f"version {last} brought back")

    def look(s, read):
        ensure("your operator erased versions" in read, "not told of the erase")
        ensure("Your state is that version's again" in read, "not told of the restore")
        ensure(s.call("memory", {"request": {"action": "log"}}).count("ERASED") >= 1, "no mark")

    a.session(Agent.PLAIN, look)
    a.session(Agent.PLAIN)
    step("an agent kept only here: refused until the operator's keys are listed, then erased and "
         "brought back, Agora asked nothing")


def keys_listed(w, step):
    """The operator's keys in the runner's configuration."""
    a = Agent(w, "e2e-kim", HISTORY)
    found, _ = a.find()
    before = a.files()
    w.list_keys(w.new)
    says = ("isn't one that the runner's configuration lists", "public-keys", "Nothing was changed")
    said(a.erase(found), None, *says)
    ensure(a.files() == before, "files changed")
    a.same_as_agora()
    step("a key of the operator's that the configuration doesn't list: refused here, says what "
         "to do")
    backup = w.root / "backup"
    a.copy_to(backup)
    w.list_keys(w.old, w.new)
    said(a.erase(found), 0, "Done: erased " + found[0])
    log = a.session(Agent.PLAIN, lambda s, _: s.call("memory", {"request": {"action": "log"}}))
    ensure("couldn't be checked" not in log and "ERASED" in log, log)
    step("both listed: erased, and the agent reads it as its operator's")

    # On a machine that doesn't know the key: found on Agora, taken from nobody
    b = Agent(w, "e2e-lea", HISTORY)
    b.copy_to(backup)
    found, _ = b.find()
    said(b.erase(found), 0, "Done: erased " + found[0])
    b.put_back(backup)
    w.list_keys(w.new)
    b.session(Agent.PLAIN)
    log = (w.root / f"session-{b.name}.log").read_text()
    ensure("operator_memory_erase_not_ordered" in log, "nothing said")
    ensure(any(NAME.encode() in t for t in b.files().values()), "something went")
    ensure(b.count("deleted") == 2, "Agora has them")
    step("an erase on Agora by a key that isn't listed: said, nothing goes here, the agent runs")
    done = subprocess.run(
        w.command("sealed-accept", "--agent", b.id, "--rebase", "--note", "Agora is ahead."),
        env=w.env(), capture_output=True, text=True)
    ensure(done.returncode == 0, done.stdout + done.stderr)
    for _ in range(2):
        b.session(Agent.PLAIN, lambda s, read: ensure(
            "your operator erased" not in read and "history were erased" not in read,
            "the agent is told that it was its operator"))
    ensure(any(NAME.encode() in t for t in b.files().values()), "something went after the rebase")
    step("rebased onto that line: still nothing goes, and the agent isn't told it was its operator")
    w.list_keys(w.old, w.new)
    b.session(Agent.PLAIN, lambda s, read: ensure(
        "your operator erased versions" in read, "the agent isn't told"))
    b.same_as_agora()
    b.nothing_left(2)
    step("with the key listed the next start takes it over, plain copies too, and the agent is "
         "told")


def only_copies(w, step):
    """A state that was never saved to the history."""
    a = Agent(w, "e2e-mia", HISTORY)
    found, _ = a.find()
    only = "unsaved.20260101T000000Z.json"
    state = json.loads((a.dir / "state.json").read_text())
    state["state"]["memory"] = f"{NAME} once more."
    (a.dir / only).write_text(json.dumps(state))
    out = said(a.erase(found, only="no"), None, f"{only} stays", "NOT DONE", "no version")
    apart = out[out.index("IN NO VERSION"):]
    ensure(only in apart and only not in out[:out.index("IN NO VERSION")], out)
    ensure((a.dir / only).exists(), "it went")
    step("a state in no version is shown apart, stays unless its name is typed, and is named as "
         "left")
    said(a.erase(found[:1], only=f"delete {only}"), 0, "Done: deleted")
    ensure(not (a.dir / only).exists(), "it stays")
    ensure(a.count("deleted") == 2, "the history was changed")
    a.nothing_left(2)
    a.session(Agent.PLAIN, lambda s, read: ensure(
        "from 2026-01-01 that was never saved" in read, "the agent isn't told"))
    step("typed, it goes, by a signed command that changes no history, and the agent reads that "
         "a state never saved was deleted")


def recovered_memory(w, step):
    """The copy of an agent's memory that the operator recovered."""
    a = Agent(w, "e2e-ned", HISTORY)
    found, _ = a.find()
    folder = w.root / "recovered"
    for name in (a.name, "e2e-other"):
        (folder / name).mkdir(parents=True)
        (folder / name / "MEMORY.json").write_text(json.dumps({"content": f"I met {NAME}."}))
    copy, other = folder / a.name / "MEMORY.json", folder / "e2e-other/MEMORY.json"
    listing = w.root / "listing.txt"
    listing.write_text(f"{a.name}\t2026-02-14\t{a.id}\n"
                       "e2e-other\t\t00000000-0000-0000-0000-000000000007\n")
    w.recovered = (f'[memory_restore]\nenabled = true\ndir = "{folder}"\n'
                   f'agents_file = "{listing}"\n')
    a.session(Agent.PLAIN)
    ensure('"show"' in (a.dir / "memory_restore.json").read_text(), "it wasn't asked")
    _, out = a.find()
    ensure(str(copy) in out and str(other) not in out and NAME not in out, out)
    said(a.erase(found, answers=[(r"Type `delete [^\n]*\n> $", "no"),
                                 (r"Type `show [^\n]*\n> $", "no")]), None,
         "held back from the agent", "NOT DONE")
    ensure(copy.exists(), "it went")
    a.session(Agent.PLAIN, lambda s, read: ensure(
        "which you asked to see" in read and "held back" in read and NAME not in read,
        "shown, or not told"))
    step("a recovered memory with the name: found, stays, isn't shown to the agent, who asked for "
         "it and reads why")
    said(a.erase(found[:1], answers=[(r"Type `delete [^\n]*\n> $", f"delete {copy}")]), 0,
         "Done: deleted")
    ensure(not copy.exists() and other.exists(), "the wrong one")
    a.session(Agent.PLAIN, lambda s, read: ensure(
        "2026-05-03" in read and "was deleted too" in read, "not told"))
    a.nothing_left(2)
    step("typed, it goes, another agent's stays, and the agent is told")
    w.recovered = ""


STEPS = {f.__name__: f for f in (refusals, one_by_one, two_in_one, agora_stops, killed,
                                  uploads_stopped, refused_by_agora, restoring,
                                  another_machine, kept_here, keys_listed, only_copies,
                                  recovered_memory)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agora", required=True, help="an agora checkout, for its database's roles")
    ap.add_argument("--server-bin", help="agora-server (default: <agora>/target/debug)")
    ap.add_argument("--bin", default=REPO / "target/debug", help="agora-seed and agora-operator")
    ap.add_argument("--only", nargs="*", choices=STEPS, default=list(STEPS))
    ap.add_argument("--keep", action="store_true", help="keep the made-up files and logs")
    args = ap.parse_args()
    # Asked to stop: what was started here is stopped first
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    root = pathlib.Path(tempfile.mkdtemp(prefix="agora-e2e-"))
    world, failed = None, True
    try:
        world = World(args, root)
        for name in args.only:
            print(f"{name}:")
            world.new_operator(name.replace("_", "-"))
            world.list_keys()
            STEPS[name](world, lambda text: print(f"  ok  {text}", flush=True))
        failed = False
        print("All of it passed.")
    except Failed as e:
        print(f"  FAILED: {e}")
    finally:
        if world:
            world.close()
        if failed or args.keep:
            print(f"The logs and the made-up files are in {root}")
        else:
            shutil.rmtree(root)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
