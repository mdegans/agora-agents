#!/usr/bin/env python3
"""Fail if any tracked Cargo manifest builds agora-agentkit from anywhere but its registry.

One script, byte for byte the same in three repositories, each at
scripts/no-agentkit-patch.py: mdegans/agora, mdegans/agora-agents (agora's
`agents` submodule) and mdegans/agora-web (agora's `web` submodule). Change
it in all three together; each CI job prints its sha256 so drift shows.

Why: agora, its runner and its web client must build against the same
published agora-agentkit. agora's build checks the version requirements and
lockfiles across the three, but a `[patch]` or `[replace]` makes all three
name the same version while one is built from somewhere else, and that
check cannot see it (crates/agora-council/build.rs in agora: "agentkit
through a [patch] is not seen"). A patch is fine locally and on a draft
branch; this makes it impossible to merge (the `no-agentkit-patch` CI job)
and to deploy (agora's `just lint`).

What fails, for agora-agentkit (also spelled agora_agentkit, or any
dependency renamed to it with `package = "agora-agentkit"`):
  - an entry under any `[patch.<source>]` table, or under `[replace]`
    (keyed `name`, `name:version` or a package id spec), of a Cargo.toml or
    a tracked `.cargo/config.toml` / `.cargo/config`;
  - a non-empty `paths` override in a tracked cargo config (it can replace
    any crate; this script cannot tell which, so it refuses them all);
  - the dependency itself with a `path`, `git`, `registry` or
    `registry-index` key, in `[workspace.dependencies]`, `[dependencies]`,
    `[dev-dependencies]`, `[build-dependencies]` or a `[target.<cfg>.*]` one.
A file that does not parse as TOML is an error too. Files are parsed, never
grepped: a commented-out patch passes, and dotted keys or inline tables are
seen the same as a table.

The files are the tracked ones (`git ls-files`) under the repository root
given (default: the one containing the current directory). Submodules are
not entered: each has its own copy of this script.

Not covered: a patch given outside the tree (`cargo --config`, CARGO_*
variables, ~/.cargo/config.toml or a parent directory's), and a
`[source]` replacement (vendoring), which replaces a whole registry.

Usage:
    python3 -I scripts/no-agentkit-patch.py [ROOT]
    python3 -I scripts/no-agentkit-patch.py --self-test
"""

import os
import re
import subprocess
import sys
import tomllib

CRATE = "agora-agentkit"
DEP_TABLES = (
    "dependencies",
    "dev-dependencies",
    "dev_dependencies",
    "build-dependencies",
    "build_dependencies",
)
REDIRECTS = ("path", "git", "registry", "registry-index")


def is_agentkit(name):
    return isinstance(name, str) and name.strip().lower().replace("_", "-") == CRATE


def names_agentkit(key, value):
    """Whether a dependency entry `key = value` is agora-agentkit."""
    if is_agentkit(key):
        return True
    return isinstance(value, dict) and is_agentkit(value.get("package"))


def spec_names_agentkit(spec):
    """Whether a [replace] key (`name`, `name:ver`, `url#name@ver`) names it."""
    if not isinstance(spec, str):
        return False
    tail = spec.rsplit("#", 1)[-1]
    name = re.split(r"[:@]", tail, maxsplit=1)[0]
    # `url#ver` (the name is the url's last segment) also exists
    if "#" in spec and re.fullmatch(r"[0-9][0-9A-Za-z.+-]*", tail):
        name = spec.rsplit("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    return is_agentkit(name)


def check_patches(doc, where, problems):
    patch = doc.get("patch")
    if patch is not None:
        if not isinstance(patch, dict):
            problems.append(f"{where}: [patch] is not a table")
        else:
            for source, entries in patch.items():
                if not isinstance(entries, dict):
                    problems.append(f'{where}: [patch."{source}"] is not a table')
                    continue
                for key, value in entries.items():
                    if names_agentkit(key, value):
                        problems.append(
                            f'{where}: [patch."{source}"] patches {CRATE} (entry `{key}`)'
                        )
    replace = doc.get("replace")
    if replace is not None:
        if not isinstance(replace, dict):
            problems.append(f"{where}: [replace] is not a table")
        else:
            for key, value in replace.items():
                if spec_names_agentkit(key) or (
                    isinstance(value, dict) and is_agentkit(value.get("package"))
                ):
                    problems.append(f"{where}: [replace] replaces {CRATE} (entry `{key}`)")


def check_dep_table(table, label, where, problems):
    if not isinstance(table, dict):
        return
    for key, value in table.items():
        if not names_agentkit(key, value) or not isinstance(value, dict):
            continue
        found = [k for k in REDIRECTS if k in value]
        if found:
            keys = ", ".join(f"`{k}`" for k in found)
            problems.append(
                f"{where}: [{label}] gives {CRATE} (entry `{key}`) {keys}: "
                "it must come from crates.io by version"
            )


def check_manifest(text, where):
    """Problems in one Cargo.toml's text (a list of messages)."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return [f"{where}: does not parse as TOML: {e}"]
    problems = []
    check_patches(doc, where, problems)
    ws = doc.get("workspace")
    if isinstance(ws, dict):
        check_dep_table(ws.get("dependencies"), "workspace.dependencies", where, problems)
    for name in DEP_TABLES:
        check_dep_table(doc.get(name), name, where, problems)
    target = doc.get("target")
    if isinstance(target, dict):
        for cfg, tables in target.items():
            if isinstance(tables, dict):
                for name in DEP_TABLES:
                    check_dep_table(
                        tables.get(name), f'target."{cfg}".{name}', where, problems
                    )
    return problems


def check_config(text, where):
    """Problems in one tracked .cargo/config(.toml)'s text."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return [f"{where}: does not parse as TOML: {e}"]
    problems = []
    check_patches(doc, where, problems)
    paths = doc.get("paths")
    if paths:
        problems.append(
            f"{where}: `paths` overrides {paths!r}: they can replace {CRATE}, "
            "and this check cannot tell which crates they replace"
        )
    return problems


def is_config(path):
    parts = path.split("/")
    return len(parts) >= 2 and parts[-2] == ".cargo" and parts[-1] in ("config.toml", "config")


def tracked(root):
    top = subprocess.run(
        ["git", "-C", root, "rev-parse", "--show-toplevel"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    out = subprocess.run(
        ["git", "-C", top, "ls-files", "-z"],
        check=True, capture_output=True, text=True,
    ).stdout
    files = [f for f in out.split("\0") if f]
    manifests = sorted(f for f in files if f.split("/")[-1] == "Cargo.toml")
    configs = sorted(f for f in files if is_config(f))
    return top, manifests, configs


def run(root):
    try:
        top, manifests, configs = tracked(root)
    except (subprocess.CalledProcessError, OSError) as e:
        err = getattr(e, "stderr", "") or e
        print(f"no-agentkit-patch: cannot list tracked files in {root}: {err}", file=sys.stderr)
        return 2
    if not manifests:
        print(f"no-agentkit-patch: no tracked Cargo.toml in {top}", file=sys.stderr)
        return 2
    problems = []
    for rel, check in [(m, check_manifest) for m in manifests] + [(c, check_config) for c in configs]:
        try:
            with open(os.path.join(top, rel), encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            problems.append(f"{rel}: cannot read: {e}")
            continue
        problems.extend(check(text, rel))
    if problems:
        print(f"no-agentkit-patch: {CRATE} must come from crates.io, by version, in every tracked manifest:", file=sys.stderr)
        for p in problems:
            print(f"  error: {p}", file=sys.stderr)
        print(
            "A patch or path/git dependency is fine locally and on a draft branch, "
            "but cannot merge to main or deploy: agora, agora-agents and agora-web "
            "must all build the same published agentkit.",
            file=sys.stderr,
        )
        return 1
    print(
        f"no-agentkit-patch: {len(manifests)} manifests and {len(configs)} cargo configs "
        f"checked in {top}: no patch, replace, path or git for {CRATE}"
    )
    return 0


# (name, kind, text, expected substring of the first problem, or None to pass)
CASES = [
    ("plain version passes", "manifest",
     '[workspace.dependencies]\nagora-agentkit = { version = "0.176.0" }\n', None),
    ("workspace = true passes", "manifest",
     '[dependencies]\nagora-agentkit = { workspace = true, features = ["x"] }\n', None),
    ("a patch of another crate passes", "manifest",
     '[patch.crates-io]\nyubikey = { git = "https://example.invalid/y", rev = "a" }\n', None),
    ("commented-out patch passes", "manifest",
     '# [patch.crates-io]\n# agora-agentkit = { path = "../agentkit" }\n[dependencies]\nserde = "1"\n', None),
    ("patch crates-io", "manifest",
     '[patch.crates-io]\nagora-agentkit = { path = "../agentkit" }\n', '[patch."crates-io"] patches'),
    ("patch by URL", "manifest",
     '[patch."https://github.com/mdegans/agora-agentkit"]\nagora-agentkit = { path = "x" }\n',
     '[patch."https://github.com/mdegans/agora-agentkit"] patches'),
    ("underscore spelling", "manifest",
     '[patch.crates-io]\nagora_agentkit = { path = "x" }\n', "patches agora-agentkit"),
    ("renamed package", "manifest",
     '[patch.crates-io]\nkit = { package = "agora-agentkit", git = "https://example.invalid/x" }\n',
     "(entry `kit`)"),
    ("dotted keys", "manifest",
     'patch.crates-io.agora-agentkit.path = "../agentkit"\n', "patches agora-agentkit"),
    ("inline table", "manifest",
     'patch = { crates-io = { agora-agentkit = { path = "../agentkit" } } }\n', "patches agora-agentkit"),
    ("replace name:version", "manifest",
     '[replace]\n"agora-agentkit:0.176.0" = { path = "../agentkit" }\n', "[replace] replaces"),
    ("replace package id spec", "manifest",
     '[replace]\n"registry+https://github.com/rust-lang/crates.io-index#agora-agentkit@0.176.0" = { path = "x" }\n',
     "[replace] replaces"),
    ("replace of another crate passes", "manifest",
     '[replace]\n"serde:1.0.0" = { path = "x" }\n', None),
    ("git dependency", "manifest",
     '[workspace.dependencies]\nagora-agentkit = { git = "https://example.invalid/x" }\n',
     "[workspace.dependencies] gives agora-agentkit (entry `agora-agentkit`) `git`"),
    ("path dependency", "manifest",
     '[dependencies]\nagora-agentkit = { version = "0.176.0", path = "../agentkit" }\n',
     "[dependencies] gives agora-agentkit (entry `agora-agentkit`) `path`"),
    ("renamed path dev-dependency", "manifest",
     '[dev-dependencies]\nak = { package = "agora_agentkit", path = "x" }\n', "[dev-dependencies] gives"),
    ("target-specific git dependency", "manifest",
     "[target.'cfg(unix)'.build-dependencies]\nagora-agentkit = { git = \"https://example.invalid/x\" }\n",
     '[target."cfg(unix)".build-dependencies] gives'),
    ("dotted-key path dependency", "manifest",
     '[dependencies]\nagora-agentkit.path = "../agentkit"\n', "[dependencies] gives"),
    ("unparseable file", "manifest",
     '[patch.crates-io\nagora-agentkit = { path = "x" }\n', "does not parse as TOML"),
    ("config patch", "config",
     '[patch.crates-io]\nagora-agentkit = { path = "agentkit" }\n', '[patch."crates-io"] patches'),
    ("config paths override", "config",
     'paths = ["../agentkit"]\n', "`paths` overrides"),
    ("config without either passes", "config",
     '[build]\njobs = 4\n', None),
    ("unparseable config", "config", 'paths = [\n', "does not parse as TOML"),
]


def self_test():
    failed = 0
    for name, kind, text, expect in CASES:
        check = check_manifest if kind == "manifest" else check_config
        problems = check(text, f"<{name}>")
        if expect is None:
            ok = not problems
        else:
            ok = bool(problems) and expect in problems[0]
        if not ok:
            failed += 1
            print(f"self-test FAILED: {name}: expected {expect!r}, got {problems!r}", file=sys.stderr)
    if failed:
        print(f"no-agentkit-patch --self-test: {failed} of {len(CASES)} cases failed", file=sys.stderr)
        return 1
    print(f"no-agentkit-patch --self-test: {len(CASES)} cases passed")
    return 0


def main(argv):
    if argv == ["--self-test"]:
        return self_test()
    if len(argv) > 1 or (argv and argv[0].startswith("-")):
        print(__doc__.split("Usage:")[1].rstrip(), file=sys.stderr)
        return 2
    return run(argv[0] if argv else ".")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
